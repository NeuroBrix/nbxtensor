"""Tensor - Tensor type for --triton mode.

Wraps raw CUDA device pointers with shape/strides/dtype metadata.
All metadata ops are pure Python CPU computation.
Triton kernels receive Tensor via .data_ptr() and .dtype.

Dependencies: ctypes (stdlib), math (stdlib), triton (lazy, for dtype mapping).

Weight loading: safetensors → numpy → cudaMemcpy H2D → Tensor
Allocation: raw cudaMalloc via ctypes
Metadata ops: pure Python stride/shape computation
"""
from __future__ import annotations


import re
import bisect          # module level, NOT inside the range helpers: they run on the
                      # finalizer path, and at interpreter shutdown `sys.meta_path` is
                      # None, so a function-level import raises ImportError AFTER the
                      # cudaFree has already happened - aborting the bookkeeping that
                      # follows it and printing a traceback that can mask a real
                      # [NBX-CUDA-ERROR] from the same free (observed 2026-09-18).
import ctypes
import functools
import math
import struct
import sys
import threading
from enum import IntEnum
from typing import Dict, List, Optional, Sequence, Tuple

from nbxtensor.shape import (
    MAX_NDIM,
    broadcast_strides,
    contiguous_strides,
    is_contiguous,
    max_linear_offset,
    slice_bounds,
    view_shape,
    view_strides,
)
from nbxtensor.dtype.nbx_dtype import (DType, _COMPLEX_DTYPES, _DTYPE_FROM_STR, _DTYPE_SIZES,  # noqa: F401
                                      _DTYPE_TYPESTR, _FLOATING_DTYPES, _NUMPY_DTYPE_MAP, dtype_size, parse_dtype)
from nbxtensor.memory.allocator import DeviceAllocator  # noqa: F401
from nbxtensor.memory import allocator as _alloc
from nbxtensor.backend.launch_grid import AXIS_LIMIT, axis_slices
from nbxtensor.backend import launcher as _launcher, runtime as _rt, capabilities as _caps, faults as _faults  # noqa: F401
import logging

__all__ = [
    "Tensor", "empty", "zeros", "ones", "empty_like", "zeros_like", "ones_like", "cat", "stack",
]

_FROM_NUMPY_NP = None
_IS_CPU_DEVICE_FN = None

_log = logging.getLogger(__name__)


# ============================================================================
# TRITON DTYPE MAPPING (lazy import)
# ============================================================================

_TL_DTYPE_MAP = None
# The `struct` spelling of one element (Tensor.item); bfloat16 has none.
_ITEM_FORMATS = {DType.float16: 'e', DType.float32: 'f', DType.float64: 'd', DType.int8: 'b', DType.int16: 'h',
                 DType.int32: 'i', DType.int64: 'q', DType.uint8: 'B', DType.bool_: '?', DType.complex64: 'ff',
                 DType.complex128: 'dd'}
# The integer that reads an element of each width as its bits (Tensor.bits).
_BITS_OF_WIDTH = {1: DType.uint8, 2: DType.int16, 4: DType.int32, 8: DType.int64}


def _get_tl_dtype(nbx_dtype: DType):
    """Map DType → triton.language dtype. Lazy import of triton."""
    global _TL_DTYPE_MAP
    if _TL_DTYPE_MAP is None:
        import triton.language as tl
        _TL_DTYPE_MAP = {
            DType.float16: tl.float16,
            DType.bfloat16: tl.bfloat16,
            DType.float32: tl.float32,
            DType.float64: tl.float64,
            DType.int8: tl.int8,
            DType.int16: tl.int16,
            DType.int32: tl.int32,
            DType.int64: tl.int64,
            DType.uint8: tl.uint8,
            DType.bool_: tl.uint8,  # bool stored as uint8 (same as PyTorch)
            # a complex element is a pair of floats and a kernel only ever sees the pair: the type of one of its floats
            DType.complex64: tl.float32,
            DType.complex128: tl.float64,
        }
    result = _TL_DTYPE_MAP.get(nbx_dtype)
    if result is None:
        raise TypeError(f"no Triton type corresponds to the library dtype {nbx_dtype!r}")
    return result


def _cast_before_a_store(src: DType, dst: DType) -> bool:
    """Whether a source of dtype `src` is cast before it is written into a `dst` of another dtype: a complex element is
    a pair the copy kernel does not convert, and a boolean says "not zero", which a store into its byte does not."""
    return src in _COMPLEX_DTYPES or dst in _COMPLEX_DTYPES or dst == DType.bool_


# ============================================================================
# STRIDED COPY
# ============================================================================

# Shape/stride metadata buffers, keyed by (values, device). Never
# evicted - a frozen replay plan records raw device pointers inside its
# recorded kernel launches, so a freed buffer would leave the plan
# pointing at reclaimed memory. See _upload_int64_array. Dropped only with
# the device's context (_drop_int64_arrays), when the memory is gone anyway.
_INT64_ARRAY_CACHE: dict = {}


def _drop_int64_arrays(device_idx: Optional[int] = None) -> None:
    """Forget the shape/stride buffers of one device (None: of every device): its context was given back, or the
    runtime that allocated them is being dropped, and their addresses died with it."""
    for key in [k for k in _INT64_ARRAY_CACHE if device_idx is None or k[1] == int(device_idx)]:
        del _INT64_ARRAY_CACHE[key]


def _saturating_cast(src_dtype, dst_dtype) -> bool:
    """The protected float16 downcast (clamp finite values to ±65504) -
    the triton mirror of the compiled DtypeEngine's conversion contract,
    decided once here for every cast path (`.to`, `copy_`, `__setitem__`)."""
    return (dst_dtype == DType.float16
            and src_dtype in (DType.float32, DType.float64, DType.bfloat16))


def _copy_nd_cpu(src: 'Tensor', dst: 'Tensor', *, allow_overlap: bool = False) -> None:
    """Copy host tensor `src` into host tensor `dst` (any strides, broadcast, or dtype cast via Tensor.to)."""
    if dst._numel == 0:
        return
    if not allow_overlap and any(d > 1 and st == 0 for d, st in zip(dst._shape, dst._strides)):
        raise RuntimeError(
            "unsupported operation: more than one element of the written-to tensor refers to a single memory location.")
    if not allow_overlap and src.shares_storage(dst):
        if (src.data_ptr() == dst.data_ptr() and tuple(src._shape) == tuple(dst._shape)
                and tuple(src._strides) == tuple(dst._strides) and src._dtype == dst._dtype):
            return
        src_esz, dst_esz = dtype_size(src._dtype), dtype_size(dst._dtype)
        src_lo = src.data_ptr()
        src_hi = src_lo + (1 + sum((d - 1) * st for d, st in zip(src._shape, src._strides) if d > 0)) * src_esz
        dst_lo = dst.data_ptr()
        dst_hi = dst_lo + (1 + sum((d - 1) * st for d, st in zip(dst._shape, dst._strides) if d > 0)) * dst_esz
        if src_lo < dst_hi and dst_lo < src_hi:
            raise RuntimeError(
                "unsupported operation: some elements of the input tensor and the written-to tensor refer to a single "
                "memory location. Please clone() the tensor before performing the operation.")
    import numpy as np
    if src._dtype != dst._dtype:
        src = src.to(dst._dtype)
    esz = dtype_size(dst._dtype)
    src_c = src.contiguous()
    raw = np.ctypeslib.as_array(
        ctypes.cast(src_c.data_ptr(), ctypes.POINTER(ctypes.c_ubyte)),
        shape=(src_c._nbytes,),
    ).reshape(tuple(src_c._shape) + (esz,))
    src_bytes = np.broadcast_to(raw, tuple(dst._shape) + (esz,))

    if dst.is_contiguous() and src_bytes.flags.c_contiguous:
        ctypes.memmove(dst.data_ptr(), src_bytes.ctypes.data, dst._nbytes)
        return
    max_elem_offset = 1 + sum(
        (dim - 1) * st for dim, st in zip(dst._shape, dst._strides)
        if dim > 0)
    dst_raw = np.ctypeslib.as_array(
        ctypes.cast(dst.data_ptr(), ctypes.POINTER(ctypes.c_ubyte)),
        shape=(max_elem_offset * esz,),
    )
    dst_view = np.lib.stride_tricks.as_strided(
        dst_raw,
        shape=tuple(dst._shape) + (esz,),
        strides=tuple(s * esz for s in dst._strides) + (1,),
    )
    dst_view[...] = src_bytes.copy() if src_c.shares_storage(dst) else src_bytes


def _copy_to_host(src: 'Tensor', dst: 'Tensor') -> None:
    """Write device tensor `src` into host tensor `dst`: the one rule of `copy_` and `__setitem__`.

    A contiguous destination of the source's shape and dtype is written in place, by one device-to-host copy and with
    no host buffer (a source that is not contiguous is laid out on its device first). Any other destination - strided,
    of another dtype, or wider than a source to broadcast - takes the source's own elements on the host once, pinned as
    the destination is, and `_copy_nd_cpu` places them. A shape that does not broadcast is refused, an empty one too.
    """
    src.expand(*dst._shape)                    # refuses a shape that does not broadcast; moves nothing
    if dst._numel == 0:
        return
    if dst.is_contiguous() and src._dtype == dst._dtype and tuple(src._shape) == tuple(dst._shape):
        src = src if src.is_contiguous() else src.contiguous()
        _read_bytes(src, dst.data_ptr())
        return
    _copy_nd_cpu(src.to_host(pinned=dst._pinned), dst)


def _copy_on_card(src: 'Tensor', dst: 'Tensor') -> None:
    """Write the bytes of `src` over those of `dst`, both contiguous, of one size and on one card: the one rule of
    `clone`, `copy_` and `__setitem__`. The copy joins the queue of the card that is current when it is asked: that card
    is made theirs first, so that it runs after what was launched on them and before what is launched next."""
    _rt.set_device(dst)
    DeviceAllocator.memcpy(dst.data_ptr(), src.data_ptr(), dst._nbytes)


def _on_card_of(t: 'Tensor', act, *args) -> None:
    """`act(*args)`, a fill or a copy asked of the runtime, on the card of device tensor `t`. Either joins the queue of
    the card that is current when it is asked, and nothing orders two cards' queues: on another card's, a fill lands
    after the write that follows it and a read comes before the write it follows. The card that was current is current
    again on return, as `empty` leaves it: what is allocated next without a device stays where it was."""
    card = t._device_idx
    if card == _rt._cached_device_idx():
        act(*args)
        return
    previous = DeviceAllocator.get_device()
    if previous == card:
        act(*args)
        return
    DeviceAllocator.set_device(card)
    try:
        act(*args)
    finally:
        DeviceAllocator.restore_device(previous)


def _fill_bytes(t: 'Tensor', value: int) -> None:
    """Every byte of contiguous device tensor `t` set to `value`, in the queue of its card (`_on_card_of`): the one rule
    of `zeros`, of a fill with 0 and of the mark an index selection leaves. The address alone does not say the card, so
    the rule is here and not in `DeviceAllocator.fill_device_bytes`."""
    _on_card_of(t, DeviceAllocator.fill_device_bytes, t.data_ptr(), value, t._nbytes)


def _read_bytes(t: 'Tensor', host_address: int) -> None:
    """The bytes of contiguous device tensor `t` written at `host_address`, after what was launched on its card
    (`_on_card_of`), and the device faults checked: the one read of `to_host`, `numpy` and `_copy_to_host`."""
    _on_card_of(t, DeviceAllocator.memcpy, host_address, t.data_ptr(), t._nbytes, 2)
    # A device result crossing to the host is an observation, and a D2H copy has already flushed. Checking here rather
    # than only at `sync_device` matters because a decode never calls that: it reads its logits, and this is that read.
    _faults.check_device_faults()


def _copy_nd(src: 'Tensor', dst: 'Tensor'):
    """Copy `src` into `dst` - any strides on either side, `src` broadcast
    to `dst`'s shape, the dtype converted on the store - in ONE launch.

    Real dtypes only: a complex source keeps the contiguous-then-cast
    path (the kernel sees a float pointer, and a complex cast is a pair
    of floats per element that `copy_kernel` already handles).
    """
    import triton
    from nbxtensor._impl.ops.strided_copy import strided_copy_nd_kernel

    if tuple(src._shape) != tuple(dst._shape):
        src = src.expand(*dst._shape)
    ndim = dst.ndim
    if ndim > MAX_NDIM:
        raise RuntimeError(
            f"Tensor._copy_nd: ndim={ndim} exceeds the PyTorch hard limit "
            f"of {MAX_NDIM}. Please open an issue with the model name and the place it was raised.")
    n = dst._numel
    if n == 0:
        return
    if ndim == 0:
        # a scalar: one element, both offsets 0 - a rank-1 walk of extent 1
        shape, sst, dst_st = (1,), (0,), (0,)
        ndim = 1
    else:
        shape, sst, dst_st = tuple(dst._shape), tuple(src._strides), tuple(dst._strides)
    shape_buf = _upload_int64_array(shape, dst._device_idx)
    src_stride_buf = _upload_int64_array(sst, dst._device_idx)
    dst_stride_buf = _upload_int64_array(dst_st, dst._device_idx)
    _m = _ew_meta(n)                 # the certified tile of the count's class (ops/elementwise_launch.py)
    BLOCK = _m['BLOCK_SIZE']
    _rt.set_device(dst)
    strided_copy_nd_kernel[_ew_grid_of(_per_tile(n))](
        src, dst, n, shape_buf, src_stride_buf, dst_stride_buf,
        BLOCK_SIZE=BLOCK, num_warps=_m['num_warps'], NDIM=ndim,
        SATURATE_F16=_saturating_cast(src._dtype, dst._dtype),
        WIDE=_index_wide(n, max_linear_offset(shape, sst), max_linear_offset(shape, dst_st)))


def _ew_grid_of(*axes):
    """`ops/elementwise_launch.ew_grid_of`, imported at use (that module imports this one)."""
    from nbxtensor._impl.ops.elementwise_launch import ew_grid_of
    return ew_grid_of(*axes)


def _per_tile(n: int, times: int = 1):
    """`elementwise_launch.per_tile`, imported at use."""
    from nbxtensor._impl.ops.elementwise_launch import per_tile
    return per_tile(n, times)


_EW_META_CACHE: dict[int, dict] = {}


def _ew_meta(n: int) -> dict:
    """An element-wise launch's certified tile and warps (`ops/elementwise_launch.ew_meta`), imported at use: that
    module resolves through an autotuner that allocates its scratch here."""
    hit = _EW_META_CACHE.get(n)
    if hit is not None:
        return hit
    from nbxtensor._impl.ops.elementwise_launch import ew_meta
    res = _EW_META_CACHE[n] = ew_meta(n)
    return res


def _upload_int64_array(values, device_idx: int) -> 'Tensor':
    """Upload a small tuple/list of ints to the GPU as a contiguous
    int64 Tensor. Used to hand shape and stride vectors to the N-D
    strided_copy / strided_scatter kernels.

    Zero-torch: goes through `Tensor.from_numpy`, which internally
    uses `DeviceAllocator.alloc_device` + `DeviceAllocator.memcpy` (via
    `_GPU_BACKENDS`).

    MEMOISED by value. The original form allocated, uploaded and freed a
    fresh buffer per call, on the reasoning that "200 bytes per upload is
    amortised across a whole forward pass (< 1 ms total)". Measured on
    2026-08-20 that reasoning does not hold: `strided_copy` runs ~757
    times per decode token on the canonical 30B row, so these metadata
    uploads were **616 host-to-device transfers per token** - costing
    more than every matmul in the model combined. The assumption was
    true when the strided path was rare and false once it became hot.

    The values are shapes and strides: a model touches a few hundred
    distinct tuples, so the cache is bounded in practice at tens of
    kilobytes.

    It is deliberately NEVER evicted, and that is a correctness
    requirement rather than a simplification: a frozen replay plan
    records raw device POINTERS inside its kernel launches, so evicting
    a buffer between recording and replay would leave the plan pointing
    at freed memory.

    Safe to share because every consumer is read-only - the four call
    sites are `_strided_copy` and `_strided_scatter`, and the kernels
    only `tl.load` these pointers, never `tl.store` to them.
    """
    key = (tuple(int(v) for v in values), int(device_idx))
    hit = _INT64_ARRAY_CACHE.get(key)
    if hit is not None:
        return hit

    import numpy as _np
    arr = _np.asarray(values, dtype=_np.int64)
    DeviceAllocator.set_device(device_idx)
    buf = Tensor.from_numpy(arr)
    _INT64_ARRAY_CACHE[key] = buf
    return buf


def _upload_index_array(values, device_idx: int, max_offset: int) -> 'Tensor':
    """The same, in the NARROWEST integer that holds every index the kernel
    will compute from it.

    The element type of this buffer decides the width of the whole index
    computation downstream: `tl.load(shape_ptr + dim)` takes its dtype from
    the pointer, and Triton then promotes the flat offset, every `%`, every
    `//` and every stride multiply to match. At int64 that is a 64-bit
    integer division and modulo per dimension per element, on hardware -
    Apple's - that has no integer-division instruction at any width and
    emulates both.

    Measured 2026-09-08 on an M4 Pro, `strided_copy_kernel` over a
    (2048, 5632) bf16 transpose, the same kernel and the same launch, only
    the metadata's width changed:

        int64 metadata   3.794 ms    12.2 GB/s
        int32 metadata   1.411 ms    32.7 GB/s
        a contiguous copy of the same bytes    0.384 ms   120.3 GB/s

    `max_offset` is the largest linear offset the kernel can form from these
    values - `sum((shape[i] - 1) * stride[i])` at the call site. int32 is
    used only when that bound and every value fit in it, so the narrower
    buffer computes the SAME offsets rather than nearly the same ones; a
    tensor large enough to overflow keeps int64 and keeps today's behaviour.
    Numerically inert on CUDA by the same argument, where it is also the
    cheaper arithmetic.
    """
    key = (tuple(int(v) for v in values), int(device_idx), "narrow")
    hit = _INT64_ARRAY_CACHE.get(key)
    if hit is not None:
        return hit

    import numpy as _np
    _I32_MAX = 2 ** 31 - 1
    fits = (abs(int(max_offset)) <= _I32_MAX
            and all(abs(int(v)) <= _I32_MAX for v in values))
    arr = _np.asarray(values, dtype=_np.int32 if fits else _np.int64)
    DeviceAllocator.set_device(device_idx)
    buf = Tensor.from_numpy(arr)
    _INT64_ARRAY_CACHE[key] = buf
    return buf


def _index_wide(n_elements: int, *max_offsets: int) -> bool:
    """64-bit index arithmetic in the strided kernels (`WIDE`) when the element count or an operand's largest offset
    is within a factor of two of 2^31 (a masked lane forms an offset past the extent before its mask drops it; the
    factor covers it). Below it the 32-bit path computes the same offsets. The kernels' flat offset was made 64-bit
    from the program id for tensors past 2^31 elements, and that promoted every `%` and `//` of every copy back to
    64-bit - emulated on Apple's GPU: the (1,128,9,242,362) bf16 permute copy of a VAE conv3d ran 84 ms (4.8 GB/s)
    against 8.3 ms (48 GB/s) at 32 bits, same bytes (Mac, 2026-10-21); the narrow metadata of `_upload_index_array`
    had stopped mattering."""
    return max([int(n_elements)] + [abs(int(b)) for b in max_offsets]) >= (1 << 30)




_TRANSPOSE_2D_KERNEL = None
_CAT_COPY_KERNELS = None


def _strided_copy(src: 'Tensor', dst: 'Tensor'):
    """Copy non-contiguous src into contiguous dst via the N-D scalable
    Triton kernel.

    The kernel is parameterised by `NDIM: tl.constexpr`; Triton's
    kernel cache stores one specialised compilation per distinct ndim
    encountered at runtime (first call compiles, subsequent calls hit
    the cache at near-zero overhead). Shape and strides travel via
    small int64 scratch buffers on-device, loaded inside the kernel
    body - this keeps the kernel text identical regardless of ndim.

    History: the prior 5-D-hardcoded kernel silently dropped dims
    beyond 5 (via `[1] * (5 - ndim)` returning `[]` when `ndim > 5`),
    producing OOB reads. 6-D PixArt patchify clones corrupted
    (Alpha) or crashed (Sigma) on this path; 8-D SANA-Video VAE
    clones never reached production. N-D path covers all of them
    without a hardcoded ceiling.
    """
    import triton
    from nbxtensor._impl.ops.strided_copy import strided_copy_kernel

    # Complex tensors are stored interleaved [real, imag], but Triton sees the
    # data_ptr as a plain float (no complex dtype). The strided kernel would copy
    # ONE float per element with the per-(complex)-element strides applied as
    # float offsets - corrupting the imaginary half (chatterbox s3gen stft does
    # fft_r2c -> transpose -> contiguous; the transposed-complex contiguous
    # mangled the imag spectrum). Reinterpret both as a float view with a
    # trailing [2] dim (strides * 2 in elements, +1 for the re/imag axis) and
    # recurse - this copies BOTH floats per complex element with correct strides.
    # Built manually (NOT view_as_real, which calls .contiguous() on strided
    # input → would recurse back into this same broken path).
    if src.is_complex():
        _fdt = (DType.float64 if src._dtype == DType.complex128
                else DType.float32)
        _fsrc = Tensor(
            src._data_ptr, tuple(src._shape) + (2,),
            tuple(s * 2 for s in src._strides) + (1,),
            _fdt, src._device, src._offset * 2,
            device_idx=src._device_idx,
            base=src._base if src._base is not None else src, is_view=True, pinned=src._pinned)
        _fdst_shape = tuple(dst._shape) + (2,)
        _fdst = Tensor(
            dst._data_ptr, _fdst_shape, contiguous_strides(_fdst_shape),
            _fdt, dst._device, dst._offset * 2,
            device_idx=dst._device_idx,
            base=dst._base if dst._base is not None else dst, is_view=True, pinned=dst._pinned)
        _strided_copy(_fsrc, _fdst)
        return

    ndim = src.ndim
    if ndim > MAX_NDIM:
        raise RuntimeError(
            f"Tensor._strided_copy: ndim={ndim} exceeds the PyTorch "
            f"hard limit of {MAX_NDIM}. Please open an issue with the "
            f"model name and the place it was raised."
        )
    if (
        not src.is_complex()
        and src._dtype != DType.bool_
        and (ndim == 2 or (ndim == 3 and src._strides[0] >= 0))
        and 0 < src._strides[-2] <= src._strides[-1]
        and src._shape[-1] <= AXIS_LIMIT * 32        # its tile is 32 columns: past it, the linear kernel below
    ):
        global _TRANSPOSE_2D_KERNEL
        if _TRANSPOSE_2D_KERNEL is None:
            from nbxtensor._impl.ops.strided_copy import transpose_2d_kernel as _t2d
            _TRANSPOSE_2D_KERNEL = _t2d
        Z = 1 if ndim == 2 else src._shape[0]
        M, N = src._shape[-2], src._shape[-1]
        if Z > 0 and M > 0 and N > 0:
            stride_z = 0 if ndim == 2 else src._strides[0]
            _rt.set_device(src)
            for z, s, d in axis_slices(Z, src, dst):
                t_grid = ((M + 31) // 32, (N + 31) // 32, z)
                _TRANSPOSE_2D_KERNEL[t_grid](
                    s, d, M, N, stride_z, src._strides[-2], src._strides[-1],
                    BLOCK_M=32, BLOCK_N=32, num_warps=4,
                )
        return
    n = src._numel

    _bound = max_linear_offset(src._shape, src._strides)
    shape_buf = _upload_index_array(src._shape, src._device_idx, _bound)
    stride_buf = _upload_index_array(src._strides, src._device_idx, _bound)

    _m = _ew_meta(n)                 # the certified tile of the count's class (ops/elementwise_launch.py)
    BLOCK = _m['BLOCK_SIZE']
    _rt.set_device(src)
    strided_copy_kernel[_ew_grid_of(_per_tile(n))](
        src, dst, n,
        shape_buf, stride_buf,
        BLOCK_SIZE=BLOCK, num_warps=_m['num_warps'],
        NDIM=ndim,
        WIDE=_index_wide(n, _bound),
    )


def _strided_scatter(src: 'Tensor', dst: 'Tensor'):
    """Scatter contiguous src into non-contiguous dst via the N-D
    scalable Triton kernel. Inverse of `_strided_copy`.

    Used by `Tensor.__setitem__` for KV-cache indexed writes where
    the destination is a narrow view with non-contiguous strides. KV
    caches are typically 4-D today so this path rarely exercises the
    N-D machinery, but it stays in sync with `_strided_copy` for
    consistency and to future-proof any emerging cache layouts.
    """
    import triton
    from nbxtensor._impl.ops.strided_copy import strided_scatter_kernel

    ndim = dst.ndim
    if ndim > MAX_NDIM:
        raise RuntimeError(
            f"Tensor._strided_scatter: ndim={ndim} exceeds the "
            f"PyTorch hard limit of {MAX_NDIM}. Please open an issue."
        )
    n = src._numel

    _bound = max_linear_offset(dst._shape, dst._strides)
    shape_buf = _upload_index_array(dst._shape, dst._device_idx, _bound)
    stride_buf = _upload_index_array(dst._strides, dst._device_idx, _bound)

    _m = _ew_meta(n)                 # the certified tile of the count's class (ops/elementwise_launch.py)
    BLOCK = _m['BLOCK_SIZE']
    grid = _ew_grid_of(_per_tile(n))       # a function of the tile (elementwise_launch.ew_grid_of)
    _rt.set_device(src)
    strided_scatter_kernel[grid](
        src, dst, n,
        shape_buf, stride_buf,
        BLOCK_SIZE=BLOCK, num_warps=_m['num_warps'],
        NDIM=ndim,
        WIDE=_index_wide(n, _bound),
    )


def _refuse_past_64_bits(value, high: int = 2 ** 64) -> None:
    """A Python whole number that no 64-bit integer holds is refused by name, in every dtype."""
    if isinstance(value, int) and not -2 ** 63 <= value < high:
        raise OverflowError(f"{value!r} is past the 64-bit integers: it cannot be read as a tensor's element")


def _number_for(dtype: DType, value, taken_as: str = "fill"):
    """The Python or NumPy number `value` as an element of `dtype` holds it, by torch's rules: a boolean says "not zero",
    an integer drops the fraction, a real takes the real part of a complex with no imaginary part. What a value past the
    dtype's range becomes is the rule of the call that takes it (`taken_as`): "fill" (`fill_`, `full`) refuses it by
    name; "element" (a write by index, `where`) stores the nearest half, an infinity past its range, and refuses it in
    every other dtype; "operand" (an element-wise op) makes it an infinity in every real dtype and keeps the low bits of
    a whole number. Anything that is not a number is a TypeError naming its type."""
    if type(value) not in (float, int, bool, complex):
        import numpy as np
        if isinstance(value, np.bool_):
            value = bool(value)
        elif isinstance(value, np.integer):
            value = int(value)
        elif isinstance(value, np.floating):
            value = float(value)
        elif isinstance(value, np.complexfloating):
            value = complex(value)
        elif not isinstance(value, (int, float, complex)):
            raise TypeError(f"can't write a {type(value).__name__} into a {dtype.name} tensor: "
                            f"a Python or NumPy number, or a Tensor, is expected")
    if taken_as == "fill" or dtype == DType.bool_:
        _refuse_past_64_bits(value, 2 ** 64 if taken_as == "fill" else 2 ** 63)
    if dtype == DType.bool_:
        return int(value != 0)
    if dtype in _COMPLEX_DTYPES:
        part = DType.float64 if dtype == DType.complex128 else DType.float32
        value = value if isinstance(value, complex) else complex(value, 0.0)
        return complex(_number_for(part, value.real, taken_as), _number_for(part, value.imag, taken_as))
    refused = f"{value!r} cannot be written into a {dtype.name} tensor without overflow"
    if isinstance(value, complex):
        if value.imag != 0:
            raise RuntimeError(refused)
        value = value.real
    if dtype not in _FLOATING_DTYPES:
        bits = 8 * dtype_size(dtype)
        low, high = (0, 2 ** bits - 1) if dtype == DType.uint8 else (-2 ** (bits - 1), 2 ** (bits - 1) - 1)
        if taken_as == "operand" and isinstance(value, int):
            if not -2 ** 63 <= value < 2 ** 63:              # no element of an integer tensor: refused, not wrapped
                raise OverflowError(refused)
            return (int(value) - low) % 2 ** bits + low
        if isinstance(value, float):
            if not math.isfinite(value) or value < low or int(value) > high:
                raise RuntimeError(refused)
            return int(value)
        if dtype == DType.uint8 and -high <= value < 0:       # torch wraps a negative whole number into uint8
            return int(value) + high + 1
        if not low <= value <= high:
            raise RuntimeError(refused)
        return int(value)
    from nbxtensor.dtype.itemsize import finite_max
    given, value = value, float(value)
    size = dtype_size(dtype)
    if not math.isfinite(value) or size == 8:
        return value
    if abs(value) > finite_max(dtype):
        if size == 2 and taken_as != "fill":
            return _host_element(dtype, value).item()        # the nearest half: an infinity, or the largest finite one
        if taken_as == "operand":
            return math.copysign(math.inf, value)
        raise RuntimeError(refused)
    return int(given) if isinstance(given, int) and abs(given) < 2 ** 63 else value      # whole: one rounding, on the card


def _host_element(dtype: DType, number) -> 'Tensor':
    """A 0-d host tensor of `dtype` holding `number` (`_number_for`'s)."""
    import numpy as np
    from nbxtensor.dtype.convert import f32_to_bf16_bits
    if dtype == DType.bfloat16:
        with np.errstate(over="ignore"):
            element = f32_to_bf16_bits(np.array([number]).astype(np.float32)).reshape(())
    elif dtype == DType.float16:                             # through float32, as a kernel's scalar argument goes
        with np.errstate(over="ignore"):
            element = np.array(number).astype(np.float32).astype(np.float16)
    else:
        element = np.array(number, dtype=dtype.name.rstrip("_"))
    return Tensor.from_numpy(element, dtype, device="cpu")


def _halves(t: 'Tensor') -> list:
    """The real and the imaginary parts of a complex `t`, each a strided view of its memory."""
    part = DType.float64 if t._dtype == DType.complex128 else DType.float32
    return [Tensor(t._data_ptr, t._shape, tuple(s * 2 for s in t._strides), part, t._device, t._offset * 2 + half,
                   device_idx=t._device_idx, base=t._base if t._base is not None else t, is_view=True, pinned=t._pinned)
            for half in (0, 1)]


def _fill_number(t: 'Tensor', value, taken_as: str = "fill") -> 'Tensor':
    """Every element of `t` (host or device, any strides) set to the number `value`, converted by `_number_for`."""
    number = _number_for(t._dtype, value, taken_as)
    if t._nbytes == 0:
        return t
    if t._device == 'cpu':
        _copy_nd_cpu(_host_element(t._dtype, number), t)
        return t
    if t._contig and number == 0 and "-" not in repr(number):      # -0.0 is not all zero bytes
        # Bytes zero only over a contiguous span: on a strided view the span from data_ptr() is not the view's
        # elements (it zeroes ones outside the view and misses ones inside), so a view goes to the kernel.
        _fill_bytes(t, 0)
        return t
    if t._dtype in _COMPLEX_DTYPES:
        for half, part in zip(_halves(t), (number.real, number.imag)):
            _fill_number(half, part)
        return t
    return _fill_constant(t, number)


def _fill_constant(t: 'Tensor', value) -> 'Tensor':
    """Fill a device Tensor of real elements with a number its dtype holds (`fill_kernel`) or a 0-d Tensor of its
    device (`fill_scalar_dev_kernel`, without host `.item()` sync): the launches behind `fill_`."""
    from nbxtensor._impl.ops.fill_op import fill_kernel, fill_scalar_dev_kernel

    n = t._numel
    _m = _ew_meta(n)                 # the certified tile of the count's class (ops/elementwise_launch.py)
    # Flat 1-D indexing assumes contiguous storage; on a strided view it
    # would write the wrong addresses. Fill a contiguous temp, then scatter
    # into the view's strided positions.
    flat = t if t.is_contiguous() else empty(t._shape, t._dtype, t.device)
    _rt.set_device(flat)
    kernel = fill_scalar_dev_kernel if isinstance(value, Tensor) else fill_kernel
    kernel[_ew_grid_of(_per_tile(n))](flat, value, n, BLOCK_SIZE=_m['BLOCK_SIZE'], num_warps=_m['num_warps'])
    if flat is not t:
        _strided_scatter(flat, t)
    return t


# ============================================================================
# STRIDE COMPUTATION
# ============================================================================

# ============================================================================
# Tensor
# ============================================================================

@functools.lru_cache(maxsize=None)
def _device_named(kind: str, index: int):
    """One `nbxtensor.Device` per (kind, index), made and checked once: a tensor's `device` is read on every op."""
    from nbxtensor.device import Device
    return Device(kind, index)


def _device_index(device, door: str) -> int:
    """The runtime ordinal a copy to a device names: a `nbxtensor.Device` or its text ("metal:0") of the backend in
    force, or the ordinal itself (the device doors' own rule, `nbxtensor.device`). The host, or another backend's
    device, is refused by name: `to_host` copies to the host."""
    from nbxtensor.device import Device, DeviceNotNamed
    if isinstance(device, str):
        device = Device.parse(device)
    if isinstance(device, Device):
        if device.kind == "cpu":
            raise DeviceNotNamed(f"{door}({device}): the host is not a device; to_host copies to it")
        backend = _rt.gpu_backend()
        if device.kind != backend:
            raise DeviceNotNamed(f"{door}({device}): the backend in force is {backend!r}; a {device.kind!r} device "
                                 f"is not one this process runs on")
        return device.index
    if isinstance(device, bool) or not isinstance(device, int) or device < 0:
        raise DeviceNotNamed(f"{door}({device!r}): a device is a Device, its text or the runtime's ordinal (an "
                             f"integer 0 or above)")
    return device


def _place_asked(device, t: 'Tensor') -> "Optional[int]":
    """Where `Tensor.to` is asked to bring `t`: None for the host, else the ordinal of a card of the backend in force.
    `device` is a `nbxtensor.Device`, its text ("metal:0", "cpu"), an ordinal, or another library's device object (its
    `type` and `index`). A kind alone ("cuda") is the current card. What names no device, a card of another backend and
    a card this process does not see are refused by name (`DeviceNotNamed`). The driver is asked only when `t` is not
    already there."""
    from nbxtensor.device import Device, DeviceNotNamed
    door, bare = "Tensor.to", False
    if not isinstance(device, (Device, int)):
        kind, index = getattr(device, "type", None), getattr(device, "index", None)
        text = device if isinstance(device, str) else str(device) if not isinstance(kind, str) \
            else kind if index is None else f"{kind}:{index}"
        device, bare = Device.parse(text), ":" not in text
    if isinstance(device, Device) and device.kind == "cpu":
        return None
    card = _device_index(device, door)
    if bare:
        return DeviceAllocator.get_device()
    if (t._device == "cpu" or t._device_idx != card) and card >= DeviceAllocator.device_count():
        raise DeviceNotNamed(f"{door}({device}): this process sees {DeviceAllocator.device_count()} device(s)")
    return card


def _positional_target(a):
    """What a positional `.to()` argument asks: (the dtype to cast to, or None; True when it names a device). A string is
    a device ("cuda:0", "cpu", "mps") or a dtype name; a tensor asks its own dtype; any other object is read
    by its text (a device-like object says "cuda", "cuda:1", "cpu" or "device")."""
    if isinstance(a, DType):
        return a, False
    if isinstance(a, Tensor):
        return a._dtype, False
    if isinstance(a, type):                                   # a numpy scalar class, as numpy.float32
        import numpy as np
        a = np.dtype(a)
    s = a if isinstance(a, str) else str(a)
    from nbxtensor.device import Device, _kinds
    if ":" in s or s in _kinds() or s in Device._KIND_ALIASES or (not isinstance(a, str) and 'device' in s):
        return None, True
    return parse_dtype(s), False


from nbxtensor._native_loader import load_native

_NATIVE = load_native()


def _native_fallback_free(ptr: int, dev_idx: int, gen: int, pinned: bool) -> None:
    if sys.is_finalizing() or getattr(_alloc, "DeviceAllocator", None) is None:
        return
    if pinned:
        DeviceAllocator.free_host_pinned(ptr)
    else:
        DeviceAllocator.free_device(ptr, dev_idx, gen)


def _native_dead_free(ptr: int, dev_idx: int, gen: int, _pinned: bool) -> None:
    """The free of a native pool's block whose device context or runtime is gone: the generation rule's named no-op."""
    if sys.is_finalizing() or getattr(_alloc, "DeviceAllocator", None) is None:
        return
    DeviceAllocator._dead_free(ptr, dev_idx, gen)


_NATIVE.register_free_callbacks(_native_fallback_free, _native_dead_free)


class _TensorBase(_NATIVE.NativeTensorBase):
    __slots__ = ()


class Tensor(_TensorBase):
    """Tensor descriptor for --triton mode."""
    __slots__ = ()

    def __init__(self, data_ptr: int, shape: Tuple[int, ...],
                 strides: Tuple[int, ...], dtype: DType,
                 device: str = 'cuda', offset: int = 0, owns_data: bool = False,
                 device_idx: int = 0, base=None, pinned: bool = False, is_view: bool = False):
        self._data_ptr = data_ptr
        self._shape = tuple(shape)
        self._strides = tuple(strides)
        self._dtype = dtype
        self._device = device
        self._offset = offset
        self._owns_data = owns_data
        self._device_idx = device_idx
        # read before anything here can raise: a tensor that owns its storage must reach the free in __del__
        self._generation = DeviceAllocator._device_generation.get(device_idx, 0) if owns_data else 0
        self._base = base  # keep parent alive to prevent use-after-free on views
        # a window a tensor operation opened on another tensor's storage; a tensor a loader laid over an arena's or a
        # file's memory keeps that owner as `_base` and is no view (`memory_pool.break_aliases` tells a tie from a view)
        self._is_view = is_view
        self._pinned = pinned
        self._numel = math.prod(shape) if shape else 1
        # C6b: element size cached once - shape/strides/dtype are fixed at
        # construction (every view/reshape builds a NEW Tensor; __init__
        # is the single construction path). `_elem_size` and `_nbytes` are
        # derived from `dtype` HERE and never again, so assigning `_dtype`
        # after construction leaves a tensor whose declared length belongs
        # to the old dtype - a buffer overrun when the new dtype is smaller.
        # There is no such retag left in the tree: the bf16-bits site
        # (graph_executor._load_constant_triton) declares the dtype to
        # from_numpy instead.
        self._elem_size = dtype_size(dtype)
        self._nbytes = self._numel * self._elem_size
        # C6a: contiguity is a pure function of the (immutable) shape and
        # strides - compute the flag once instead of per is_contiguous()
        # call in the hot loops.
        self._contig = is_contiguous(self._shape, self._strides)

    # ========================================================================
    # PROPERTIES
    # ========================================================================

    def data_ptr(self) -> int:
        """Raw CUDA pointer. Triton kernels read this."""
        return self._data_ptr + self._offset * self._elem_size

    @property
    def shape(self) -> Tuple[int, ...]:
        return self._shape

    @property
    def dtype(self):
        """Returns triton.language dtype for Triton JIT compatibility."""
        return _get_tl_dtype(self._dtype)

    @property
    def nbx_dtype(self) -> DType:
        """Internal dtype - zero dependency."""
        return self._dtype

    @property
    def device(self) -> "Device":
        """The device this tensor's memory is on, a `nbxtensor.Device`: the host ("cpu:0") or the card of the
        backend in force at the allocator's index ("metal:0", "cuda:1"). `t.device.kind` and `t.device.index` are
        the one way to read it."""
        return _device_named("cpu" if self._device == "cpu" else _rt.gpu_backend(),
                             0 if self._device == "cpu" else int(self._device_idx))

    @property
    def ndim(self) -> int:
        return len(self._shape)

    def numel(self) -> int:
        """Element count. Method (not property) for ATen API compat."""
        return self._numel

    def nbytes(self) -> int:
        return self._nbytes

    def element_size(self) -> int:
        return dtype_size(self._dtype)

    def is_contiguous(self) -> bool:
        """Method for ATen API compat. Returns the flag computed at
        construction (C6a): _shape/_strides are never mutated after
        __init__ - every view/reshape/slice constructs a new Tensor."""
        return self._contig

    def is_expanded(self) -> bool:
        """True when the view replays elements along a broadcast axis.

        Expand views have one or more (shape > 1, stride == 0) axes, which
        means `numel * element_size > actual_backing_bytes`. Any caller that
        intends to `memcpy(nbytes)` across a device boundary MUST first
        materialise via `contiguous()` - otherwise the H2D / D2D read runs
        past the real allocation and copies garbage.
        """
        return any(st == 0 and sh > 1
                   for sh, st in zip(self._shape, self._strides))

    def spans_densely(self) -> bool:
        """True when the view's elements tile exactly one dense span of
        `nbytes` starting at data_ptr() - contiguous, or a permutation of a
        contiguous layout (a transpose). False for an expand view (stride 0
        on a broadcast axis) and for a narrow on an inner axis (gaps between
        rows): a single memcpy of nbytes copies the wrong bytes from those.
        The one definition: `triton.device_transfer.transfer_tensor` asks it too."""
        if self._numel == 0:
            return True
        expected = 1
        for sh, st in sorted(((sh, st) for sh, st in zip(self._shape, self._strides)
                              if sh != 1), key=lambda p: p[1]):
            if st != expected:
                return False
            expected *= sh
        return True

    @property
    def is_cpu(self) -> bool:
        """True for Tensor allocated on host memory (zero3 offload,
        pinned or unpinned). Every Tensor is either CUDA or CPU
        today; there is no third state."""
        return self._device == 'cpu'

    @property
    def is_pinned(self) -> bool:
        """True for CPU-backed tensors allocated via cudaMallocHost
        (fast non_blocking H2D DMA). False otherwise, including all
        CUDA tensors."""
        return self._pinned

    # ========================================================================
    # TYPE CHECKS
    # ========================================================================

    def is_floating_point(self) -> bool:
        return self._dtype in _FLOATING_DTYPES

    def is_complex(self) -> bool:
        return self._dtype in _COMPLEX_DTYPES

    # ========================================================================
    # COMPLEX SUPPORT - complex64/128 stored as interleaved [real, imag] pairs
    # (numpy '<c8'/'<c16', torch convention). Reinterprets are zero-copy when
    # contiguous: the complex storage IS the float [..,N,2] storage. _offset is
    # in elements of _dtype, so the complex↔float offset converts ×2 / ÷2.
    # ========================================================================

    def view_as_real(self) -> 'Tensor':
        """complex [..,N] → float [..,N,2] (interleaved real/imag)."""
        if not self.is_complex():
            return self
        x = self if self.is_contiguous() else self.contiguous()
        fdt = DType.float64 if x._dtype == DType.complex128 else DType.float32
        new_shape = x._shape + (2,)
        return Tensor(x._data_ptr, new_shape, contiguous_strides(new_shape),
                         fdt, x._device, x._offset * 2,
                         device_idx=x._device_idx,
                         base=x._base if x._base is not None else x, is_view=True, pinned=x._pinned)

    def view_as_complex(self) -> 'Tensor':
        """float [..,N,2] → complex [..,N] (interleaved real/imag).

        complex64 requires fp32 real/imag pairs and complex128 requires fp64
        pairs - there is no complex32. A half-precision input (fp16/bf16, e.g.
        a rotary-embedding q/k narrowed to the V100 compute dtype) therefore
        CANNOT be reinterpreted as complex64 in place: the storage is half the
        size the complex64 tag implies, so the downstream complex kernels read
        past the data and produce garbage/Inf. Promote fp16/bf16 to fp32 first
        (a real copy), then tag complex64. fp32→complex64 and fp64→complex128
        stay zero-copy views.
        """
        x = self if self.is_contiguous() else self.contiguous()
        if x._dtype in (DType.float16, DType.bfloat16):
            x = x.to(DType.float32)
        assert x._shape and x._shape[-1] == 2, \
            f"view_as_complex expects last dim == 2, got {x._shape}"
        cdt = DType.complex128 if x._dtype == DType.float64 else DType.complex64
        new_shape = x._shape[:-1]
        return Tensor(x._data_ptr, new_shape, contiguous_strides(new_shape),
                         cdt, x._device, x._offset // 2,
                         device_idx=x._device_idx,
                         base=x._base if x._base is not None else x, is_view=True, pinned=x._pinned)

    @property
    def real(self) -> 'Tensor':
        """Real part (strided view, stride 2) of a complex tensor; self if real."""
        if not self.is_complex():
            return self
        vr = self.view_as_real()
        return vr.select(vr.ndim - 1, 0)

    @property
    def imag(self) -> 'Tensor':
        """Imaginary part (strided view, stride 2) of a complex tensor."""
        if not self.is_complex():
            return zeros(self._shape, dtype=self._dtype, device=self._device)
        vr = self.view_as_real()
        return vr.select(vr.ndim - 1, 1)

    # ========================================================================
    # SHAPE QUERY METHODS
    # ========================================================================

    def size(self, dim=None):
        if dim is not None:
            return self._shape[dim]
        return self._shape

    def dim(self) -> int:
        return len(self._shape)

    def stride(self, dim=None):
        if dim is not None:
            return self._strides[dim]
        return self._strides

    # ========================================================================
    # __cuda_array_interface__ - standard CUDA interop
    # ========================================================================

    @property
    def __cuda_array_interface__(self):
        return {
            'shape': self._shape,
            'typestr': _DTYPE_TYPESTR[self._dtype],
            'data': (self.data_ptr(), False),
            'version': 3,
            'strides': tuple(s * dtype_size(self._dtype) for s in self._strides),
        }

    # ========================================================================
    # FACTORY METHODS - raw cudaMalloc
    # ========================================================================







    @staticmethod
    def from_numpy(arr, dtype: 'Optional[DType]' = None, device=None) -> 'Tensor':
        """Load a NumPy array onto a GPU device, or wrap it on `"cpu"` without a GPU runtime (shares contiguous host memory).

        `device` ("cpu", an index, or "cuda:N"; anything else is refused by name): the device the array is placed on -
        it is SELECTED first. Without it the array lands on the CURRENT device, whatever a call before left current.

        `dtype` names the NBX dtype the BITS in `arr` already are, for the
        types numpy cannot express - bf16 travels in a uint16 container. It
        is authoritative and must agree with the container's element size:
        the buffer allocated here is `arr.nbytes`, and a tensor whose dtype
        implies a different element size declares a length its own
        allocation does not have. That mismatch used to be created by
        retagging `_dtype` after construction (the tensor kept the
        `_elem_size` / `_nbytes` of the dtype it was BUILT with): TinyLlama's
        22 rotary tables, uint16 bf16 bits mistagged float32 by the fallback
        below, each declared 524288 bytes over a 262144-byte buffer, and
        every consumer that trusts `_nbytes` then ran off the end into
        whichever allocation followed it - which is why the answer depended
        on the sequence length. Measured 2026-09-07 on Apple.

        An unmapped numpy dtype is refused rather than silently called
        float32: guessing an element size is what produced the above.
        """
        global _FROM_NUMPY_NP, _IS_CPU_DEVICE_FN
        np = _FROM_NUMPY_NP
        if np is None:
            import numpy as np
            _FROM_NUMPY_NP = np
        dtype_name = str(arr.dtype)
        if dtype is not None:
            nbx_dt = dtype if isinstance(dtype, DType) else parse_dtype(dtype)
            if dtype_size(nbx_dt) != arr.dtype.itemsize:
                raise ValueError(
                    f"from_numpy: dtype {nbx_dt.name} is "
                    f"{dtype_size(nbx_dt)} bytes per element but the numpy "
                    f"container '{dtype_name}' is {arr.dtype.itemsize}; the "
                    f"buffer is sized from the container, so the two must "
                    f"agree.")
        elif dtype_name in _NUMPY_DTYPE_MAP:
            nbx_dt = _NUMPY_DTYPE_MAP[dtype_name]
        else:
            raise TypeError(
                f"from_numpy: numpy dtype '{dtype_name}' has no NBX "
                f"equivalent. Pass dtype=DType.<t> to declare what the "
                f"bits are (bf16 travels as uint16); do not let the element "
                f"size be guessed.")
        arr_c = arr if (isinstance(arr, np.ndarray) and arr.flags.c_contiguous) else np.ascontiguousarray(arr)
        nbytes = arr_c.nbytes
        shape = arr_c.shape
        is_cpu_fn = _IS_CPU_DEVICE_FN
        if is_cpu_fn is None:
            from nbxtensor.functional._door import _is_cpu_device as is_cpu_fn
            _IS_CPU_DEVICE_FN = is_cpu_fn
        if is_cpu_fn(device):
            return Tensor(
                arr_c.ctypes.data if nbytes else 0,
                shape,
                contiguous_strides(shape),
                nbx_dt,
                "cpu",
                owns_data=False,
                device_idx=0,
                base=arr_c,
            )
        dev_idx = DeviceAllocator.get_device()
        if device is not None:
            want_idx = _device_index(device, "from_numpy")
            if want_idx != dev_idx:
                DeviceAllocator.set_device(want_idx)
                dev_idx = want_idx
        ptr = DeviceAllocator.alloc_device(nbytes)
        # H2D copy
        DeviceAllocator.memcpy(ptr, arr_c.ctypes.data, nbytes, kind=1)
        return Tensor(ptr, shape, contiguous_strides(shape), nbx_dt, 'cuda',
                         owns_data=True, device_idx=dev_idx)

    @staticmethod
    def from_numpy_as(arr, dtype, device=None) -> 'Tensor':
        """The VALUES of a numpy array as a tensor of `dtype` (a DType or a name), placed as `from_numpy` places
        it. A float64 array is narrowed to float32 on the host first unless `dtype` is float64: a backend without
        float64 (Metal) misreads a float64 element rather than casting it. Float64 -> float32 -> bfloat16 on the host
        gives the bits of a single float64 -> bfloat16 rounding (measured 2026-09-28 on Sana 4K's sincos grids at
        three sizes: 0 of 41 287 680 elements differ)."""
        import numpy as np
        want = dtype if isinstance(dtype, DType) else parse_dtype(str(dtype).replace("torch.", ""))
        arr = np.asarray(arr)
        if arr.dtype == np.float64 and want != DType.float64:
            arr = arr.astype(np.float32)
        out = Tensor.from_numpy(np.ascontiguousarray(arr), device=device)
        return out.to(want) if out.nbx_dtype != want else out

    def new_tensor(self, data) -> 'Tensor':
        """torch's `Tensor.new_tensor`: `data` (a numpy array, or what `np.asarray` reads) as a new tensor of this
        tensor's dtype on this tensor's card; the current device is left as it was."""
        current = DeviceAllocator.get_device()
        out = Tensor.from_numpy_as(data, self._dtype, device=self._device_idx)
        if current != self._device_idx:
            DeviceAllocator.set_device(current)
        return out

    @staticmethod
    def from_raw(ptr: int, shape: Tuple[int, ...], dtype: DType,
                 device: str = 'cuda', owns_data: bool = False,
                 device_idx: int = 0, base=None, is_view: bool = False) -> 'Tensor':
        """Wrap an existing raw pointer. For interop at boundaries.

        Args:
            base: Reference to the object owning the memory (prevents GC).
                  For torch.Tensor → Tensor conversion, pass the torch.Tensor
                  so it stays alive as long as the Tensor exists.
            is_view: True when the pointer is a window on another tensor's storage (`Tensor.is_view`); False, the
                  default, for memory the caller lays a tensor over: a weight in its arena, another library's array.
        """
        return Tensor(ptr, shape, contiguous_strides(shape), dtype, device,
                         owns_data=owns_data, device_idx=device_idx, base=base, is_view=is_view)

    # ------------------------------------------------------------------
    # CPU form - zero3 weight offload and similar scenarios where
    # weights live on host memory between promotions to GPU. Uses numpy
    # for unpinned backing (default) or cudaMallocHost for pinned
    # backing (faster H2D DMA). Zero torch dependency.
    # ------------------------------------------------------------------

    @staticmethod
    def empty_host(shape, dtype: 'Optional[DType]' = None, pinned: bool = False) -> 'Tensor':
        """Allocate a CPU-backed Tensor.

        Unpinned (pinned=False, default): backed by a numpy array. Cheap
        to allocate, usable by numpy-based prep code, but incurs a
        pageable→pinned staging copy on H2D.

        Pinned (pinned=True): backed by cudaMallocHost-allocated memory.
        Enables non_blocking DMA at ~2× unpinned throughput. Used by
        zero3 for weights that will be transferred on the hot path.
        """
        if isinstance(shape, int):
            shape = (shape,)
        if isinstance(shape, list):
            shape = tuple(shape)
        nbx_dt = dtype if isinstance(dtype, DType) else (
            parse_dtype(str(dtype)) if dtype else DType.float32)
        numel = math.prod(shape) if shape else 1
        elem = dtype_size(nbx_dt)
        nbytes = numel * elem

        if nbytes == 0:
            return Tensor(0, shape, contiguous_strides(shape), nbx_dt,
                             'cpu', device_idx=0)

        if pinned:
            ptr = DeviceAllocator.malloc_host_pinned(nbytes)
            return Tensor(ptr, shape, contiguous_strides(shape), nbx_dt,
                             'cpu', owns_data=True, device_idx=0,
                             pinned=True)
        else:
            # Numpy backing - keep the array alive via _base.
            import numpy as np
            np_dtype_name = {
                DType.float32: np.float32,
                DType.float16: np.float16,
                DType.bfloat16: np.uint16,   # bf16 stored as uint16 bits
                DType.float64: np.float64,
                DType.int64: np.int64,
                DType.int32: np.int32,
                DType.int16: np.int16,
                DType.int8: np.int8,
                DType.uint8: np.uint8,
                DType.bool_: np.uint8,
                DType.complex64: np.complex64,
                DType.complex128: np.complex128,
            }
            # TOTAL, and it REFUSES what it does not know. `.get(nbx_dt,
            # np.float32)` stood here with no complex entry, so the host buffer
            # was allocated at four bytes an element while `to_host` copied
            # `self._nbytes`, eight bytes an element, into it. Double the buffer,
            # every complex readback, at every size: `malloc(): corrupted top
            # size`. And not at the copy -- the first small probe printed a
            # correct-looking array and the NEXT allocation died, which is how it
            # survived. complex128 was the same bug at four times over.
            #
            # A default makes "a dtype I do not know" indistinguishable from
            # "float32": a wrong-sized allocation waiting for that dtype to
            # arrive. Every DType is named above; a new one that is not gets a
            # refusal naming itself, not a corrupted heap.
            if nbx_dt not in np_dtype_name:
                raise RuntimeError(
                    f"empty_host has no numpy backing for {nbx_dt}: add it to the "
                    f"map above. Defaulting would size the host buffer for "
                    f"another dtype and the copy that follows would write past it.")
            arr = np.empty(shape, dtype=np_dtype_name[nbx_dt])
            return Tensor(arr.ctypes.data, shape,
                             contiguous_strides(shape), nbx_dt, 'cpu',
                             owns_data=True, device_idx=0,
                             base=arr,  # keep numpy alive
                             pinned=False)

    def to_device(self, device=0) -> 'Tensor':
        """Copy this tensor to a device of the backend in force: `device` is a `nbxtensor.Device`, its text
        ("metal:0") or the runtime's ordinal, as the device doors take it (`_device_index`). Returns a new device
        Tensor, or self when it is already there.

        Handles host→device (kind=1 H2D) and device→device: the one copy between two cards
        (`device_transfer._copy_between_cards`), which reads a finished source and is over when this returns.
        A view whose elements do not tile one dense span (an expand view's
        stride-0 axis, or a narrow on an inner axis - a stacked expert
        slab's gate half) is materialised first: the copy is ONE memcpy of
        nbytes from data_ptr, which is the view's bytes only when they are
        dense.
        """
        device_idx = _device_index(device, "to_device")
        if self._device != 'cpu':
            if self._device_idx == device_idx:
                return self
            from nbxtensor.memory.device_transfer import _copy_between_cards
            return _copy_between_cards(self, device_idx)
        src = self if self.spans_densely() else self.contiguous()
        DeviceAllocator.set_device(device_idx)
        ptr = DeviceAllocator.alloc_device(src._nbytes)
        if src._nbytes > 0:
            DeviceAllocator.memcpy(ptr, src.data_ptr(), src._nbytes, kind=1)
        return Tensor(ptr, src._shape, src._strides, src._dtype,
                         'cuda', owns_data=True, device_idx=device_idx)

    def to_device_async(self, device=0, stream=0) -> 'Tensor':
        """Non-blocking variant of `to_device` (the same `device`), for zero3 pipelining.

        Enqueues the memcpy on `stream` instead of running synchronously.
        Caller is responsible for sequencing - either via stream_wait_event
        before reading the returned tensor, or via stream_synchronize.

        For H2D to actually overlap with compute on the default stream, the
        source Tensor MUST be pinned (self._pinned == True). Otherwise
        the driver falls back to a synchronous bounce-buffer copy and no
        overlap happens.

        Returns a GPU Tensor backed by a freshly-malloc'd pointer. The
        allocation itself is synchronous (cudaMalloc); only the fill is
        asynchronous.
        """
        device_idx = _device_index(device, "to_device_async")
        if self._device != 'cpu' and self._device_idx == device_idx:
            return self
        src = self if self.spans_densely() else self.contiguous()
        DeviceAllocator.set_device(device_idx)
        ptr = DeviceAllocator.alloc_device(src._nbytes)
        if src._nbytes > 0:
            kind = 1 if src._device == 'cpu' else 3
            stream_handle = int(stream) if stream is not None else 0
            if kind == 3:                 # nothing orders two cards' queues: the source is finished before the copy is posted
                _on_card_of(src, DeviceAllocator.sync_device)
            DeviceAllocator.memcpy_async(
                ptr, src.data_ptr(), src._nbytes,
                kind=kind, stream=stream_handle)
        return Tensor(ptr, src._shape, src._strides, src._dtype,
                         'cuda', owns_data=True, device_idx=device_idx)

    def to_host(self, pinned: bool = False) -> 'Tensor':
        """Copy this tensor to host memory. Returns a new CPU Tensor.

        pinned=True allocates via cudaMallocHost for fast future H2D
        promotion; pinned=False uses numpy backing.
        """
        if self._device == 'cpu' and self._pinned == pinned:
            return self
        dst = Tensor.empty_host(self._shape, self._dtype, pinned=pinned)
        # The destination is row-major: a source that is not (a transpose, a
        # narrow on an inner axis, an expand) is laid out row-major on its own
        # side first - one memcpy of nbytes from data_ptr is its elements only
        # when it already is.
        src = self if self.is_contiguous() else self.contiguous()
        if src._nbytes > 0:
            if src._device != 'cpu':
                _read_bytes(src, dst.data_ptr())
            else:                                  # the host's own bytes, packed again
                DeviceAllocator.memcpy(dst.data_ptr(), src.data_ptr(), src._nbytes, kind=0)
        return dst

    def numpy(self):
        """Host numpy array (boundary conversion - copies to CPU). Used at the
        triton output boundary (e.g. saving a waveform). float/int dtypes only;
        bf16 has no numpy dtype (cast to float32 first)."""
        import numpy as np
        import ctypes
        f = self.contiguous()
        typestr = _DTYPE_TYPESTR[f._dtype]          # every member has its type string in the dtype table
        nbytes = f.numel() * dtype_size(f._dtype)
        # A view over the host buffer, then one copy. `ctypes.string_at(ptr, n)` hands `n` to
        # PyBytes_FromStringAndSize as a C int: a tensor of 2 GiB or more read back as
        # "Negative size passed to PyBytes_FromStringAndSize" (the certifier on 2026-09-07:
        # seven census shapes whose fp32 output exceeds 2 GiB - a 4K convolution, a
        # 1,221,120-row matmul, a 16384² baddbmm - "no config could run").
        if nbytes == 0:
            return np.empty(tuple(self._shape), dtype=np.dtype(typestr))
        if f._device != 'cpu':
            out = np.empty(tuple(self._shape), dtype=np.dtype(typestr))
            _read_bytes(f, out.ctypes.data)
            return out
        from nbxtensor.backend.metal_device import host_reads
        host_reads()                                # a kernel may still be writing it (a unified alias)
        buf = (ctypes.c_uint8 * nbytes).from_address(f.data_ptr())
        view = np.ctypeslib.as_array(buf).view(np.dtype(typestr)).reshape(tuple(self._shape))
        out = view.copy()
        del view, buf                                   # nothing outlives the host buffer
        return out

    def host_view(self):
        """A numpy array over this tensor's own memory, with NO copy: on a backend where the host reads a device
        tensor at its device address (the launch fact `host_reads_device_address`, Metal's shared storage), and for
        a tensor already on the host. The kernels encoded so far retire first; a kernel launched after the view
        writes what the array shows once the host waits for it again (`backend.metal_device.host_reads`). The array
        holds the tensor alive and writes through it are the tensor's. Refused by name (`HostViewRefused`) on a
        backend whose device addresses the host cannot read, and for a strided tensor: `numpy()` copies there."""
        import numpy as np
        from nbxtensor.errors import HostViewRefused
        if self._device != 'cpu':
            from nbxtensor.backend.device_facts import launch_facts
            fact = launch_facts()["host_reads_device_address"]
            if not fact["value"]:
                raise HostViewRefused(f"the host cannot read a {self.device} tensor in place ({fact['source']}): "
                                      f"numpy() copies it")
        if not self.is_contiguous():
            raise HostViewRefused(f"a strided tensor (shape {tuple(self._shape)}, strides {tuple(self._strides)}) "
                                  f"is not one run of memory: contiguous() first, or numpy()")
        if self._numel == 0:
            return np.empty(tuple(self._shape), dtype=np.dtype(_DTYPE_TYPESTR[self._dtype]))
        from nbxtensor.backend.metal_device import host_reads
        host_reads()
        return np.asarray(_HostView(self))

    def pin_host(self) -> 'Tensor':
        """Promote an unpinned CPU tensor to pinned host memory.

        No-op if the tensor is already pinned. Used by Zero3Strategy to
        accelerate subsequent H2D transfers during block-wise execution.
        Raises on non-CPU tensors - pinning a GPU tensor is nonsensical.
        """
        if self._device != 'cpu':
            raise RuntimeError(
                f"pin_host() called on device={self.device}; pinning only "
                f"applies to CPU-backed Tensors")
        if self._pinned:
            return self
        return self.to_host(pinned=True)

    def to_host_async(self, *, pinned: bool = True, stream=0) -> 'Tensor':
        """Non-blocking D2H / H2H copy into a CPU Tensor on ``stream``. Without a stream of the caller's the copy joins the
        default queue of this tensor's card, whichever card is current: after what was launched there."""
        if self._device == 'cpu' and self._pinned == pinned:
            return self
        dst = Tensor.empty_host(self._shape, self._dtype, pinned=pinned)
        src = self if self.is_contiguous() else self.contiguous()
        if src._nbytes > 0:
            stream_handle = int(stream) if stream is not None else 0
            if src._device == 'cpu':
                DeviceAllocator.memcpy_async(dst.data_ptr(), src.data_ptr(), src._nbytes, kind=0, stream=stream_handle)
            elif stream_handle == 0:
                _on_card_of(src, DeviceAllocator.memcpy_async, dst.data_ptr(), src.data_ptr(), src._nbytes, 2, 0)
            else:
                DeviceAllocator.memcpy_async(dst.data_ptr(), src.data_ptr(), src._nbytes, kind=2, stream=stream_handle)
        return dst

    # ========================================================================
    # METADATA OPS - pure Python, zero data movement
    # ========================================================================

    def view(self, *shape) -> 'Tensor':
        """The same elements in the same order under another shape, as torch's `view`: no copy whenever strides can say it
        (`nbxtensor.shape.view_strides`), a turned, cut or stretched tensor included. Where torch refuses because none can,
        the tensor is brought to one row-major run first. A shape of another element count is refused by name. A caller that
        needs a row-major result asks `contiguous()` or `reshape`."""
        if len(shape) == 1 and isinstance(shape[0], (list, tuple)):
            shape = tuple(shape[0])
        shape = view_shape(self._numel, shape)
        if self.is_contiguous():
            strides = contiguous_strides(shape)
        else:
            strides = view_strides(self._shape, self._strides, shape)
            if strides is None:
                return self.contiguous().view(*shape)
        return self.as_strided(shape, strides)

    def reshape(self, *shape) -> 'Tensor':
        if len(shape) == 1 and isinstance(shape[0], (list, tuple)):
            shape = tuple(shape[0])
        if self.is_contiguous():
            return self.view(*shape)
        return self.contiguous().view(*shape)

    def unflatten(self, dim: int, sizes) -> 'Tensor':
        """Split ONE dim into `sizes` (their product its extent), as torch's `unflatten` does: a pure
        view on any strides - the split dim walks memory at its own stride, so its parts walk it at
        that stride times the sizes after them. `reshape` makes a non-contiguous tensor contiguous
        first: a sliced stretch's reading of a strided input copied the WHOLE input for every slice
        (HAT-S at 2048 px, q/k/v views of the 6 912 MB qkv, 3 x 2 304 MB per pass, 2026-10-22)."""
        dim = dim % self.ndim
        sizes = [int(v) for v in sizes]
        prod = 1
        for v in sizes:
            prod *= v
        if prod != int(self._shape[dim]):
            raise ValueError(f"unflatten: sizes {sizes} do not make extent {self._shape[dim]} of dim {dim}")
        st, inner = [], int(self._strides[dim])
        for v in reversed(sizes):
            st.append(inner)
            inner *= v
        shape = tuple(self._shape[:dim]) + tuple(sizes) + tuple(self._shape[dim + 1:])
        strides = tuple(self._strides[:dim]) + tuple(reversed(st)) + tuple(self._strides[dim + 1:])
        return self.as_strided(shape, strides)

    def merge_dims(self, d0: int, d1: int) -> 'Tensor':
        """Merge two ADJACENT dims into one - as a pure view when the
        strides allow it, else via reshape (which materialises).

        The merge is a legal view iff stride(d0) == shape(d1)*stride(d1)
        - the two dims already walk memory as one. This holds on tensors
        whose non-contiguity lives in ANOTHER dim: the bucketed KV-cache
        view `buffer[:, :, :padded, :]` is non-contiguous in the T dim,
        so plain `reshape(BH, T, D)` copied the whole padded K/V per
        layer per decode step (the copies-at-source census, 2026-08-23),
        while its (B, H) pair still merges for free. Callers that feed
        the merged tensor to a kernel must handle its strides
        (`bmm(..., allow_strided_b=True)`); the fallback keeps the
        semantics identical for every stride pattern.
        """
        d0 = d0 % self.ndim
        d1 = d1 % self.ndim
        if d1 != d0 + 1:
            raise ValueError(f"merge_dims needs adjacent dims, got {d0},{d1}")
        if self._strides[d0] != self._shape[d1] * self._strides[d1]:
            new_shape = (self._shape[:d0]
                         + (self._shape[d0] * self._shape[d1],)
                         + self._shape[d1 + 1:])
            return self.reshape(new_shape)
        new_shape = (self._shape[:d0]
                     + (self._shape[d0] * self._shape[d1],)
                     + self._shape[d1 + 1:])
        new_strides = (self._strides[:d0] + (self._strides[d1],)
                       + self._strides[d1 + 1:])
        return Tensor(self._data_ptr, new_shape, new_strides,
                         self._dtype, self._device, self._offset,
                         device_idx=self._device_idx,
                         base=self._base if self._base is not None else self, is_view=True,
                         pinned=self._pinned)

    def unsqueeze(self, dim: int) -> 'Tensor':
        dim = dim % (self.ndim + 1) if dim >= 0 else dim + self.ndim + 1
        new_shape = list(self._shape)
        new_strides = list(self._strides)
        stride_val = new_strides[dim] * self._shape[dim] if dim < len(self._strides) else 1
        new_shape.insert(dim, 1)
        new_strides.insert(dim, stride_val)
        return Tensor(self._data_ptr, tuple(new_shape), tuple(new_strides),
                         self._dtype, self._device, self._offset, device_idx=self._device_idx, base=self._base if self._base is not None else self, is_view=True, pinned=self._pinned)

    def squeeze(self, dim=None) -> 'Tensor':
        if dim is not None:
            dim = dim % self.ndim
            if self._shape[dim] != 1:
                return self
            s = list(self._shape)
            st = list(self._strides)
            s.pop(dim)
            st.pop(dim)
        else:
            s, st = [], []
            for sz, sr in zip(self._shape, self._strides):
                if sz != 1:
                    s.append(sz)
                    st.append(sr)
        return Tensor(self._data_ptr, tuple(s), tuple(st),
                         self._dtype, self._device, self._offset, device_idx=self._device_idx, base=self._base if self._base is not None else self, is_view=True, pinned=self._pinned)

    def permute(self, *dims) -> 'Tensor':
        if len(dims) == 1 and isinstance(dims[0], (list, tuple)):
            dims = tuple(dims[0])
        return Tensor(self._data_ptr,
                         tuple(self._shape[d] for d in dims),
                         tuple(self._strides[d] for d in dims),
                         self._dtype, self._device, self._offset, device_idx=self._device_idx, base=self._base if self._base is not None else self, is_view=True, pinned=self._pinned)

    def transpose(self, dim0: int, dim1: int) -> 'Tensor':
        dim0, dim1 = dim0 % self.ndim, dim1 % self.ndim
        s = list(self._shape)
        st = list(self._strides)
        s[dim0], s[dim1] = s[dim1], s[dim0]
        st[dim0], st[dim1] = st[dim1], st[dim0]
        return Tensor(self._data_ptr, tuple(s), tuple(st),
                         self._dtype, self._device, self._offset, device_idx=self._device_idx, base=self._base if self._base is not None else self, is_view=True, pinned=self._pinned)

    def t(self) -> 'Tensor':
        if self.ndim < 2:
            return self
        return self.transpose(0, 1)

    @property
    def T(self) -> 'Tensor':
        return self.transpose(-2, -1) if self.ndim >= 2 else self

    def expand(self, *shape) -> 'Tensor':
        if len(shape) == 1 and isinstance(shape[0], (list, tuple)):
            shape = tuple(shape[0])
        new_s, new_st = broadcast_strides(self._shape, self._strides, shape)
        return Tensor(self._data_ptr, new_s, new_st,
                         self._dtype, self._device, self._offset, device_idx=self._device_idx, base=self._base if self._base is not None else self, is_view=True, pinned=self._pinned)

    def expand_as(self, other) -> 'Tensor':
        return self.expand(*other._shape if isinstance(other, Tensor) else other.shape)

    def repeat(self, *sizes) -> 'Tensor':
        """aten::repeat - TILE the tensor `sizes[i]` times along each dim
        (numpy.tile / torch.Tensor.repeat), NOT element-wise repeat_interleave.
        When len(sizes) > ndim, leading singleton dims are prepended. R33-pure:
        view → expand (stride-0 broadcast) → contiguous → reshape; the
        interleaved `[1,d0,1,d1,…]` view collapses to `[r0*d0, r1*d1, …]`.
        """
        if len(sizes) == 1 and isinstance(sizes[0], (list, tuple)):
            sizes = tuple(sizes[0])
        sizes = tuple(int(s) for s in sizes)
        m = len(sizes)
        assert m >= self.ndim, f"repeat sizes {sizes} fewer than ndim {self.ndim}"
        x = self.contiguous()
        base = (1,) * (m - x.ndim) + tuple(x._shape)
        view_shape, expand_shape, out_shape = [], [], []
        for i in range(m):
            view_shape += [1, base[i]]
            expand_shape += [sizes[i], base[i]]
            out_shape.append(sizes[i] * base[i])
        return (x.view(tuple(view_shape))
                 .expand(tuple(expand_shape))
                 .contiguous()
                 .reshape(tuple(out_shape)))

    def narrow(self, dim: int, start: int, length: int) -> 'Tensor':
        dim = dim % self.ndim
        s = list(self._shape)
        s[dim] = length
        new_off = self._offset + start * self._strides[dim]
        return Tensor(self._data_ptr, tuple(s), self._strides,
                         self._dtype, self._device, new_off, device_idx=self._device_idx, base=self._base if self._base is not None else self, is_view=True, pinned=self._pinned)

    def select(self, dim: int, index: int) -> 'Tensor':
        dim = dim % self.ndim
        # PyTorch semantics: negative index counts from the end.
        # Without this, `select(0, -1)` on a (300,) contiguous tensor
        # produced `new_off = -1 * 1 = -1`, and `data_ptr() = base - elem`
        # pointed 4 bytes BEFORE the cudaMalloc'd block. Triton's
        # cuPointerGetAttribute then flagged the pointer as CPU memory
        # and raised "Pointer argument (at 0) cannot be accessed from
        # Triton (cpu tensor?)" (PixArt T5 encoder aten.select+aten.add
        # chain at position_ids build).
        size = self._shape[dim]
        if not -size <= index < size:
            # torch's refusal. Without it the view's pointer lay outside the tensor, and Python's iteration (which
            # indexes until IndexError) never ended: `tuple(t)` grew the process until the host swapped.
            raise IndexError(f"select(): index {index} out of range for tensor of size {list(self._shape)} at "
                             f"dimension {dim}")
        if index < 0:
            index = size + index
        new_off = self._offset + index * self._strides[dim]
        s = list(self._shape)
        st = list(self._strides)
        s.pop(dim)
        st.pop(dim)
        return Tensor(self._data_ptr, tuple(s), tuple(st),
                         self._dtype, self._device, new_off, device_idx=self._device_idx, base=self._base if self._base is not None else self, is_view=True, pinned=self._pinned)

    def flatten(self, start_dim: int = 0, end_dim: int = -1) -> 'Tensor':
        start_dim = start_dim % self.ndim
        end_dim = end_dim % self.ndim
        if start_dim == end_dim:
            return self
        flat = 1
        for i in range(start_dim, end_dim + 1):
            flat *= self._shape[i]
        new_s = list(self._shape[:start_dim]) + [flat] + list(self._shape[end_dim + 1:])
        return self.view(*new_s)

    def contiguous(self) -> 'Tensor':
        if self._contig:
            return self
        if self._device == 'cpu':
            return self._contiguous_cpu()
        n = self._numel
        if (
            n > 0
            and isinstance(self, _NATIVE.NativeTensorBase)
            and DeviceAllocator._interceptor is None
            and DeviceAllocator._pool_enabled
            and DeviceAllocator._pool_enabled_init
            and _alloc._MALLOC_TRACE_FILE is None
            and not DeviceAllocator._POOL.ranges
            and _launcher.native_replay_allowed()
        ):
            gen = DeviceAllocator._device_generation.get(self._device_idx, 0)
            stream, rt = _launcher._fast_op_stream()
            res = _NATIVE.op_contig_strided_fast(Tensor, self, stream, gen)
            if res is not None:
                if rt is not None:
                    rt.note_dispatch(0)
                return res
            shape_extra = (len(self._shape), *self._shape, *self._strides)
            def _run_contig():
                out = empty(self._shape, self._dtype, self.device)
                _strided_copy(self, out)
                return out
            return _launcher.record_op_plan(
                5, self._device_idx, int(self._dtype), shape_extra,
                [self], _run_contig,
            )
        new = empty(self._shape, self._dtype, self.device)
        if n > 0:
            _strided_copy(self, new)
        return new

    def _contiguous_cpu(self) -> 'Tensor':
        """CPU-side materialization of a non-contiguous view.

        The shared _strided_copy path launches a Triton kernel over GPU
        pointers, so it cannot reach host memory. This helper performs
        the same strided → contiguous copy in numpy (C-implemented
        `ascontiguousarray` over an `as_strided` view) and preserves the
        source's pinned / unpinned backing. Expand views (stride == 0)
        materialize correctly because numpy replays the same source
        element along zero-stride axes.
        """
        import numpy as np
        dst = Tensor.empty_host(self._shape, self._dtype, pinned=self._pinned)
        if self._numel == 0:
            return dst
        esz = dtype_size(self._dtype)
        # Byte window touched by the strided view starting at self.data_ptr():
        # last-reachable element offset + one element for esz bytes.
        max_elem_offset = 1 + sum(
            (dim - 1) * st for dim, st in zip(self._shape, self._strides)
            if dim > 0)
        n_bytes = max_elem_offset * esz
        src_bytes = np.ctypeslib.as_array(
            ctypes.cast(self.data_ptr(), ctypes.POINTER(ctypes.c_ubyte)),
            shape=(n_bytes,),
        )
        byte_strides = tuple(s * esz for s in self._strides)
        strided_view = np.lib.stride_tricks.as_strided(
            src_bytes,
            shape=tuple(self._shape) + (esz,),
            strides=byte_strides + (1,),
        )
        contig = np.ascontiguousarray(strided_view)
        ctypes.memmove(dst.data_ptr(), contig.ctypes.data, dst._nbytes)
        return dst

    def unfold(self, dimension: int, size: int, step: int) -> 'Tensor':
        dimension = dimension % self.ndim
        n = (self._shape[dimension] - size) // step + 1
        s = list(self._shape)
        st = list(self._strides)
        s[dimension] = n
        s.append(size)
        st[dimension] = self._strides[dimension] * step
        st.append(self._strides[dimension])
        return Tensor(self._data_ptr, tuple(s), tuple(st),
                         self._dtype, self._device, self._offset, device_idx=self._device_idx, base=self._base if self._base is not None else self, is_view=True, pinned=self._pinned)

    def as_strided(self, size, stride, storage_offset=None) -> 'Tensor':
        off = storage_offset if storage_offset is not None else self._offset
        return Tensor(self._data_ptr, tuple(size), tuple(stride),
                         self._dtype, self._device, off, device_idx=self._device_idx, base=self._base if self._base is not None else self, is_view=True, pinned=self._pinned)

    def view_as(self, other) -> 'Tensor':
        s = other._shape if isinstance(other, Tensor) else other.shape
        return self.view(*s)

    def reshape_as(self, other) -> 'Tensor':
        s = other._shape if isinstance(other, Tensor) else other.shape
        return self.reshape(*s)

    def movedim(self, src: int, dst: int) -> 'Tensor':
        src, dst = src % self.ndim, dst % self.ndim
        dims = list(range(self.ndim))
        dims.pop(src)
        dims.insert(dst, src)
        return self.permute(*dims)

    def _same_view(self) -> 'Tensor':
        """Return a new view over the exact same storage, shape, strides, and offset."""
        return Tensor(
            self._data_ptr, self._shape, self._strides,
            self._dtype, self._device, self._offset,
            device_idx=self._device_idx,
            base=self._base if self._base is not None else self, is_view=True,
            pinned=self._pinned,
        )

    def __getitem__(self, key):
        """Basic tensor indexing: t[0], t[:, :, 0], t[:, 2:5], t[..., -1], etc.

        Supports Python and NumPy integers, slices (step 1), None (an axis of
        size 1 inserted where it stands) and at most one Ellipsis ('...'),
        alone or in a tuple, matching NumPy's axis mapping. The result is a
        view. Fancy indexing (Python lists, NumPy arrays, Tensors), booleans,
        and any other unsupported key type are refused explicitly.
        """
        if isinstance(key, list):
            raise RuntimeError(
                "ZERO FALLBACK: Tensor does not support fancy indexing by "
                "Python list (e.g. tensor[[0, 1, 2]]). Use narrow + cat for "
                "static patterns or index_select_wrapper for dynamic indices. "
                "See src/neurobrix/core/components/handlers/text_encoder_handler.py "
                "for an example of the narrow + cat pattern."
            )
        keys = key if isinstance(key, tuple) else (key,)

        ellipsis_pos = -1
        normalized = []
        np_integer = None
        for i, k in enumerate(keys):
            if k is Ellipsis:
                if ellipsis_pos != -1:
                    raise IndexError("an index can only have a single ellipsis ('...')")
                ellipsis_pos = i
                normalized.append(Ellipsis)
            elif k is None or isinstance(k, slice):
                normalized.append(k)
            elif type(k) is int:
                normalized.append(k)
            elif isinstance(k, bool):
                raise TypeError(f"Tensor indexing does not support key of type {type(k).__name__}")
            elif isinstance(k, int):
                normalized.append(int(k))
            elif isinstance(k, list):
                raise RuntimeError(
                    "ZERO FALLBACK: Tensor does not support fancy indexing "
                    "by Python list within a tuple (e.g. tensor[:, [0, 1, 2]]). "
                    "Use narrow + cat for static patterns or "
                    "index_select_wrapper for dynamic indices. See "
                    "src/neurobrix/core/components/handlers/text_encoder_handler.py "
                    "for an example of the narrow + cat pattern."
                )
            else:
                if np_integer is None:
                    import numpy as np
                    np_integer = np.integer
                if isinstance(k, np_integer):
                    normalized.append(int(k))
                else:
                    raise TypeError(f"Tensor indexing does not support key of type {type(k).__name__}")

        n_other = sum(k is not None and k is not Ellipsis for k in normalized)    # None reads no axis
        if n_other > self.ndim:
            raise IndexError(
                f"too many indices for tensor of dimension {self.ndim}: got {n_other}"
            )
        if ellipsis_pos != -1:
            missing = self.ndim - n_other
            expanded = (
                normalized[:ellipsis_pos]
                + [slice(None)] * missing
                + normalized[ellipsis_pos + 1:]
            )
        else:
            expanded = normalized

        if not expanded:
            return self._same_view()

        result = self
        dim = 0
        for k in expanded:
            if type(k) is int:
                result = result.select(dim, k)
            elif k is None:
                result = result.unsqueeze(dim)
                dim += 1
            else:
                if k.start is None and k.stop is None and k.step in (None, 1):
                    if result is self:
                        result = self._same_view()
                    dim += 1
                else:
                    start, stop = slice_bounds(k.start, k.stop, result._shape[dim], k.step)
                    result = result.narrow(dim, start, stop - start)
                    dim += 1
        return result

    def __setitem__(self, key, value):
        """Indexed write: buffer[..., start:end, :] = source.

        Handles the KV cache pattern: contiguous slice assignment.
        Uses strided_scatter_kernel when the destination view is non-contiguous.
        Guards: dtype cast and device transfer before copy.
        A Python or NumPy number is written into every element of the view (`fill_`); past a two-byte float's range it
        is an infinity, as torch writes it. Any other type is a TypeError naming it.
        """
        dst = self[key]
        if not isinstance(value, Tensor):
            _fill_number(dst, value, "element")
        else:
            if dst._device == 'cpu' and value._device == 'cpu':
                _copy_nd_cpu(value, dst, allow_overlap=True)
                return
            if dst._device == 'cpu':
                _copy_to_host(value, dst)
                return
            if value._device == 'cpu':               # its index says no card: a host value has its own way up
                dst.copy_(value)
                return
            # Dtype guard: a complex source is cast first (the nd copy kernel
            # is real-only), so is a source written into a boolean; any other
            # real source is converted on the copy's store.
            if value._dtype != dst._dtype and _cast_before_a_store(value._dtype, dst._dtype):
                value = value.to(dst._dtype)
            # Device guard: transfer source to destination device
            if value._device_idx != dst._device_idx:
                value = value.to_device(dst._device_idx)
            if (value.is_contiguous() and dst.is_contiguous()
                    and tuple(value._shape) == tuple(dst._shape)):
                _copy_on_card(value, dst)
            elif dst._numel > 0:
                # One launch reads the source by its strides and writes the
                # view by its own - no contiguous copy of the source first
                # (the KV cache's V arrives as a head-strided view: its write
                # was a strided copy, a cast and a scatter per layer per token).
                _copy_nd(value, dst)

    def unbind(self, dim: int = 0) -> tuple:
        dim = dim % self.ndim
        return tuple(self.select(dim, i) for i in range(self._shape[dim]))

    # ========================================================================
    # DATA OPS - cudaMemcpy
    # ========================================================================

    def clone(self) -> 'Tensor':
        """Return a newly allocated contiguous copy of this tensor on the same device."""
        new = empty(self._shape, self._dtype, self.device)
        n = self._numel
        if self._device == 'cpu':
            _copy_nd_cpu(self, new)
        elif n > 0:
            if self.is_contiguous():
                _copy_on_card(self, new)
            else:
                _strided_copy(self, new)
        return new

    def detach(self) -> 'Tensor':
        return self  # no autograd in triton mode

    def fill_(self, value) -> 'Tensor':
        """Every element set to `value`, in place (`torch.Tensor.fill_`): a Python or NumPy number, or a one-element
        Tensor. A number the dtype cannot hold and a type that is no number are refused by name."""
        if not isinstance(value, Tensor):
            return _fill_number(self, value)
        value = value.reshape(())
        if 'cpu' in (self._device, value._device) or (value.is_complex() and not self.is_complex()):
            return _fill_number(self, value.item())
        if self._nbytes == 0:
            return self
        # aten::fill carries its value as a 0-dim tensor (e.g. via
        # aten::lift_fresh); keep it on-device via fill_scalar_dev_kernel.
        value = value.to_device(self._device_idx)
        if self._dtype == DType.bool_:
            return _fill_constant(self, value.to(DType.bool_))
        if self.is_complex():
            real, imag = _halves(self)
            _fill_constant(real, value.real)
            _fill_constant(imag, value.imag) if value.is_complex() else _fill_number(imag, 0.0)
            return self
        return _fill_constant(self, value)

    def zero_(self) -> 'Tensor':
        """Every element set to zero, in place (`torch.Tensor.zero_`): what Triton's tuning calls on each argument a
        kernel declares `reset_to_zero`, before every configuration it measures."""
        return self.fill_(0)

    def is_same_memory(self, other: 'Tensor') -> bool:
        """Whether `other` reads the very elements `self` does, in the same order: one address, one device, one dtype,
        one shape and one stride per axis - two views of one layout. Not an overlap test: any difference is False."""
        return self.memory_layout() == other.memory_layout()

    def memory_layout(self) -> tuple:
        """(address of the first element, device kind, device index, dtype, shape, strides): what a kernel reads."""
        return (self.data_ptr(), self._device, self._device_idx, self._dtype, tuple(self._shape), tuple(self._strides))

    def bits(self) -> 'Tensor':
        """The same bytes read as an integer of the element's width (uint8, int16, int32, int64), a bool tensor as
        itself; no copy of a contiguous tensor. A width with no integer (complex128) is refused by name."""
        if not self._contig:
            return self.contiguous().bits()
        if self._dtype == DType.bool_:
            return self
        if self._elem_size not in _BITS_OF_WIDTH:
            raise TypeError(f"no integer is {self._elem_size} bytes wide: a {self._dtype.name}'s bits cannot be read")
        return Tensor(self._data_ptr, self._shape, self._strides, _BITS_OF_WIDTH[self._elem_size], self._device,
                         self._offset, device_idx=self._device_idx,
                         base=self._base if self._base is not None else self, is_view=True)

    def same_bits(self, other: 'Tensor') -> bool:
        """Whether `other` holds the very bits `self` does: same shape, dtype and device, and every element bit for
        bit (a NaN equals the same NaN; +0.0 differs from -0.0). Compared on the device by the library's kernels. A
        dtype with no integer of its width is never the same (False: the caller evaluates again)."""
        if (tuple(self._shape) != tuple(other.shape) or self._dtype != other.nbx_dtype
                or self.memory_layout()[2] != other.memory_layout()[2]):
            return False
        if self._numel == 0:
            return True
        if self._dtype != DType.bool_ and self._elem_size not in _BITS_OF_WIDTH:
            return False
        from nbxtensor._impl.ops import elementwise_wrappers as _ew, reduction_wrappers as _red
        return bool(_red.all_wrapper(_ew.eq(self.bits(), other.bits())).item())

    def saturated(self, dtype) -> 'Tensor':
        """`self`, unless it is a one-element float32 or float64 tensor holding a finite value beyond the range of the
        half floating `dtype` (a name or an enum member) - then a new one-element tensor of self's dtype, shape and
        card holding that value clamped to the range (`dtype.convert.saturate_scalar`): a mask sentinel written for
        one half format holds in the other. The element is read on the host (one element, once)."""
        if self._numel != 1 or self._dtype not in (DType.float32, DType.float64):
            return self
        import numpy as np
        from nbxtensor.dtype.convert import saturate_scalar
        v = float(self.numpy().reshape(-1)[0])
        sv = saturate_scalar(v, dtype)
        if sv == v:
            return self
        host = np.full(self._shape, sv, dtype=np.float64 if self._dtype == DType.float64 else np.float32)
        return Tensor.from_numpy(host, device=self._device_idx)

    def storage_root(self) -> 'Tensor':
        """The allocation this tensor reads: a view keeps its chain's root as `_base`, so the root is one step away. A
        base that is not a Tensor (the numpy array a host tensor keeps alive) is no device allocation: the tensor
        is its own root."""
        return self._base if isinstance(self._base, Tensor) else self

    def is_view(self) -> bool:
        """Whether this tensor is a window a tensor operation opened on another tensor's storage (`view`, `reshape`
        that copies nothing, a slice, `transpose`, `expand`, `view_as_real`...). A tensor that was allocated is none;
        neither is a weight a loader laid over memory its arena or its file owns, nor a second such tensor over the
        same weight (a tie), even when that arena is itself a Tensor (a slab of bytes the weights are laid in): what
        the tensor keeps alive says nothing of it, only what made it does."""
        return self._is_view

    def storage_address(self) -> int:
        """The address the allocation this tensor views starts at (`data_ptr()` less the view's offset)."""
        return self._data_ptr

    def shares_storage(self, other: 'Tensor') -> bool:
        """Whether `self` and `other` view one allocation: one start address, or one root of their view chains."""
        return (self._data_ptr == other.storage_address()
                or self.storage_root().storage_address() == other.storage_root().storage_address())

    def copy_(self, src, non_blocking: bool = False) -> 'Tensor':
        """Write `src` into this tensor in place, broadcast to its shape and converted to its dtype, whichever side
        each is on (`torch.Tensor.copy_`). Returns self. From a device into a contiguous host tensor of the same shape
        and dtype - a slice of a pinned buffer - it is one copy, with no buffer in between. The bytes are there when
        it returns, whatever `non_blocking` says."""
        if not isinstance(src, Tensor):
            raise TypeError(f"Tensor.copy_ takes a Tensor, not a {type(src).__name__}")
        if self._device == "cpu" and src._device == "cpu":
            _copy_nd_cpu(src, self)
            return self
        if self._device == "cpu" and src._device != "cpu":
            _copy_to_host(src, self)
            return self
        if self._device != "cpu" and src._device == "cpu":
            if self._numel == 0:
                return self
            staged = src.to(self._dtype) if src._dtype != self._dtype else src
            if tuple(staged._shape) != tuple(self._shape) or not staged.is_contiguous():
                staged = staged.expand(*self._shape).contiguous()      # one host buffer, pinned as the source is
            if self.is_contiguous():
                DeviceAllocator.ensure_launch_device(self._device_idx)
                DeviceAllocator.memcpy(self.data_ptr(), staged.data_ptr(), self._nbytes, kind=1)
                return self
            return self.copy_(staged.to_device(self._device_idx))
        if self._device_idx != src._device_idx:
            src = src.to_device(self._device_idx)
        # PyTorch Tensor.copy_ converts src to self's dtype. A raw byte
        # memcpy across a dtype boundary reinterprets the bits - e.g. an
        # fp16 source written into an fp32 destination decodes the fp16
        # bit-pairs as fp32 (≈0), and the byte counts differ (the chatterbox
        # s3gen prompt-feat copy: fp16 src 50240 B into fp32 dst 100480 B).
        # Cast to self's dtype first, then contiguous-pack the source so the
        # flat copy of self._nbytes bytes is well-defined.
        if src._dtype != self._dtype and _cast_before_a_store(src._dtype, self._dtype):
            src = src.to(self._dtype)
        if not (src.is_contiguous() and self.is_contiguous()
                and src._dtype == self._dtype
                and tuple(src._shape) == tuple(self._shape)) and not self.is_complex():
            # Strides on either side, a dtype to convert, or a source to
            # broadcast: one launch, the source read in place.
            _copy_nd(src, self)
            return self
        if not src.is_contiguous():
            src = src.contiguous()
        if not self.is_contiguous():
            # Destination is a STRIDED view, e.g. an in-place slice-assignment
            # `buf[..., :k] = src` that the builder lowers to slice + copy_.
            # A flat memcpy of self._nbytes would write the source CONTIGUOUSLY
            # at self.data_ptr(), ignoring the view's strides - scattering the
            # data to the wrong addresses. (Wan RoPE builds the rotated Q/K via
            # an empty_like buffer + slice-copy; the flat memcpy left the buffer
            # garbage → zero self-attn Q/K → washed-out VACE.) Scatter the
            # contiguous src into self's strided layout via the same dedicated
            # kernel `__setitem__` and `_fill_constant` use. R33-pure.
            #
            # The scatter maps flat src index i -> dst's strided position of
            # multi-index i, so it requires equal element counts. A broadcast
            # copy_ (src smaller than dst) into a strided view is unsupported
            # - surface it loudly rather than silently under-writing. The old
            # flat memcpy was already broken for that case (it read past src),
            # so this raises no previously-working path.
            if src._numel != self._numel:
                raise RuntimeError(
                    "Tensor.copy_ into a strided (non-contiguous) "
                    "destination requires matching element counts; "
                    "broadcast copy_ into a strided view is unsupported "
                    f"(src._numel={src._numel} dst._numel={self._numel}).")
            if self.is_complex():
                # The scatter kernel sees a plain float ptr; reinterpret both
                # as a float view with a trailing [2] (re/imag) so each complex
                # element's two floats land at the correct strided positions.
                # Mirrors _strided_copy's complex handling.
                _fdt = (DType.float64 if self._dtype == DType.complex128
                        else DType.float32)
                _src_shape2 = tuple(src._shape) + (2,)
                _fsrc = Tensor(
                    src._data_ptr, _src_shape2, contiguous_strides(_src_shape2),
                    _fdt, src._device, src._offset * 2,
                    device_idx=src._device_idx,
                    base=src._base if src._base is not None else src, is_view=True,
                    pinned=src._pinned)
                _fdst = Tensor(
                    self._data_ptr, tuple(self._shape) + (2,),
                    tuple(s * 2 for s in self._strides) + (1,),
                    _fdt, self._device, self._offset * 2,
                    device_idx=self._device_idx,
                    base=self._base if self._base is not None else self, is_view=True,
                    pinned=self._pinned)
                _strided_scatter(_fsrc, _fdst)
            else:
                _strided_scatter(src, self)
            return self
        _copy_on_card(src, self)
        return self

    def item(self):
        """The one element as a Python number (float, int, bool or complex by the dtype), read from the device or the
        host."""
        assert self._numel == 1, f"item() requires 1 element, got {self._numel}"
        esz = dtype_size(self._dtype)
        if self._device == 'cpu':
            raw = ctypes.string_at(self.data_ptr(), esz)
        else:
            buf = (ctypes.c_char * esz)()
            _on_card_of(self, DeviceAllocator.memcpy, ctypes.addressof(buf), self.data_ptr(), esz, 2)
            raw = buf.raw
        if self._dtype == DType.bfloat16:                    # the high half of a float32
            return struct.unpack('<f', b'\0\0' + raw)[0]
        if self._dtype not in _ITEM_FORMATS:
            raise TypeError(f"Tensor.item reads no {self._dtype.name} element")
        parts = struct.unpack('<' + _ITEM_FORMATS[self._dtype], raw)
        return parts[0] if len(parts) == 1 else complex(*parts)

    # ========================================================================
    # DTYPE CONVERSION
    # ========================================================================

    def to(self, *args, **kwargs) -> 'Tensor':
        """This tensor at the device, the dtype or both that are asked, as torch's `to`: `t.to(dtype)`, `t.to(device)`,
        `t.to(device, dtype)`, `t.to(other)` (its dtype), `t.to(device=..., dtype=...)`. The tensor itself when it is
        already so, else a copy.

        A device is a `nbxtensor.Device`, its text ("cuda:1", "metal:0", "cpu"; a kind alone is the current card), an
        ordinal (by keyword), or another library's device object; one this process cannot reach is refused by name
        (`DeviceNotNamed`), never answered with the tensor left where it was. `device=None` asks for no move.

        With `non_blocking=True` or a `stream` the copy is queued and not waited for (`to_device_async`,
        `to_host_async`, pinned unless `pinned=False`): the caller orders what follows. Asked for a dtype too, it is done
        when it returns: the converted copy between the two would not outlive the call."""
        non_blocking = bool(kwargs.get("non_blocking", False))
        stream = kwargs.get("stream", None)
        target = None
        device_arg = kwargs.get("device", None)
        if args:
            rest = args[1:]
            if args[0] is not None:
                target, as_it_is = _positional_target(args[0])
                if as_it_is:
                    device_arg = args[0]
                else:
                    rest = ()
            if rest and rest[0] is not None and not isinstance(rest[0], bool):
                target, no_dtype = _positional_target(rest[0])        # .to(device, dtype): asked beside the device
                if no_dtype:
                    raise TypeError(f"Tensor.to({args[0]!r}, {args[1]!r}): the second is not a dtype")
        if kwargs.get('dtype') is not None:
            d = kwargs['dtype']
            target = d if isinstance(d, DType) else parse_dtype(str(d))
        if device_arg is None:
            return self._cast(target)
        card = _place_asked(device_arg, self)
        if (non_blocking or stream is not None) and target in (None, self._dtype):
            queue = int(stream) if stream is not None else 0
            if card is None:
                return self.to_host_async(pinned=bool(kwargs.get("pinned", True)), stream=queue)
            return self.to_device_async(card, stream=queue)
        if card is None:
            return self._cast(target) if self._device == 'cpu' else self.to_host()._cast(target)
        src = self._cast(target)
        if src._device != 'cpu' and src._device_idx == card:
            return src
        current = DeviceAllocator.get_device()          # current again on return, as `empty` leaves it
        try:
            return src.to_device(card)
        finally:
            DeviceAllocator.restore_device(current)

    def _cast(self, target: Optional[DType]) -> 'Tensor':
        """This tensor at the dtype `target` (None: its own), where it is; itself when it already is."""
        if target is None or target == self._dtype:
            return self
        # Complex tensors must never be downcast to a REAL dtype via .to():
        # PyTorch itself raises on complex->real .to() (real conversions go via
        # .real / view_as_real). When it appears here it is always a spurious
        # compute-dtype downcast of a complex tensor (e.g. the RoPE frequency
        # table, stored complex128) by the AMP/Prism dtype pipeline - which would
        # reinterpret the interleaved real/imag bytes as a single real array and
        # poison the value with NaN. Preserve the complex tensor. complex<->complex
        # casts (complex128<->complex64) still proceed below.
        if self.is_complex() and target not in _COMPLEX_DTYPES:
            return self
        if self._device == 'cpu':
            return self._to_cpu(target)
        # A float64 element on a backend whose kernels have none is not cast, it is misread:
        # refused by name (`backend_has_fp64`, asked only when fp64 is in play). The caller places the array at a dtype the
        # backend has (a float64 formula result is cast on the host first).
        if (self._dtype in (DType.float64, DType.complex128)
                or target in (DType.float64, DType.complex128)) and not _caps.backend_has_fp64():
            raise RuntimeError(
                f"ZERO FALLBACK: a cast from {self._dtype.name} to {target.name} on the "
                f"'{_rt.gpu_backend()}' backend, whose kernels have no float64: its lowering "
                f"narrows double in silence and the result would be garbage, not a cast "
                f"(2026-09-28: 1 139 of 143 360 bits right on the Sana 4K positional embedding). "
                f"Place the array at a dtype this backend has; a float64 formula result is cast "
                f"on the host first.")
        if self.is_complex():
            # a complex element is a pair of floats: the pair is cast, the kernel never sees a complex pointer
            part = DType.float64 if target == DType.complex128 else DType.float32
            return self.view_as_real().to(part).view_as_complex()
        if target in _COMPLEX_DTYPES:
            # a real element is the pair (itself, 0): a copy kernel would write the reals one after the other
            pairs = zeros(self._shape + (2,), DType.float64 if target == DType.complex128 else DType.float32, self.device)
            pairs.select(-1, 0).copy_(self)
            return pairs.view_as_complex()
        if target == DType.bool_:
            # a boolean says "not zero": a store into its byte would truncate 0.5 and 256 to 0
            from nbxtensor._impl.ops.elementwise_wrappers import ne
            return ne(self, 0)
        # Cast via Triton copy kernel (tl.store auto-converts dtype).
        # Downcasts from wider floats to float16 use the PROTECTED
        # conversion (clamp finite values to ±65504) - the triton mirror
        # of the compiled DtypeEngine contract; raw tl.store overflows
        # bf16/fp32-range sentinels (finfo.min mask fills) to ±inf.
        _sat = _saturating_cast(self._dtype, target)
        new = empty(self._shape, target, self.device)
        n = self._numel
        if n > 0 and not self.is_contiguous():
            # a strided source is read in place and cast on the store -
            # one launch instead of a contiguous copy and a cast of it
            _copy_nd(self, new)
            return new
        if n > 0:
            from nbxtensor._impl.ops.copy_op import copy_kernel
            import triton
            src = self.contiguous()
            _rt.set_device(src)
            _m = _ew_meta(n)                     # the certified tile of the count's class (ops/elementwise_launch.py)
            copy_kernel[_ew_grid_of(_per_tile(n))](src, new, n,
                                                 BLOCK_SIZE=_m['BLOCK_SIZE'], num_warps=_m['num_warps'],
                                                 SATURATE_F16=_sat)
        return new

    def _to_cpu(self, target: DType) -> 'Tensor':
        """Cast a host (`cpu`) Tensor to `target` on the host without launching a device kernel."""
        import numpy as np
        from nbxtensor.dtype.convert import bf16_bits_to_f32, f32_to_bf16_bits

        np_dtype_map = {
            DType.float32: np.float32, DType.float16: np.float16, DType.bfloat16: np.uint16,
            DType.float64: np.float64, DType.int64: np.int64, DType.int32: np.int32,
            DType.int16: np.int16, DType.int8: np.int8, DType.uint8: np.uint8,
            DType.bool_: np.bool_, DType.complex64: np.complex64, DType.complex128: np.complex128,
        }
        if self._dtype not in np_dtype_map or target not in np_dtype_map:
            raise RuntimeError(f"host Tensor.to() does not support {self._dtype} -> {target}")
        dst = Tensor.empty_host(self._shape, target, pinned=self._pinned)
        if self._numel == 0:  # Empty host tensors may carry data_ptr == 0
            return dst
        src = self if self._contig else self._contiguous_cpu()
        buf = (ctypes.c_uint8 * src._nbytes).from_address(src.data_ptr())
        arr = np.ctypeslib.as_array(buf).view(np_dtype_map[src._dtype]).reshape(tuple(self._shape))
        if src._dtype == DType.bfloat16:
            arr = bf16_bits_to_f32(arr)
        if _saturating_cast(self._dtype, target):
            f32 = arr.astype(np.float32, copy=False)
            out_c = np.ascontiguousarray(np.where(np.isfinite(f32), np.clip(f32, -65504.0, 65504.0), f32), dtype=np.float16)
        elif target == DType.bfloat16:
            out_c = f32_to_bf16_bits(arr.astype(np.float32, copy=False))
        else:
            out_c = np.ascontiguousarray(arr, dtype=np_dtype_map[target])
        ctypes.memmove(dst.data_ptr(), out_c.ctypes.data, dst._nbytes)
        return dst

    def float(self) -> 'Tensor':
        return self.to(DType.float32)

    def half(self) -> 'Tensor':
        return self.to(DType.float16)

    def bfloat16(self) -> 'Tensor':
        return self.to(DType.bfloat16)

    def int(self) -> 'Tensor':
        return self.to(DType.int32)

    def long(self) -> 'Tensor':
        return self.to(DType.int64)

    def type_as(self, other) -> 'Tensor':
        target = other._dtype if isinstance(other, Tensor) else parse_dtype(str(other.dtype))
        return self.to(target)

    # ========================================================================
    # CREATION HELPERS
    # ========================================================================

    def new_zeros(self, size, **kwargs) -> 'Tensor':
        dtype = self._dtype if kwargs.get('dtype') is None else kwargs['dtype']
        device = self.device if kwargs.get('device') is None else kwargs['device']
        return zeros(tuple(size) if isinstance(size, list) else size, dtype, device)

    def new_ones(self, size, **kwargs) -> 'Tensor':
        # Must actually FILL ones - the former `empty` returned
        # uninitialized memory (a leftover TODO). The Allegro/T5 extended
        # attention mask opens with `aten::new_ones([]) & (positions >= 0)`;
        # the uninitialized 0-dim byte read as 0 -> False -> the AND zeroed the
        # whole [1,1,S,1] q-side -> extended mask = -inf on ALL keys -> every
        # T5 self-attention row went UNIFORM (softmax of a constant row), so
        # positive-prompt embeddings washed toward the pad-token mean (cond
        # branch corr 0.9288 vs the sequential oracle while the empty-prompt
        # uncond branch stayed clean).
        dtype = self._dtype if kwargs.get('dtype') is None else kwargs['dtype']
        device = self.device if kwargs.get('device') is None else kwargs['device']
        return ones(tuple(size) if isinstance(size, list) else size, dtype, device)

    def new_empty(self, size, **kwargs) -> 'Tensor':
        dtype = self._dtype if kwargs.get('dtype') is None else kwargs['dtype']
        device = self.device if kwargs.get('device') is None else kwargs['device']
        return empty(tuple(size) if isinstance(size, list) else size, dtype, device)

    # ========================================================================
    # STATIC ASSEMBLY - cat, stack (require data copy)
    # ========================================================================



    # ========================================================================
    # REPR
    # ========================================================================

    # ========================================================================
    # PYTHON OPERATORS - delegate to kernel wrappers
    # ========================================================================

    def __add__(self, other):
        from nbxtensor._impl.ops.elementwise_wrappers import add
        return add(self, other)

    def __radd__(self, other):
        from nbxtensor._impl.ops.elementwise_wrappers import add
        return add(other, self)

    def __sub__(self, other):
        from nbxtensor._impl.ops.elementwise_wrappers import sub
        return sub(self, other)

    def __rsub__(self, other):
        from nbxtensor._impl.ops.elementwise_wrappers import rsub
        return rsub(self, other)

    def __mul__(self, other):
        from nbxtensor._impl.ops.elementwise_wrappers import mul
        return mul(self, other)

    def __rmul__(self, other):
        from nbxtensor._impl.ops.elementwise_wrappers import mul
        return mul(other, self)

    def __truediv__(self, other):
        from nbxtensor._impl.ops.elementwise_wrappers import div
        return div(self, other)

    def __rtruediv__(self, other):
        """`other / self` as torch computes it, `self.reciprocal() * other`: two roundings, and a finite result where
        `other` alone is past the dtype's range."""
        from nbxtensor._impl.ops.elementwise_wrappers import mul, reciprocal
        return mul(reciprocal(self), other)

    #: A NumPy number on the left leaves the operation to the tensor's reflected operator, as torch's does.
    __array_priority__ = 1000

    def __neg__(self):
        from nbxtensor._impl.ops.elementwise_wrappers import neg
        return neg(self)

    def __repr__(self) -> str:
        return (f"Tensor(shape={self._shape}, dtype={self._dtype.name}, "
                f"device={self.device}, ptr=0x{self._data_ptr:x})")


# The allocations and joins of the library's own code (the public doors are `nbxtensor.empty`, ...):
# module functions, not methods of the class, so each act has one name.


def empty(shape, dtype=None, device=None) -> 'Tensor':
    """A tensor of `shape` on a device or on the host (`cpu`), its values not written (float32 and the current device by
    default)."""
    if type(shape) is not tuple:
        if isinstance(shape, int):
            shape = (shape,)
        elif isinstance(shape, list):
            shape = tuple(shape)
    nbx_dt = DType.float32 if dtype is None else (dtype if type(dtype) is DType else parse_dtype(str(dtype)))
    dev_str = 'cuda'
    dev_idx = None
    if device is not None:
        t_dev = type(device)
        if t_dev is str:
            if device.startswith('cpu'):
                return _host_empty(shape, nbx_dt)
            if ':' in device:
                dev_idx = int(device.split(':')[1])
        elif t_dev is int:
            dev_idx = device
        elif getattr(device, 'kind', None) == 'cpu':
            return _host_empty(shape, nbx_dt)
        elif hasattr(device, '_device_idx'):
            dev_idx = device._device_idx
        elif hasattr(device, 'index') and device.index is not None:
            dev_idx = device.index

    elem_size = _DTYPE_SIZES[nbx_dt] if nbx_dt in _DTYPE_SIZES else dtype_size(nbx_dt)
    if (
        (dev_idx is None or dev_idx == _rt._cached_device_idx())
        and DeviceAllocator._interceptor is None
        and DeviceAllocator._pool_enabled
        and DeviceAllocator._pool_enabled_init
        and _alloc._MALLOC_TRACE_FILE is None
        and not DeviceAllocator._POOL.ranges
    ):
        resolved_dev = dev_idx if dev_idx is not None else DeviceAllocator.get_device()
        gen = DeviceAllocator._device_generation.get(resolved_dev, 0)
        res = _NATIVE.fast_empty(Tensor, shape, nbx_dt, dev_str, resolved_dev, elem_size, gen)
        if res is not None:
            return res

    numel = math.prod(shape) if shape else 1
    nbytes = numel * elem_size
    if nbytes == 0:
        if dev_idx is None:
            dev_idx = DeviceAllocator.get_device()
        return Tensor(0, shape, contiguous_strides(shape), nbx_dt, dev_str, device_idx=dev_idx)

    if dev_idx is None:
        # No explicit device: allocate on the current one. Single
        # query, no switch, and the resolved idx is threaded into
        # alloc_device so it does not re-query.
        dev_idx = DeviceAllocator.get_device()
        ptr = DeviceAllocator.alloc_device(nbytes, dev_idx=dev_idx)
    elif dev_idx == _rt._cached_device_idx():
        # Explicit device already fully current (C2 cache invariant
        # guarantees the runtime device equals the cached idx): no
        # driver query, no switch.
        ptr = DeviceAllocator.alloc_device(nbytes, dev_idx=dev_idx)
    else:
        # Multi-GPU: allocate on the requested device, restore the
        # previous one after. The restore target comes from a real
        # driver query (never from the cache) so a cold/invalidated
        # cache can never misdirect the restore.
        cur = DeviceAllocator.get_device()
        if cur != dev_idx:
            DeviceAllocator.set_device(dev_idx)
        ptr = DeviceAllocator.alloc_device(nbytes, dev_idx=dev_idx)
        if cur != dev_idx:
            DeviceAllocator.set_device(cur)

    return _make_contig_tensor(ptr, shape, contiguous_strides(shape), nbx_dt, dev_str,
                               dev_idx, numel, elem_size, nbytes)


def _host_empty(shape: tuple, dtype: DType) -> 'Tensor':
    """`empty` on the host: NumPy's memory, held by the tensor. No device and no runtime is asked."""
    import numpy as np
    memory = np.empty(math.prod(shape) * dtype_size(dtype), dtype=np.uint8)
    return Tensor(memory.ctypes.data if memory.nbytes else 0, shape, contiguous_strides(shape), dtype, "cpu",
                  owns_data=False, device_idx=0, base=memory)


def _make_contig_tensor(ptr: int, shape: tuple, strides: tuple, dtype: DType,
                        dev_str: str, dev_idx: int, numel: int, elem_size: int, nbytes: int) -> 'Tensor':
    """Construct a contiguous owning Tensor directly without re-running math.prod / is_contiguous."""
    t = Tensor.__new__(Tensor)
    t._data_ptr = ptr
    t._shape = shape
    t._strides = strides
    t._dtype = dtype
    t._device = dev_str
    t._offset = 0
    t._owns_data = True
    t._device_idx = dev_idx
    t._generation = DeviceAllocator._device_generation.get(dev_idx, 0)
    t._base = None
    t._pinned = False
    t._numel = numel
    t._elem_size = elem_size
    t._nbytes = nbytes
    t._contig = True
    return t


def zeros(shape, dtype=None, device=None) -> 'Tensor':
    """A tensor of `shape` filled with 0."""
    t = empty(shape, dtype, device)
    if t._device == 'cpu':
        ctypes.memset(t._data_ptr, 0, t._nbytes)
    elif t._nbytes > 0:
        _fill_bytes(t, 0)
    return t


def ones(shape, dtype=None, device=None) -> 'Tensor':
    """A tensor of `shape` filled with 1."""
    return empty(shape, dtype, device).fill_(1.0)


def _like_device(other, device):
    if device is not None:
        return device
    if (
        other._device != "cpu"
        and getattr(other, "_device_idx", None) is not None
        and ":" not in str(other._device)
    ):
        return f"{other._device}:{other._device_idx}"
    return other._device


def empty_like(other: 'Tensor', dtype=None, device=None) -> 'Tensor':
    """`empty` with the shape, dtype and device of `other`, each replaced when given."""
    if (
        dtype is None
        and device is None
        and other._device != "cpu"                  # the pool's memory is a device's: never under a host tensor's name
        and DeviceAllocator._interceptor is None
        and DeviceAllocator._pool_enabled
        and DeviceAllocator._pool_enabled_init
        and _alloc._MALLOC_TRACE_FILE is None
        and not DeviceAllocator._POOL.ranges
    ):
        gen = DeviceAllocator._device_generation.get(other._device_idx, 0)
        res = _NATIVE.fast_empty_like(Tensor, other, gen)
        if res is not None:
            return res
    dev = _like_device(other, device)
    return empty(other._shape,
                           dtype if dtype is not None else other._dtype,
                           dev)


def zeros_like(other: 'Tensor', dtype=None, device=None) -> 'Tensor':
    """`zeros` with the shape, dtype and device of `other`, each replaced when given."""
    return zeros(other._shape,
                           dtype if dtype is not None else other._dtype,
                           _like_device(other, device))


def ones_like(other: 'Tensor', dtype=None, device=None) -> 'Tensor':
    """`ones` with the shape, dtype and device of `other`, each replaced when given."""
    return ones(other._shape,
                          dtype if dtype is not None else other._dtype,
                          _like_device(other, device))


def _joined(tensors: Sequence['Tensor'], dim: int) -> Tuple[int, Tuple[int, ...], DType]:
    """(the axis, the shape, the dtype) of `tensors` joined along `dim`, refused when they do not fit: every size but the
    axis's is the same. A tensor of shape (0,) joins anything and adds nothing, its dtype included. Tensors of different
    kinds (bool, whole, floating, complex) meet in the higher one; of one kind, in the first's own dtype."""
    from nbxtensor.dtype.itemsize import canonical_name, kind
    from nbxtensor.dtype.nbx_dtype import parse_dtype
    from nbxtensor.dtype.promotion import binary_result
    shapes = [tuple(t._shape) for t in tensors]
    if not shapes:
        raise ValueError("cat: no tensor is given to join")
    if () in shapes:
        raise ValueError(f"cat: a tensor of no dimension (number {shapes.index(())}) has no axis to join along")
    first = next((i for i, shape in enumerate(shapes) if shape != (0,)), None)
    if first is None:
        return 0, (0,), tensors[0]._dtype
    whole = list(shapes[first])
    if not -len(whole) <= dim < len(whole):
        raise IndexError(f"cat: dim {dim} of a tensor of {len(whole)} dimensions")
    axis = dim % len(whole)
    for i, shape in enumerate(shapes):
        if i == first or shape == (0,):
            continue
        if len(shape) != len(whole) or any(a != b for d, (a, b) in enumerate(zip(shape, shapes[first])) if d != axis):
            raise ValueError(f"cat along dim {axis}: tensor {i} of shape {list(shape)} does not fit tensor {first} of shape "
                             f"{list(shapes[first])}; every other size must be the same")
        whole[axis] += shape[axis]
    names = [canonical_name(t._dtype) for t, shape in zip(tensors, shapes) if shape != (0,)]
    if len({kind(name) for name in names}) == 1:
        return axis, tuple(whole), tensors[first]._dtype
    return axis, tuple(whole), parse_dtype(functools.reduce(binary_result, names))


def _host_cat(tensors: list, dim: int, shape: tuple, dtype: DType) -> 'Tensor':
    """`cat` of host tensors, on the host; a device's tensor among them is refused by name, as torch refuses it."""
    if any(t._device != 'cpu' for t in tensors):
        places = sorted({str(t.device) for t in tensors})
        raise RuntimeError(f"cat: every tensor is expected on one device, got {places}")
    out, start = empty(shape, dtype, "cpu"), 0
    for t in tensors:
        _copy_nd_cpu(t, out.narrow(dim, start, t._shape[dim]))
        start += t._shape[dim]
    return out


def cat(tensors: list, dim: int = 0) -> 'Tensor':
    """The tensors joined along `dim`; dtypes of two kinds meet in the higher one, of one kind in the first's."""
    dim, joined_shape, target_dtype = _joined(tensors, dim)
    if len({(t._device, 0 if t._device == 'cpu' else t._device_idx) for t in tensors}) > 1:
        places = sorted({str(t.device) for t in tensors})
        raise RuntimeError(f"cat: every tensor is expected on one device, got {places}")
    valid = [t for t in tensors if t._numel > 0]
    if not valid:
        return empty(joined_shape, target_dtype, tensors[0]._device)
    valid = [t.to(target_dtype) if t._dtype != target_dtype else t for t in valid]
    if len(valid) == 1:
        return valid[0]
    tensors = valid
    # Complex cat: the copy kernel concatenates the interleaved [re,im] float
    # storage as if it were flat floats. For dim==0 that is correct (whole
    # element-blocks stay contiguous), but for any inner dim it splits the
    # boundary mid-pair, pairing re of one operand with im of the next
    # (the Wan rotary freqs concat per-axis along the last dim). Route via
    # the real view: cat on the same element dim with the [.,2] pair axis
    # appended (untouched), then reinterpret as complex.
    if valid[0].is_complex():
        real_parts = [t.view_as_real() for t in valid]
        return cat(real_parts, dim).view_as_complex()
    # Contiguous-guard (manifesto pattern): the cat copy kernels
    # flat-index their sources; a strided view (e.g. the MLA rope
    # de-interleave slices x[..., 0::2]) fed directly reads wrong
    # addresses - layout-dependent illegal access at runtime.
    # Contiguous inputs short-circuit at zero cost.
    if any(t._device == 'cpu' for t in tensors):
        return _host_cat(tensors, dim, joined_shape, target_dtype)
    tensors = [t.contiguous() for t in tensors]
    out_shape = joined_shape
    # Allocate on same device as first input tensor
    DeviceAllocator.set_device(tensors[0]._device_idx)
    out = empty(out_shape, target_dtype, tensors[0]._device)

    if dim == 0 and _rt.gpu_backend() == "metal":
        from nbxtensor.backend.metal_device import runtime as _metal_rt
        import objc as _objc
        rt = _metal_rt()
        dst_buf_off = rt.buffer_for_pointer(out.data_ptr())
        if dst_buf_off is not None and dst_buf_off[0] is not None:
            srcs = []
            ok = True
            for t in tensors:
                # where the view starts (`data_ptr`, its offset in), never its storage's first element
                bo = rt.buffer_for_pointer(t.data_ptr())
                if bo is None or bo[0] is None:
                    ok = False
                    break
                srcs.append((_objc.pyobjc_id(bo[0]), int(bo[1]), int(t._nbytes)))
            if ok:
                _cb, encoder = rt.encoder_for(0, kind="blit")
                if encoder is not None:
                    _NATIVE.metal_cat_blit_fast(
                        _objc.pyobjc_id(encoder),
                        _objc.pyobjc_id(dst_buf_off[0]),
                        int(dst_buf_off[1]),
                        srcs,
                    )
                    rt.note_dispatch(0)
                    return out
        offset = 0
        elem_sz = _DTYPE_SIZES[out._dtype]
        for t in tensors:
            tc = t.contiguous()
            if tc._nbytes > 0:
                DeviceAllocator.memcpy(
                    out._data_ptr + offset * elem_sz,
                    tc.data_ptr(), tc._nbytes)
            offset += tc._numel
        return out

    # One launch per group of inputs, in the narrowest form that holds the inputs left (4, 8 or 16 slots): every slot
    # is bound whether live or not, and on Metal each bound buffer costs, so a wider form than needed is slower than
    # one more launch. Metal binds at most 31 buffers: 16 inputs and the output is the widest form every backend binds.
    global _CAT_COPY_KERNELS
    if _CAT_COPY_KERNELS is None:
        from nbxtensor._impl.ops.cat_op import cat_copy_kernel_4, cat_copy_kernel_8, cat_copy_kernel_16
        _CAT_COPY_KERNELS = {4: cat_copy_kernel_4, 8: cat_copy_kernel_8, 16: cat_copy_kernel_16}

    dim_size_out = out_shape[dim]
    # Product of dims after cat dim
    dim_prod_post = 1
    for d in range(dim + 1, len(out_shape)):
        dim_prod_post *= out_shape[d]

    dim_offset = 0
    batch_start = 0
    while batch_start < len(tensors):
        width = next(w for w in (4, 8, 16) if w >= min(len(tensors) - batch_start, 16))
        batch = tensors[batch_start:batch_start + width]
        batch_start += len(batch)
        # Pad to the kernel's width with dummy (zero-element) slots: the grid's second axis is the live inputs only
        contig = [t.contiguous() for t in batch]
        contig += [out] * (width - len(batch))

        sizes = [c._shape[dim] if i < len(batch) else 0 for i, c in enumerate(contig)]
        totals = [c._numel if i < len(batch) else 0 for i, c in enumerate(contig)]
        offsets = []
        off = dim_offset
        for s in sizes:
            offsets.append(off)
            off += s

        max_total = max(totals)
        if max_total == 0:
            continue
        _m = _ew_meta(max_total)                 # the certified tile of the count's class (ops/elementwise_launch.py)
        BLOCK = _m['BLOCK_SIZE']
        grid = _ew_grid_of(_per_tile(max_total), len(batch))
        _rt.set_device(out)
        _CAT_COPY_KERNELS[width][grid](
            out, *contig, *sizes, dim_size_out, dim_prod_post, *offsets, *totals,
            BLOCK_X=BLOCK, num_warps=_m['num_warps'],
        )
        dim_offset = off

    return out


class _HostView:
    """The array interface of a contiguous tensor at its own address, the tensor held by the view (numpy keeps this
    object as the array's base, so the memory outlives every array over it)."""

    def __init__(self, tensor):
        """The view of `tensor`, which it keeps alive."""
        self.tensor = tensor
        self.__array_interface__ = {"shape": tuple(tensor._shape), "typestr": _DTYPE_TYPESTR[tensor._dtype],
                                    "data": (tensor.data_ptr(), False), "version": 3}


def stack(tensors: list, dim: int = 0) -> 'Tensor':
    """The tensors, all of one shape, joined along a new axis `dim`."""
    return cat([t.unsqueeze(dim) for t in tensors], dim=dim)


class _CallableTensorModule(type(sys)):
    """`nbxtensor.tensor` is this module (`Tensor` and its helpers) AND, called, the functional
    `nbxtensor.tensor(data, dtype=None, device=None)` (`functional.tensor`): the package's functional name and its
    submodule share the one spelling, as torch's `torch.tensor` reads, without breaking `from nbxtensor.tensor import
    Tensor` or `import nbxtensor.tensor as T`."""

    def __call__(self, data, dtype=None, device=None):
        from nbxtensor.functional import tensor
        return tensor(data, dtype=dtype, device=device)


sys.modules[__name__].__class__ = _CallableTensorModule
