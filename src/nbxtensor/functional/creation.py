"""Creation and joining: `tensor`, `zeros`, `ones`, `full`, `empty`, `arange`, `cat`, `stack`, `where`, `topk`, `pad`,
`frombuffer`, `quantile`, `conv3d` (lot 2 of the separation)."""
from __future__ import annotations

import math
from typing import Optional, Sequence

from nbxtensor.device import Device as _Device
from nbxtensor.dtype.nbx_dtype import DType as _DType
from nbxtensor.functional._door import _dtype, _host_or_placement, _op, _placement, _refuse

_ORIG_OP = _op
_FAST_INIT = False
_launcher = None
_rt = None
_alloc = None
_nt_mod = None
_NATIVE = None
_DA = None
_DTYPE_SIZES = None
_TENSOR_CLS = None
_FAST_EMPTY = None
_DEV_CACHE = None
_DEV_GEN = None
_GPU_KIND = None
_IS_METAL_CAT = None
_CAT_METAL_RT = None
_CAT_BACKEND_CODE = None


def _forget_runtime() -> None:
    """Drop the Metal runtime the dim-0 cat fast path holds: after a runtime reset its blit encoder belongs to the
    dead runtime, and a cat encoded on it never runs (`backend.launcher.reset_caches` calls this)."""
    global _CAT_METAL_RT
    _CAT_METAL_RT = None


def _init_fast():
    global _FAST_INIT, _launcher, _rt, _alloc, _nt_mod, _NATIVE, _DA, _DTYPE_SIZES, _TENSOR_CLS, _FAST_EMPTY, _DEV_CACHE, _DEV_GEN
    from nbxtensor.backend import launcher as launcher_mod, runtime as rt_mod
    from nbxtensor.memory import allocator as alloc_mod
    from nbxtensor import tensor as nt_mod
    _launcher = launcher_mod
    _rt = rt_mod
    _alloc = alloc_mod
    _nt_mod = nt_mod
    _NATIVE = nt_mod._NATIVE
    _DA = alloc_mod.DeviceAllocator
    _DTYPE_SIZES = nt_mod._DTYPE_SIZES
    _TENSOR_CLS = nt_mod.Tensor
    _FAST_EMPTY = _NATIVE.fast_empty
    _DEV_CACHE = rt_mod._DEVICE_CACHE
    _DEV_GEN = _DA._device_generation
    _FAST_INIT = True

__all__ = ["tensor", "from_numpy", "zeros", "ones", "full", "empty", "arange", "cat", "stack", "where", "topk", "pad", "from_bytes",
           "frombuffer", "quantile", "conv3d", "empty_like", "zeros_like", "ones_like", "full_like"]


def _scalar_dtype(value):
    """torch's dtype for a Python scalar: bool -> bool, int -> int64, float -> float32 (the default float dtype)."""
    from nbxtensor.dtype.nbx_dtype import DType
    if isinstance(value, bool):
        return DType.bool_
    if isinstance(value, int):
        return DType.int64
    return DType.float32


_NP_MOD = None
_DENSE_ENTRY_FN = None
_PY_KINDS = {"b": "bool", "i": "int64", "u": "int64", "f": "float32", "c": "complex64"}


def tensor(data, dtype=None, device=None):
    """A new tensor holding a copy of `data` (a Python scalar, a nested list, or a NumPy array) on `device`. Without
    `dtype`, a NumPy array keeps its dtype and Python data takes torch's (bool -> bool, int -> int64, float ->
    float32, complex -> complex64). A dtype NumPy cannot hold (bfloat16, the float8 formats) is reached from the
    float32 values by the library's cast, as torch converts a Python float through float32 to them. A Tensor is
    refused (`.clone()` copies one)."""
    global _NP_MOD, _DENSE_ENTRY_FN, _TENSOR_CLS
    np = _NP_MOD
    if np is None:
        import numpy as np
        _NP_MOD = np
    tensor_cls = _TENSOR_CLS
    if tensor_cls is None:
        from nbxtensor.tensor import Tensor as tensor_cls
        _TENSOR_CLS = tensor_cls
    if isinstance(data, tensor_cls):
        raise TypeError("nbxtensor.tensor: data is already a Tensor; .clone() copies it, .to(dtype) casts it")
    where = _host_or_placement(device, "nbxtensor.tensor")
    want = _dtype(dtype)
    if isinstance(data, np.ndarray):
        # CPU tensors share host memory, so copy on CPU; GPU tensors already copy via H2D memcpy.
        if where is not None and where.kind == "cpu":
            arr = np.array(data, copy=True)
        else:
            arr = data if data.flags.c_contiguous else np.ascontiguousarray(data)
    else:
        arr = np.asarray(data)
        if arr.dtype.kind not in _PY_KINDS:
            raise TypeError(f"nbxtensor.tensor: {type(data).__name__} data of NumPy kind {arr.dtype.kind!r} holds no "
                            f"number")
        arr = arr.astype(_PY_KINDS[arr.dtype.kind])
    if want is not None:
        dense_entry = _DENSE_ENTRY_FN
        if dense_entry is None:
            from nbxtensor.dtype.itemsize import _dense_entry as dense_entry
            _DENSE_ENTRY_FN = dense_entry
        numpy_name = dense_entry(want.name)[1].get("numpy")
        if numpy_name is None:                                   # bfloat16, float8: through float32, then the cast
            out = tensor_cls.from_numpy(np.ascontiguousarray(arr, dtype=np.float32), device=where)
            return out.to(dtype=want)
        if str(arr.dtype) != numpy_name:
            arr = arr.astype(numpy_name)
    if not arr.flags.c_contiguous:
        arr = np.ascontiguousarray(arr)
    return tensor_cls.from_numpy(arr, device=where)


def from_numpy(arr, device=None, dtype=None):
    """Wrap or copy NumPy array `arr` onto `device` (no op: wraps via `Tensor.from_numpy`).

    When `device="cpu"`, shares memory with `arr` (when contiguous) without requiring a GPU runtime;
    unlike `nbxtensor.tensor(..., device="cpu")`, which always copies."""
    from nbxtensor.tensor import Tensor
    where = _host_or_placement(device, "nbxtensor.from_numpy")
    return Tensor.from_numpy(arr, dtype=dtype, device=where)


def zeros(*size, dtype=None, device=None):
    """A tensor of `size` (ints, or one sequence of them) filled with 0, float32 unless `dtype` is given (op `zeros`)."""
    return _op("zeros")(_size(size), dtype=_dtype(dtype), device=_host_or_placement(device, "nbxtensor.zeros"))


def ones(*size, dtype=None, device=None):
    """A tensor of `size` filled with 1, float32 unless `dtype` is given (op `ones`)."""
    return _op("ones")(_size(size), dtype=_dtype(dtype), device=_host_or_placement(device, "nbxtensor.ones"))


def empty(*size, dtype=None, device=None):
    """A tensor of `size` whose values are whatever the memory held, float32 unless `dtype` is given (op `empty`)."""
    global _GPU_KIND
    if _op is _ORIG_OP and (dtype is None or type(dtype) is _DType):
        if not _FAST_INIT:
            _init_fast()
        if device is None:
            if (
                _FAST_EMPTY is not None
                and _DA._interceptor is None
                and _DA._pool_enabled
                and _DA._pool_enabled_init
                and _alloc._MALLOC_TRACE_FILE is None
                and not _DA._POOL.ranges
            ):
                shape = size[0] if (len(size) == 1 and type(size[0]) is tuple) else _size(size)
                nbx_dt = _DType.float32 if dtype is None else dtype
                elem_size = _DTYPE_SIZES[nbx_dt] if nbx_dt in _DTYPE_SIZES else _nt_mod.dtype_size(nbx_dt)
                resolved_dev = getattr(_DEV_CACHE, "idx", None)
                if resolved_dev is None:
                    resolved_dev = _DA.get_device()
                res = _FAST_EMPTY(_TENSOR_CLS, shape, nbx_dt, "cuda", resolved_dev, elem_size, _DEV_GEN.get(resolved_dev, 0))
                if res is not None:
                    return res
            shape = size[0] if (len(size) == 1 and type(size[0]) is tuple) else _size(size)
            return _nt_mod.empty(shape, dtype, device)
        if type(device) is _Device and device.kind != "cpu":
            gk = _GPU_KIND
            if gk is None:
                gk = _rt.gpu_backend()
                _GPU_KIND = gk
            if device.kind == gk:
                shape = size[0] if (len(size) == 1 and type(size[0]) is tuple) else _size(size)
                if (
                    _FAST_EMPTY is not None
                    and (device.index is None or device.index == getattr(_DEV_CACHE, "idx", None))
                    and _DA._interceptor is None
                    and _DA._pool_enabled
                    and _DA._pool_enabled_init
                    and _alloc._MALLOC_TRACE_FILE is None
                    and not _DA._POOL.ranges
                ):
                    nbx_dt = _DType.float32 if dtype is None else dtype
                    elem_size = _DTYPE_SIZES[nbx_dt] if nbx_dt in _DTYPE_SIZES else _nt_mod.dtype_size(nbx_dt)
                    resolved_dev = getattr(_DEV_CACHE, "idx", None) if device.index is None else device.index
                    if resolved_dev is None:
                        resolved_dev = _DA.get_device()
                    res = _FAST_EMPTY(_TENSOR_CLS, shape, nbx_dt, "cuda", resolved_dev, elem_size, _DEV_GEN.get(resolved_dev, 0))
                    if res is not None:
                        return res
                return _nt_mod.empty(shape, dtype, device)
    return _op("empty")(_size(size), dtype=_dtype(dtype), device=_host_or_placement(device, "nbxtensor.empty"))


def full(size, fill_value, dtype=None, device=None):
    """A tensor of `size` filled with `fill_value` (op `full`); without `dtype`, torch's dtype of the value (bool ->
    bool, int -> int64, float -> float32)."""
    want = _scalar_dtype(fill_value) if dtype is None else _dtype(dtype)   # float16 is DType 0: never `or`
    return _op("full")(_size((size,)), fill_value, dtype=want, device=_host_or_placement(device, "nbxtensor.full"))


def arange(start, end=None, step=1, dtype=None, device=None):
    """The values from `start` (0 when only one bound is given) up to `end`, excluded, every `step` (op `arange`);
    int64 when the bounds and step are ints and `dtype` is not given, else float32 (the op's choice, torch's)."""
    return _op("arange")(start, end, step, dtype=_dtype(dtype), device=_placement(device, "nbxtensor.arange"))


def cat(tensors: Sequence, dim: int = 0):
    """The tensors joined along their existing dimension `dim`, every other size the same or the join is refused; a tensor
    of shape (0,) adds nothing, and tensors of different kinds meet in the higher one (op `cat`)."""
    if not _FAST_INIT:
        _init_fast()
    ts = tensors if type(tensors) is list else list(tensors)
    n = len(ts)
    if (
        _op is _ORIG_OP
        and 2 <= n <= 4
        and isinstance(ts[0], _NATIVE.NativeTensorBase)
        and "cpu" not in [t._device for t in ts]    # its native copies run between device buffers alone
        and len({t._device_idx for t in ts}) == 1
        and _DA._interceptor is None
        and _DA._pool_enabled
        and _DA._pool_enabled_init
        and _alloc._MALLOC_TRACE_FILE is None
        and not _DA._POOL.ranges
        and _launcher._BUILD is None
        and _launcher._RECORDER is None
    ):
        global _IS_METAL_CAT, _CAT_METAL_RT, _CAT_BACKEND_CODE
        d = int(dim)
        gen = _DEV_GEN.get(ts[0]._device_idx, 0)
        is_metal = _IS_METAL_CAT
        if is_metal is None:
            gk = _rt.gpu_backend()
            is_metal = (gk == "metal")
            _IS_METAL_CAT = is_metal
            _CAT_BACKEND_CODE = {"cuda": 0, "hip": 1, "xpu": 2}.get(gk, -1)
        if d == 0:
            if is_metal:
                rt = _CAT_METAL_RT
                if rt is None:
                    from nbxtensor.backend.metal_device import runtime as _metal_rt
                    rt = _metal_rt()
                    _CAT_METAL_RT = rt
                enc_ptr = rt.fast_encoder_ptr("blit")
                if enc_ptr:
                    res = _NATIVE.metal_op_cat_dim0_fast(
                        _TENSOR_CLS, ts, enc_ptr, str(ts[0]._device), gen
                    )
                    if res is not None:
                        rt.note_dispatch(0)
                        return res
            elif _CAT_BACKEND_CODE >= 0:
                cat_stream = _launcher._ze_cmd_list(_launcher._stream()) if _CAT_BACKEND_CODE == 2 else _launcher._stream()
                res = _NATIVE.op_cat_dim0_memcpy_fast(
                    _TENSOR_CLS, ts, _CAT_BACKEND_CODE, cat_stream, str(ts[0]._device), gen
                )
                if res is not None:
                    return res
        stream, rt = _launcher._fast_op_stream()
        res = _NATIVE.op_cat_fast(_nt_mod.Tensor, ts, d, stream, gen)
        if res is not None:
            if rt is not None:
                rt.note_dispatch(0)
            return res
        if ts[0]._contig and ts[0]._numel > 0:
            shape_extra = [d, n]
            for t in ts:
                if not isinstance(t, _NATIVE.NativeTensorBase):
                    shape_extra = None
                    break
                shape_extra.append(len(t._shape))
                shape_extra.extend(t._shape)
            if shape_extra is not None:
                return _launcher.record_op_plan(
                    2, ts[0]._device_idx, int(ts[0]._dtype), tuple(shape_extra),
                    ts, lambda: _op("cat")(ts, dim),
                )
    return _op("cat")(ts, dim)


def stack(tensors: Sequence, dim: int = 0):
    """The tensors, all of one shape, joined along a new dimension `dim` (op `stack`)."""
    return _op("stack")(list(tensors), dim)


def where(condition, input, other):
    """`input` where `condition` is true, `other` elsewhere, the three broadcast together (op `where`)."""
    return _op("where")(condition, input, other)


def topk(input, k: int, dim: int = -1, largest: bool = True, sorted: bool = True):
    """(values, indices) of the `k` largest (or smallest) entries of `input` along `dim` (op `topk`)."""
    return _op("topk")(input, k, dim, largest, sorted)


def pad(input, pad: Sequence[int], mode: str = "constant", value: float = 0.0):
    """`input` padded by `pad` (before, after pairs from the last dimension backwards), `mode` "constant", "reflect"
    or "replicate" (op `pad`)."""
    return _op("pad")(input, list(pad), mode, value)


def frombuffer(buffer, dtype, count: int = -1, offset: int = 0, device=None):
    """A one-dimensional tensor of `dtype` holding a copy of the bytes of `buffer` (any object exposing the buffer
    protocol), `count` elements (-1: all) from byte `offset`, as torch's `frombuffer` reads them; bfloat16 and the
    float8 formats are read as their bits. A byte count that is not a whole number of elements is refused (no op: a
    host copy placed by `Tensor.from_numpy`)."""
    import numpy as np
    from nbxtensor.dtype.itemsize import itemsize
    from nbxtensor.tensor import Tensor
    want = _dtype(dtype)
    width = itemsize(want.name)
    container = {1: np.uint8, 2: np.uint16, 4: np.uint32, 8: np.uint64}[width]
    raw = np.frombuffer(buffer, dtype=np.uint8, offset=offset)
    n = raw.size // width if count < 0 else count
    if (count < 0 and raw.size % width) or n * width > raw.size:
        raise ValueError(f"nbxtensor.frombuffer: {raw.size} bytes from offset {offset} are not {n} {want.name} "
                         f"elements of {width} bytes")
    bits = raw[: n * width].view(container)
    return Tensor.from_numpy(np.array(bits), dtype=want, device=_placement(device, "nbxtensor.frombuffer"))


def from_bytes(buffer, dtype, count: int = -1, offset: int = 0, device=None):
    """Create a 1-D tensor of `dtype` from raw bytes in `buffer` (no op: host copy via `frombuffer`)."""
    return frombuffer(buffer, dtype, count=count, offset=offset, device=device)


def quantile(input, q: float, dim: Optional[int] = None, keepdim: bool = False):
    """The `q`-quantile (0 <= q <= 1, a Python number) of `input` along `dim` (None: of every value), by linear
    interpolation between the two nearest ranks, torch's default and torch's algorithm: the values sorted (op `sort`),
    the rank `q * (n - 1)` computed in the input's dtype, the two neighbours interpolated by op `lerp` (the result's
    last rounding is that op's: torch's own backends differ there); a slice holding a NaN answers NaN. float32 and
    float64 inputs, as torch's (ops `sort`, `narrow`, `movedim`, `lerp`, `isnan`, `where`)."""
    from nbxtensor.dtype.nbx_dtype import DType
    if input.nbx_dtype not in (DType.float32, DType.float64):
        raise TypeError(f"nbxtensor.quantile: input dtype {input.nbx_dtype.name} is not float32 or float64")
    if not 0.0 <= float(q) <= 1.0:
        raise ValueError(f"nbxtensor.quantile: q={q} is not in [0, 1]")
    # along the last dimension, as torch's quantile works (op `sort` sorts the last dimension)
    d = None if dim is None else dim % input.ndim
    x = input.reshape((input.numel(),)) if d is None else _op("movedim")(input, d, -1).contiguous()
    n = x.shape[-1]
    if n == 0:
        raise ValueError("nbxtensor.quantile: an empty slice has no quantile")
    ordered = _op("sort")(x, -1, False)[0]
    rank = _rank(float(q), n, input.nbx_dtype)
    below, above = math.floor(rank), math.ceil(rank)           # torch's: equal when the rank is whole
    last = x.ndim - 1
    lo = _op("narrow")(ordered, last, below, 1)
    hi = _op("narrow")(ordered, last, above, 1)
    out = _op("lerp")(lo, hi, rank - below)
    nan = _op("narrow")(ordered, last, n - 1, 1)
    out = _op("where")(_op("isnan")(nan), nan, out)            # sort puts NaN last: a slice with one answers NaN
    if d is None:
        return out.reshape((1,) * input.ndim) if keepdim else out.reshape(())
    return _op("movedim")(out, -1, d).contiguous() if keepdim else out.squeeze(-1)


def _rank(q: float, n: int, dtype) -> float:
    """`q * (n - 1)` as torch computes it: in the input's dtype (q is made a tensor of it)."""
    import numpy as np
    from nbxtensor.dtype.nbx_dtype import DType
    np_dt = np.float64 if dtype == DType.float64 else np.float32
    return float(np_dt(q) * np_dt(n - 1))


def conv3d(input, weight, bias=None, stride=1, padding=0, dilation=1, groups=1, *, contract_half: bool = False):
    """A three-dimensional convolution of `input` (N, C, D, H, W) by `weight` (O, C/groups, kD, kH, kW) (op
    `convolution`, its five-dimensional route); `contract_half` the store width the caller decided (False:
    conservative)."""
    if input.ndim != 5 or weight.ndim != 5:
        raise ValueError(f"nbxtensor.conv3d: input and weight are five-dimensional, got {input.ndim} and "
                         f"{weight.ndim}")
    return _op("convolution")(input, weight, bias, stride, padding, dilation, False, 0, groups,
                              contract_half=contract_half)


def _size(size) -> tuple:
    """`(2, 3)`, `((2, 3),)` or `([2, 3],)` as the tuple (2, 3)."""
    if len(size) == 1 and isinstance(size[0], (tuple, list)):
        size = size[0]
    return tuple(int(s) for s in size)


def _like(door: str, input, fill, dtype, layout, device, requires_grad, memory_format):
    _refuse(door, layout=layout, requires_grad=requires_grad, memory_format=memory_format)
    args = (input,) if fill is None else (input, fill)
    return _op(door)(*args, dtype=_dtype(dtype), device=_host_or_placement(device, f"nbxtensor.{door}"))


def empty_like(input, *, dtype=None, layout=None, device=None, requires_grad=False, memory_format=None):
    """A tensor of `input`'s shape (and dtype and device unless given), its entries not set (op `empty_like`)."""
    return _like("empty_like", input, None, dtype, layout, device, requires_grad, memory_format)


def zeros_like(input, *, dtype=None, layout=None, device=None, requires_grad=False, memory_format=None):
    """Zeros in `input`'s shape (and dtype and device unless given) (op `zeros_like`)."""
    return _like("zeros_like", input, None, dtype, layout, device, requires_grad, memory_format)


def ones_like(input, *, dtype=None, layout=None, device=None, requires_grad=False, memory_format=None):
    """Ones in `input`'s shape (and dtype and device unless given) (op `ones_like`)."""
    return _like("ones_like", input, None, dtype, layout, device, requires_grad, memory_format)


def full_like(input, fill_value, *, dtype=None, layout=None, device=None, requires_grad=False, memory_format=None):
    """`fill_value` in `input`'s shape (and dtype and device unless given) (op `full_like`)."""
    return _like("full_like", input, fill_value, dtype, layout, device, requires_grad, memory_format)
