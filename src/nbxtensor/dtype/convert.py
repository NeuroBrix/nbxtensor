"""Host conversions between bfloat16, float16 and float32 - the one module that does them.

numpy has no bfloat16. A bfloat16 array on the host is carried as its 16-bit patterns (`uint16`), or as the 2-byte
void array a bfloat16 tensor's host copy comes back as (`<V2`, the array interface's typestr for a type numpy does
not know). Every conversion between that carrier and real numbers lives here, once: rounding float32 to bfloat16,
widening bfloat16 to float32, and narrowing bfloat16 to float16.

Pure functions of numpy arrays: no device, no global state, no thread pool of their own (R-NBXT 11). A caller that
splits a large array across workers calls them on each span with `out=`.
"""
from __future__ import annotations

from typing import Optional

import numpy as np

from nbxtensor._native_loader import load_native

__all__ = ["f32_to_bf16_bits", "bf16_bits_to_f32", "bf16_bits_to_f16", "bf16_bits", "bf16_abs_max", "saturate_scalar"]

# The quiet NaN every NaN becomes, sign dropped: PyTorch's `round_to_nearest_even`
# (torch/headeronly/util/BFloat16.h: `if (std::isnan(src)) return UINT16_C(0x7FC0);`).
_QUIET_NAN = np.uint16(0x7FC0)
# The elements one step of the rounding works on: its temporaries are one step's, never the operand's size (a 5.1 GB
# operand took four full-size uint32 temporaries and the reference Apple Silicon host's certifier to its 14 GB guard, 2026-09-28).
_STEP = 1 << 18


def bf16_bits(a: np.ndarray) -> np.ndarray:
    """The `uint16` patterns of a bfloat16 host carrier: the array itself when it already is `uint16`, a view when
    it is the 2-byte void carrier. Anything else is refused by name."""
    a = np.asarray(a)
    if a.dtype == np.uint16:
        return a
    if a.dtype.kind == "V" and a.dtype.itemsize == 2:
        return np.ascontiguousarray(a).view(np.uint16).reshape(a.shape)    # ascontiguousarray makes a 0-d array (1,)
    raise TypeError(f"a bfloat16 host carrier is uint16 bits or a 2-byte void array, not {a.dtype}")


def f32_to_bf16_bits(a: np.ndarray, out: Optional[np.ndarray] = None) -> np.ndarray:
    """float32 values narrowed to bfloat16, returned as their `uint16` patterns: round to nearest, ties to even -
    the rounding `torch.Tensor.to(torch.bfloat16)` applies and the device cast applies. `+0x7FFF` alone rounds an
    exact half down; `((u >> 16) & 1)` adds the one that makes it ties-to-even. Values past the bfloat16 maximum
    become infinities; every NaN becomes the quiet NaN 0x7FC0. Streamed in fixed steps: the peak is the output plus
    one step: one `uint32` and one `bool` buffer of `min(size, _STEP)` elements, made once and reused by every step
    (`_f32_to_bf16_workspace`)."""
    shape = np.shape(a)                                       # () stays (): ascontiguousarray makes a 0-d array (1,)
    flat = np.ascontiguousarray(a, dtype=np.float32).reshape(-1)
    u = flat.view(np.uint32)
    bits = np.empty(flat.shape, dtype=np.uint16) if out is None else out.reshape(-1)
    width = min(flat.size, _STEP)
    t_buf, nan_buf = np.empty(width, np.uint32), np.empty(width, np.bool_)
    for i in range(0, flat.size, _STEP):
        uc = u[i:i + _STEP]
        t, nan = t_buf[:uc.size], nan_buf[:uc.size]
        np.right_shift(uc, np.uint32(16), out=t)
        np.bitwise_and(t, np.uint32(1), out=t)
        np.add(t, np.uint32(0x7FFF), out=t)
        np.add(t, uc, out=t)
        np.right_shift(t, np.uint32(16), out=t)
        np.copyto(bits[i:i + _STEP], t, casting="unsafe")
        np.isnan(flat[i:i + _STEP], out=nan)
        if nan.any():
            np.copyto(bits[i:i + _STEP], _QUIET_NAN, where=nan)
    return bits.reshape(shape) if out is None else out


def _f32_to_bf16_workspace(elements: int) -> int:
    """The temporary bytes `f32_to_bf16_bits` holds over `elements` float32 values: its two step buffers (`uint32` and
    `bool`, `min(elements, _STEP)` each), the output and the operand not counted."""
    width = min(max(0, int(elements)), _STEP)
    return width * (np.dtype(np.uint32).itemsize + np.dtype(np.bool_).itemsize)


def _widen(bits: np.ndarray) -> np.ndarray:
    """The float32 values of contiguous `uint16` bfloat16 patterns, shifted in place in the one `uint32` copy:
    `(b.astype(np.uint32) << 16)` holds a second temporary of the same size on interpreters where numpy cannot
    elide it (Python 3.14 and later), so the peak would depend on the interpreter."""
    wide = bits.astype(np.uint32)
    np.left_shift(wide, np.uint32(16), out=wide)
    return wide.view(np.float32)


def bf16_bits_to_f32(bits: np.ndarray) -> np.ndarray:
    """The exact float32 values of bfloat16 patterns (`uint16`, or the 2-byte void carrier): a bfloat16 is the top
    sixteen bits of a float32, so the widening loses nothing."""
    b = bf16_bits(bits)
    return _widen(np.ascontiguousarray(b)).reshape(b.shape)


def bf16_bits_to_f16(bits: np.ndarray, out: Optional[np.ndarray] = None, saturate: bool = False) -> np.ndarray:
    """bfloat16 patterns (`uint16`, or the 2-byte void carrier) narrowed to float16 by the IEEE 754 rule: round to
    nearest even; past the float16 range: infinity; a NaN stays a NaN, its sign and payload bits kept. `saturate`: a
    value past the float16 range, an infinity included, is held at +-65504 instead, clamped once converted, in float16,
    where 65504 is exact (in bfloat16 the bound rounds to 65536, which converts to an infinity).

    `out`, when given, is a writable float16 array of the same number of elements the result is written into and
    returned (a caller splitting the work across workers passes spans); it may share its bytes with `bits`, in place or
    shifted. The loop is the native module's (`native/src/dtype_convert.rs`): the interpreter's lock is released once
    for the whole call, so workers convert side by side and beside a busy Python thread, and nothing is allocated for
    arrays that are contiguous (a strided `bits` or `out` goes through one contiguous copy)."""
    src = np.ascontiguousarray(bf16_bits(bits))
    if out is None:
        dst = np.empty(np.shape(bits), dtype=np.float16)
    else:
        if out.dtype != np.float16 or not out.flags.writeable or out.size != src.size:
            raise ValueError(f"bf16_bits_to_f16: out must be a writable float16 array of {src.size} elements, not "
                             f"{out.size} of {out.dtype}{'' if out.flags.writeable else ', read-only'}")
        dst = out if out.flags.c_contiguous else np.empty(out.shape, dtype=np.float16)
    load_native().bf16_to_f16_host_fast(src.ctypes.data, dst.ctypes.data, src.size, bool(saturate))
    if out is None or dst is out:
        return dst
    np.copyto(out, dst)
    return out


# Unsigned magnitude bit mask and infinity pattern in IEEE-754 bfloat16:
# 0x0000..0x7F7F are finite magnitudes in strict ascending uint16 order, 0x7F80 is +inf, >0x7F80 are NaNs.
_BF16_ABS_MASK = np.uint16(0x7FFF)
_BF16_INF_BITS = np.uint16(0x7F80)


def bf16_abs_max(bits: np.ndarray) -> float:
    """The largest magnitude among bfloat16 patterns, NaN ignored (an infinity is infinite): what a caller compares to
    a narrower dtype's `finite_max` to know whether the values fit it. Compares unsigned magnitude bits directly in
    fixed `_STEP` blocks (one reused uint16 step buffer) and widens only the single winning pattern to float."""
    flat = np.ascontiguousarray(bf16_bits(bits)).reshape(-1)
    if flat.size == 0:
        return 0.0
    if flat.size <= _STEP:
        mag = np.bitwise_and(flat, _BF16_ABS_MASK)
        m = int(mag.max())
        if m > 0x7F80:
            mag[mag > _BF16_INF_BITS] = np.uint16(0)
            m = int(mag.max())
        if m == 0x7F80:
            return float("inf")
        return float(np.uint32(m << 16).view(np.float32))
    top_bits = 0
    buf = np.empty(_STEP, dtype=np.uint16)
    for i in range(0, flat.size, _STEP):
        n = min(_STEP, flat.size - i)
        mag = buf[:n]
        np.bitwise_and(flat[i:i + n], _BF16_ABS_MASK, out=mag)
        m = int(mag.max())
        if m > 0x7F80:
            mag[mag > _BF16_INF_BITS] = np.uint16(0)
            m = int(mag.max())
        if m > top_bits:
            top_bits = m
            if top_bits == 0x7F80:
                return float("inf")
    return float(np.uint32(top_bits << 16).view(np.float32))


def saturate_scalar(value, dtype):
    """A Python number clamped to the finite range of a half floating `dtype` (a name or an enum member; the range is
    the dtype table's `max`), anything else unchanged: a bool, a non-number, a dtype wider than two bytes or not
    floating, a NaN, an infinity the graph wrote on purpose. A mask sentinel written for one half format then holds in
    the other (bfloat16's -3.39e38 becomes float16's -65504)."""
    from nbxtensor.dtype.itemsize import canonical_name, finite_max, itemsize, kind
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return value
    name = canonical_name(dtype)
    if kind(name) != "float" or itemsize(name) != 2:
        return value
    v = float(value)
    if v != v or v in (float("inf"), float("-inf")):
        return value
    top = finite_max(name)
    return max(-top, min(top, v))
