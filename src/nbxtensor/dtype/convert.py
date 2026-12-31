"""Host conversions between bfloat16, float16 and float32 - the one module that does them.

numpy has no bfloat16. A bfloat16 array on the host is carried as its 16-bit patterns (`uint16`), or as the 2-byte
void array a bfloat16 tensor's host copy comes back as (`<V2`, the array interface's typestr for a type numpy does
not know). Every conversion between that carrier and real numbers lives here, once: rounding float32 to bfloat16,
widening bfloat16 to float32, and narrowing bfloat16 to float16.

Pure functions of numpy arrays: no device, no global state, no thread pool of their own (R-NBXT 11). A caller that
splits a large array across workers calls them on each span with `out=`.
"""
from __future__ import annotations

import functools
from typing import Optional

import numpy as np

__all__ = ["f32_to_bf16_bits", "bf16_bits_to_f32", "bf16_bits_to_f16", "bf16_bits", "bf16_abs_max", "saturate_scalar"]

# The quiet NaN every NaN becomes, sign dropped: PyTorch's `round_to_nearest_even`
# (torch/headeronly/util/BFloat16.h: `if (std::isnan(src)) return UINT16_C(0x7FC0);`).
_QUIET_NAN = np.uint16(0x7FC0)
# The elements one step of the rounding works on: its temporaries are one step's, never the operand's size (a 5.1 GB
# operand took four full-size uint32 temporaries and the reference Apple Silicon host's certifier to its 14 GB guard, 2026-09-28).
_STEP = 1 << 18
# The elements narrowed at a time through one index buffer (512 KiB of 64-bit indexes): under the size a C library maps
# afresh from the system, and in a core's cache. 16K / 64K / 256K elements, 3 MB weights in one load: 0.87 / 0.95 /
# 0.77 GB/s.
_LOOKUP_STEP = 1 << 16
# float16's largest finite value, numpy's own figure of the format (65504)
_F16_MAX = np.float16(np.finfo(np.float16).max)


def bf16_bits(a: np.ndarray) -> np.ndarray:
    """The `uint16` patterns of a bfloat16 host carrier: the array itself when it already is `uint16`, a view when
    it is the 2-byte void carrier. Anything else is refused by name."""
    a = np.asarray(a)
    if a.dtype == np.uint16:
        return a
    if a.dtype.kind == "V" and a.dtype.itemsize == 2:
        return np.ascontiguousarray(a).view(np.uint16)
    raise TypeError(f"a bfloat16 host carrier is uint16 bits or a 2-byte void array, not {a.dtype}")


def f32_to_bf16_bits(a: np.ndarray, out: Optional[np.ndarray] = None) -> np.ndarray:
    """float32 values narrowed to bfloat16, returned as their `uint16` patterns: round to nearest, ties to even -
    the rounding `torch.Tensor.to(torch.bfloat16)` applies and the device cast applies. `+0x7FFF` alone rounds an
    exact half down; `((u >> 16) & 1)` adds the one that makes it ties-to-even. Values past the bfloat16 maximum
    become infinities; every NaN becomes the quiet NaN 0x7FC0. Streamed in fixed steps: the peak is the output plus
    one step: one `uint32` and one `bool` buffer of `min(size, _STEP)` elements, made once and reused by every step
    (`_f32_to_bf16_workspace`)."""
    a = np.ascontiguousarray(a, dtype=np.float32)
    flat = a.reshape(-1)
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
    return bits.reshape(a.shape) if out is None else out


def _f32_to_bf16_workspace(elements: int) -> int:
    """The temporary bytes `f32_to_bf16_bits` holds over `elements` float32 values: its two step buffers (`uint32` and
    `bool`, `min(elements, _STEP)` each), the output and the operand not counted."""
    width = min(max(0, int(elements)), _STEP)
    return width * (np.dtype(np.uint32).itemsize + np.dtype(np.bool_).itemsize)


def _bf16_to_f16_workspace(elements: int) -> int:
    """The temporary bytes `bf16_bits_to_f16` holds over `elements` patterns (source and output apart): its index
    buffer of `min(elements, _LOOKUP_STEP)` `intp`, the cached lookup table not counted (`_BF16_TO_F16_TABLE_BYTES`)."""
    return min(max(0, int(elements)), _LOOKUP_STEP) * np.dtype(np.intp).itemsize


#: The bytes of one cached bfloat16 -> float16 lookup table (`_bf16_to_f16_table`): 65 536 float16 entries.
_BF16_TO_F16_TABLE_BYTES = (1 << 16) * np.dtype(np.float16).itemsize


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
    b = np.ascontiguousarray(bf16_bits(bits))
    return _widen(b).reshape(b.shape)


@functools.lru_cache(maxsize=2)
def _bf16_to_f16_table(saturate: bool) -> np.ndarray:
    """65 536-entry uint16 -> float16 lookup table (128 KiB), built once per `saturate` value from the exact
    float32 -> float16 rule (with float16 saturation at +-65504 when `saturate` is True, NaNs preserved)."""
    wide = _widen(np.arange(1 << 16, dtype=np.uint16))
    table = np.empty(1 << 16, dtype=np.float16)
    with np.errstate(over="ignore"):
        np.copyto(table, wide, casting="unsafe")
    if saturate:
        np.clip(table, -_F16_MAX, _F16_MAX, out=table)
    table.setflags(write=False)
    return table


def bf16_bits_to_f16(bits: np.ndarray, out: Optional[np.ndarray] = None, saturate: bool = False) -> np.ndarray:
    """bfloat16 patterns narrowed to float16, bit-for-bit identical to widening to float32 then numpy's
    float32 -> float16 cast (round to nearest even; past the float16 range: infinity). `out`, when given, is a float16
    array of the same number of elements the result is written into (a caller splitting the work across workers passes
    spans). `saturate`: a value past the float16 range, an infinity included, is held at +-65504 instead, clamped once
    converted, in float16, where 65504 is exact (in bfloat16 the bound rounds to 65536, which converts to an
    infinity); a NaN stays a NaN. Uses a cached 65 536-entry lookup table in blocks of `_LOOKUP_STEP`, through one index
    buffer: numpy turns 16-bit indexes into 64-bit ones, four times the source in new memory at each call, and here
    they are written into the buffer instead. The table holds every 16-bit pattern, so no index is outside it:
    `mode="clip"` changes no value, and numpy then writes into `out` directly where its default mode goes through a
    buffer of its own."""
    src = np.ascontiguousarray(bf16_bits(bits)).reshape(-1)
    dst = np.empty(src.shape, dtype=np.float16) if out is None else out.reshape(-1)
    lut = _bf16_to_f16_table(bool(saturate))
    if out is not None and src.ctypes.data != dst.ctypes.data and np.shares_memory(src, dst):
        src = src.copy()                                  # written elsewhere in its own bytes: a block not read yet
    index = np.empty(min(src.size, _LOOKUP_STEP), np.intp)
    for i in range(0, src.size, _LOOKUP_STEP):
        block = src[i:i + _LOOKUP_STEP]
        at = index[:block.size]
        np.copyto(at, block)
        np.take(lut, at, out=dst[i:i + _LOOKUP_STEP], mode="clip")
    return dst.reshape(np.shape(bits)) if out is None else out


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
