"""Natural logarithm - pure @triton.jit kernel."""

import triton
import nbxtensor._impl.ops._launch_seam  # noqa: F401  this module's launches go through nbxtensor's launcher
import triton.language as tl

from nbxtensor._impl.ops.ew_tile import tile_dependent, tile_independent  # noqa: F401  (ops/ew_tile.py)
from nbxtensor._impl.kernel_identity import kernel_identity
from nbxtensor._impl.ops._common import real
from nbxtensor._impl.ops.pow import _normal


@kernel_identity("log.parts")
@triton.jit
def _log_parts(x):
    """The fp32 `x` > 0 as 2^k * (1 + f), 1 + f in [sqrt(1/2), sqrt(2)): (k, f, h, s, t), with
    ln(1 + f) = f - h * f + s * t. A subnormal is read from its bits, which a backend may take for a zero. Every product
    that feeds an addition, here and in the callers, is a written `fma`: left to the compiler, it was fused in one tile
    and not in another, and two tiles answered one unit in the last place apart."""
    held, k = _normal(x.to(tl.int32, bitcast=True) & 0x7FFFFFFF)
    turn = (held - 0x3F3504F3) >> 23
    f = (held - (turn << 23)).to(tl.float32, bitcast=True) - 1.0
    s = f / (2.0 + f)
    z = s * s
    p = tl.math.fma(tl.math.fma(0.24279078841, z, 0.28498786688), z, 0.40000972152)
    p = tl.math.fma(p, z, 0.66666662693)
    h = 0.5 * f
    return (k + turn).to(tl.float32), f, h, s, tl.math.fma(p, z, h * f)


@kernel_identity("log.ends")
@triton.jit
def _log_ends(x, out):
    """`out`, or what a logarithm is where there is none to compute: -inf of a zero, inf of inf, NaN of a negative
    number and of a NaN."""
    bits = x.to(tl.int32, bitcast=True)
    size = bits & 0x7FFFFFFF
    out = tl.where(size == 0x7F800000, float("inf"), out)
    out = tl.where((size > 0x7F800000) | (bits < 0), float("nan"), out)
    return tl.where(size == 0, float("-inf"), out)


@kernel_identity("log.single")
@triton.jit
def _log(x):
    """ln(x) in fp32, within one unit in the last place."""
    k, f, h, s, t = _log_parts(x)
    out = tl.math.fma(-h, f, tl.math.fma(k, 9.0580006145e-06, s * t)) + f
    out = tl.math.fma(k, 0.693138122558594, out)
    return _log_ends(x, out)


@kernel_identity("log.in_base")
@triton.jit
def _log_in_base(x, SCALE: tl.constexpr, SCALE_LOW: tl.constexpr, STEP: tl.constexpr, STEP_LOW: tl.constexpr):
    """ln(x) * (SCALE + SCALE_LOW), where a doubling of `x` adds STEP + STEP_LOW: each constant in two words, the first
    short enough for its product to be exact."""
    k, f, h, s, t = _log_parts(x)
    high = (tl.math.fma(-h, f, f).to(tl.int32, bitcast=True) & -4096).to(tl.float32, bitcast=True)
    low = tl.math.fma(s, t, tl.math.fma(-h, f, f - high))
    out = tl.math.fma(low + high, SCALE_LOW, k * STEP_LOW)
    out = tl.math.fma(high, SCALE, tl.math.fma(low, SCALE, out))
    out = tl.math.fma(k, STEP, out)
    return _log_ends(x, out)


@tile_independent
@kernel_identity("log.forward")
@triton.jit
def log_forward_kernel(
    input_ptr, output_ptr,
    n_elements,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    offset = pid.to(tl.int64) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)   # 64-bit from the program id: the product itself wraps past 2^31 elements (register 58)
    mask = offset < n_elements

    x = tl.load(input_ptr + offset, mask=mask)
    if x.dtype == tl.float64:
        out = tl.log(x)
    else:
        out = _log(real(x))
    tl.store(output_ptr + offset, out, mask=mask)
