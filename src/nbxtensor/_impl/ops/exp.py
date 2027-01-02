"""Exponential - pure @triton.jit kernel."""

import triton
import nbxtensor._impl.ops._launch_seam  # noqa: F401  this module's launches go through nbxtensor's launcher
import triton.language as tl

from nbxtensor._impl.ops.ew_tile import tile_dependent, tile_independent  # noqa: F401  (ops/ew_tile.py)
from nbxtensor._impl.kernel_identity import kernel_identity


@kernel_identity("exp.reduced")
@triton.jit
def _exp_reduced(r, r_low, n):
    """2^n * exp(r + r_low) in fp32, |r| at most ln(2) / 2, `n` a whole fp32 number between -160 and 146. The power of
    two is given in two factors, each of them a normal number."""
    p = tl.math.fma(tl.math.fma(1.9875691500e-4, r, 1.3981999507e-3), r, 8.3334519073e-3)
    p = tl.math.fma(tl.math.fma(tl.math.fma(p, r, 4.1665795894e-2), r, 1.6666665459e-1), r, 5.0000001201e-1)
    mantissa = 1.0 + (r + (r_low + r * r * p))
    n = n.to(tl.int32)
    half = n >> 1
    return mantissa * ((half + 127) << 23).to(tl.float32, bitcast=True) * ((n - half + 127) << 23).to(tl.float32, bitcast=True)


@kernel_identity("exp.pair")
@triton.jit
def _exp_pair(x, x_low):
    """exp(x + x_low) in fp32, `x_low` the small second word of the exponent."""
    over, under = x > 100.0, x < -110.0
    x = tl.where(over | under, 0.0, x)
    x_low = tl.where(over | under, 0.0, x_low)
    n = tl.floor(x * 1.4426950408889634 + 0.5)
    near = tl.math.fma(-n, 0.693145751953125, x)                    # exact: 13 bits of ln 2 are left for n
    rest = tl.math.fma(-n, 1.428606765330187e-06, x_low)
    r = near + rest
    out = _exp_reduced(r, rest - (r - near), n)
    return tl.where(over, float("inf"), tl.where(under, 0.0, out))


@kernel_identity("exp.single")
@triton.jit
def _exp(x):
    """exp(x) in fp32, within one unit in the last place. The device's own is an approximation, several units off."""
    return _exp_pair(x, 0.0)            # a scalar: a Gluon kernel compiles this too, where zeros_like has no layout


@tile_independent
@kernel_identity("exp.forward")
@triton.jit
def exp_forward_kernel(
    input_ptr, output_ptr,
    n_elements,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    offset = pid.to(tl.int64) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)   # 64-bit from the program id: the product itself wraps past 2^31 elements (register 58)
    mask = offset < n_elements

    x = tl.load(input_ptr + offset, mask=mask)
    if x.dtype == tl.float64:
        out = tl.exp(x)
    else:
        out = _exp(x.to(tl.float32))
    tl.store(output_ptr + offset, out, mask=mask)
