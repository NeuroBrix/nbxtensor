# Rewritten by NeuroBrix (Copyright NeuroBrix, Apache-2.0); derived from FlagGems (Apache-2.0), original notice kept
# Change: rewritten as a pure Triton kernel with no PyTorch import.
# Original notice: the provenance statement in the docstring below, unchanged, and THIRD_PARTY_NOTICES.md.
"""Tan (tangent) - pure @triton.jit kernel. Logic from FlagGems."""

import triton
import nbxtensor._impl.ops._launch_seam  # noqa: F401  this module's launches go through nbxtensor's launcher
import triton.language as tl
from triton.language.extra import libdevice

from nbxtensor._impl.ops.ew_tile import tile_dependent, tile_independent  # noqa: F401  (ops/ew_tile.py)
from nbxtensor._impl.kernel_identity import kernel_identity


@kernel_identity("tan.less")
@triton.jit
def _less(a, b):
    """a - b as (the rounded difference, its rounding error)."""
    out = a - b
    back = out - a
    return out, (a - (out - back)) - (b + back)


@kernel_identity("tan.single")
@triton.jit
def _tan(x):
    """tan(x) in fp32, within two units in the last place: x less the nearest multiple of pi/2, in two words, then an odd
    polynomial, or minus its inverse one quarter turn further. pi/2 is held in four parts, the second and the third of
    eight bits: their products by q are exact, so a compiler that fuses a product into the next sum changes nothing. Past
    2^16 the multiple no longer leaves an exact rest: the sine over the cosine, each reduced by the backend's own."""
    size = x.to(tl.int32, bitcast=True) & 0x7FFFFFFF
    far = size > 0x47800000
    near = tl.where(far, 0.0, x)
    q = tl.floor(near * 0.6366197723675814 + 0.5)
    rest = tl.math.fma(-q, 1.5707963705062866, near)                    # exact: pi/2 rounded to 24 bits
    nearer, lost = _less(rest, q * -4.377216100692749e-08)
    r, lost_too = _less(nearer, q * 6.093614501878619e-11)
    r_low = lost + lost_too - q * -1.6513995574653217e-13
    z = r * r
    p = 0.004370422568172216
    p = tl.math.fma(p, z, 0.00010162886610487476)
    p = tl.math.fma(p, z, 0.010826156474649906)
    p = tl.math.fma(p, z, 0.02128591015934944)
    p = tl.math.fma(p, z, 0.054059214890003204)
    p = tl.math.fma(p, z, 0.1333266943693161)
    p = tl.math.fma(p, z, 0.33333349227905273)
    low = r * z * p + r_low * (1.0 + z)
    t = r + low
    t_low = low - (t - r)
    odd = (q.to(tl.int32) & 1) != 0
    inverse = -1.0 / tl.where(odd, t, 1.0)
    inverse = inverse + inverse * (tl.math.fma(inverse, t, 1.0) + inverse * t_low)
    out = tl.where(odd, inverse, t)
    out = tl.where(far, tl.sin(x) / tl.cos(x), out)
    return tl.where(size < 0x39800000, x, out)                          # under 2^-12 the answer is x, its bits kept


@tile_independent
@kernel_identity("tan.forward")
@triton.jit
def tan_forward_kernel(
    input_ptr, output_ptr,
    n_elements,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    offset = pid.to(tl.int64) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)   # 64-bit from the program id: the product itself wraps past 2^31 elements (register 58)
    mask = offset < n_elements

    x = tl.load(input_ptr + offset, mask=mask)
    if x.dtype == tl.float64:
        out = libdevice.tan(x)
    else:
        out = _tan(x.to(tl.float32))
    tl.store(output_ptr + offset, out, mask=mask)
