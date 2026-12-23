"""Remainder (modulo) - pure @triton.jit kernel.

torch.remainder / Python `%` define the result to follow the sign of the
DIVISOR: remainder(a, b) = a - floor(a / b) * b, so the result lies in [0, b)
for b > 0 (e.g. remainder(-0.1, 1) = 0.9). Triton's `%` operator on floats is C
`fmod` (trunc division), which follows the sign of the DIVIDEND (fmod(-0.1, 1) =
-0.1). Using `%` silently broke any negative-input modulo - surfaced by the
Kokoro SineGen phase wrap `(f0*harmonics/sr) % 1`, where the predictor's
unconstrained (sometimes negative) F0 produced negative phases that never
wrapped into [0,1), degrading the harmonic source. The floor formula matches
torch for floats and for integers (the result is integer-valued, cast back
cleanly); x/y promotes to float so `floor` is well-defined for int inputs too.
"""

import triton
import nbxtensor._impl.ops._launch_seam  # noqa: F401  this module's launches go through nbxtensor's launcher
import triton.language as tl
from triton.language.extra import libdevice

from nbxtensor._impl.ops.ew_tile import tile_dependent, tile_independent  # noqa: F401  (ops/ew_tile.py)
from nbxtensor._impl.ops.ew_tile import synthetic  # noqa: E402  the tile proof's synthetic recipe (ops/ew_synthetic.py)
from nbxtensor._impl.ops.ew_synthetic import flat  # noqa: E402
from nbxtensor._impl.kernel_identity import kernel_identity


@tile_independent
@kernel_identity("remainder.forward")
@triton.jit
def remainder_forward_kernel(
    x_ptr, y_ptr, output_ptr,
    n_elements,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    offset = pid.to(tl.int64) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)   # 64-bit from the program id: the product itself wraps past 2^31 elements (register 58)
    mask = offset < n_elements

    x = tl.load(x_ptr + offset, mask=mask)
    y = tl.load(y_ptr + offset, mask=mask)
    if x.dtype == tl.float64:
        rest = libdevice.fmod(x, y)      # exact, with the sign of x
        result = tl.where((rest != 0) & ((rest < 0) != (y < 0)), rest + y, rest)
    elif x.dtype.is_int():
        rest = x % y                   # C's, with the sign of x: the quotient in fp32 is wrong past 2^24
        result = tl.where((rest != 0) & ((rest < 0) != (y < 0)), rest + y, rest)
    else:
        result = x - tl.math.floor((x / y).to(tl.float32)).to(x.dtype) * y
    tl.store(output_ptr + offset, result, mask=mask)

@synthetic(flat("n_elements"))
@tile_independent
@kernel_identity("remainder.scalar")
@triton.jit
def remainder_scalar_kernel(
    x_ptr, output_ptr,
    n_elements,
    divisor,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    offset = pid.to(tl.int64) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)   # 64-bit from the program id: the product itself wraps past 2^31 elements (register 58)
    mask = offset < n_elements

    x = tl.load(x_ptr + offset, mask=mask)
    if x.dtype == tl.float64:
        rest = libdevice.fmod(x, tl.zeros_like(x) + divisor)      # exact, with the sign of x
        result = tl.where((rest != 0) & ((rest < 0) != (divisor < 0)), rest + divisor, rest)
    elif x.dtype.is_int():
        rest = (x if x.dtype.is_int_signed() else x.to(tl.int64)) % divisor                   # C's, with the sign of x: the quotient in fp32 is wrong past 2^24
        result = tl.where((rest != 0) & ((rest < 0) != (divisor < 0)), rest + divisor, rest)
    else:
        result = x - tl.math.floor((x / divisor).to(tl.float32)).to(x.dtype) * divisor
    tl.store(output_ptr + offset, result, mask=mask)
