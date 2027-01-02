"""Square root - pure @triton.jit kernel."""

import triton
import nbxtensor._impl.ops._launch_seam  # noqa: F401  this module's launches go through nbxtensor's launcher
import triton.language as tl

from nbxtensor._impl.ops.ew_tile import tile_dependent, tile_independent  # noqa: F401  (ops/ew_tile.py)
from nbxtensor._impl.kernel_identity import kernel_identity
from nbxtensor._impl.ops._common import real
from nbxtensor._impl.ops.pow import _normal


@kernel_identity("sqrt.parts")
@triton.jit
def _sqrt_parts(x):
    """The square root of the fp32 magnitude |x| as (r, small): r, times 2^-75 where `small`. A subnormal is 2^-150 times
    a normal number, whose root is taken: a backend may read the subnormal as zero."""
    held, k = _normal(x.to(tl.int32, bitcast=True) & 0x7FFFFFFF)
    small = k != 0
    number = held.to(tl.float32, bitcast=True)
    return tl.math.sqrt_rn(tl.where(small, 2.0 * number, number)), small


@kernel_identity("sqrt.single")
@triton.jit
def _sqrt(x):
    """sqrt(x) in fp32, correctly rounded: NaN of a negative number, a subnormal one included, and a zero as it came."""
    root, small = _sqrt_parts(x)
    bits = x.to(tl.int32, bitcast=True)
    out = tl.where(small, root * 2.6469779601696886e-23, root)
    return tl.where((bits & 0x7FFFFFFF) == 0, x, tl.where(bits < 0, float("nan"), out))


@tile_independent
@kernel_identity("sqrt.forward")
@triton.jit
def sqrt_forward_kernel(
    input_ptr, output_ptr,
    n_elements,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    offset = pid.to(tl.int64) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)   # 64-bit from the program id: the product itself wraps past 2^31 elements (register 58)
    mask = offset < n_elements

    x = tl.load(input_ptr + offset, mask=mask)
    if x.dtype == tl.float64:
        out = tl.sqrt(x)
    else:
        out = _sqrt(real(x))
    tl.store(output_ptr + offset, out, mask=mask)
