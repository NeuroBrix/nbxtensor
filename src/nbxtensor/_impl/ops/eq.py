"""Equal - pure @triton.jit kernel."""

import triton
import nbxtensor._impl.ops._launch_seam  # noqa: F401  this module's launches go through nbxtensor's launcher
import triton.language as tl

from nbxtensor._impl.ops.ew_tile import tile_dependent, tile_independent  # noqa: F401  (ops/ew_tile.py)
from nbxtensor._impl.ops.ew_tile import synthetic  # noqa: E402  the tile proof's synthetic recipe (ops/ew_synthetic.py)
from nbxtensor._impl.ops.ew_synthetic import flat  # noqa: E402
from nbxtensor._impl.kernel_identity import kernel_identity


# A float32 is compared by its IEEE-754 bits. An Apple GPU reads a number below the smallest normal one (1.18e-38) as
# zero wherever it compares: 1e-40 was equal to 0.0 and was not over it. No compiler flag changes it, so the device's
# comparison is not asked. Every other dtype takes the device's own comparison.
@kernel_identity("eq.order")
@triton.jit
def _order(x):
    """The int32 in the order of the fp32 `x`: one whole number for +0.0 and -0.0, a subnormal's own for a subnormal."""
    bits = x.to(tl.int32, bitcast=True)
    size = bits & 0x7FFFFFFF
    return tl.where(bits < 0, -size, size)


@kernel_identity("eq.is_number")
@triton.jit
def _is_number(x):
    """Whether the fp32 `x` is not a NaN, read from its bits."""
    return (x.to(tl.int32, bitcast=True) & 0x7FFFFFFF) <= 0x7F800000


@tile_independent
@kernel_identity("eq.forward")
@triton.jit
def eq_forward_kernel(
    x_ptr, y_ptr, output_ptr,
    n_elements,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    offset = pid.to(tl.int64) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)   # 64-bit from the program id: the product itself wraps past 2^31 elements (register 58)
    mask = offset < n_elements

    x = tl.load(x_ptr + offset, mask=mask)
    y = tl.load(y_ptr + offset, mask=mask)
    if x.dtype == tl.float32:
        answer = (_order(x) == _order(y)) & _is_number(x) & _is_number(y)
    else:
        answer = x == y
    tl.store(output_ptr + offset, answer.to(tl.int1), mask=mask)

@synthetic(flat("n_elements"))
@tile_independent
@kernel_identity("eq.scalar")
@triton.jit
def eq_scalar_kernel(
    x_ptr, output_ptr,
    n_elements,
    scalar,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    offset = pid.to(tl.int64) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)   # 64-bit from the program id: the product itself wraps past 2^31 elements (register 58)
    mask = offset < n_elements

    x = tl.load(x_ptr + offset, mask=mask)
    if x.dtype == tl.float32:
        answer = (_order(x) == _order(scalar)) & _is_number(x) & _is_number(scalar)
    else:
        answer = x == scalar
    tl.store(output_ptr + offset, answer.to(tl.int1), mask=mask)
