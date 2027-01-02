"""Equal - pure @triton.jit kernel."""

import triton
import nbxtensor._impl.ops._launch_seam  # noqa: F401  this module's launches go through nbxtensor's launcher
import triton.language as tl

from nbxtensor._impl.ops.ew_tile import tile_dependent, tile_independent  # noqa: F401  (ops/ew_tile.py)
from nbxtensor._impl.ops.ew_tile import synthetic  # noqa: E402  the tile proof's synthetic recipe (ops/ew_synthetic.py)
from nbxtensor._impl.ops.ew_synthetic import flat  # noqa: E402
from nbxtensor._impl.kernel_identity import kernel_identity
from nbxtensor._impl.ops._common import real


# A float32 or a half is compared by IEEE-754 bits. An Apple GPU reads a number below the smallest normal one (1.18e-38)
# as zero wherever it compares: 1e-40 was equal to 0.0 and was not over it. No compiler flag changes it, so the device's
# comparison is not asked. Whole numbers and float64 take the device's own comparison.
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


@kernel_identity("eq.compared")
@triton.jit
def _compared(x, y, OP: tl.constexpr):
    """x OP y as booleans, OP one of eq, ne, lt, le, gt, ge. A NaN is unequal to everything and ordered with nothing."""
    if (x.dtype.is_int()) | (x.dtype == tl.float64):
        a, b = x, y
        numbers = True
    else:
        a, b = _order(real(x)), _order(real(y))
        numbers = _is_number(real(x)) & _is_number(real(y))
    if OP == "eq":
        answer = (a == b) & numbers
    elif OP == "ne":
        answer = (a != b) | (numbers == 0)
    elif OP == "lt":
        answer = (a < b) & numbers
    elif OP == "le":
        answer = (a <= b) & numbers
    elif OP == "gt":
        answer = (a > b) & numbers
    else:
        tl.static_assert(OP == "ge", "eq.compared: no such comparison")
        answer = (a >= b) & numbers
    return answer.to(tl.int1)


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
    tl.store(output_ptr + offset, _compared(x, y, "eq"), mask=mask)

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
    tl.store(output_ptr + offset, _compared(x, scalar, "eq"), mask=mask)
