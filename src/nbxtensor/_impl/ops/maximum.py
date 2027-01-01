"""Element-wise maximum - pure @triton.jit kernel."""

import triton
import nbxtensor._impl.ops._launch_seam  # noqa: F401  this module's launches go through nbxtensor's launcher
import triton.language as tl

from nbxtensor._impl.ops.ew_tile import tile_dependent, tile_independent  # noqa: F401  (ops/ew_tile.py)
from nbxtensor._impl.kernel_identity import kernel_identity


# The larger and the smaller of two float32 are chosen and handed back by their IEEE-754 bits. An Apple GPU compares a
# subnormal as zero and flushes the one it returns; and `tl.maximum` drops a NaN, where the answer is a NaN as soon as
# one side is. -0.0 is under +0.0 (IEEE 754-2019, maximum and minimum). Every other dtype takes the device's operation.
@kernel_identity("maximum.rank")
@triton.jit
def _rank(bits):
    """The int32 in the order of the fp32 whose bits are `bits`, -0.0 right under +0.0."""
    return tl.where(bits < 0, bits ^ 0x7FFFFFFF, bits)


@kernel_identity("maximum.with_nan")
@triton.jit
def _with_nan(x_bits, y_bits, kept):
    """`kept`, or the bits of a NaN when either side is one."""
    nan = ((x_bits & 0x7FFFFFFF) > 0x7F800000) | ((y_bits & 0x7FFFFFFF) > 0x7F800000)
    return tl.where(nan, tl.zeros_like(kept) + 0x7FC00000, kept)


@kernel_identity("maximum.larger")
@triton.jit
def _larger(x, y):
    """The larger of two fp32, NaN if either is."""
    x_bits = x.to(tl.int32, bitcast=True)
    y_bits = y.to(tl.int32, bitcast=True)
    kept = tl.where(_rank(x_bits) >= _rank(y_bits), x_bits, y_bits)
    return _with_nan(x_bits, y_bits, kept).to(x.dtype, bitcast=True)


@tile_independent
@kernel_identity("maximum.forward")
@triton.jit
def maximum_forward_kernel(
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
        out = _larger(x, y)
    else:
        out = tl.maximum(x, y)
    tl.store(output_ptr + offset, out, mask=mask)
