"""Element-wise maximum - pure @triton.jit kernel."""

import triton
import nbxtensor._impl.ops._launch_seam  # noqa: F401  this module's launches go through nbxtensor's launcher
import triton.language as tl

from nbxtensor._impl.ops.ew_tile import tile_dependent, tile_independent  # noqa: F401  (ops/ew_tile.py)
from nbxtensor._impl.kernel_identity import kernel_identity


# The larger and the smaller of two floats of one format are chosen and handed back by their IEEE-754 bits. An Apple GPU
# compares a subnormal as zero and flushes the one it returns; and `tl.maximum` drops a NaN, where the answer is a NaN as
# soon as one side is. -0.0 is under +0.0 (IEEE 754-2019, maximum and minimum). Integers take the device's operation.
@kernel_identity("maximum.kept")
@triton.jit
def _kept(x_bits, y_bits, MAGNITUDE: tl.constexpr, INFINITY: tl.constexpr, QUIET_NAN: tl.constexpr,
          LARGER: tl.constexpr):
    """The bits of the larger (LARGER) or the smaller of two floats, those of a NaN when either side is one. The bits
    of a float without its sign order its magnitude; a negative one's are turned over, -0.0 right under +0.0."""
    x_rank = tl.where(x_bits < 0, x_bits ^ MAGNITUDE, x_bits)
    y_rank = tl.where(y_bits < 0, y_bits ^ MAGNITUDE, y_bits)
    if LARGER:
        kept = tl.where(x_rank >= y_rank, x_bits, y_bits)
    else:
        kept = tl.where(x_rank <= y_rank, x_bits, y_bits)
    nan = ((x_bits & MAGNITUDE) > INFINITY) | ((y_bits & MAGNITUDE) > INFINITY)
    # The NaN is made of `kept`, not put in its place: Apple's compiler reads "this constant if NaN, else the value" as a
    # bfloat16 canonicalisation, and flushes the value when it is subnormal (Mac M4 Pro, 2027-01-01).
    return tl.where(nan, kept | QUIET_NAN, kept)


@kernel_identity("maximum.of_floats")
@triton.jit
def _of_floats(x, y, LARGER: tl.constexpr):
    """The larger (LARGER) or the smaller of two floats, NaN if either is, in the format of `x`, to which `y` is brought."""
    y = y.to(x.dtype)
    if x.dtype == tl.float64:
        out = _kept(x.to(tl.int64, bitcast=True), y.to(tl.int64, bitcast=True),
                    0x7FFFFFFFFFFFFFFF, 0x7FF0000000000000, 0x7FF8000000000000, LARGER)
    elif x.dtype == tl.float32:
        out = _kept(x.to(tl.int32, bitcast=True), y.to(tl.int32, bitcast=True),
                    0x7FFFFFFF, 0x7F800000, 0x7FC00000, LARGER)
    elif x.dtype == tl.bfloat16:
        out = _kept(x.to(tl.int16, bitcast=True), y.to(tl.int16, bitcast=True), 0x7FFF, 0x7F80, 0x7FC0, LARGER)
    else:
        tl.static_assert(x.dtype == tl.float16, "maximum: no such floating dtype")
        out = _kept(x.to(tl.int16, bitcast=True), y.to(tl.int16, bitcast=True), 0x7FFF, 0x7C00, 0x7E00, LARGER)
    return out.to(x.dtype, bitcast=True)


@kernel_identity("maximum.larger")
@triton.jit
def _larger(x, y):
    """The larger of two elements: of two floats by their bits, NaN if either is; of two integers as they are."""
    if x.dtype.is_floating():
        out = _of_floats(x, y, True)
    else:
        out = tl.maximum(x, y)
    return out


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
    tl.store(output_ptr + offset, _larger(x, y), mask=mask)
