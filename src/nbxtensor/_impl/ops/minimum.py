"""Element-wise minimum - pure @triton.jit kernel."""

import triton
import nbxtensor._impl.ops._launch_seam  # noqa: F401  this module's launches go through nbxtensor's launcher
import triton.language as tl

from nbxtensor._impl.ops.ew_tile import tile_dependent, tile_independent  # noqa: F401  (ops/ew_tile.py)
from nbxtensor._impl.kernel_identity import kernel_identity
from nbxtensor._impl.ops.maximum import _rank, _with_nan


@kernel_identity("minimum.smaller")
@triton.jit
def _smaller(x, y):
    """The smaller of two fp32, NaN if either is, chosen by their bits (ops/maximum.py)."""
    x_bits = x.to(tl.int32, bitcast=True)
    y_bits = y.to(tl.int32, bitcast=True)
    kept = tl.where(_rank(x_bits) <= _rank(y_bits), x_bits, y_bits)
    return _with_nan(x_bits, y_bits, kept).to(x.dtype, bitcast=True)


@tile_independent
@kernel_identity("minimum.forward")
@triton.jit
def minimum_forward_kernel(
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
        out = _smaller(x, y)
    else:
        out = tl.minimum(x, y)
    tl.store(output_ptr + offset, out, mask=mask)
