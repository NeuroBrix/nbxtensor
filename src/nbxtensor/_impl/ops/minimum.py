"""Element-wise minimum - pure @triton.jit kernel."""

import triton
import nbxtensor._impl.ops._launch_seam  # noqa: F401  this module's launches go through nbxtensor's launcher
import triton.language as tl

from nbxtensor._impl.ops.ew_tile import tile_dependent, tile_independent  # noqa: F401  (ops/ew_tile.py)
from nbxtensor._impl.kernel_identity import kernel_identity
from nbxtensor._impl.ops.maximum import _of_floats


@kernel_identity("minimum.smaller")
@triton.jit
def _smaller(x, y):
    """The smaller of two elements: of two floats by their bits, NaN if either is (ops/maximum.py); of two integers as
    they are."""
    if x.dtype.is_floating():
        out = _of_floats(x, y, False)
    else:
        out = tl.minimum(x, y)
    return out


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
    tl.store(output_ptr + offset, _smaller(x, y), mask=mask)
