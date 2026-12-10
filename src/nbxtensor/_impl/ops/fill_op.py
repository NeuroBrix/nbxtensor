"""Fill — pure @triton.jit kernel.

Fills a tensor with a scalar value.
"""

import triton
import nbxtensor._impl.ops._launch_seam  # noqa: F401  this module's launches go through nbxtensor's launcher
import triton.language as tl

from nbxtensor._impl.ops.ew_tile import tile_dependent, tile_independent  # noqa: F401  (ops/ew_tile.py)
from nbxtensor._impl.ops.ew_tile import synthetic  # noqa: E402  the tile proof's synthetic recipe (ops/ew_synthetic.py)
from nbxtensor._impl.ops.ew_synthetic import flat  # noqa: E402
from nbxtensor._impl.kernel_identity import kernel_identity


@synthetic(flat("n_elements"))
@tile_independent
@kernel_identity("fill")
@triton.jit
def fill_kernel(
    output_ptr,
    value,
    n_elements,
    BLOCK_SIZE: tl.constexpr,
):
    """Fill output with a scalar value."""
    pid = tl.program_id(0).to(tl.int64)
    offset = pid.to(tl.int64) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)   # 64-bit from the program id: the product itself wraps past 2^31 elements (register 58)
    mask = offset < n_elements
    tl.store(output_ptr + offset, value, mask=mask)


@synthetic(flat("n_elements"))
@tile_independent
@kernel_identity("fill_scalar_dev")
@triton.jit
def fill_scalar_dev_kernel(
    output_ptr,
    value_ptr,
    n_elements,
    BLOCK_SIZE: tl.constexpr,
):
    """Fill output with a device-resident 0-d scalar tensor without host sync."""
    val = tl.load(value_ptr).to(output_ptr.dtype.element_ty)
    pid = tl.program_id(0).to(tl.int64)
    offset = pid.to(tl.int64) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offset < n_elements
    tl.store(output_ptr + offset, val, mask=mask)
