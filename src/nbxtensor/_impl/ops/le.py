# Rewritten by NeuroBrix (Copyright NeuroBrix, Apache-2.0); derived from FlagGems (Apache-2.0), original notice kept
# Change: rewritten as a pure Triton kernel with no PyTorch import.
# Original notice: the provenance statement in the docstring below, unchanged, and THIRD_PARTY_NOTICES.md.
"""Less than or equal - pure @triton.jit kernel.

Logic from FlagGems le.py. Both tensor-tensor and scalar variants.
"""

import triton
import nbxtensor._impl.ops._launch_seam  # noqa: F401  this module's launches go through nbxtensor's launcher
import triton.language as tl

from nbxtensor._impl.ops.ew_tile import tile_dependent, tile_independent  # noqa: F401  (ops/ew_tile.py)
from nbxtensor._impl.ops.ew_tile import synthetic  # noqa: E402  the tile proof's synthetic recipe (ops/ew_synthetic.py)
from nbxtensor._impl.ops.ew_synthetic import flat  # noqa: E402
from nbxtensor._impl.kernel_identity import kernel_identity
from nbxtensor._impl.ops.eq import _is_number, _order
from nbxtensor._impl.ops._common import float_dtype


@tile_independent
@kernel_identity("le.forward")
@triton.jit
def le_forward_kernel(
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
        answer = (_order(x) <= _order(y)) & _is_number(x) & _is_number(y)
    else:
        answer = x <= y
    tl.store(output_ptr + offset, answer.to(tl.int1), mask=mask)

@synthetic(flat("n_elements"))
@tile_independent
@kernel_identity("le.scalar")
@triton.jit
def le_scalar_kernel(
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
        answer = (_order(x) <= _order(scalar)) & _is_number(x) & _is_number(scalar)
    else:
        answer = (x if x.dtype.is_int() else x.to(float_dtype(x.dtype))) <= scalar
    tl.store(output_ptr + offset, answer.to(tl.int1), mask=mask)
