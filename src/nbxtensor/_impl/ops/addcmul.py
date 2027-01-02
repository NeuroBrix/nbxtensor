# Rewritten by NeuroBrix (Copyright NeuroBrix, Apache-2.0); derived from FlagGems (Apache-2.0), original notice kept
# Change: rewritten as a pure Triton kernel with no PyTorch import.
# Original notice: the provenance statement in the docstring below, unchanged, and THIRD_PARTY_NOTICES.md.
"""Addcmul kernel - extracted from FlagGems.

Pure Triton. ZERO PyTorch imports.
Logic: result = input + value * tensor1 * tensor2
"""

import triton
import nbxtensor._impl.ops._launch_seam  # noqa: F401  this module's launches go through nbxtensor's launcher
import triton.language as tl

from nbxtensor._impl.ops.ew_tile import tile_dependent, tile_independent  # noqa: F401  (ops/ew_tile.py)
from nbxtensor._impl.ops.ew_tile import synthetic  # noqa: E402  the tile proof's synthetic recipe (ops/ew_synthetic.py)
from nbxtensor._impl.ops.ew_synthetic import flat  # noqa: E402
from nbxtensor._impl.kernel_identity import kernel_identity
from nbxtensor._impl.ops._common import real


@synthetic(flat("n_elements"))
@tile_independent
@kernel_identity("addcmul.forward")
@triton.jit
def addcmul_forward_kernel(
    input_ptr,
    tensor1_ptr,
    tensor2_ptr,
    output_ptr,
    n_elements,
    value,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    offset = pid.to(tl.int64) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)   # 64-bit from the program id: the product itself wraps past 2^31 elements (register 58)
    mask = offset < n_elements

    x = tl.load(input_ptr + offset, mask=mask)
    t1 = tl.load(tensor1_ptr + offset, mask=mask)
    t2 = tl.load(tensor2_ptr + offset, mask=mask)

    if x.dtype.is_int():
        result = x + value * t1 * t2
    else:
        result = real(x) + value * real(t1) * real(t2)      # a half computed in itself overflows before the sum
    tl.store(output_ptr + offset, result, mask=mask)
