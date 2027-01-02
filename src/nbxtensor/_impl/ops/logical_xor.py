# Rewritten by NeuroBrix (Copyright NeuroBrix, Apache-2.0); derived from FlagGems (Apache-2.0), original notice kept
# Change: rewritten as a pure Triton kernel with no PyTorch import.
# Original notice: the provenance statement in the docstring below, unchanged, and THIRD_PARTY_NOTICES.md.
"""Logical XOR - pure @triton.jit kernel.

Computes: output = (x != 0) XOR (y != 0)

Result is boolean (stored as int8: 0 or 1).

Extracted from FlagGems reference (logical_xor.py).
"""

import triton
import nbxtensor._impl.ops._launch_seam  # noqa: F401  this module's launches go through nbxtensor's launcher
import triton.language as tl

from nbxtensor._impl.ops.ew_tile import tile_dependent, tile_independent  # noqa: F401  (ops/ew_tile.py)
from nbxtensor._impl.kernel_identity import kernel_identity
from nbxtensor._impl.ops.logical_not import _truth


@tile_independent
@kernel_identity("logical_xor")
@triton.jit
def logical_xor_kernel(
    x_ptr,
    y_ptr,
    output_ptr,
    n_elements,
    BLOCK_SIZE: tl.constexpr,
):
    """Logical XOR: out = (x != 0) ^ (y != 0).

    Output is int8 (0 or 1).
    """
    pid = tl.program_id(0).to(tl.int64)
    offset = pid.to(tl.int64) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)   # 64-bit from the program id: the product itself wraps past 2^31 elements (register 58)
    mask = offset < n_elements

    x = tl.load(x_ptr + offset, mask=mask, other=0.0)
    y = tl.load(y_ptr + offset, mask=mask, other=0.0)

    # Convert to bool then XOR
    x_bool = _truth(x)
    y_bool = _truth(y)
    result = x_bool ^ y_bool

    tl.store(output_ptr + offset, result.to(tl.int8), mask=mask)
