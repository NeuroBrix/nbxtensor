# Rewritten by NeuroBrix (Copyright NeuroBrix, Apache-2.0); derived from FlagGems (Apache-2.0), original notice kept
# Change: rewritten as a pure Triton kernel with no PyTorch import.
# Original notice: the provenance statement in the docstring below, unchanged, and THIRD_PARTY_NOTICES.md.
"""Logical NOT kernel - extracted from FlagGems.

Pure Triton. ZERO PyTorch imports.
Logic: result = (x == 0)
"""

import triton
import nbxtensor._impl.ops._launch_seam  # noqa: F401  this module's launches go through nbxtensor's launcher
import triton.language as tl

from nbxtensor._impl.ops.ew_tile import tile_dependent, tile_independent  # noqa: F401  (ops/ew_tile.py)
from nbxtensor._impl.kernel_identity import kernel_identity


@kernel_identity("logical.truth")
@triton.jit
def _truth(x):
    """Whether an element is not zero. A float is read by its bits: a backend that flushes subnormals calls the smallest
    numbers zero when it compares them."""
    if x.dtype == tl.float32:
        out = (x.to(tl.int32, bitcast=True) & 0x7FFFFFFF) != 0
    elif (x.dtype.is_floating()) & (x.dtype.primitive_bitwidth == 16):
        out = (x.to(tl.int16, bitcast=True) & 0x7FFF) != 0
    else:
        out = x != 0
    return out


@tile_independent
@kernel_identity("logical_not.forward")
@triton.jit
def logical_not_forward_kernel(
    x_ptr,
    output_ptr,
    n_elements,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    offset = pid.to(tl.int64) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)   # 64-bit from the program id: the product itself wraps past 2^31 elements (register 58)
    mask = offset < n_elements

    x = tl.load(x_ptr + offset, mask=mask)

    result = ~_truth(x)
    tl.store(output_ptr + offset, result, mask=mask)
