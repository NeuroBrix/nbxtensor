# Rewritten by NeuroBrix (Copyright NeuroBrix, Apache-2.0); derived from FlagGems (Apache-2.0), original notice kept
# Change: rewritten as a pure Triton kernel with no PyTorch import.
# Original notice: the provenance statement in the docstring below, unchanged, and THIRD_PARTY_NOTICES.md.
"""Lerp (linear interpolation) kernel - extracted from FlagGems.

Pure Triton. ZERO PyTorch imports.

Tensor variant: result = where(|w| < 0.5, a + w*(b-a), b - (b-a)*(1-w))
Scalar variant (head): result = a + w*(b-a)
Scalar variant (tail): result = b - (b-a)*(1-w)
"""

import triton
import nbxtensor._impl.ops._launch_seam  # noqa: F401  this module's launches go through nbxtensor's launcher
import triton.language as tl

from nbxtensor._impl.ops.ew_tile import tile_dependent, tile_independent  # noqa: F401  (ops/ew_tile.py)
from nbxtensor._impl.ops.ew_tile import synthetic  # noqa: E402  the tile proof's synthetic recipe (ops/ew_synthetic.py)
from nbxtensor._impl.ops.ew_synthetic import flat  # noqa: E402
from nbxtensor._impl.kernel_identity import kernel_identity
from nbxtensor._impl.ops._common import real


@tile_independent
@kernel_identity("lerp.tensor_forward")
@triton.jit
def lerp_tensor_forward_kernel(
    input_ptr,
    end_ptr,
    weight_ptr,
    output_ptr,
    n_elements,
    BLOCK_SIZE: tl.constexpr,
):
    """Lerp with tensor weight: numerically stable two-branch formula."""
    pid = tl.program_id(0).to(tl.int64)
    offset = pid.to(tl.int64) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)   # 64-bit from the program id: the product itself wraps past 2^31 elements (register 58)
    mask = offset < n_elements

    a = real(tl.load(input_ptr + offset, mask=mask))
    b = real(tl.load(end_ptr + offset, mask=mask))
    w = real(tl.load(weight_ptr + offset, mask=mask))

    result = tl.where(
        tl.abs(w) < 0.5,
        a + w * (b - a),
        b - (b - a) * (1 - w),
    )
    tl.store(output_ptr + offset, result, mask=mask)

@synthetic(flat("n_elements"))
@tile_independent
@kernel_identity("lerp.scalar_head")
@triton.jit
def lerp_scalar_head_kernel(
    input_ptr,
    end_ptr,
    output_ptr,
    n_elements,
    weight,
    BLOCK_SIZE: tl.constexpr,
):
    """Lerp with scalar weight < 0.5: a + w*(b-a)."""
    pid = tl.program_id(0).to(tl.int64)
    offset = pid.to(tl.int64) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)   # 64-bit from the program id: the product itself wraps past 2^31 elements (register 58)
    mask = offset < n_elements

    a = real(tl.load(input_ptr + offset, mask=mask))
    b = real(tl.load(end_ptr + offset, mask=mask))

    result = a + weight * (b - a)
    tl.store(output_ptr + offset, result, mask=mask)

@synthetic(flat("n_elements"))
@tile_independent
@kernel_identity("lerp.scalar_tail")
@triton.jit
def lerp_scalar_tail_kernel(
    input_ptr,
    end_ptr,
    output_ptr,
    n_elements,
    weight,
    BLOCK_SIZE: tl.constexpr,
):
    """Lerp with scalar weight >= 0.5: b - (b-a)*(1-w)."""
    pid = tl.program_id(0).to(tl.int64)
    offset = pid.to(tl.int64) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)   # 64-bit from the program id: the product itself wraps past 2^31 elements (register 58)
    mask = offset < n_elements

    a = real(tl.load(input_ptr + offset, mask=mask))
    b = real(tl.load(end_ptr + offset, mask=mask))

    result = b - (b - a) * (1 - weight)
    tl.store(output_ptr + offset, result, mask=mask)
