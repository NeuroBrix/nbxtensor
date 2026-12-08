# Rewritten by NeuroBrix (Copyright NeuroBrix, Apache-2.0); derived from FlagGems (Apache-2.0), original notice kept
# Change: rewritten as a pure Triton kernel with no PyTorch import.
# Original notice: the provenance statement in the docstring below, unchanged, and THIRD_PARTY_NOTICES.md.
"""Linspace — pure @triton.jit kernel.

Generate evenly spaced values between start and end.
Uses bidirectional computation for numerical stability:
    forward:  value = start + idx * step
    backward: value = end - (steps - idx - 1) * step
    result:   pick forward for first half, backward for second half.

Extracted from FlagGems (Apache 2.0).

Grid: (ceil(steps / BLOCK_SIZE),)
"""

import triton
import nbxtensor._impl.ops._launch_seam  # noqa: F401  this module's launches go through nbxtensor's launcher
import triton.language as tl
from nbxtensor._impl.kernel_identity import kernel_identity


@kernel_identity("linspace")
@triton.jit
def linspace_kernel(
    out_ptr,
    out_stride0,
    start,
    mid,
    end,
    step_size,
    steps,
    BLOCK_SIZE: tl.constexpr,
):
    """Generate evenly spaced values from start to end.

    Uses bidirectional computation: forward from start for the first half,
    backward from end for the second half. This reduces floating-point
    drift for large step counts — the endpoints are always exact.
    """
    pid = tl.program_id(0).to(tl.int64)
    idx = pid.to(tl.int64) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)   # 64-bit from the program id: the product itself wraps past 2^31 elements (register 58)
    mask = idx < steps

    # Forward: start + step * idx (accurate near start)
    fw_mask = idx < mid
    fw_values = start + (step_size * idx)

    # Backward: end - step * (steps - idx - 1) (accurate near end)
    bd_values = end - step_size * (steps - idx - 1)

    out_val = tl.where(fw_mask, fw_values, bd_values)
    tl.store(out_ptr + idx * out_stride0, out_val, mask=mask)
