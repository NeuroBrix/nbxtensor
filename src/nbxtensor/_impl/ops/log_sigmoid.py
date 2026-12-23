# Rewritten by NeuroBrix (Copyright NeuroBrix, Apache-2.0); derived from FlagGems (Apache-2.0), original notice kept
# Change: rewritten as a pure Triton kernel with no PyTorch import.
# Original notice: the provenance statement in the docstring below, unchanged, and THIRD_PARTY_NOTICES.md.
"""Log-sigmoid - pure @triton.jit kernel. Logic from FlagGems."""

import triton
import nbxtensor._impl.ops._launch_seam  # noqa: F401  this module's launches go through nbxtensor's launcher
import triton.language as tl
from triton.language.extra import libdevice
from nbxtensor._impl.kernel_identity import kernel_identity

@kernel_identity("log_sigmoid.forward")
@triton.jit
def log_sigmoid_forward_kernel(
    input_ptr, output_ptr,
    n_elements,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    offset = pid.to(tl.int64) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)   # 64-bit from the program id: the product itself wraps past 2^31 elements (register 58)
    mask = offset < n_elements

    x = tl.load(input_ptr + offset, mask=mask)
    if x.dtype == tl.float64:
        out = tl.where(x < 0, x, 0.0) - libdevice.log1p(tl.exp(-tl.abs(x)))
        tl.store(output_ptr + offset, out, mask=mask)
    else:
        x_fp32 = x.to(tl.float32)
        out = tl.where(
            x_fp32 >= 0,
            -tl.log(1.0 + tl.exp(-x_fp32)),
            x_fp32 - tl.log(1.0 + tl.exp(x_fp32)),
        )
        tl.store(output_ptr + offset, out, mask=mask)
