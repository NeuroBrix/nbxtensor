# Rewritten by NeuroBrix (Copyright NeuroBrix, Apache-2.0); derived from FlagGems (Apache-2.0), original notice kept
# Change: rewritten as a pure Triton kernel with no PyTorch import.
# Original notice: the provenance statement in the docstring below, unchanged, and THIRD_PARTY_NOTICES.md.
"""Softplus activation - pure @triton.jit kernel.

Logic from FlagGems softplus.py: softplus(x) = log(1 + exp(beta * x)) / beta.
For large beta*x, returns x directly (numerical stability).
"""

import triton
import nbxtensor._impl.ops._launch_seam  # noqa: F401  this module's launches go through nbxtensor's launcher
import triton.language as tl
from triton.language.extra import libdevice

from nbxtensor._impl.ops.ew_tile import tile_dependent, tile_independent  # noqa: F401  (ops/ew_tile.py)
from nbxtensor._impl.ops.ew_tile import synthetic  # noqa: E402  the tile proof's synthetic recipe (ops/ew_synthetic.py)
from nbxtensor._impl.ops.ew_synthetic import flat  # noqa: E402
from nbxtensor._impl.kernel_identity import kernel_identity


@synthetic(flat("n_elements"))
@tile_independent
@kernel_identity("softplus.forward")
@triton.jit
def softplus_forward_kernel(
    x_ptr, output_ptr,
    n_elements,
    beta,
    threshold,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    offset = pid.to(tl.int64) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)   # 64-bit from the program id: the product itself wraps past 2^31 elements (register 58)
    mask = offset < n_elements

    x = tl.load(x_ptr + offset, mask=mask)
    if x.dtype == tl.float64:
        z = x * beta
        out = tl.where(z > threshold, x, libdevice.log1p(tl.exp(z)) / beta)
        tl.store(output_ptr + offset, out, mask=mask)
    else:
        x_fp = x.to(tl.float32)
        z = x_fp * beta
        soft_z = tl.where(z > threshold, z, tl.log(1.0 + tl.exp(z)))
        result = soft_z / beta
        tl.store(output_ptr + offset, result, mask=mask)
