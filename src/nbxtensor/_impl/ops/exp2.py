# Rewritten by NeuroBrix (Copyright NeuroBrix, Apache-2.0); derived from FlagGems (Apache-2.0), original notice kept
# Change: rewritten as a pure Triton kernel with no PyTorch import.
# Original notice: the provenance statement in the docstring below, unchanged, and THIRD_PARTY_NOTICES.md.
"""Exp2 (base-2 exponential) - pure @triton.jit kernel. Logic from FlagGems."""

import triton
import nbxtensor._impl.ops._launch_seam  # noqa: F401  this module's launches go through nbxtensor's launcher
import triton.language as tl

from nbxtensor._impl.ops.ew_tile import tile_dependent, tile_independent  # noqa: F401  (ops/ew_tile.py)
from nbxtensor._impl.kernel_identity import kernel_identity
from nbxtensor._impl.ops.exp import _exp_reduced


@kernel_identity("exp2.single")
@triton.jit
def _exp2(x):
    """2 ** x in fp32, within one unit in the last place: the whole part of `x` is exact, the rest is exp(rest * ln 2)."""
    over, under = x > 140.0, x < -160.0
    x = tl.where(over | under, 0.0, x)
    n = tl.floor(x + 0.5)
    rest = x - n
    r = rest * 0.6931471824645996
    r_low = tl.math.fma(rest, 0.6931471824645996, -r) + rest * -1.904654299957768e-09
    out = _exp_reduced(r, r_low, n)
    return tl.where(over, float("inf"), tl.where(under, 0.0, out))


@tile_independent
@kernel_identity("exp2.forward")
@triton.jit
def exp2_forward_kernel(
    input_ptr, output_ptr,
    n_elements,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    offset = pid.to(tl.int64) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)   # 64-bit from the program id: the product itself wraps past 2^31 elements (register 58)
    mask = offset < n_elements

    x = tl.load(input_ptr + offset, mask=mask)
    if x.dtype == tl.float64:
        out = tl.exp2(x)
    else:
        out = _exp2(x.to(tl.float32))
    tl.store(output_ptr + offset, out, mask=mask)
