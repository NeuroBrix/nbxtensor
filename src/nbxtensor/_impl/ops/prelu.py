"""PReLU, a leaky ReLU whose slope is learnt, one a channel or one for all - pure @triton.jit kernel."""

import triton
import nbxtensor._impl.ops._launch_seam  # noqa: F401  this module's launches go through nbxtensor's launcher
import triton.language as tl

from nbxtensor._impl.ops.ew_tile import tile_dependent, tile_independent  # noqa: F401  (ops/ew_tile.py)
from nbxtensor._impl.ops.ew_tile import synthetic  # noqa: E402  the tile proof's synthetic recipe (ops/ew_synthetic.py)
from nbxtensor._impl.kernel_identity import kernel_identity


def _prelu_recipe(S):
    """The synthetic launch of `prelu_forward_kernel` (`ops/ew_synthetic.py`): x and out of the ladder's count, a slope
    for each of `channels`, runs of `inner` elements that share one."""
    from nbxtensor._impl.ops.ew_synthetic import WIDE
    channels, inner = S.int("channels", 7), S.int("inner", 3)
    reads = channels if channels < WIDE else S.n        # wide `channels` (past 2^31): lane i < n reads slope[i // inner]
    return {"n_elements": S.n, "channels": channels, "inner": inner, "slope_ptr": S.buf("slope_ptr", reads)}, None


_prelu_recipe.count = "n_elements"
_prelu_recipe.description = "flat(n_elements, slope_ptr=channels)"


@synthetic(_prelu_recipe)
@tile_independent
@kernel_identity("prelu.forward")
@triton.jit
def prelu_forward_kernel(
    input_ptr, slope_ptr, output_ptr,
    n_elements, channels, inner,
    BLOCK_SIZE: tl.constexpr,
):
    """out[i] = x[i] where positive, slope[(i // inner) % channels] * x[i] elsewhere."""
    pid = tl.program_id(0).to(tl.int64)
    offset = pid.to(tl.int64) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)   # 64-bit from the program id: the product itself wraps past 2^31 elements (register 58)
    mask = offset < n_elements

    x = tl.load(input_ptr + offset, mask=mask)
    slope = tl.load(slope_ptr + (offset // inner) % channels, mask=mask)
    tl.store(output_ptr + offset, tl.where(x > 0, x, slope * x), mask=mask)
