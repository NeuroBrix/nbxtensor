"""Sigmoid - pure @triton.jit kernel."""

import triton
import nbxtensor._impl.ops._launch_seam  # noqa: F401  this module's launches go through nbxtensor's launcher
import triton.language as tl

from nbxtensor._impl.ops.ew_tile import tile_dependent, tile_independent  # noqa: F401  (ops/ew_tile.py)
from nbxtensor._impl.kernel_identity import kernel_identity
from nbxtensor._impl.ops.exp import _exp


@kernel_identity("sigmoid.single")
@triton.jit
def _sigmoid_single(x):
    """1 / (1 + exp(-x)) in fp32, from the exponential under 1 on either side: 1 / (1 + e) or e / (1 + e)."""
    small = _exp(-tl.abs(x))
    return tl.math.div_rn(tl.where(x < 0.0, small, 1.0), 1.0 + small)


@tile_independent
@kernel_identity("sigmoid.forward")
@triton.jit
def sigmoid_forward_kernel(
    input_ptr, output_ptr,
    n_elements,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    offset = pid.to(tl.int64) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)   # 64-bit from the program id: the product itself wraps past 2^31 elements (register 58)
    mask = offset < n_elements

    x = tl.load(input_ptr + offset, mask=mask)
    if x.dtype == tl.float64:
        out = 1.0 / (1.0 + tl.exp(-x))
    else:
        out = _sigmoid_single(x.to(tl.float32))
    tl.store(output_ptr + offset, out, mask=mask)
