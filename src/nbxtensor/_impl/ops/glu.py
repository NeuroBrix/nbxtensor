# Rewritten by NeuroBrix (Copyright NeuroBrix, Apache-2.0); derived from attorch (MIT), original notice kept
# Change: rewritten as a pure Triton kernel with no PyTorch import.
# Original notice: the provenance statement in the docstring below, unchanged, and THIRD_PARTY_NOTICES.md.
"""GLU (Gated Linear Unit) - pure @triton.jit kernel. Ported from attorch (MIT).

Supports arbitrary activation functions via the gate path.
SwiGLU = GLU with SiLU activation.
"""

import triton
import nbxtensor._impl.ops._launch_seam  # noqa: F401  this module's launches go through nbxtensor's launcher
import triton.language as tl

from nbxtensor._impl.ops.ew_tile import tile_dependent, tile_independent  # noqa: F401  (ops/ew_tile.py)


from nbxtensor._impl.ops._common import float_dtype, sigmoid
from nbxtensor._impl.ops.gelu import gelu_erf_fp64, gelu_gate_fp32
from nbxtensor._impl.kernel_identity import kernel_identity

@tile_independent
@kernel_identity("glu.forward")
@triton.jit
def glu_forward_kernel(
    input1_ptr, input2_ptr, output_ptr,
    size,
    act_func: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    """GLU forward: out = input1 * act(input2).

    input1, input2: [size] (the two halves of the gated input)
    act_func: 'sigmoid' (standard GLU), 'silu' (SwiGLU), 'gelu', 'relu'
    """
    pid = tl.program_id(0).to(tl.int64)
    offset = pid.to(tl.int64) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)   # 64-bit from the program id: the product itself wraps past 2^31 elements (register 58)
    mask = offset < size

    x1 = tl.load(input1_ptr + offset, mask=mask)
    x2 = tl.load(input2_ptr + offset, mask=mask)

    x2f = x2.to(float_dtype(x2.dtype))
    if act_func == 'silu':
        out = x1 * (x2f * sigmoid(x2f))
    elif act_func == 'gelu':
        if x2f.dtype == tl.float64:
            out = x1 * gelu_erf_fp64(x2f)
        else:
            out = gelu_gate_fp32(x2f, x1.to(tl.float32))
    elif act_func == 'relu':
        out = x1 * tl.maximum(0, x2f)
    else:
        out = x1 * sigmoid(x2f)
    tl.store(output_ptr + offset, out, mask=mask)
