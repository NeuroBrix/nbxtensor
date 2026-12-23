"""SiLU (Swish) - pure @triton.jit kernel."""

import triton
import nbxtensor._impl.ops._launch_seam  # noqa: F401  this module's launches go through nbxtensor's launcher
import triton.language as tl

from nbxtensor._impl.ops.ew_tile import tile_dependent, tile_independent  # noqa: F401  (ops/ew_tile.py)


from nbxtensor._impl.ops._common import float_dtype, sigmoid
from nbxtensor._impl.kernel_identity import kernel_identity

@tile_independent
@kernel_identity("silu.forward")
@triton.jit
def silu_forward_kernel(
    input_ptr, output_ptr,
    n_elements,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    # Cast offset to int64 so that mask `offset < n_elements`
    # works correctly when n_elements >= 2^31 (e.g. Sana 4Kpx VAE
    # silu input 1*128*4096*4096 = 2^31 elements). Without this,
    # int32 n_elements wraps to negative and the mask is all-False,
    # silently skipping every element and leaving output as
    # uninitialized memory (= garbage).
    offset = pid.to(tl.int64) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)   # 64-bit from the program id: the product itself wraps past 2^31 elements (register 58)
    mask = offset < n_elements

    x = tl.load(input_ptr + offset, mask=mask)
    xf = x.to(float_dtype(x.dtype))
    out = xf * sigmoid(xf)
    tl.store(output_ptr + offset, out, mask=mask)
