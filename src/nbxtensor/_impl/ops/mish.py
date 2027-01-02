"""Mish - pure @triton.jit kernel."""

import triton
import nbxtensor._impl.ops._launch_seam  # noqa: F401  this module's launches go through nbxtensor's launcher
import triton.language as tl
from triton.language.extra import libdevice

from nbxtensor._impl.kernel_identity import kernel_identity

@kernel_identity("mish.forward")
@triton.jit
def mish_forward_kernel(
    input_ptr, output_ptr,
    n_elements,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    offset = pid.to(tl.int64) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)   # 64-bit from the program id: the product itself wraps past 2^31 elements (register 58)
    mask = offset < n_elements

    x = tl.load(input_ptr + offset, mask=mask)
    if x.dtype == tl.float64:
        out = x * libdevice.tanh(libdevice.log1p(tl.exp(x)))
        tl.store(output_ptr + offset, out, mask=mask)
    else:
        x_fp32 = x.to(tl.float32)
        # tanh(ln(1 + e)) = (e^2 + 2e) / (e^2 + 2e + 2), e = exp(x): no logarithm rounds 1 + e; past 20 it is 1
        e = tl.exp(tl.minimum(x_fp32, 20.0))
        grown = e * (e + 2.0)
        out = x_fp32 * (grown / (grown + 2.0))
        tl.store(output_ptr + offset, out, mask=mask)
