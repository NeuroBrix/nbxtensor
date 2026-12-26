"""GELU - pure @triton.jit kernel (exact and approximate)."""

import triton
import nbxtensor._impl.ops._launch_seam  # noqa: F401  this module's launches go through nbxtensor's launcher
import triton.language as tl
from triton.language.extra import libdevice

from nbxtensor._impl.ops.ew_tile import tile_dependent, tile_independent  # noqa: F401  (ops/ew_tile.py)


from ._common import tanh_fn
from nbxtensor._impl.kernel_identity import kernel_identity


@kernel_identity("gelu.fp32")
@triton.jit
def gelu_fp32(x, approximate: tl.constexpr):
    """GELU on an fp32 value: tanh approximation when `approximate`, else exact erf."""
    if approximate:
        # Tanh approximation: 0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x^3)))
        cdf = 0.5 * (1.0 + tanh_fn(0.7978845608 * x * (1.0 + 0.044715 * x * x)))
    else:
        # Exact GELU: x * 0.5 * (1 + erf(x / sqrt(2)))
        cdf = 0.5 * (1.0 + tl.math.erf(0.707106781 * x))
    return cdf * x


@tile_independent
@kernel_identity("gelu.forward")
@triton.jit
def gelu_forward_kernel(
    input_ptr, output_ptr,
    n_elements,
    approximate: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    """GELU forward. approximate=True for tanh approximation, False for exact."""
    pid = tl.program_id(0).to(tl.int64)
    offset = pid.to(tl.int64) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)   # 64-bit from the program id: the product itself wraps past 2^31 elements (register 58)
    mask = offset < n_elements

    x = tl.load(input_ptr + offset, mask=mask)
    if x.dtype == tl.float64:
        if approximate:
            cdf = 0.5 * (1.0 + libdevice.tanh(0.7978845608028654 * x * (1.0 + 0.044715 * x * x)))
        else:
            cdf = 0.5 * libdevice.erfc(-0.7071067811865476 * x)
        out = cdf * x
        tl.store(output_ptr + offset, out, mask=mask)
    else:
        x_fp32 = x.to(tl.float32)
        out = gelu_fp32(x_fp32, approximate)
        tl.store(output_ptr + offset, out, mask=mask)
