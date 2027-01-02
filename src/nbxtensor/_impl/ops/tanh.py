"""Tanh - pure @triton.jit kernel."""

import triton
import nbxtensor._impl.ops._launch_seam  # noqa: F401  this module's launches go through nbxtensor's launcher
import triton.language as tl
from triton.language.extra import libdevice

from nbxtensor._impl.ops.ew_tile import tile_dependent, tile_independent  # noqa: F401  (ops/ew_tile.py)


from nbxtensor._impl.kernel_identity import kernel_identity
from nbxtensor._impl.ops.exp import _exp


@kernel_identity("tanh.single")
@triton.jit
def _tanh_single(x):
    """tanh(x) in fp32: an odd polynomial under 0.625, where a difference of exponentials cancels, 1 - 2 / (e^2|x| + 1)
    above, and x itself under 2^-12, its bits kept."""
    bits = x.to(tl.int32, bitcast=True)
    size = bits & 0x7FFFFFFF
    a = size.to(tl.float32, bitcast=True)
    z = x * x
    p = tl.math.fma(tl.math.fma(-5.70498872745e-3, z, 2.06390887954e-2), z, -5.37397155531e-2)
    p = tl.math.fma(tl.math.fma(p, z, 1.33314422036e-1), z, -3.33332819422e-1)
    near = tl.math.fma(x * z, p, x)
    e = _exp(2.0 * tl.where(size > 0x41200000, 10.0, a))
    above = 1.0 - 2.0 / (e + 1.0)
    above = (above.to(tl.int32, bitcast=True) | (bits & -0x80000000)).to(tl.float32, bitcast=True)
    out = tl.where(a < 0.625, near, above)
    return tl.where((size < 0x39800000) | (size > 0x7F800000), x, out)


@tile_independent
@kernel_identity("tanh.forward")
@triton.jit
def tanh_forward_kernel(
    input_ptr, output_ptr,
    n_elements,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    offset = pid.to(tl.int64) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)   # 64-bit from the program id: the product itself wraps past 2^31 elements (register 58)
    mask = offset < n_elements

    x = tl.load(input_ptr + offset, mask=mask)
    if x.dtype == tl.float64:
        tl.store(output_ptr + offset, libdevice.tanh(x), mask=mask)
    else:
        tl.store(output_ptr + offset, _tanh_single(x.to(tl.float32)), mask=mask)
