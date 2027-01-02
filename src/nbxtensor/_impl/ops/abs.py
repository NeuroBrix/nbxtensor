"""Absolute value - pure @triton.jit kernel."""

import triton
import nbxtensor._impl.ops._launch_seam  # noqa: F401  this module's launches go through nbxtensor's launcher
import triton.language as tl

from nbxtensor._impl.ops.ew_tile import tile_dependent, tile_independent  # noqa: F401  (ops/ew_tile.py)
from nbxtensor._impl.kernel_identity import kernel_identity
from nbxtensor._impl.ops.sqrt import _sqrt


@kernel_identity("abs.magnitude")
@triton.jit
def _magnitude(x):
    """|x|. A float32 or a half has its sign bit cleared: an Apple GPU's own absolute value makes a zero of a subnormal."""
    if x.dtype == tl.float32:
        out = (x.to(tl.int32, bitcast=True) & 0x7FFFFFFF).to(tl.float32, bitcast=True)
    elif (x.dtype == tl.float16) | (x.dtype == tl.bfloat16):
        out = (x.to(tl.int16, bitcast=True) & 0x7FFF).to(x.dtype, bitcast=True)
    else:
        out = tl.abs(x)
    return out


@tile_independent
@kernel_identity("abs.forward")
@triton.jit
def abs_forward_kernel(
    input_ptr, output_ptr,
    n_elements,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    offset = pid.to(tl.int64) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)   # 64-bit from the program id: the product itself wraps past 2^31 elements (register 58)
    mask = offset < n_elements

    x = tl.load(input_ptr + offset, mask=mask)
    tl.store(output_ptr + offset, _magnitude(x), mask=mask)


@kernel_identity("abs.of_parts")
@triton.jit
def _of_parts(re, im):
    """The magnitude of re + i*im, the larger part brought near 1 before it is squared: no square overflows or vanishes."""
    a, b = _magnitude(re), _magnitude(im)
    big, little = tl.where(a > b, a, b), tl.where(a > b, b, a)
    if re.dtype == tl.float64:
        scale = tl.where(big > 2.0**500, 2.0**-600, tl.where(big < 2.0**-400, 2.0**600, 1.0)).to(tl.float64)
        back = tl.where(big > 2.0**500, 2.0**600, tl.where(big < 2.0**-400, 2.0**-600, 1.0)).to(tl.float64)
        p, q = big * scale, little * scale
        size = tl.sqrt(p * p + q * q) * back
    else:
        scale = tl.where(big > 2.0**60, 2.0**-70, tl.where(big < 2.0**-50, 2.0**70, 1.0))
        back = tl.where(big > 2.0**60, 2.0**70, tl.where(big < 2.0**-50, 2.0**-70, 1.0))
        p, q = big * scale, little * scale
        size = _sqrt(tl.math.fma(p, p, q * q)) * back
    return tl.where((a == float("inf")) | (b == float("inf")), float("inf"), size)


@tile_independent
@kernel_identity("abs.complex")
@triton.jit
def abs_complex_kernel(
    re_ptr, im_ptr, output_ptr,
    n_elements,
    BLOCK_SIZE: tl.constexpr,
):
    """out = the magnitude of a complex number, its two parts given apart."""
    pid = tl.program_id(0).to(tl.int64)
    offset = pid.to(tl.int64) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offset < n_elements
    tl.store(output_ptr + offset, _of_parts(tl.load(re_ptr + offset, mask=mask), tl.load(im_ptr + offset, mask=mask)), mask=mask)
