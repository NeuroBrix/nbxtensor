"""Reciprocal square root - pure @triton.jit kernel."""

import triton
import nbxtensor._impl.ops._launch_seam  # noqa: F401  this module's launches go through nbxtensor's launcher
import triton.language as tl

from nbxtensor._impl.ops.ew_tile import tile_dependent, tile_independent  # noqa: F401  (ops/ew_tile.py)
from nbxtensor._impl.kernel_identity import kernel_identity
from nbxtensor._impl.ops._common import real
from nbxtensor._impl.ops.sqrt import _sqrt_parts


@kernel_identity("rsqrt.single")
@triton.jit
def _rsqrt(x):
    """1 / sqrt(x) in fp32, a root and a division each correctly rounded: infinity with the sign of a zero, NaN of a
    negative number, a subnormal one included."""
    root, small = _sqrt_parts(x)
    bits = x.to(tl.int32, bitcast=True)
    out = tl.math.div_rn(1.0, root)
    out = tl.where(small, out * 3.777893186295716e+22, out)
    zero = (bits & 0x7FFFFFFF) == 0
    out = tl.where(zero, float("inf"), tl.where(bits < 0, float("nan"), out))
    return (out.to(tl.int32, bitcast=True) | tl.where(zero, bits, 0)).to(tl.float32, bitcast=True)


@tile_independent
@kernel_identity("rsqrt.forward")
@triton.jit
def rsqrt_forward_kernel(
    input_ptr, output_ptr,
    n_elements,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    offset = pid.to(tl.int64) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)   # 64-bit from the program id: the product itself wraps past 2^31 elements (register 58)
    mask = offset < n_elements

    x = tl.load(input_ptr + offset, mask=mask)
    # In fp64 the division is written: Triton lowers `tl.rsqrt` of a double to NVIDIA's bare `rsqrt.approx.f64`,
    # an estimate nothing refines.
    if x.dtype == tl.float64:
        tl.store(output_ptr + offset, 1.0 / tl.sqrt(x), mask=mask)
    else:
        tl.store(output_ptr + offset, _rsqrt(real(x)), mask=mask)
