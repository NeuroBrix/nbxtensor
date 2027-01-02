"""Error function - pure @triton.jit kernel."""

import triton
import nbxtensor._impl.ops._launch_seam  # noqa: F401  this module's launches go through nbxtensor's launcher
import triton.language as tl

from nbxtensor._impl.ops.ew_tile import tile_dependent, tile_independent  # noqa: F401  (ops/ew_tile.py)
from nbxtensor._impl.kernel_identity import kernel_identity
from nbxtensor._impl.ops._common import float_dtype, real


# One float32 erf for every device, within 2 steps of the exact answer. The device's own was 31317 steps away at 9e-5 on
# an Apple GPU and answered zero under 1.5e-7. The magnitude's bits choose the branch, the sign bit is put back at the end:
#   under 2.1e-38, on whole numbers: x + 0.128379167 x counted in steps of 2^-149, which no device flushes;
#   under 1e-4     2/sqrt(pi) x: the next term, x^3/3, is under half a step;
#   to 0.921875    x + x P(x^2), P the minimax polynomial of erf(x)/x - 1;
#   beyond         1 - exp(Q(x)), Q the minimax polynomial of log(erfc(x)) to 4, past which erf is 1.0 in float32.
# Both polynomials were fitted in float64 against `math.erf` and `math.erfc`.
@kernel_identity("erf.fp32")
@triton.jit
def _erf(x):
    """erf of the fp32 `x`: the sign of a zero kept, 1 at infinity, NaN of a NaN."""
    bits = x.to(tl.int32, bitcast=True)
    size = bits & 0x7FFFFFFF
    a = size.to(x.dtype, bitcast=True)
    s = a * a
    p = 8.37010011e-05
    p = p * s - 0.000814270403
    p = p * s + 0.00520103239
    p = p * s - 0.0268593989
    p = p * s + 0.112836957
    p = p * s - 0.376126349
    p = p * s + 0.128379166
    near = tl.where(a < 1e-4, a * 1.1283791671, a + a * p)
    t = tl.minimum(a, 4.0)
    q = -2.11184924e-05
    q = q * t + 0.000434733665
    q = q * t - 0.00417237636
    q = q * t + 0.0251228865
    q = q * t - 0.108285442
    q = q * t - 0.633342028
    q = q * t - 1.12951732
    q = q * t + 0.000175184497
    out = tl.where(a <= 0.921875, near, 1.0 - tl.exp(q)).to(tl.int32, bitcast=True)
    steps = size + (size.to(x.dtype) * 0.128379167 + 0.5).to(tl.int32)
    out = tl.where(size < 0x00E00000, steps, out)
    out = tl.where(size > 0x7F800000, tl.zeros_like(out) + 0x7FC00000, out)
    return (out | (bits & -0x80000000)).to(x.dtype, bitcast=True)


@tile_independent
@kernel_identity("erf.forward")
@triton.jit
def erf_forward_kernel(
    input_ptr, output_ptr,
    n_elements,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    offset = pid.to(tl.int64) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)   # 64-bit from the program id: the product itself wraps past 2^31 elements (register 58)
    mask = offset < n_elements

    x = tl.load(input_ptr + offset, mask=mask)
    xf = real(x)
    # float_dtype(x.dtype) is tl.float32 for every dtype except tl.float64 (fp32, fp16, bf16, ints).
    if xf.dtype == tl.float32:
        out = _erf(xf)
    else:
        tl.static_assert(float_dtype(x.dtype) == tl.float64, "erf.forward: tl.math.erf is only for float64")
        out = tl.math.erf(xf)
    tl.store(output_ptr + offset, out, mask=mask)
