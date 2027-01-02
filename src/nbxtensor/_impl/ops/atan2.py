"""atan2(y, x) - pure @triton.jit kernel (element-wise, fp32).

`tl.extra.CUDA.libdevice.atan2` stood here. That namespace is NVIDIA's device
library and does not lower on any other backend: Kokoro-82M died at
`aten.angle::0` (1, 11, 15361) on triton-ext with "PassManager::run failed",
`angle` being atan2(imag, real). Triton 3.8.0 exposes no portable `atan` either
(`tl.math` has abs, ceil, cos, div_rn, erf, exp, exp2, fdiv, floor, fma, log,
log2, rsqrt, sin, sqrt, sqrt_rn, umulhi), so the function is built here.
"""

import triton
import nbxtensor._impl.ops._launch_seam  # noqa: F401  this module's launches go through nbxtensor's launcher
import triton.language as tl
from triton.language.extra import libdevice

from nbxtensor._impl.ops.ew_tile import tile_dependent, tile_independent  # noqa: F401  (ops/ew_tile.py)
from nbxtensor._impl.kernel_identity import kernel_identity
from nbxtensor._impl.ops._common import real
from nbxtensor._impl.ops.pow import _normal, _two_sum


@kernel_identity("atan2.single")
@triton.jit
def _atan2(y, x):
    """atan2(y, x) in fp32, within one unit in the last place. The smaller magnitude is divided by the larger one on their
    mantissas, the exponents apart, so that no quotient overflows, and a subnormal is read on a backend that flushes it.
    The quotient above 1/2 is folded about pi/4 and carried in two words; the answer is k * pi/4 + or - its arctangent, k
    counting the eighths of a turn. Infinities, zeros and the sign of a zero are IEEE 754's, read from the bits."""
    INF: tl.constexpr = 0x7F800000
    y_bits, x_bits = y.to(tl.int32, bitcast=True), x.to(tl.int32, bitcast=True)
    ay, ax = y_bits & 0x7FFFFFFF, x_bits & 0x7FFFFFFF
    steep = ay > ax
    large, large_k = _normal(tl.where(steep, ay, ax))
    small, small_k = _normal(tl.where(steep, ax, ay))
    apart = (large >> 23) + large_k - (small >> 23) - small_k
    apart = tl.where((small == 0) | (apart > 160), 160, apart)
    part = apart >> 1                                                   # two steps: 2^-160 has no fp32 of its own
    a = ((large & 0x007FFFFF) | 0x3F800000).to(tl.float32, bitcast=True)
    b = ((small & 0x007FFFFF) | 0x3F800000).to(tl.float32, bitcast=True)
    b = b * ((127 - part) << 23).to(tl.float32, bitcast=True) * ((127 - apart + part) << 23).to(tl.float32, bitcast=True)
    b = tl.where(large == INF, tl.where(small == INF, a, 0.0), b)
    folded = b > 0.5 * a
    under, under_low = _two_sum(a, tl.where(folded, b, 0.0))
    over = tl.where(folded, b - a, b)                                   # exact: a/2 < b <= a
    q = over / under
    q_low = (tl.math.fma(-q, under, over) - q * under_low) / under
    z = q * q
    p = -0.05124378949403763
    p = tl.math.fma(p, z, 0.1015487089753151)
    p = tl.math.fma(p, z, -0.1417388916015625)
    p = tl.math.fma(p, z, 0.19994127750396729)
    p = tl.math.fma(p, z, -0.3333323299884796)
    q_low = q_low + q * z * p
    k = tl.where(folded, 1.0, 0.0)
    turned = steep != (x_bits < 0)
    k = tl.where(steep, 2.0 - k, k)
    k = tl.where(x_bits < 0, 4.0 - k, k)
    q, q_low = tl.where(turned, -q, q), tl.where(turned, -q_low, q_low)
    base = k * 0.7853981852531433                                       # pi/4 in two words
    base_low = tl.math.fma(k, 0.7853981852531433, -base) + k * -2.1855694143368964e-08
    total, total_low = _two_sum(base, q)
    out = total + (total_low + (base_low + q_low))
    out = ((out.to(tl.int32, bitcast=True) & 0x7FFFFFFF) | (y_bits & -0x80000000)).to(tl.float32, bitcast=True)
    return tl.where((ay > INF) | (ax > INF), float("nan"), out)


@tile_independent
@kernel_identity("atan2")
@triton.jit
def atan2_kernel(y_ptr, x_ptr, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0).to(tl.int64)
    offs = pid.to(tl.int64) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)   # 64-bit from the program id: the product itself wraps past 2^31 elements (register 58)
    mask = offs < n_elements
    if y_ptr.dtype.element_ty == tl.float64:
        out = libdevice.atan2(tl.load(y_ptr + offs, mask=mask), tl.load(x_ptr + offs, mask=mask))
    else:
        y = real(tl.load(y_ptr + offs, mask=mask))
        x = real(tl.load(x_ptr + offs, mask=mask))
        out = _atan2(y, x)
    tl.store(out_ptr + offs, out, mask=mask)
