"""GELU - pure @triton.jit kernel (exact and approximate)."""

import triton
import nbxtensor._impl.ops._launch_seam  # noqa: F401  this module's launches go through nbxtensor's launcher
import triton.language as tl
from triton.language.extra import libdevice

from nbxtensor._impl.ops.ew_tile import tile_dependent, tile_independent  # noqa: F401  (ops/ew_tile.py)


from ._common import tanh_fn
from nbxtensor._impl.kernel_identity import kernel_identity


# One exact float32 gelu for every device, within 2 steps of the exact answer. `x * (1 + erf(x / sqrt(2))) / 2` cannot be:
# below zero the sum cancels, and every step of erf becomes hundreds. With t = |x|:
#   under 2^-125   x / 2 counted in steps of 2^-149, a tie to the even one, which no device flushes;
#   to 0.55        x / 2 + x^2 P(x^2), P the minimax polynomial of erf(x / sqrt(2)) / (2 x);
#   beyond         tail = exp(-t^2 / 2) G(t), G(t) = t erfcx(t / sqrt(2)) / 2, then -tail below zero and x - tail above.
# G is one minimax polynomial of t - 1 to 2.5 and another of 1 / t^2 to 15, past which the tail rounds to zero. The
# exponential is formed here: t is cut to 12 bits so that its square is exact, and the device's own exp loses a step for
# every two units of its argument. All four polynomials are of fp64 fits against `math.erf` and `math.erfc`.
@kernel_identity("gelu.erf_parts")
@triton.jit
def gelu_erf_parts(x):
    """The exact GELU of the fp32 `x` as (value, rest): the value rounded to fp32 and what its last sum rounded off, for a
    caller that multiplies it again. NaN at minus infinity (minus infinity times zero) and of a NaN."""
    bits = x.to(tl.int32, bitcast=True)
    size = bits & 0x7FFFFFFF
    a = size.to(x.dtype, bitcast=True)
    s = a * a
    p = -8.803168384474702e-06
    p = p * s + 0.00011518997780513018
    p = p * s - 0.0011872828472405672
    p = p * s + 0.009973553009331226
    p = p * s - 0.06649038195610046
    p = p * s + 0.3989422917366028
    half = 0.5 * x
    bend = x * (x * p)
    near = half + bend
    near_rest = bend - (near - half)

    t = tl.minimum(a, 15.0)
    middle = t < 2.5
    v = tl.where(middle, t - 1.0, 1.0 / (t * t))
    m = -5.0469834604882635e-06
    m = m * v + 4.503641321207397e-05
    m = m * v - 0.00020665656484197825
    m = m * v + 0.0007095210603438318
    m = m * v - 0.002157325390726328
    m = m * v + 0.006090878043323755
    m = m * v - 0.01582939364016056
    m = m * v + 0.03702126070857048
    m = m * v - 0.07525687664747238
    m = m * v + 0.12421431392431259
    f = 2529.320556640625
    f = f * v - 2120.914794921875
    f = f * v + 803.7332763671875
    f = f * v - 189.743896484375
    f = f * v + 34.02317810058594
    f = f * v - 5.765130996704102
    f = f * v + 1.1932629346847534
    f = f * v - 0.3989138603210449
    lead = tl.where(middle, 0.2615782916545868, 0.3989422023296356)
    bend = v * tl.where(middle, m, f)
    g = lead + bend
    g_rest = bend - (g - lead)
    # exp(-t^2 / 2) = 2^k (1 + q): -cut^2 / 2 is exact, and so is what k ln2's high part leaves of it
    cut = (t.to(tl.int32, bitcast=True) & -4096).to(x.dtype, bitcast=True)
    square = -0.5 * cut * cut
    k = tl.floor(square * 1.44269504 + 0.5)
    high = square - k * 0.693359375
    low = k * 2.12194440e-4 - 0.5 * (t - cut) * (t + cut)
    r = high + low
    q = 1.98412698e-4
    q = q * r + 1.38888889e-3
    q = q * r + 8.33333333e-3
    q = q * r + 4.16666667e-2
    q = q * r + 1.66666667e-1
    q = q * r + 0.5
    q = r + (r * r * q + (low - (r - high)))
    added = g_rest + g * q
    tail = g + added
    tail_rest = added - (tail - g)
    # scaled by 2^64 until it is known whether the tail is a normal number
    scale = ((k.to(tl.int32) + 191) << 23).to(x.dtype, bitcast=True)
    tail = tail * scale
    normal = tail >= 2.168404344971009e-19                                    # 2^-62
    steps = (tl.minimum(tail * 3.8685626227668134e+25, 16777216.0) + 0.5).to(tl.int32)      # 2^85, in steps of 2^-149
    tail = tl.where(normal, tail * 5.421010862427522e-20, steps.to(x.dtype, bitcast=True))  # 2^-64
    tail_rest = tl.where(normal, tail_rest * scale * 5.421010862427522e-20, 0.0)
    above = x - tail
    below = (tail.to(tl.int32, bitcast=True) | -0x80000000).to(x.dtype, bitcast=True)
    far = tl.where(x > 0, above, below)
    far_rest = tl.where(x > 0, (x - above) - tail, -tail_rest)

    value = tl.where(a < 0.55, near, far).to(tl.int32, bitcast=True)
    rest = tl.where(a < 0.55, near_rest, far_rest)
    halved = ((size + ((size >> 1) & 1)) >> 1) | (bits & -0x80000000)
    value = tl.where(size < 0x01000000, halved, value)
    value = tl.where((size > 0x7F800000) | (bits == -0x00800000), 0x7FC00000, value)
    rest = tl.where((size < 0x01000000) | (size >= 0x7F800000), 0.0, rest)
    return value.to(x.dtype, bitcast=True), rest


@kernel_identity("gelu.fp32")
@triton.jit
def gelu_fp32(x, approximate: tl.constexpr):
    """GELU on an fp32 value: tanh approximation when `approximate`, else exact."""
    if approximate:
        # Tanh approximation: 0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x^3)))
        cdf = 0.5 * (1.0 + tanh_fn(0.7978845608 * x * (1.0 + 0.044715 * x * x)))
        out = cdf * x
    else:
        out, _ = gelu_erf_parts(x)
    return out


@kernel_identity("gelu.gate_fp32")
@triton.jit
def gelu_gate_fp32(x, other):
    """`gelu(x) * other` of two fp32 values, x's gelu exact and carried as (value, rest) into the product
    (within 3 ULP outside subnormals for |other| <= 8). A gelu below the normal numbers, which a device may read as
    zero, enters the product as its integer count of steps of 2^-149 (accurate to a few steps of 2^-149 for
    |other| <= 8)."""
    value, rest = gelu_erf_parts(x)
    finite = (other.to(tl.int32, bitcast=True) & 0x7FFFFFFF) < 0x7F800000
    out = value * other + tl.where(finite, rest, 0.0) * tl.where(finite, other, 0.0)
    bits = value.to(tl.int32, bitcast=True)
    steps = bits & 0x7FFFFFFF
    count = steps.to(x.dtype)
    count = tl.where(bits < 0, -count, count)
    under = count * 2.6469779601696886e-23 * other * 5.293955920339377e-23     # 2^-75, then 2^-74
    return tl.where((steps > 0) & (steps < 0x00800000), under, out)


@kernel_identity("gelu.erf_fp64")
@triton.jit
def gelu_erf_fp64(x):
    """The exact GELU of the fp64 `x`, by the device's own double erfc: below zero nothing cancels."""
    return 0.5 * libdevice.erfc(-0.7071067811865476 * x) * x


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
            out = 0.5 * (1.0 + libdevice.tanh(0.7978845608028654 * x * (1.0 + 0.044715 * x * x))) * x
        else:
            out = gelu_erf_fp64(x)
        tl.store(output_ptr + offset, out, mask=mask)
    else:
        x_fp32 = x.to(tl.float32)
        out = gelu_fp32(x_fp32, approximate)
        tl.store(output_ptr + offset, out, mask=mask)
