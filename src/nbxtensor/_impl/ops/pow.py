"""Power - pure @triton.jit kernel."""

import triton
import nbxtensor._impl.ops._launch_seam  # noqa: F401  this module's launches go through nbxtensor's launcher
import triton.language as tl
from triton.language.extra import libdevice

from nbxtensor._impl.ops.ew_tile import tile_dependent, tile_independent  # noqa: F401  (ops/ew_tile.py)
from nbxtensor._impl.ops.ew_tile import synthetic  # noqa: E402  the tile proof's synthetic recipe (ops/ew_synthetic.py)
from nbxtensor._impl.ops.ew_synthetic import flat  # noqa: E402
from nbxtensor._impl.kernel_identity import kernel_identity
from nbxtensor._impl.ops._common import real
from nbxtensor._impl.ops.exp import _exp_pair


@kernel_identity("pow.wide")
@triton.jit
def _power_wide(x, exponent, INT_EXP: tl.constexpr):
    """x ** exponent in fp64: the small integer powers by multiplication, as ATen's own (`pow_tensor_scalar_kernel`),
    every other by the device library's `pow`, exact to its published bound where exp(e * log x) multiplies the
    logarithm's error by e."""
    if INT_EXP == 1:
        y = x
    elif INT_EXP == 2:
        y = x * x
    elif INT_EXP == 3:
        y = x * x * x
    elif INT_EXP == -1:
        y = 1.0 / x
    elif INT_EXP == -2:
        y = 1.0 / (x * x)
    else:
        y = libdevice.pow(x, exponent)
    return y


@kernel_identity("pow.normal")
@triton.jit
def _normal(bits):
    """The fp32 magnitude `bits` (sign bit clear) as (the bits of a normal number, k): |x| = number * 2^k. A subnormal
    is the whole number its mantissa holds, counted in units of 2^-149: a backend that flushes it still reads it."""
    small = bits < 0x00800000
    counted = bits.to(tl.float32).to(tl.int32, bitcast=True)
    return tl.where(small, counted, bits), tl.where(small, -149, 0)


@kernel_identity("pow.two_sum")
@triton.jit
def _two_sum(a, b):
    """a + b as (the rounded sum, its rounding error), for |a| >= |b|."""
    total = a + b
    return total, b - (total - a)


@kernel_identity("pow.two_product")
@triton.jit
def _two_product(ah, al, bh, bl):
    """(ah + al) * (bh + bl) as (the rounded product, its error)."""
    high = ah * bh
    return high, tl.math.fma(ah, bh, -high) + (ah * bl + al * bh)


@kernel_identity("pow.single")
@triton.jit
def _power(x, y):
    """x ** y in fp32, within one unit in the last place, by 2^k * exp(y * ln|x|) with the logarithm carried in two
    fp32 words: y multiplies the logarithm's error, and one word of it is wrong by up to y * ln|x| units. Every test is
    made on the bits, which no backend flushes, and the special cases are IEEE 754's `pow`: 1 for y = 0 and for x = 1 even
    against a NaN, a NaN for a finite negative x to a power that is not whole, the sign of an odd whole power kept."""
    ONE: tl.constexpr = 0x3F800000
    INF: tl.constexpr = 0x7F800000
    x_bits = x.to(tl.int32, bitcast=True)
    y_bits = y.to(tl.int32, bitcast=True)
    ax, ay = x_bits & 0x7FFFFFFF, y_bits & 0x7FFFFFFF
    # ln|x|: |x| = m * 2^k, m in [sqrt(1/2), sqrt(2)); q = (m - 1) / (m + 1); ln m = 2 q + q^3 (2/3 + ...)
    held, k = _normal(ax)
    turn = (held - 0x3F3504F3) >> 23
    m = (held - (turn << 23)).to(tl.float32, bitcast=True)
    k = (k + turn).to(tl.float32)
    above, above_low = _two_sum(tl.where(m > 1.0, m, 1.0), tl.where(m > 1.0, 1.0, m))
    qh = (m - 1.0) / above
    ql = (tl.math.fma(-qh, above, m - 1.0) - qh * above_low) / above
    sh, sl = _two_product(qh, ql, qh, ql)
    t = tl.math.fma(tl.math.fma(0.24032036, sh, 0.28511268), sh, 0.400008) * sh
    ch, cl = _two_sum(0.6666666269302368, t)
    cl = cl + 3.69183861e-09
    th, tl_ = _two_product(sh, sl, qh, ql)
    th, tl_ = _two_product(th, tl_, ch, cl)
    lh, ll = _two_sum(k * 0.693145751953125, 2.0 * qh)                  # exact: 13 bits of ln 2 are left for k
    lh = tl.where(k == 0.0, 2.0 * qh, lh)
    ll = tl.where(k == 0.0, 0.0, ll)
    lh, more = _two_sum(lh, th)
    ll = ll + more + (k * 1.428606765330187e-06 + 2.0 * ql + tl_)
    # exp(y * ln|x|)
    eh, el = _two_product(lh, ll, y, 0.0)
    out = _exp_pair(eh, el)
    # the cases no logarithm answers
    grows = tl.where(y_bits < 0, ax < ONE, ax > ONE)
    out = tl.where((ax == 0) | (ax == INF) | (ay == INF), tl.where(grows, float("inf"), 0.0), out)
    whole = (tl.floor(y) == y) & ((ay >= ONE) | (ay == 0))
    odd = whole & (tl.floor(y * 0.5) * 2.0 != y) & (ay < 0x4B800000)
    out = tl.where(ax == ONE, 1.0, out)
    out = (out.to(tl.int32, bitcast=True) | tl.where((x_bits < 0) & odd, -0x80000000, 0)).to(tl.float32, bitcast=True)
    out = tl.where((x_bits < 0) & (ax != 0) & (ax != INF) & ~whole & (ay != INF), float("nan"), out)
    out = tl.where((ax > INF) | (ay > INF), float("nan"), out)
    return tl.where((ay == 0) | (x_bits == ONE), 1.0, out)


@synthetic(flat("n_elements"))
@tile_independent
@kernel_identity("pow.forward")
@triton.jit
def pow_forward_kernel(
    input_ptr, output_ptr,
    n_elements,
    exponent,
    BLOCK_SIZE: tl.constexpr,
    INT_EXP: tl.constexpr = 0,
):
    pid = tl.program_id(0).to(tl.int64)
    offset = pid.to(tl.int64) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)   # 64-bit from the program id: the product itself wraps past 2^31 elements (register 58)
    mask = offset < n_elements

    x = tl.load(input_ptr + offset, mask=mask)
    if x.dtype == tl.float64:
        out = _power_wide(x, tl.zeros_like(x) + exponent, INT_EXP)
    else:
        x = real(x)
        if INT_EXP == 1:
            out = x
        elif INT_EXP == 2:                          # a square or a cube is a product: one rounding each, no logarithm
            out = x * x
        elif INT_EXP == 3:
            out = x * x * x
        elif INT_EXP == -1:
            out = tl.math.div_rn(1.0, x)
        else:
            tl.static_assert(INT_EXP == 0, "pow.forward: this power has no product of its own")
            out = _power(x, tl.zeros_like(x) + exponent)
    tl.store(output_ptr + offset, out, mask=mask)


@synthetic(flat("n_elements"))
@tile_independent
@kernel_identity("pow.scalar_base")
@triton.jit
def pow_scalar_base_kernel(
    input_ptr, output_ptr,
    n_elements,
    base,
    BLOCK_SIZE: tl.constexpr,
):
    """out = base ** x, `base` one number (a rotary table's 10000 ** (i / d))."""
    pid = tl.program_id(0).to(tl.int64)
    offset = pid.to(tl.int64) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offset < n_elements
    x = tl.load(input_ptr + offset, mask=mask)
    if x.dtype == tl.float64:
        out = libdevice.pow(tl.zeros_like(x) + base, x)
    else:
        x = real(x)
        out = _power(tl.zeros_like(x) + base, x)
    tl.store(output_ptr + offset, out, mask=mask)


@tile_independent
@kernel_identity("pow.elements")
@triton.jit
def pow_elements_kernel(
    x_ptr, y_ptr, output_ptr,
    n_elements,
    BLOCK_SIZE: tl.constexpr,
):
    """out = x ** y, element by element."""
    pid = tl.program_id(0).to(tl.int64)
    offset = pid.to(tl.int64) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offset < n_elements
    x = tl.load(x_ptr + offset, mask=mask)
    y = tl.load(y_ptr + offset, mask=mask)
    if x.dtype == tl.float64:
        out = libdevice.pow(x, y)
    else:
        out = _power(real(x), real(y))
    tl.store(output_ptr + offset, out, mask=mask)


@kernel_identity("pow.of_integers")
@triton.jit
def _integer_power(x, y):
    """x ** y in the whole numbers of one dtype: squarings and products, wrapping as the dtype does. A negative power is
    torch's (`powi`): 1 for a base of 1, 1 or -1 by the power's parity for a base of -1, else 0."""
    bits: tl.constexpr = x.dtype.primitive_bitwidth
    power, square, left = tl.zeros_like(x) + 1, x, y
    for _ in range(bits):                                  # a loop on the card: unrolled, 64 turns compile for minutes
        power = tl.where((left & 1) != 0, power * square, power)
        square = square * square
        left = left >> 1
    if x.dtype.is_int_signed():
        inverse = tl.where(x == 1, 1, tl.where(x == -1, tl.where((y & 1) != 0, -1, 1), 0))
        power = tl.where(y < 0, inverse, power)
    return power.to(x.dtype)


@tile_independent
@kernel_identity("pow.whole")
@triton.jit
def pow_whole_kernel(
    x_ptr, y_ptr, output_ptr,
    n_elements,
    BLOCK_SIZE: tl.constexpr,
):
    """out = x ** y in whole numbers, element by element (`_integer_power`)."""
    pid = tl.program_id(0).to(tl.int64)
    offset = pid.to(tl.int64) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offset < n_elements
    x = tl.load(x_ptr + offset, mask=mask)
    y = tl.load(y_ptr + offset, mask=mask)
    tl.store(output_ptr + offset, _integer_power(x, y), mask=mask)
