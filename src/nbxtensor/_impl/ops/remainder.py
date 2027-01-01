"""Remainder (modulo) and floor division of floating numbers - pure @triton.jit kernels.

remainder(a, b) has the sign of the DIVISOR: for b > 0 it lies in [0, b) (remainder(-0.1, 1) = 0.9), where C's fmod has
the sign of the dividend. floor_divide(a, b) is the whole quotient that remainder leaves. Both start from the exact fmod
(`_fmod`), as torch's do: a - floor(a / b) * b answers from the rounded quotient, which is already 0 for a tiny negative
over one, where the quotient is -1 and the remainder one. Signs and zeros are read from the bits (`floor._sign_bit`,
`floor._not_zero`): an Apple GPU compares a subnormal as a zero. A subnormal DIVISOR is a zero to its division, whatever
the kernel does.
"""

import triton
import nbxtensor._impl.ops._launch_seam  # noqa: F401  this module's launches go through nbxtensor's launcher
import triton.language as tl
from triton.language.extra import libdevice

from nbxtensor._impl.ops.ew_tile import tile_dependent, tile_independent  # noqa: F401  (ops/ew_tile.py)
from nbxtensor._impl.ops.ew_tile import synthetic  # noqa: E402  the tile proof's synthetic recipe (ops/ew_synthetic.py)
from nbxtensor._impl.ops.ew_synthetic import flat  # noqa: E402
from nbxtensor._impl.kernel_identity import kernel_identity
from nbxtensor._impl.ops.floor import _floor, _not_zero, _sign_bit, _trunc


@kernel_identity("remainder.signed_zero")
@triton.jit
def _signed_zero(sign_of):
    """The zero that has the sign of `sign_of`."""
    if sign_of.dtype == tl.float64:
        zero = ((sign_of.to(tl.int64, bitcast=True) >> 63) << 63).to(tl.float64, bitcast=True)
    else:
        zero = ((sign_of.to(tl.int32, bitcast=True) >> 31) << 31).to(tl.float32, bitcast=True)
    return zero


@kernel_identity("remainder.fmod")
@triton.jit
def _fmod(x, y):
    """C's fmod, with the sign of `x`: exact in fp64, and in fp32 as long as |x / y| is below 2^46."""
    if x.dtype == tl.float64:
        rest = libdevice.fmod(x, y)
    else:
        rest = x
        for _ in tl.static_range(2):                       # each pass takes 23 bits of the quotient, without rounding
            q = _trunc(rest / y)
            rest = tl.where(q == 0, rest, tl.math.fma(-q, y, rest))
        step = tl.where(x < 0, -tl.abs(y), tl.abs(y))      # a rounded quotient is one off at most
        rest = tl.where((rest != 0) & ((rest < 0) != (x < 0)), rest + step, rest)
        rest = tl.where(tl.abs(rest) >= tl.abs(y), rest - step, rest)
    return tl.where(_not_zero(rest), rest, _signed_zero(x))


@kernel_identity("remainder.of_floats")
@triton.jit
def _float_remainder(x, y):
    """torch.remainder of two floating numbers of one dtype; a half is computed in fp32, where its fmod is a half's own."""
    wide = tl.float64 if x.dtype == tl.float64 else tl.float32
    a, b = x.to(wide), y.to(wide)
    rest = _fmod(a, b)
    rest = tl.where(_not_zero(rest) & (_sign_bit(rest) != _sign_bit(b)), rest + b, rest)
    return rest.to(x.dtype)


@kernel_identity("floor_divide.of_floats")
@triton.jit
def _float_floor_divide(x, y):
    """torch.floor_divide of two floating numbers; a half is computed in fp32 and rounded once, at the end."""
    wide = tl.float64 if x.dtype == tl.float64 else tl.float32
    a, b = x.to(wide), y.to(wide)
    rest = _fmod(a, b)
    dividend = a - rest
    quotient = dividend / b
    nearer = quotient + tl.math.fma(-quotient, b, dividend) / b            # the device's fp32 quotient is a unit off
    quotient = tl.where(tl.abs(nearer) < float("inf"), nearer, quotient)
    quotient = tl.where(_not_zero(rest) & (_sign_bit(b) != _sign_bit(rest)), quotient - 1, quotient)
    whole = _floor(quotient)
    whole = tl.where(quotient - whole > 0.5, whole + 1, whole)
    whole = tl.where(quotient == 0, _signed_zero(a / b), whole)
    return tl.where(b == 0, a / b, whole).to(x.dtype)


@tile_independent
@kernel_identity("remainder.forward")
@triton.jit
def remainder_forward_kernel(
    x_ptr, y_ptr, output_ptr,
    n_elements,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    offset = pid.to(tl.int64) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)   # 64-bit from the program id: the product itself wraps past 2^31 elements (register 58)
    mask = offset < n_elements

    x = tl.load(x_ptr + offset, mask=mask)
    y = tl.load(y_ptr + offset, mask=mask)
    if x.dtype.is_int():
        rest = x % y                   # C's, with the sign of x: the quotient in fp32 is wrong past 2^24
        result = tl.where((rest != 0) & ((rest < 0) != (y < 0)), rest + y, rest)
    else:
        result = _float_remainder(x, y)
    tl.store(output_ptr + offset, result, mask=mask)

@synthetic(flat("n_elements"))
@tile_independent
@kernel_identity("remainder.scalar")
@triton.jit
def remainder_scalar_kernel(
    x_ptr, output_ptr,
    n_elements,
    divisor,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    offset = pid.to(tl.int64) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)   # 64-bit from the program id: the product itself wraps past 2^31 elements (register 58)
    mask = offset < n_elements

    x = tl.load(x_ptr + offset, mask=mask)
    if x.dtype.is_int():
        rest = (x if x.dtype.is_int_signed() else x.to(tl.int64)) % divisor                   # C's, with the sign of x: the quotient in fp32 is wrong past 2^24
        result = tl.where((rest != 0) & ((rest < 0) != (divisor < 0)), rest + divisor, rest)
    else:
        result = _float_remainder(x, (tl.zeros_like(x) + divisor).to(x.dtype))      # torch rounds the number to a half
    tl.store(output_ptr + offset, result, mask=mask)


@tile_independent
@kernel_identity("floor_divide.forward")
@triton.jit
def floor_divide_forward_kernel(
    x_ptr, y_ptr, output_ptr,
    n_elements,
    BLOCK_SIZE: tl.constexpr,
):
    """out = the quotient of two floating tensors, rounded down."""
    pid = tl.program_id(0).to(tl.int64)
    offset = pid.to(tl.int64) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offset < n_elements
    x = tl.load(x_ptr + offset, mask=mask)
    y = tl.load(y_ptr + offset, mask=mask)
    tl.store(output_ptr + offset, _float_floor_divide(x, y), mask=mask)


@synthetic(flat("n_elements"))
@tile_independent
@kernel_identity("floor_divide.scalar")
@triton.jit
def floor_divide_scalar_kernel(
    x_ptr, output_ptr,
    n_elements,
    divisor,
    BLOCK_SIZE: tl.constexpr,
):
    """out = the quotient of a floating tensor by a number, rounded down."""
    pid = tl.program_id(0).to(tl.int64)
    offset = pid.to(tl.int64) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offset < n_elements
    x = tl.load(x_ptr + offset, mask=mask)
    wide = tl.float64 if x.dtype == tl.float64 else tl.float32       # the number at its value, not rounded to a half
    tl.store(output_ptr + offset, _float_floor_divide(x, tl.zeros_like(x.to(wide)) + divisor), mask=mask)


@synthetic(flat("n_elements"))
@tile_independent
@kernel_identity("trunc_divide.scalar")
@triton.jit
def trunc_divide_scalar_kernel(
    x_ptr, output_ptr,
    n_elements,
    inverse,
    BLOCK_SIZE: tl.constexpr,
):
    """out = a floating tensor by a number, rounded toward zero: the product by the number's inverse, as torch's own; a
    half is computed in fp32 and rounded once, at the end."""
    pid = tl.program_id(0).to(tl.int64)
    offset = pid.to(tl.int64) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offset < n_elements
    x = tl.load(x_ptr + offset, mask=mask)
    wide = tl.float64 if x.dtype == tl.float64 else tl.float32
    tl.store(output_ptr + offset, _trunc(x.to(wide) * inverse).to(x.dtype), mask=mask)
