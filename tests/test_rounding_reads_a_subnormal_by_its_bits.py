"""The rounding operations of a fp32 tensor answer IEEE's whole number for a number below the smallest normal one too. An
Apple GPU reads such a number as zero in its arithmetic and its comparisons, and its floor, ceil, trunc and rint hand it
back as it came: floor(8.8e-39) was 8.8e-39, and 3.0 over the largest fp32, rounded, was 8.8e-39 as well.

The signs of the zeros are part of the answers (compared bit for bit)."""
import numpy as np
import pytest

import nbxtensor as nt

TINY = np.finfo(np.float32).tiny                                 # the smallest normal fp32, 1.18e-38
SIZES = [0.0, 1e-45, 8.816208e-39, np.nextafter(TINY, np.float32(0)), TINY, 1e-30, 0.5, 1.0, 1.5, 2.5, 8388609.0]
VALUES = np.array([s for size in SIZES for s in (size, -size)], np.float32)
LARGEST = np.finfo(np.float32).max

ONE = {"floor": np.floor, "ceil": np.ceil, "trunc": np.trunc, "round": np.rint}


def _card(values, strided):
    """`values` on the card, as one run of memory or as every other element of one."""
    if not strided:
        return nt.Tensor.from_numpy(values, device=0)
    return nt.Tensor.from_numpy(np.stack([values, values + 7], axis=1), device=0)[:, 0]


def _same_bits(ours, want, label=""):
    got, want = np.ascontiguousarray(ours.numpy()), np.ascontiguousarray(np.asarray(want, np.float32))
    np.testing.assert_array_equal(got, want, err_msg=label)
    np.testing.assert_array_equal(np.signbit(got), np.signbit(want), err_msg=f"{label}: the sign of a zero")


def _quotient_and_rest(values, divisor):
    """floor_divide and remainder in fp64, where every one of these operands and its fmod is exact."""
    x, y = values.astype(np.float64), float(divisor)
    rest = np.fmod(x, y)
    other_side = (rest != 0) & (np.signbit(rest) != np.signbit(y))
    quotient = np.rint((x - rest) / y) - other_side
    quotient = np.where(quotient == 0, np.copysign(0.0, x / y), quotient)
    return quotient, np.where(other_side, rest + y, rest)


@pytest.mark.parametrize("strided", [False, True])
@pytest.mark.parametrize("name", sorted(ONE))
def test_a_subnormal_is_rounded_to_a_whole_number(name, strided):
    _same_bits(getattr(nt, name)(_card(VALUES, strided)), ONE[name](VALUES), name)


@pytest.mark.parametrize("beside", ["number", "tensor", "strided"])
@pytest.mark.parametrize("divisor", [1.0, -1.0, 3.0, -3.0, LARGEST, -LARGEST])
def test_a_quotient_and_a_remainder_of_a_subnormal(divisor, beside):
    x = _card(VALUES, beside == "strided")
    y = float(divisor) if beside == "number" else _card(np.full_like(VALUES, divisor), beside == "strided")
    quotient, rest = _quotient_and_rest(VALUES, divisor)
    _same_bits(nt.floor_divide(x, y), quotient, f"floor_divide by {divisor}")
    _same_bits(nt.remainder(x, y), rest, f"remainder by {divisor}")


@pytest.mark.parametrize("beside", ["number", "tensor"])
@pytest.mark.parametrize("divisor", [1.0, -1.0, LARGEST, -LARGEST])
def test_a_quotient_toward_zero_that_is_a_subnormal(divisor, beside):
    """3.0 over the largest fp32 is 8.8e-39, and the largest over itself is one: the inverse of that divisor is itself a
    subnormal."""
    values = np.array([3.0, -3.0, 1.0, 8.816208e-39, -8.816208e-39, LARGEST, -LARGEST], np.float32)
    y = float(divisor) if beside == "number" else _card(np.full_like(values, divisor), False)
    _same_bits(nt.div(_card(values, False), y, rounding_mode="trunc"),
               np.trunc((values.astype(np.float64) / float(divisor)).astype(np.float32)), f"by {divisor}")
