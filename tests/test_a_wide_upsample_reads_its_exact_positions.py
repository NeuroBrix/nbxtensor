"""The bilinear upsampling of a long axis reads each position where it is, past 2**31 too.

Output entry o reads the input at (o * step + start) / den, a fraction of whole numbers: on an axis of some 33 000
entries o * step passes 2**31, and a given scale makes a denominator of up to 60 bits. What these tests would do if the
code were wrong: positions formed in 32 bits wrap, and the far end of the axis reads the input's first entry (red)."""
from fractions import Fraction

import numpy as np
import pytest

import nbxtensor
from nbxtensor._impl.ops import linalg_wrappers as W

#: (input length, output length, align_corners, scale): the largest o * step is just under 2**31, just over, then past it
CASES = {"just under": (32767, 32768, False, None), "just over": (32771, 32768, False, None),
         "past": (30001, 40000, False, None), "past, corners": (50001, 60000, True, None),
         "a scale of 60 bits": (30001, 37038, False, 1.2345678912345)}


def _positions(size, out_size, corners, scale):
    """The exact position of every output entry, a Fraction clamped to the input."""
    if corners:
        at = (Fraction(o * (size - 1), out_size - 1) for o in range(out_size))
    else:
        step = Fraction(size, out_size) if scale is None else 1 / Fraction(scale)
        at = ((o + Fraction(1, 2)) * step - Fraction(1, 2) for o in range(out_size))
    return [min(max(p, Fraction(0)), Fraction(size - 1)) for p in at]


def test_the_cases_stand_on_both_sides_of_32_bits():
    far = {name: (case[1] - 1) * W._source_steps(*case)[0] for name, case in CASES.items()}
    assert 2 ** 31 - 2 ** 18 < far["just under"] < 2 ** 31 < far["just over"] < 2 ** 31 + 2 ** 18
    assert min(far["past"], far["past, corners"]) > 2 ** 31 and far["a scale of 60 bits"] > 2 ** 50


@pytest.mark.parametrize("name", CASES)
def test_the_steps_are_the_exact_fraction_within_64_bits(name):
    size, out_size, corners, scale = CASES[name]
    step, start, den, last = W._source_steps(size, out_size, corners, scale)
    assert all(type(v) is int for v in (step, start, den, last))
    assert (out_size - 1) * step + abs(start) < 2 ** 63 and last < 2 ** 63 and last == (size - 1) * den
    for o, want in enumerate(_positions(size, out_size, corners, scale)):
        got = Fraction(min(max(o * step + start, 0), last), den)
        # a given scale is inverted in float64: half a last place of the step, 2**-54, over the axis's 2**16 entries
        assert got == want if scale is None else abs(got - want) <= Fraction(1, 2 ** 38)


@pytest.mark.usefixtures("needs_device")
@pytest.mark.parametrize("axis", ["rows", "columns"])
@pytest.mark.parametrize("name", CASES)
def test_a_long_axis_is_read_at_its_exact_positions(name, axis):
    size, out_size, corners, scale = CASES[name]
    held = np.random.default_rng(3).uniform(-1.0, 1.0, size).astype(np.float32)
    at = _positions(size, out_size, corners, scale)
    low = np.array([p.numerator // p.denominator for p in at])
    part = np.array([float(p - int(i)) for p, i in zip(at, low)])
    high = np.minimum(low + 1, size - 1)
    want = held.astype(np.float64)[low] * (1.0 - part) + held.astype(np.float64)[high] * part
    shape, out = ((1, 1, size, 1), (out_size, 1)) if axis == "rows" else ((1, 1, 1, size), (1, out_size))
    scales = (scale, None) if axis == "rows" else (None, scale)
    x = nbxtensor.Tensor.from_numpy(held.reshape(shape), device=0)
    got = W.upsample_bilinear2d_wrapper(x, out, corners, *scales).numpy()
    assert got.shape == (1, 1, *out)
    worst = np.abs(got.reshape(-1).astype(np.float64) - want)
    assert worst.max() <= 2.0 ** -21, (int(worst.argmax()), float(worst.max()))
