"""`nbxtensor.functional.bucketize` answers as NumPy's `searchsorted` (which ATen's `bucketize` is) on every dtype the
library holds, any input shape, both `right` values, an empty boundary vector, entries below, above and equal to a
boundary, and NaN (which sorts after every boundary); a boundary that is not one vector is refused by name.

What this test would catch: NaN given index 0 (no comparison with NaN is true, so a plain count misses it), a 2-D
boundary tensor read as its first axis, a wrong `right` comparison, a shape or dtype of the answer that is not
ATen's, a mixed int/float comparison that truncates.
"""
import numpy as np
import pytest

import nbxtensor.functional as F
from nbxtensor.tensor import Tensor

SIDES = {False: "left", True: "right"}
INTS = [np.int8, np.int16, np.int32, np.int64, np.uint8]
FLOATS = [np.float16, np.float32]


def _ask(x, b, right, out_int32=False):
    return F.bucketize(Tensor.from_numpy(x), Tensor.from_numpy(b), right=right, out_int32=out_int32).numpy()


@pytest.mark.parametrize("right", [False, True])
@pytest.mark.parametrize("dtype", INTS + FLOATS)
def test_every_dtype_and_shape_answers_as_searchsorted(needs_device, dtype, right):
    rng = np.random.default_rng(7)
    b = np.array([2, 5, 5, 9, 20], dtype=dtype)                  # a repeated boundary: right decides the side
    for shape in [(7,), (3, 4), (2, 3, 5), (1, 1, 1, 6)]:
        x = rng.integers(0, 25, size=shape).astype(dtype)
        x.flat[:5] = b                                             # entries equal to each boundary
        got = _ask(x, b, right)
        assert got.dtype == np.int64 and got.shape == x.shape
        np.testing.assert_array_equal(got, np.searchsorted(b, x, side=SIDES[right]))


@pytest.mark.parametrize("right", [False, True])
@pytest.mark.parametrize("dtype", FLOATS)
def test_nan_sorts_after_every_boundary_and_the_ends_are_the_ends(needs_device, dtype, right):
    b = np.array([-1.5, 0.0, 2.25], dtype=dtype)
    x = np.array([np.nan, -np.inf, -2.0, -1.5, 0.0, 1.0, 2.25, 3.0, np.inf, np.nan], dtype=dtype)
    got = _ask(x, b, right)
    np.testing.assert_array_equal(got, np.searchsorted(b, x, side=SIDES[right]))
    assert got[0] == got[-1] == len(b)


@pytest.mark.parametrize("right", [False, True])
def test_an_empty_boundary_vector_answers_zeros_and_int32_is_asked_by_name(needs_device, right):
    x = np.array([[np.nan, -3.0], [0.0, 8.0]], dtype=np.float32)
    got = _ask(x, np.zeros((0,), np.float32), right)
    np.testing.assert_array_equal(got, np.zeros(x.shape, np.int64))
    got32 = _ask(x, np.array([0.0], np.float32), right, out_int32=True)
    assert got32.dtype == np.int32
    np.testing.assert_array_equal(got32, np.searchsorted(np.array([0.0], np.float32), x, side=SIDES[right]))


def test_float_entries_against_integer_boundaries_compare_after_promotion(needs_device):
    b = np.array([1, 3], dtype=np.int64)
    x = np.array([0.5, 1.0, 1.5, 2.999, 3.0, 3.5], dtype=np.float32)
    for right in (False, True):
        np.testing.assert_array_equal(_ask(x, b, right), np.searchsorted(b.astype(np.float32), x, side=SIDES[right]))


def test_boundaries_that_are_not_one_vector_are_refused_by_name(needs_device):
    x = np.arange(6, dtype=np.float32)
    with pytest.raises(ValueError, match=r"the boundaries must be one sorted vector \(1-D\); got shape \[2, 2\]"):
        _ask(x, np.array([[1, 2], [3, 4]], np.float32), False)
