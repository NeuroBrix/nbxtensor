"""`round` of a whole number is that number, and a running sum and a range of int64 values are exact past 2 ** 24.

Before: the half-to-even test of `round` read floor(x + 0.5), which float32 itself rounds up for an odd whole number
past 2 ** 23 (8 388 609 gave 8 388 610); `cumsum` stored its partial sums in float32 whatever the elements; `arange` handed its whole bounds to the kernel as float32."""
import numpy as np
import pytest

pytest.importorskip("triton")

import nbxtensor as nt  # noqa: E402

pytestmark = pytest.mark.usefixtures("needs_device")


def test_round_is_half_to_even_and_leaves_a_whole_number():
    rng = np.random.default_rng(3838)
    x = np.concatenate([np.array([8388609, 8388611, -8388609, 16777215, 0.5, 1.5, 2.5, -0.5, -1.5, 0.49999997, 0.0, -0.0,
                                  np.inf, -np.inf, np.nan], np.float32),
                        rng.integers(2 ** 22, 2 ** 24, 4000).astype(np.float32), rng.uniform(-100, 100, 4000).astype(np.float32)])
    got, want = nt.round(nt.tensor(x)).numpy(), np.rint(x)
    assert np.array_equal(got, want, equal_nan=True), x[(got != want) & ~np.isnan(want)][:5]


def test_a_running_sum_of_whole_numbers_is_exact():
    x = np.full(9001, 2 ** 22 + 1, np.int64)
    assert np.array_equal(nt.cumsum(nt.tensor(x), 0).numpy(), np.cumsum(x))
    y = np.random.default_rng(1).integers(0, 2 ** 20, (3, 5000))
    assert np.array_equal(nt.cumsum(nt.tensor(y), 1).numpy(), np.cumsum(y, 1))


@pytest.mark.parametrize("bounds", [(2 ** 24 - 3, 2 ** 24 + 900, 1), (2 ** 40 + 1, 2 ** 40 + 4001, 7), (5, -2 ** 33, -(2 ** 24 + 1)), (3, 3, 1)])
def test_a_range_of_whole_numbers_is_exact(bounds):
    assert np.array_equal(nt.arange(*bounds).numpy(), np.arange(*bounds))
