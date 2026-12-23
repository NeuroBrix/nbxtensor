"""`prelu`: the input where positive, a learnt slope times it elsewhere, one slope a channel or one for all; and the graph's
`_prelu_kernel`, whose slopes are already spread. Against numpy, which computes the same product at the same width."""
import numpy as np
import pytest

import nbxtensor as nt
import nbxtensor.nn.functional as F
from nbxtensor.tuning import resolve_op

WIDTHS = {"float32": np.float32, "float16": np.float16}


def _drawn(shape, dtype=np.float32):
    return np.random.default_rng(sum(shape)).normal(0, 3, shape).astype(dtype)


def _expected(x, slopes):
    return np.where(x > 0, x, slopes * x)


@pytest.mark.parametrize("dtype", sorted(WIDTHS))
@pytest.mark.parametrize("shape", [(2, 5, 7, 3), (1, 32, 9, 11), (3, 4), (2, 6, 5), (2, 3, 2, 3, 4)])
def test_each_channel_has_its_slope(shape, dtype):
    x, slopes = _drawn(shape, WIDTHS[dtype]), _drawn((shape[1],), WIDTHS[dtype])
    spread = slopes.reshape(-1, *[1] * (len(shape) - 2))
    for got in (F.prelu(nt.tensor(x), nt.tensor(slopes)), resolve_op("_prelu_kernel")(nt.tensor(x), nt.tensor(spread[None]))):
        assert np.array_equal(got.numpy(), _expected(x, spread)) and got.dtype == nt.tensor(x).dtype


@pytest.mark.parametrize("shape", [(7,), (2, 5, 4), (1, 1, 6)])
def test_one_slope_serves_every_element(shape):
    x = _drawn(shape)
    assert np.array_equal(F.prelu(nt.tensor(x), nt.tensor(np.array([0.25], np.float32))).numpy(),
                          _expected(x, np.float32(0.25)))


@pytest.mark.parametrize("spread", [(1, 3, 1, 1), (3, 4, 1), (2, 1, 1, 5), (1, 3, 1, 5), (2, 1, 4, 1), (2, 3, 4, 5), (5,), (1,), ()])
def test_slopes_spread_over_any_axes_are_read_where_they_belong(spread):
    x, slopes = _drawn((2, 3, 4, 5)), _drawn(spread + (1,)).reshape(spread)
    assert np.array_equal(resolve_op("_prelu_kernel")(nt.tensor(x), nt.tensor(slopes)).numpy(), _expected(x, slopes))


def test_the_edges_are_atens():
    x = np.array([[0.0, -0.0, np.inf, -np.inf, np.nan, -1e-45]], np.float32).T
    got = F.prelu(nt.tensor(x), nt.tensor(np.array([-2.0], np.float32))).numpy()
    assert np.signbit(got[:2, 0]).tolist() == [True, False], "0 is not positive: it is multiplied, and takes the slope's sign"
    assert np.array_equal(got[:5], np.array([[0.0, 0.0, np.inf, np.inf, np.nan]], np.float32).T, equal_nan=True)


def test_a_permuted_input_and_an_empty_one():
    x, slopes = _drawn((2, 4, 5, 3)), _drawn((3,))
    turned = nt.tensor(x).permute(0, 3, 1, 2)
    assert np.array_equal(F.prelu(turned, nt.tensor(slopes)).numpy(),
                          _expected(x.transpose(0, 3, 1, 2), slopes[:, None, None]))
    assert tuple(F.prelu(nt.tensor(np.zeros((0, 3, 2), np.float32)), nt.tensor(slopes)).shape) == (0, 3, 2)


def test_slopes_that_fit_no_channel_or_of_another_type_are_refused():
    x = nt.tensor(_drawn((2, 3, 4)))
    for slopes, why in ((np.ones(4, np.float32), "3 channels"), (np.ones((3, 1), np.float32), "3 channels"),
                        (np.ones(3, np.float16), "one type")):
        with pytest.raises(ValueError, match=why):
            F.prelu(x, nt.tensor(slopes))
