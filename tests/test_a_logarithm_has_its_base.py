"""`log2` and `log10` against float64: every magnitude fp32 holds, the edges ATen defines, the type each input is read
at, and a permuted input's own layout."""
import numpy as np
import pytest

import nbxtensor as nt

BASES = {"log2": np.log2, "log10": np.log10}


@pytest.fixture(params=sorted(BASES))
def base(request):
    return getattr(nt, request.param), BASES[request.param]


def test_every_normal_magnitude_is_within_four_units_of_the_last_place(base):
    """Near 1 the answer goes to 0 and is held to the unit of 0.25."""
    ours, exact = base
    values = np.concatenate([np.logspace(-37, 38, 4001), 10.0 ** np.arange(-37, 39), 2.0 ** np.arange(-126, 128)])
    values = values.astype(np.float32)
    got, want = ours(nt.tensor(values)).numpy(), exact(values.astype(np.float64))
    assert got.dtype == np.float32
    unit = np.spacing(np.maximum(np.abs(want), 0.25).astype(np.float32))
    assert (np.abs(got - want) / unit).max() <= 4


def test_the_edges_are_atens(base):
    ours, _ = base
    got = ours(nt.tensor(np.array([0.0, -1.0, np.inf, np.nan, 1.0], np.float32))).numpy()
    assert np.array_equal(got, np.array([-np.inf, np.nan, np.inf, np.nan, 0.0], np.float32), equal_nan=True)


@pytest.mark.parametrize("dtype, read_at", [("int64", "float32"), ("int32", "float32"), ("float16", "float16"),
                                            ("bfloat16", "bfloat16")])
def test_a_whole_number_is_read_at_the_default_float_and_a_half_keeps_its_type(base, dtype, read_at):
    ours, exact = base
    values = np.array([1, 2, 10, 64, 1000], np.float32)
    got = ours(nt.tensor(values).to(dtype))
    assert got.dtype == nt.tensor(values).to(read_at).dtype
    np.testing.assert_allclose(got.to("float32").numpy(), exact(values), rtol=2.0 ** -7 if "16" in read_at else 1e-6)


def test_a_permuted_input_keeps_its_own_layout(base):
    ours, exact = base
    values = np.arange(1, 25, dtype=np.float32).reshape(2, 3, 4)
    turned = nt.tensor(values).permute(2, 0, 1)
    got = ours(turned)
    assert tuple(got.stride()) == tuple(turned.stride())
    np.testing.assert_allclose(got.numpy(), exact(values.transpose(2, 0, 1)), rtol=1e-6, atol=1e-6)
