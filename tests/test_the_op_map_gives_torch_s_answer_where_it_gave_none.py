"""Op map entries that answered something other than torch's answer, found by the torch-named doors (SEP-c lot 4) and
fixed at their source: `tensor_split` returned its input unsplit, `atleast_1d` / `atleast_2d` returned their input
unchanged, `angle` of a real tensor answered 0 for negative entries, `repeat_interleave` with an int count raised, and
`interpolate` in nearest mode with a scale factor raised, and `bernoulli` of a probability tensor raised. The expected values are torch's (its documented rules,
computed here with NumPy)."""
import math

import numpy as np
import pytest

import nbxtensor as nt
from nbxtensor._impl.ops.dispatch import dispatch


def host(t):
    return t.numpy()


def test_tensor_split_cuts_into_near_equal_parts_or_at_indices():
    x = nt.tensor(np.arange(14, dtype=np.float32).reshape(2, 7))
    parts = dispatch("tensor_split")(x, 3, 1)
    assert [p.shape for p in parts] == [(2, 3), (2, 2), (2, 2)]
    assert np.array_equal(np.concatenate([host(p) for p in parts], 1), host(x))
    parts = dispatch("tensor_split")(x, [1, 4], 1)
    assert [p.shape[1] for p in parts] == [1, 3, 3]
    assert host(parts[1]).tolist() == [[1.0, 2.0, 3.0], [8.0, 9.0, 10.0]]


def test_atleast_adds_the_missing_axes():
    s = dispatch("sum")(nt.tensor(np.ones(3, np.float32)))
    assert s.ndim == 0 and dispatch("atleast_1d")(s).shape == (1,)
    assert dispatch("atleast_2d")(s).shape == (1, 1)
    v = nt.tensor(np.arange(3, dtype=np.float32))
    assert dispatch("atleast_2d")(v).shape == (1, 3)
    m = nt.tensor(np.zeros((2, 2), np.float32))
    a, b = dispatch("atleast_2d")(v, m)
    assert a.shape == (1, 3) and b.shape == (2, 2)


def test_angle_of_a_real_tensor_is_pi_where_negative():
    x = nt.tensor(np.array([-2.0, 0.0, 3.0, -0.5, np.nan], np.float32))
    got = host(dispatch("angle")(x))
    want = np.array([math.pi, 0.0, 0.0, math.pi, np.nan], np.float32)
    assert np.array_equal(got, want, equal_nan=True)


def test_repeat_interleave_with_an_int_count():
    a = np.arange(6, dtype=np.float32).reshape(3, 2)
    got = host(dispatch("repeat_interleave")(nt.tensor(a), 2, 0))
    assert np.array_equal(got, np.repeat(a, 2, axis=0))


@pytest.mark.parametrize("scale", [2, (2, 3)])
def test_interpolate_nearest_by_a_scale_factor(scale):
    a = np.arange(18, dtype=np.float32).reshape(1, 2, 3, 3)
    got = host(dispatch("interpolate")(nt.tensor(a), None, scale, "nearest"))
    sh, sw = (scale, scale) if isinstance(scale, int) else scale
    assert np.array_equal(got, np.repeat(np.repeat(a, sh, axis=2), sw, axis=3))


def test_bernoulli_of_certain_probabilities():
    p = np.array([[0.0, 1.0, 1.0], [1.0, 0.0, 0.0]], np.float32)
    assert np.array_equal(host(dispatch("bernoulli")(nt.tensor(p))), p)
