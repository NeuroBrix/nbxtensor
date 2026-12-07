"""Two op-map answers torch gives otherwise, found by the functional names (#1924, 06:44): op `topk` of float32 values
returns the float32 values themselves (not rounded through float16: past 65504 they became inf, and values float16
cannot tell apart ranked by chance), and op `arange` with int bounds and step and no dtype is int64, as torch's."""
import numpy as np
import pytest

from nbxtensor.dtype.nbx_dtype import NBXDtype
from nbxtensor.ops.dispatch import dispatch
from nbxtensor.tensor import NBXTensor


def _topk(x, k, largest=True):
    v, i = dispatch("topk")(NBXTensor.from_numpy(x), k, -1, largest, True)
    return v.numpy(), i.numpy()


@pytest.mark.parametrize("n", [7, 300, 5000])           # one chunk, and the stage-2 merge
def test_float32_values_come_back_as_they_are(n):
    x = np.random.RandomState(n).randn(3, n).astype(np.float32)
    v, i = _topk(x, 5)
    assert v.dtype == np.float32
    assert np.array_equal(v, np.take_along_axis(x, i, -1))
    assert np.array_equal(v, -np.sort(-x, -1)[:, :5])


def test_float32_past_the_float16_range_stays_finite():
    x = np.array([[1e5, -3.0, 7e38 / 10, 2.0]], np.float32)
    v, i = _topk(x, 2)
    assert v.tolist() == [[np.float32(7e37), 1e5]] and i.tolist() == [[2, 0]]


def test_values_float16_cannot_tell_apart_are_ranked_by_their_float32_value():
    x = np.array([[1.0001, 1.0002, 1.0003, 0.5]], np.float32)   # one float16 value, three float32 values
    v, i = _topk(x, 3)
    assert i.tolist() == [[2, 1, 0]] and np.array_equal(v, x[:, [2, 1, 0]])


def test_smallest_too():
    x = np.random.RandomState(1).randn(2, 50).astype(np.float32)
    v, i = _topk(x, 4, largest=False)
    assert np.array_equal(v, np.sort(x, -1)[:, :4])


@pytest.mark.parametrize("args, dtype", [((5,), NBXDtype.int64), ((2, 11, 3), NBXDtype.int64),
                                         ((0, 5, 1.5), NBXDtype.float32), ((0.0, 3), NBXDtype.float32)])
def test_arange_takes_int64_only_when_every_bound_is_an_int(args, dtype):
    out = dispatch("arange")(*args)
    assert out.nbx_dtype == dtype
    assert np.array_equal(out.numpy(), np.arange(*args).astype(np.int64 if dtype == NBXDtype.int64 else np.float32))
