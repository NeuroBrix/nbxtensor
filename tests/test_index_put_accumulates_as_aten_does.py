"""index_put with `accumulate` adds every value to the cell its index names, repeated and negative indices included, in
every dtype, as ATen does.

Before: an int64 accumulate (a boolean and a uint8 pass through it) launched an atomic Metal does not have, and its
compiler stopped; an int8 or an int16 asked for an atomic no device has; a boolean mask with one value WROTE the value
over the cells instead of adding it."""
import numpy as np
import pytest

pytest.importorskip("triton")

from nbxtensor._impl.ops import index_wrappers as IX  # noqa: E402
from nbxtensor.tensor import Tensor  # noqa: E402

pytestmark = pytest.mark.usefixtures("needs_device")
DTYPES = ("bool", "uint8", "int8", "int16", "int32", "int64", "float16", "float32")
ROW, GRID = np.array([1, 1, -1, 0, -4, 1]), np.array([[1, -1], [1, 3]], np.int32)
MASK = np.array([True, False, True, True])
#: name -> (index into the 4 rows, shape of the values): 5 columns
CASES = {"repeated and negative rows": (ROW, (6, 5)), "one value for all": (ROW, (1,)),
         "a value per column": (ROW, (5,)), "a grid of int32 rows": (GRID, (2, 2, 5)), "no row": (ROW[:0], (0, 5)),
         "a mask": (MASK, (3, 5)), "a mask and one value": (MASK, (1,))}


def _values(rng, dtype, shape):
    """The whole range of an integer, so that a sum wraps around as ATen's; -9 to 8, exact in a float16, for a float."""
    if dtype == "bool":
        return rng.integers(0, 2, shape).astype(bool)
    if dtype.startswith("float"):
        return rng.integers(-9, 9, shape).astype(dtype)
    held = np.iinfo(dtype)
    return rng.integers(held.min, held.max, shape, dtype=dtype, endpoint=True)


def _index_put_accumulate_np(x, index, values):
    want = x.copy()
    if index.dtype == bool:
        bval = np.broadcast_to(values, want[index].shape)
        if x.dtype == bool:
            want[index] = want[index] | bval
        else:
            want[index] = want[index] + bval
        return want
    idx = index.astype(np.int64)
    bval = np.broadcast_to(values, (*idx.shape, x.shape[1]))
    if x.dtype == bool:
        np.logical_or.at(want, idx, bval)
    else:
        np.add.at(want, idx, bval)
    return want


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("case", CASES)
def test_an_accumulate_gives_aten_s_sum(case, dtype):
    index, shape = CASES[case]
    rng = np.random.default_rng(4045)
    x, values = _values(rng, dtype, (4, 5)), _values(rng, dtype, shape)
    want = _index_put_accumulate_np(x, index, values)
    held = Tensor.from_numpy(x)
    got = IX.index_put_wrapper(held, [Tensor.from_numpy(index)], Tensor.from_numpy(values), True).numpy()
    assert got.dtype == want.dtype and np.array_equal(got, want)
    assert np.array_equal(held.numpy(), x), "the tensor accumulated into keeps its own values"
