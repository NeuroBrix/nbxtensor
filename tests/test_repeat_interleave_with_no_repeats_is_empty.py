"""`repeat_interleave` with an empty `repeats` returns an empty tensor, as torch does.

The wrapper read its output length from the last running sum of the repeats. With no repeats there is no last sum:
before the bounds check on `select` it read past the buffer, and with that check it raised IndexError. Torch answers
an empty index tensor, and an input with nothing along the axis stays empty."""
import numpy as np

from nbxtensor.dtype.nbx_dtype import DType
from nbxtensor.ops import shape_wrappers as S
from nbxtensor.tensor import Tensor


def test_no_repeats_give_an_empty_index_tensor_of_the_repeats_dtype():
    repeats = Tensor.from_numpy(np.array([], dtype=np.int64))
    out = S.repeat_interleave_tensor_wrapper(repeats)
    assert tuple(out.shape) == (0,)
    assert out.nbx_dtype == DType.int64


def test_an_empty_input_with_no_repeats_stays_empty_along_its_axis():
    x = Tensor.from_numpy(np.zeros((0, 3), dtype=np.float32))
    repeats = Tensor.from_numpy(np.array([], dtype=np.int64))
    out = S.repeat_interleave_self_tensor_wrapper(x, repeats, dim=0)
    assert tuple(out.shape) == (0, 3)


def test_repeats_still_give_each_index_its_count():
    repeats = Tensor.from_numpy(np.array([2, 3, 1], dtype=np.int64))
    out = S.repeat_interleave_tensor_wrapper(repeats)
    assert out.to_cpu().numpy().ravel().tolist() == [0, 0, 1, 1, 1, 2]


def test_the_running_sum_of_an_empty_tensor_is_empty():
    """The source of the first failure: the running sum divided its element count by an empty axis's length."""
    from nbxtensor.ops import reduction_wrappers as R
    for shape, dim in (((0,), 0), ((2, 0), 1), ((0, 4), 1)):
        out = R.cumsum_wrapper(Tensor.from_numpy(np.zeros(shape, dtype=np.float32)), dim)
        assert tuple(out.shape) == shape
