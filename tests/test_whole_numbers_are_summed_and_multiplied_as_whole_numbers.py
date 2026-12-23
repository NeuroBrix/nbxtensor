"""`sum`, `prod` and `index_add` of whole numbers are carried in int64, as torch's.

Before: the three kernels loaded every element as float32, so a total past 2 ** 24 was a rounded one under an int64
name. The key of a sum says what it is carried in: its output is int64 where the input is whole, fp32 where it is not."""
import numpy as np
import pytest

pytest.importorskip("triton")

import nbxtensor as nt  # noqa: E402
from nbxtensor.dtype.nbx_dtype import DType  # noqa: E402
from nbxtensor.ops import launch_keys as LK  # noqa: E402

card = pytest.mark.usefixtures("needs_device")
WIDE = {"int64": (2 ** 24, 2 ** 40), "int32": (2 ** 24, 2 ** 30), "uint8": (0, 256)}


def _numbers(dtype, shape):
    return (np.random.default_rng(3849).integers(*WIDE[dtype], shape) | 1).astype(dtype)


@pytest.mark.parametrize("dtype, carried", [(DType.int64, "int64"), (DType.int32, "int64"), (DType.uint8, "int64"),
                                            (DType.bfloat16, "fp32"), (DType.float32, "fp32")])
def test_the_key_of_a_sum_says_what_it_is_carried_in(dtype, carried):
    (_, key), = LK.row_reduce_launches("sum", 8, 512, dtype)
    assert key[-1] == carried


def test_a_mean_is_carried_in_fp32():
    (_, key), = LK.row_reduce_launches("mean", 8, 512, DType.float32)
    assert key[-1] == "fp32"


@card
@pytest.mark.parametrize("dtype", list(WIDE))
@pytest.mark.parametrize("dim", [None, 0, 1, (0, 1)])
def test_a_sum_of_whole_numbers_is_exact(dtype, dim):
    x = _numbers(dtype, (37, 9001))
    got = nt.sum(nt.tensor(x), dim).numpy()
    assert got.dtype == np.int64 and np.array_equal(got, x.astype(np.int64).sum(dim))


@card
@pytest.mark.parametrize("dim", [None, 0, 1])
def test_a_product_of_whole_numbers_is_exact(dim):
    x = np.random.default_rng(3849).integers(1, 4, (5, 7)) * 2 + 1          # odd: 2 ** 24 is passed and no bit is spare
    got = nt.prod(nt.tensor(x[:3] if dim is None else x), dim).numpy()
    assert np.array_equal(got, np.prod(x[:3] if dim is None else x, axis=dim))


@card
@pytest.mark.parametrize("dtype", ["int64", "int32"])
@pytest.mark.parametrize("alpha", [1, -3])
def test_index_add_of_whole_numbers_is_exact(dtype, alpha):
    x, source, index = _numbers(dtype, (6, 700)), _numbers(dtype, (4, 700))[::-1] // 8, np.array([4, 0, 4, 2])
    want = x.copy()
    np.add.at(want, index, (alpha * source).astype(dtype))
    got = nt.index_add(nt.tensor(x), 0, nt.tensor(index), nt.tensor(source.copy()), alpha=alpha).numpy()
    assert np.array_equal(got, want)


@card
def test_index_add_of_whole_numbers_refuses_a_fractional_alpha():
    x = nt.tensor(np.arange(6))
    with pytest.raises(TypeError, match="alpha 0.5 is not a whole number"):
        nt.index_add(x, 0, nt.tensor(np.array([1])), nt.tensor(np.array([3])), alpha=0.5)
