"""`nbxtensor.host_ops`: ATen operations on the host, at the width of their arrays."""
import math

import numpy as np
import pytest

from nbxtensor import host_ops

E = host_ops.evaluate


def test_a_rotary_table_is_the_fp64_one():
    d, theta = 56, 256.0
    t = E("aten::arange", (0, d, 2), {"dtype": "float64"})
    freqs = E("aten::reciprocal", (E("aten::pow", (theta, E("aten::div", (t, d)))),))
    angles = E("aten::mul", (E("unsqueeze", (E("arange", (512,), {"dtype": "float64"}), 1)), freqs))
    assert angles.dtype == np.float64 and angles.shape == (512, 28)
    for i, j in ((511, 27), (37, 5), (1, 0)):
        assert angles[i, j] == pytest.approx(i / math.pow(theta, 2 * j / d), rel=4e-16)
    out = E("aten::_to_copy", (angles,), {"dtype": "float32"})
    assert out.dtype == np.float32


def test_a_number_takes_the_dtype_of_the_array_beside_it():
    x = np.arange(4, dtype=np.float32)
    assert E("aten::mul", (x, 0.1)).dtype == np.float32
    assert E("aten::add", (x.astype(np.float64), 0.1)).dtype == np.float64
    assert E("aten::mul", (x, x.astype(np.float64))).dtype == np.float64


@pytest.mark.parametrize("args,kwargs,want", [((5,), {}, [0, 1, 2, 3, 4]), ((2, 9, 3), {}, [2, 5, 8]), ((3, 0, -1), {}, [3, 2, 1]),
                                              ((0, 1, 0.25), {"dtype": "float64"}, [0, .25, .5, .75]), ((4, 4), {}, [])])
def test_arange_is_atens(args, kwargs, want):
    out = E("aten::arange", args, kwargs)
    assert out.tolist() == want and out.dtype == np.dtype(kwargs.get("dtype", "int64"))


def test_the_layout_operations():
    x = np.arange(12.0).reshape(3, 4)
    assert np.array_equal(E("aten::slice", (x, 1, 0, 2 ** 62)), x)
    assert E("aten::slice", (x, 1, 1, 4, 2)).tolist() == [[1, 3], [5, 7], [9, 11]]
    assert E("aten::unsqueeze", (x, -1)).shape == (3, 4, 1)
    assert E("aten::expand", (E("unsqueeze", (x, 0)), [5, -1, -1])).shape == (5, 3, 4)
    assert E("aten::view", (x, [2, -1])).shape == (2, 6)
    assert E("aten::flatten", (np.zeros((2, 3, 4, 5)), 1, 2)).shape == (2, 12, 5)
    assert E("aten::cat", ([x, x], 1)).shape == (3, 8)
    assert E("aten::add.Tensor", (x, x), {"alpha": 2})[1, 1] == 15


def test_what_it_does_not_compute_is_refused_by_name():
    assert not host_ops.supports("aten::matmul") and host_ops.supports("aten::sin")
    assert {"arange", "sin", "cat"} <= host_ops.operations()
    with pytest.raises(NotImplementedError, match="aten::matmul"):
        E("aten::matmul", (np.eye(2), np.eye(2)))
    with pytest.raises(TypeError, match="int64"):
        E("aten::div", (np.arange(3), 2))
