"""A non-commutative op given a Python scalar or a 0-d tensor FIRST answers what numpy answers: the scalar keeps its
side. The binary preparation moves a scalar to the second slot, which serves commutative ops only; `2.5 - t` was
computed as `t - 2.5`, `2.5 % t` as `t % 2.5`, and an ordered comparison `2.5 < t` as `t < 2.5`.

Run: python -m pytest tests/test_a_scalar_first_operand_keeps_its_side.py   (a GPU device)
"""

import numpy as np
import pytest

import nbxtensor as nt
from nbxtensor import device as D
from nbxtensor.tensor import Tensor

pytestmark = pytest.mark.skipif(not D.available(), reason="a device runs the element-wise kernels")

_F = nt.functional
_X = np.array([[1.5, -2.0, 3.25, 0.0], [4.0, 0.5, -1.0, 2.5]], np.float32)
_XI = np.array([[3, -7, 5, 4], [9, 2, -4, 6]], np.int32)   # no zero: a remainder by zero is not the question here

_OPS = {
    "sub": np.subtract,
    "div": np.divide,
    "remainder": np.remainder,
    "lt": np.less,
    "le": np.less_equal,
    "gt": np.greater,
    "ge": np.greater_equal,
}


def _up(a):
    return Tensor.from_numpy(np.asarray(a)).to_device(D.current())


def _first_operands(scalar, dtype):
    return {"python scalar": (scalar, scalar),
            "0-d tensor": (_up(np.array(scalar, dtype)), np.array(scalar, dtype))}


@pytest.mark.parametrize("first", ["python scalar", "0-d tensor"])
@pytest.mark.parametrize("name", sorted(_OPS))
def test_a_float_scalar_first_keeps_its_side(name, first):
    ours, theirs = _first_operands(2.5, np.float32)[first]
    got = getattr(_F, name)(ours, _up(_X)).to_host().numpy()
    want = _OPS[name](theirs, _X)
    np.testing.assert_allclose(got.astype(np.float64), np.asarray(want, np.float64), rtol=1e-6, atol=1e-6)


@pytest.mark.parametrize("first", ["python scalar", "0-d tensor"])
@pytest.mark.parametrize("name", ["sub", "remainder", "lt", "le", "gt", "ge"])
def test_an_integer_scalar_first_keeps_its_side_on_an_integer_tensor(name, first):
    ours, theirs = _first_operands(4, np.int32)[first]
    got = getattr(_F, name)(ours, _up(_XI)).to_host().numpy()
    want = _OPS[name](theirs, _XI)
    np.testing.assert_array_equal(got, want)


@pytest.mark.parametrize("name", ["lt", "le", "gt", "ge"])
def test_a_float_scalar_first_compares_an_integer_tensor_in_floats(name):
    # 2.5 is not truncated to 2 on its way to an integer tensor: `2.5 < 2` and `2 < 2` differ
    got = getattr(_F, name)(2.5, _up(np.array([2, 3, -1], np.int32))).to_host().numpy()
    np.testing.assert_array_equal(got, _OPS[name](2.5, np.array([2, 3, -1], np.int32)))


def test_the_tensor_operator_with_a_0d_tensor_first_subtracts_in_order():
    got = (_up(np.array(2.5, np.float32)) - _up(_X)).to_host().numpy()
    np.testing.assert_allclose(got, 2.5 - _X, rtol=1e-6)


def test_a_sub_with_alpha_and_a_scalar_first_scales_the_second_operand():
    got = _F.sub(2.5, _up(_X), alpha=2.0).to_host().numpy()
    np.testing.assert_allclose(got, 2.5 - 2.0 * _X, rtol=1e-6)


@pytest.mark.parametrize("name", ["sub", "remainder", "div"])
def test_a_float_scalar_first_on_an_integer_tensor_is_spread_at_the_result_dtype(name):
    # the spread operand is not filled at the integer tensor's dtype: 2.5 would become 2
    got = getattr(_F, name)(2.5, _up(_XI)).to_host().numpy()
    np.testing.assert_allclose(got, _OPS[name](np.float32(2.5), _XI.astype(np.float32)), rtol=1e-6)
