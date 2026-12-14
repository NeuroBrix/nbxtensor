"""An op of mixed dtypes answers in the dtype the promotion rule gives, read from the dtype the library hands out.

`nbxtensor.dtype.promotion` is the one source of an element-wise op's result dtype; the kernels receive operands
already at it. Two faces of one gap, each seen red on main:

- the dtype form: a Tensor reports `.dtype` as a Triton dtype (for the JIT), and the table's `canonical_name` refused
  it by name, so an integer division of two integer tensors of DIFFERENT widths (equal ones short-circuit) raised
  ("ZERO FALLBACK ... is not a dtype name"): `arange(17) * 70` (int64) floor-divided by a 0-d int32 tensor.
  `canonical_name` now reads a Triton dtype through its launch-key spelling (`autotune_keys`).
- the rule not asked: an integer tensor with a Python float kept the integer dtype (`arange(5) * 0.5` gave zeros),
  a true division of two integer tensors stayed integer, and exp / sin / cos / sigmoid / tanh of an integer tensor
  computed in the integers; a shift read a 0-d amount past its one element and never promoted. They now ask
  `scalar_result`, `zero_dim_result`, `binary_result` and `float_math_input`.

Compared with NumPy. A float a Python scalar promotes an integer array to is the default float, float32, on every
backend (the design's scalar rule as amended: the result never depends on the card)."""
import numpy as np
import pytest

from nbxtensor.dtype import itemsize as I
from nbxtensor.dtype.nbx_dtype import DType
from nbxtensor.dtype.promotion import zero_dim_result

tl = pytest.importorskip("triton.language")

# Every Triton dtype a Tensor's `.dtype` hands out, with the table name it stands for.
_TENSOR_SPELLINGS = [
    ("float16", "float16"), ("bfloat16", "bfloat16"), ("float32", "float32"), ("float64", "float64"),
    ("int8", "int8"), ("int16", "int16"), ("int32", "int32"), ("int64", "int64"), ("uint8", "uint8"),
    ("int1", "bool"),
]


@pytest.mark.parametrize("triton_name,table_name", _TENSOR_SPELLINGS)
def test_a_triton_dtype_reads_as_its_table_name(triton_name, table_name):
    assert I.canonical_name(getattr(tl, triton_name)) == table_name


def test_a_triton_dtype_has_the_width_and_kind_of_its_table_entry():
    assert I.itemsize(tl.int64) == 8 and I.kind(tl.int64) == "int"
    assert I.itemsize(tl.float16) == 2 and I.kind(tl.bfloat16) == "float"


def test_every_form_the_library_hands_out_names_the_same_dtype():
    for member in (DType.int32, DType.int64, DType.float16, DType.bool_):
        name = "bool" if member is DType.bool_ else member.name
        assert I.canonical_name(member) == I.canonical_name(name) == name


def test_a_triton_dtype_the_table_does_not_carry_is_refused_by_name():
    with pytest.raises(ValueError, match="launch-key dtype 'fp8e4nv'"):
        I.canonical_name(tl.float8e4nv)


@pytest.mark.parametrize("dtype,zero_dim,want", [
    ("int64", "int32", "int64"), ("int32", "int64", "int32"), ("uint8", "int64", "uint8"),
    ("float16", "float32", "float16"), ("bfloat16", "float64", "bfloat16"),
    ("int64", "float32", "float32"), ("int32", "float16", "float16"), ("bool", "int32", "int32"),
    ("float32", "complex64", "complex64"), ("float64", "complex64", "complex128"),
])
def test_a_zero_dim_operand_widens_nothing_within_its_kind(dtype, zero_dim, want):
    assert zero_dim_result(dtype, zero_dim) == want


def _t(a):
    from nbxtensor.tensor import Tensor
    return Tensor.from_numpy(np.ascontiguousarray(a))


@pytest.fixture
def scalar_float(needs_device):
    """The float dtype a Python float promotes an integer array to: the default float, float32, whatever the backend
    holds (no float64 fact is asked)."""
    return np.float32


def _operands(b_shape, order):
    """int64 [17] and an int32 0-d or [17] operand (no zero divisor), in the order asked."""
    wide = np.arange(17, dtype=np.int64) * 70 - 301
    narrow = np.array(9, dtype=np.int32) if b_shape == "0-d" else (np.arange(17, dtype=np.int32) % 5) + 3
    return (wide, narrow) if order == "int64 by int32" else (narrow, wide)


def _trunc_divide(a, b):
    return (np.sign(a) * np.sign(b) * (np.abs(a) // np.abs(b))).astype(np.result_type(a, b))


_DIVISIONS = {
    "floor_divide": (lambda F, x, y: F.floor_divide(x, y), np.floor_divide),
    "div_floor": (lambda F, x, y: F.div(x, y, rounding_mode="floor"), np.floor_divide),
    "div_trunc": (lambda F, x, y: F.div(x, y, rounding_mode="trunc"), _trunc_divide),
}


@pytest.mark.parametrize("op", sorted(_DIVISIONS))
@pytest.mark.parametrize("b_shape", ["0-d", "vector"])
@pytest.mark.parametrize("order", ["int64 by int32", "int32 by int64"])
def test_a_mixed_width_integer_division_answers_as_numpy(needs_device, op, b_shape, order):
    import nbxtensor.functional as F
    a, b = _operands(b_shape, order)
    run, ref = _DIVISIONS[op]
    got = run(F, _t(a), _t(b)).numpy()
    want = ref(a, b)
    assert got.dtype == want.dtype == np.int64
    assert np.array_equal(got, want)


@pytest.mark.parametrize("op", ["mul", "rmul", "add", "sub", "rsub", "pow"])
@pytest.mark.parametrize("layout", ["contiguous", "strided"])
def test_an_integer_tensor_with_a_python_float_answers_in_a_float(scalar_float, op, layout):
    import nbxtensor.functional as F
    a = np.arange(10, dtype=np.int64).reshape(2, 5)
    x = _t(a)
    if layout == "strided":
        a, x = a.T, x.transpose(0, 1)
    run, ref = {
        "mul": (lambda t: t * 0.5, lambda v: v * 0.5), "rmul": (lambda t: 0.5 * t, lambda v: 0.5 * v),
        "add": (lambda t: F.add(t, 0.5), lambda v: v + 0.5), "sub": (lambda t: F.sub(t, 0.5), lambda v: v - 0.5),
        "rsub": (lambda t: 1.5 - t, lambda v: 1.5 - v), "pow": (lambda t: F.pow(t, 0.5), lambda v: v ** 0.5),
    }[op]
    got = run(x).numpy()
    want = ref(a).astype(scalar_float)
    assert got.dtype == want.dtype
    np.testing.assert_allclose(got, want, rtol=1e-6)


def test_arange_times_a_half_is_the_float_halves(scalar_float):
    import nbxtensor.functional as F
    got = (F.arange(5) * 0.5).numpy()
    assert got.dtype == scalar_float and np.array_equal(got, np.arange(5) * 0.5)


def test_an_integer_tensor_with_a_zero_dim_float_tensor_answers_in_its_float(needs_device):
    a = np.arange(17, dtype=np.int64) * 70
    got = (_t(a) * _t(np.array(0.25, dtype=np.float32))).numpy()
    assert got.dtype == np.float32 and np.array_equal(got, a.astype(np.float32) * np.float32(0.25))


@pytest.mark.parametrize("b_shape", ["0-d", "vector"])
def test_a_true_division_of_integer_tensors_is_the_float_quotient(needs_device, b_shape):
    import nbxtensor.functional as F
    a = np.arange(17, dtype=np.int64) * 70
    b = _operands(b_shape, "int64 by int32")[1]
    got = (_t(a) / _t(b)).numpy()
    want = a.astype(np.float32) / np.asarray(b).astype(np.float32)
    assert got.dtype == np.float32
    np.testing.assert_allclose(got, want, rtol=1e-6)
    assert np.array_equal(F.div(_t(a), _t(b)).numpy(), got)


@pytest.mark.parametrize("op", ["exp", "sin", "cos", "sigmoid", "tanh"])
def test_a_float_math_op_of_an_integer_tensor_answers_in_the_default_float(needs_device, op):
    import nbxtensor.functional as F
    a = np.arange(-4, 6, dtype=np.int64)
    ref = {"exp": np.exp, "sin": np.sin, "cos": np.cos, "tanh": np.tanh,
           "sigmoid": lambda v: 1.0 / (1.0 + np.exp(-v))}[op]
    got = getattr(F, op)(_t(a)).numpy()
    assert got.dtype == np.float32
    np.testing.assert_allclose(got, ref(a.astype(np.float64)), rtol=2e-6, atol=1e-7)


def test_an_integer_tensor_floor_divided_by_a_python_float_answers_in_a_float(scalar_float):
    import nbxtensor.functional as F
    a = np.arange(-8, 9, dtype=np.int64)
    got = F.floor_divide(_t(a), 2.5).numpy()
    assert got.dtype == scalar_float and np.array_equal(got, np.floor_divide(a, 2.5))


@pytest.mark.parametrize("shift", ["left", "right"])
@pytest.mark.parametrize("case", ["int64 by 0-d int32", "0-d int32 by int64", "int64 by int32"])
def test_a_shift_of_mixed_integer_operands_broadcasts_and_promotes_as_numpy(needs_device, shift, case):
    import nbxtensor.functional as F
    wide = np.arange(17, dtype=np.int64) * 70 - 301
    amounts = np.arange(17, dtype=np.int32) % 7
    a, b = {"int64 by 0-d int32": (wide, np.array(3, dtype=np.int32)),
            "0-d int32 by int64": (np.array(9, dtype=np.int32), amounts.astype(np.int64)),
            "int64 by int32": (wide, amounts)}[case]
    run, ref = (F.bitwise_left_shift, np.left_shift) if shift == "left" else (F.bitwise_right_shift, np.right_shift)
    got = run(_t(a), _t(b)).numpy()
    want = ref(a, b)
    assert got.dtype == want.dtype == np.int64
    assert np.array_equal(got, want)


@pytest.mark.parametrize("op, ref", [
    ("floor_divide", np.floor_divide),
    ("div_floor", np.floor_divide),
])
def test_a_python_float_dividend_divides_the_tensor_and_not_the_other_way_round(needs_device, op, ref):
    """`floor_divide(2.5, t)` is 2.5 // t, a float result (the scalar first; the divisor never swapped)."""
    import nbxtensor.functional as F
    b = np.arange(7, dtype=np.float32) + 1.5
    got = F.floor_divide(2.5, _t(b)) if op == "floor_divide" else F.div(2.5, _t(b), rounding_mode="floor")
    np.testing.assert_array_equal(got.numpy(), ref(np.float32(2.5), b))


@pytest.mark.parametrize("dividend", ["python", "0-d"])
def test_a_true_division_keeps_its_dividend_first(needs_device, dividend):
    """`div(2.5, t)` and `div(0-d 2.5, t)` are 2.5 / t (a scalar or 0-d operand is never moved to the divisor)."""
    import nbxtensor.functional as F
    b = np.arange(7, dtype=np.float32) + 1.5
    a = 2.5 if dividend == "python" else _t(np.array(2.5, dtype=np.float32))
    np.testing.assert_allclose(F.div(a, _t(b)).numpy(), np.float32(2.5) / b, rtol=1e-6)
