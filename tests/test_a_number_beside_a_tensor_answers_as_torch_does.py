"""A number beside a tensor, and whole numbers among themselves, answer by exact IEEE-754 and ATen scalar rules."""
import math

import numpy as np
import pytest

import nbxtensor as nt
from nbxtensor import DType
from nbxtensor.backend import capabilities, device_facts, launcher
from nbxtensor.dtype.convert import bf16_bits_to_f32, f32_to_bf16_bits


def _carries_fp64():
    """What this machine's backend answers; a machine with no card computes its doubles on the host."""
    try:
        return device_facts.kernels_carry_fp64()
    except Exception:  # noqa: BLE001
        return True


#: a cell of doubles is for a backend whose kernels compute them (Metal's do not)
doubles = pytest.mark.skipif(not _carries_fp64(), reason="this backend's kernels carry no float64")
DTYPES = ["float16", "float32", pytest.param("float64", marks=doubles)]


@pytest.fixture(autouse=True)
def _declared():
    held = capabilities._BACKEND_HAS_FP64
    capabilities.set_backend_has_fp64(_carries_fp64())
    yield
    capabilities._BACKEND_HAS_FP64 = held


def _t(values, dtype="float32", device=None):
    return nt.tensor(np.asarray(values, dtype=dtype), device=device)


def _is(t, values, dtype):
    assert t.nbx_dtype == dtype
    got, want = t.numpy().ravel().tolist(), list(values)
    assert [repr(v) for v in got] == [repr(v) for v in want]


def test_a_number_over_a_tensor():
    _is(6 / _t([2.0, -4.0, 0.0]), [3.0, -1.5, math.inf], DType.float32)
    _is(np.float32(6) / _t([2.0, -4.0]), [3.0, -1.5], DType.float32)
    _is(3 / _t([2, 4], "int64"), [1.5, 0.75], DType.float32)
    _is(1e5 / _t([3.0], "float16"), [33312.0], DType.float16)          # the reciprocal's rounding in float16


@pytest.mark.parametrize("dtype", DTYPES)
def test_a_number_and_a_tensor_of_no_dimension_keep_their_sides(dtype):
    x = _t(4.0, dtype)
    want = DType[dtype] if hasattr(DType, "__getitem__") else getattr(DType, dtype)
    _is(nt.div(2, x), [0.5], want)
    _is(2 / x, [0.5], want)
    _is(nt.sub(2, x), [-2.0], want)
    _is(nt.remainder(7, x), [3.0], want)
    _is(nt.floor_divide(7, x), [1.0], want)
    _is(nt.add(2, x), [6.0], want)
    _is(nt.mul(2, x), [8.0], want)


@pytest.mark.parametrize("number", [1e5, np.float32(1e5), np.float64(1e5), np.int64(100000), "host"])
def test_a_first_operand_past_the_half_is_infinite_in_the_half(number):
    if isinstance(number, str):
        number = _t(1e5, device="cpu")
    _is(nt.div(number, _t([4.0, -1000.0], "float16")), [math.inf, -math.inf], DType.float16)


def test_a_zero_remainder_and_a_zero_quotient_keep_their_sign():
    for one in (1.0, _t([1.0, 1.0, 1.0])):
        _is(nt.remainder(_t([-3.0, 3.0, -0.0]), one), [-0.0, 0.0, -0.0], DType.float32)
    _is(nt.floor_divide(_t([-0.0, 0.0, 0.5]), 1.0), [-0.0, 0.0, 0.0], DType.float32)
    _is(nt.floor_divide(_t([-0.0, 0.0, 0.5]), _t([1.0, -1.0, 2.0])), [-0.0, -0.0, 0.0], DType.float32)


@pytest.mark.parametrize("dtype", ["float16", "bfloat16", "float32"])
@pytest.mark.parametrize("scalar", [False, True])
def test_the_roundings_of_a_quotient_and_of_a_remainder_are_torch_s(dtype, scalar):
    """IEEE-754 remainder and floor-divide rounding rules in NumPy: remainder rounds fmod then step to the tensor's
    dtype; floor_divide computes in fp32 with a scalar at its own value and rounds its result alone."""
    f32, rng = np.float32, np.random.default_rng(4060)
    def held(v):
        t = nt.tensor(np.asarray(v, f32)).to(dtype)
        return t.to("float32").numpy()
    a = held(rng.uniform(-300, 300, 4096))
    for y in (0.1, 0.3, -7.3, 3.0):
        b = held(np.full(a.shape, y))
        rest = held(np.fmod(a, b))
        rest = np.where((rest != 0) & ((rest < 0) != (b < 0)), held(rest + b), rest)
        d = np.full(a.shape, y, f32) if scalar else b
        left = np.fmod(a, d)
        whole = (a - left) / d
        whole = np.where((left != 0) & ((left < 0) != (d < 0)), whole - f32(1), whole)
        low = np.floor(whole)
        low = held(np.where(whole - low > 0.5, low + f32(1), low))
        x, other = nt.tensor(a).to(dtype), y if scalar else nt.tensor(b).to(dtype)
        np.testing.assert_array_equal(nt.remainder(x, other).to("float32").numpy(), rest)
        np.testing.assert_array_equal(nt.floor_divide(x, other).to("float32").numpy(), low)


@pytest.mark.parametrize("dtype", ["float16", "float32"])
def test_a_division_by_a_number_rounded_toward_zero_multiplies_by_the_inverse(dtype):
    a = np.random.default_rng(4060).uniform(-300, 300, 4096).astype(dtype)
    for y in (0.1, 0.3, -7.3, 3.0):
        want = np.trunc(a.astype(np.float32) * np.float32(1.0 / y)).astype(dtype)
        np.testing.assert_array_equal(nt.div(_t(a, dtype), y, rounding_mode="trunc").numpy(), want)
    _is(nt.div(_t([1.0, -1.0, 0.0], dtype), 0.0, rounding_mode="trunc"), [math.inf, -math.inf, math.nan], getattr(DType, dtype))


@pytest.mark.parametrize("number, dtype, value", [(np.int64(3), DType.int64, 3), (np.int32(3), DType.int64, 3),
                                                  (np.float32(2.5), DType.float32, 2.5),
                                                  (np.bool_(True), DType.float32, 1.0), (True, DType.bool_, True)])
def test_where_reads_a_numpy_number_beside_a_boolean(number, dtype, value):
    c, b = _t([True, False], "bool"), _t([True, False], "bool")
    zero = {DType.int64: 0, DType.bool_: False}.get(dtype, 0.0)
    _is(nt.where(c, number, b), [value, zero], dtype)
    _is(nt.where(c, b, number), [type(value)(1), value], dtype)


def test_a_whole_power_is_computed_in_whole_numbers():
    e = _t([0, 1, 2, 39], "int64")
    _is(nt.pow(3, e), [1, 3, 9, 3 ** 39], DType.int64)                 # past what a float64 holds
    _is(nt.pow(_t([3, -2, 7, 3], "int64"), e), [1, -2, 49, 3 ** 39], DType.int64)
    _is(nt.pow(3, _t([1, 5, 6], "uint8")), [3, 243, 217], DType.uint8)  # wraps as the dtype does
    with pytest.raises(OverflowError, match="300 does not fit uint8"):
        nt.pow(300, _t([1], "uint8"))
    _is(nt.pow(_t([-2, 3], "int8"), _t([3, 2], "int64")), [-8, 9], DType.int64)
    _is(nt.pow(2, _t([True, False], "bool")), [2, 1], DType.int64)
    _is(nt.pow(2.0, _t([3, -1], "int32")), [8.0, 0.5], DType.float32)


@pytest.mark.parametrize("dtype, exponent", [("int64", 2 ** 32 + 1), ("int32", 2 ** 16 + 1), ("uint8", 17)])
def test_a_whole_power_reads_every_bit_of_its_exponent(dtype, exponent):
    want = [int(np.array(pow(b, exponent, 1 << 64), np.uint64).astype(dtype)) for b in (3, 5, 1)]
    _is(nt.pow(_t([3, 5, 1], dtype), _t([exponent] * 3, dtype)), want, getattr(DType, dtype))


def test_a_negative_whole_power():
    base = _t([1, -1, -1, 2, -3, 0], "int32")
    _is(nt.pow(base, _t([-5, -3, -4, -1, -2, -1], "int32")), [1, -1, 1, 0, 0, 0], DType.int32)
    with pytest.raises(RuntimeError, match="negative power -1"):
        nt.pow(_t([2], "int64"), -1)
    with pytest.raises(NotImplementedError, match="boolean"):
        nt.pow(_t([True], "bool"), _t([True], "bool"))


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("scalar", [False, True])
def test_a_tiny_negative_over_one_is_minus_one(dtype, scalar):
    one = 1.0 if scalar else _t([1.0], dtype)
    want = getattr(DType, dtype)
    _is(nt.floor_divide(_t([-1e-6], dtype), one), [-1.0], want)
    _is(nt.div(_t([-1e-6], dtype), one, rounding_mode="floor"), [-1.0], want)
    rest = nt.remainder(_t([-1e-6], dtype), one).numpy()[0]
    assert rest == np.dtype(dtype).type(1) + np.dtype(dtype).type(-1e-6)


@pytest.mark.parametrize("scalar", [False, True])
def test_the_quotient_and_the_remainder_are_exact_far_from_zero(scalar):
    x = np.array([16777215.0, -16777215.0, 1e13, -1e13, 5.0, -5.0, 0.0], np.float32)
    for y in (3.0, -3.0, 0.7):
        y32 = np.float32(y)
        d = y if scalar else _t(np.full(x.shape, y32))
        exact = [math.fmod(float(v), float(y32)) for v in x]
        exact = [r + float(y32) if r and (r < 0) != (y < 0) else r for r in exact]
        got = nt.remainder(_t(x), d).numpy()
        assert got.tolist() == [float(np.float32(r)) for r in exact]


@pytest.mark.parametrize("scalar", [False, True])
def test_a_large_quotient_is_the_nearest_one(scalar):
    """Past 2^24 a floor hides nothing of the quotient, and the device's own fp32 division is a unit off."""
    a = (2.0 ** np.random.default_rng(4060).uniform(26, 40, 4096)).astype(np.float32)
    for y in (0.7, 1.3, 3.0):
        b = np.full(a.shape, y, np.float32)
        want = np.floor((a - np.fmod(a, b)) / b)
        np.testing.assert_array_equal(nt.floor_divide(_t(a), y if scalar else _t(b)).numpy(), want)


@pytest.mark.parametrize("scalar", [False, True])
def test_a_dividend_beside_a_whole_multiple(scalar):
    """Its fp32 quotient rounds to the whole number above it: the rest changes sign, and one divisor puts it back."""
    rng = np.random.default_rng(4060)
    for y in (0.7, -1.3, 3.1):
        b = np.full(4096, y, np.float32)
        a = (b * rng.integers(1 << 18, 1 << 24, 4096)).astype(np.float32) * rng.choice([-1, 1], 4096).astype(np.float32)
        rest = np.fmod(a, b)
        under = (rest != 0) & ((rest < 0) != (b < 0))
        quotient = (a - rest) / b - under.astype(np.float32)              # exact fp32 floor-divide formula
        whole = np.floor(quotient)
        divisor = y if scalar else _t(b)
        np.testing.assert_array_equal(nt.floor_divide(_t(a), divisor).numpy(), whole + (quotient - whole > 0.5))
        np.testing.assert_array_equal(nt.remainder(_t(a), divisor).numpy(), np.where(under, rest + b, rest))


@pytest.mark.parametrize("scalar", [False, True])
def test_a_quotient_by_zero_or_infinity(scalar):
    x = _t([1.0, -1.0, 0.0, math.inf])
    d = lambda v: v if scalar else _t([v] * 4)
    _is(nt.floor_divide(x, d(0.0)), [math.inf, -math.inf, math.nan, math.inf], DType.float32)
    _is(nt.floor_divide(x, d(math.inf)), [0.0, -1.0, 0.0, math.nan], DType.float32)
    assert all(math.isnan(v) for v in nt.remainder(x, d(0.0)).numpy().tolist())
    _is(nt.floor_divide(1e5, _t([3.0], "float16")), [math.nan], DType.float16)


@pytest.mark.parametrize("dtype", ["bool", "int32", "float32"])
def test_a_whole_number_past_64_bits_fills_nothing(dtype):
    x = _t([0, 0], dtype)
    for value in (2 ** 70, 2 ** 64, -2 ** 63 - 1):
        for fill in (lambda: x.fill_(value), lambda: nt.full_like(x, value), lambda: nt.full((2,), value, dtype=dtype)):
            with pytest.raises(OverflowError, match=str(value)):
                fill()
    assert x.numpy().tolist() == [0, 0]


def test_a_card_s_tensor_is_written_into_a_host_one_and_never_joined_to_it():
    host, card = _t([0.0, 0.0], device="cpu"), _t([5.0, 6.0])
    host[0] = card[1]
    assert host.numpy().tolist() == [6.0, 0.0]
    with pytest.raises(RuntimeError, match="cat: every tensor is expected on one device"):
        nt.cat([card, host])


PAST_FP32 = ("add", "sub", "rsub", "mul", "div", "trunc", "rdiv", "floor_divide", "remainder", "maximum", "minimum",
             "gt", "ge", "lt", "le", "eq", "ne")


def _round_to_dtype(arr, dtype):
    a32 = np.asarray(arr, dtype=np.float32)
    if dtype == "float16":
        return a32.astype(np.float16).astype(np.float32)
    if dtype == "bfloat16":
        return bf16_bits_to_f32(f32_to_bf16_bits(np.ascontiguousarray(a32)))
    return a32


def _beside_nt(name, t, number):
    if name == "rsub":
        return number - t
    if name == "rdiv":
        return number / t
    if name == "trunc":
        return nt.div(t, number, rounding_mode="trunc")
    return getattr(nt, name)(t, number)


def _beside_np(name, arr, number, dtype):
    """IEEE-754 reference for tensor-beside-scalar when `number` rounds to +-inf or FLT_MAX."""
    with np.errstate(all="ignore"):
        a = _round_to_dtype(arr, dtype)
        b = _round_to_dtype(np.array(number, dtype=np.float64), dtype)
        if name == "add":
            return _round_to_dtype(a + b, dtype)
        if name == "sub":
            return _round_to_dtype(a - b, dtype)
        if name == "rsub":
            return _round_to_dtype(b - a, dtype)
        if name == "mul":
            return _round_to_dtype(a * b, dtype)
        if name == "div":
            return _round_to_dtype(a / b, dtype)
        if name == "rdiv":
            return _round_to_dtype(b / a, dtype)
        if name == "trunc":
            return _round_to_dtype(np.trunc(a / b), dtype)
        if name == "floor_divide":
            return _round_to_dtype(np.floor_divide(a, b), dtype)
        if name == "remainder":
            return _round_to_dtype(np.remainder(a, b), dtype)
        if name == "maximum":
            return _round_to_dtype(np.maximum(a, b), dtype)
        if name == "minimum":
            return _round_to_dtype(np.minimum(a, b), dtype)
        if name == "gt":
            return a > b
        if name == "ge":
            return a >= b
        if name == "lt":
            return a < b
        if name == "le":
            return a <= b
        if name == "eq":
            return a == b
        if name == "ne":
            return a != b
    raise ValueError(f"unknown op: {name}")


@pytest.mark.parametrize("strided", [False, True])
@pytest.mark.parametrize("dtype", ["float16", "bfloat16", "float32"])
@pytest.mark.parametrize("name", PAST_FP32)
def test_a_number_past_fp32_is_an_infinity(name, dtype, strided):
    """In fp32 the largest number that rounds to a finite one stays finite; values past fp32 round to +-inf."""
    values = np.array([[3, -2, 0, 0.5], [30000, 1, np.inf, -np.inf]], np.float32)
    t = nt.Tensor.from_numpy(values, device=0).to(dtype)
    r = values
    if strided:
        t, r = t.transpose(0, 1), r.T
    largest = (3.4028235e38, -3.4028235e38) if dtype == "float32" and name != "div" else ()
    for number in (1e39, -1e39, 2.0 ** 128 - 2.0 ** 103, *largest):
        ours = _beside_nt(name, t, number)
        theirs = _beside_np(name, r, number, dtype)
        if theirs.dtype != np.bool_:
            ours = ours.to("float32")
        np.testing.assert_array_equal(ours.numpy(), np.ascontiguousarray(theirs), err_msg=f"{number}")


@pytest.fixture
def first_launch(monkeypatch):
    """Every launch packs its numbers as a kernel's first one does, which refuses a number past fp32: a launch met before is
    replayed by the native path, which makes an infinity of it."""
    monkeypatch.setattr(launcher, "_fast_cache", lambda kernel: {})
    launcher.drop_op_plans()


@pytest.mark.parametrize("strided", [False, True])
@pytest.mark.parametrize("name", ["add", "sub"])
@pytest.mark.parametrize("number, alpha", [(1e39, 1e-5), (1e30, 1e10), (-1e30, 1e10)])
def test_a_number_and_its_factor_past_fp32_are_infinities(first_launch, name, number, alpha, strided):
    """The number is an infinity before its factor, and so is a product past fp32 of two numbers that are not."""
    values = np.array([[3, -2], [0, 1e30]], np.float32)
    t, r = nt.Tensor.from_numpy(values, device=0), values
    if strided:
        t, r = t.transpose(0, 1), r.T
    with np.errstate(all="ignore"):
        scaled = np.float32(np.float32(number) * np.float32(alpha))
        theirs = (r + scaled) if name == "add" else (r - scaled)
    ours = getattr(nt, name)(t, number, alpha=alpha)
    np.testing.assert_array_equal(ours.numpy(), np.ascontiguousarray(theirs))


def test_a_quotient_toward_zero_by_a_number_whose_inverse_passes_fp32(first_launch):
    _is(nt.div(_t([3.0, -2.0]), 1e-39, rounding_mode="trunc"), [math.inf, -math.inf], DType.float32)


@doubles
def test_a_number_past_fp32_beside_doubles_stays_itself():
    _is(nt.mul(_t([2.0], "float64"), 1e39), [2e39], DType.float64)
    _is(nt.div(_t([2e39], "float64"), 1e39), [2.0], DType.float64)
