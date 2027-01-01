"""What the public doors answer where they answered wrongly, or not at all: a 0-D array, a loss over no element, the
smallest magnitude as a norm, a pixel shuffle of any rank, a dtype an operation has no answer for, and a NaN beside a
number in every floating format. Each is asked on small, medium, large and empty tensors; the references are NumPy's."""
import functools
import math
import re

import numpy as np
import pytest

import nbxtensor as nt
import nbxtensor.functional as functional
import nbxtensor.nn.functional as F
from nbxtensor.backend import device_facts
from nbxtensor.dtype.nbx_dtype import DType

SIZES = {"small": 7, "medium": 4099, "large": (1 << 21) + 7, "empty": 0}
FULL = ["small", "medium", "large"]


@functools.lru_cache(maxsize=1)
def _holds_fp64():
    try:
        return device_facts.kernels_carry_fp64()
    except Exception:  # noqa: BLE001  a host without a card: its card tests skip by their own name
        return True


def _needs(dtype):
    if dtype in ("float64", "complex128") and not _holds_fp64():
        pytest.skip("this backend's kernels carry no float64")


def _tensor(values, dtype=None):
    """`values` on the card; a bfloat16 travels as its uint16 bits."""
    return nt.Tensor.from_numpy(values, device=0, **({"dtype": DType.bfloat16} if dtype == "bfloat16" else {}))


def _some(size, dtype, seed=0):
    """Random numbers of any dtype by its name, on the card."""
    n = SIZES[size]
    rng = np.random.default_rng(seed)
    if dtype == "bfloat16":
        return _tensor((rng.standard_normal(n).astype(np.float32).view(np.uint32) >> 16).astype(np.uint16), dtype)
    if dtype == "bool":
        return _tensor(rng.integers(0, 2, n).astype(np.bool_))
    if dtype.startswith("complex"):
        return _tensor((rng.standard_normal(n) + 1j * rng.standard_normal(n)).astype(dtype))
    return _tensor((rng.standard_normal(n) if "float" in dtype else rng.integers(0, 100, n)).astype(dtype))


def _refused(error, *words):
    """`error`, its message naming every word."""
    return pytest.raises(error, match="".join(f"(?=.*{re.escape(w)})" for w in words))


# ---------------------------------------------------------------------------------------------------- from_numpy_as

@pytest.mark.parametrize("value", [np.array(2.5, np.float32), np.array(2.5), np.float32(2.5), np.array(7, np.int64)],
                         ids=["float32", "float64", "number", "int64"])
@pytest.mark.parametrize("dtype", ["float32", "float16", "int32"])
@pytest.mark.parametrize("device", [0, "cpu"])
def test_an_array_of_no_dimension_stays_one(device, dtype, value):
    t = nt.Tensor.from_numpy_as(value, dtype, device=device)
    assert t.shape == () and t.ndim == 0 and t.numel() == 1
    assert t.numpy().shape == () and t.numpy().dtype == dtype and t.numpy() == np.asarray(value).astype(dtype)


@pytest.mark.parametrize("size", SIZES)
@pytest.mark.parametrize("device", [0, "cpu"])
def test_a_strided_array_is_made_one_run(device, size):
    n = SIZES[size]
    base = np.arange(6 * n, dtype=np.float32).reshape(n, 6)
    for strided in (base[:, ::2], base[:, 1], base.T, base[::-1]):
        t = nt.Tensor.from_numpy_as(strided, "float32", device=device)
        assert t.shape == strided.shape and t.is_contiguous()
        np.testing.assert_array_equal(t.numpy(), strided)


# --------------------------------------------------------------------------------------------------------- mse_loss

@pytest.mark.parametrize("dtype", ["float16", "float32"])
@pytest.mark.parametrize("size", FULL)
def test_mse_loss_of_numbers(size, dtype):
    x, y = (np.random.default_rng(s).integers(-3, 4, SIZES[size]).astype(dtype) for s in (1, 2))
    want = (x - y) ** 2
    each = F.mse_loss(_tensor(x), _tensor(y), reduction="none").numpy()
    np.testing.assert_array_equal(each, want)
    assert each.dtype == dtype
    mean = F.mse_loss(_tensor(x), _tensor(y)).numpy()
    assert mean.shape == () and mean.dtype == dtype
    np.testing.assert_allclose(mean, want.astype(np.float64).mean(), rtol=2e-3 if dtype == "float16" else 1e-6)
    if want.astype(np.float64).sum() < np.finfo(dtype).max:
        total = F.mse_loss(_tensor(x), _tensor(y), reduction="sum").numpy()
        assert total.shape == () and total.dtype == dtype
        np.testing.assert_allclose(total, want.astype(np.float64).sum(), rtol=2e-3 if dtype == "float16" else 1e-6)


@pytest.mark.parametrize("a, b", [((5, 1), (1, 4)), ((3, 4), (4,)), ((), (6,)), ((1 << 11, 1), (1, 1 << 10))])
def test_mse_loss_broadcasts(a, b):
    x, y = (np.random.default_rng(s).integers(-3, 4, shape).astype(np.float32) for s, shape in ((1, a), (2, b)))
    want = (x - y) ** 2
    np.testing.assert_array_equal(F.mse_loss(_tensor(x), _tensor(y), reduction="none").numpy(), want)
    np.testing.assert_allclose(F.mse_loss(_tensor(x), _tensor(y)).numpy(), want.mean(dtype=np.float64), rtol=1e-6)


@pytest.mark.parametrize("dtype", ["float16", "bfloat16", "float32", "float64"])
@pytest.mark.parametrize("a, b, shape", [((0,), (0,), (0,)), ((3, 0), (3, 0), (3, 0)), ((0, 1), (1, 4), (0, 4)),
                                         ((), (0,), (0,))])
def test_mse_loss_over_no_element(a, b, shape, dtype):
    _needs(dtype)
    x, y = (_tensor(np.zeros(s, np.uint16 if dtype == "bfloat16" else dtype), dtype) for s in (a, b))
    none, total, mean = (F.mse_loss(x, y, reduction=r) for r in ("none", "sum", "mean"))
    assert none.shape == shape and total.shape == () and mean.shape == ()
    assert {t.nbx_dtype for t in (none, total, mean)} == {DType[dtype]}
    total, mean = (t.numpy() if dtype == "float64" else t.to("float32").numpy() for t in (total, mean))
    assert total == 0.0 and math.isnan(mean)


def test_mse_loss_refuses_by_name():
    x = _tensor(np.ones((2, 3), np.float32))
    for other in (np.ones((2, 3), np.int64), np.ones((2, 3), np.bool_), np.ones((0,), np.int32)):
        for pair in ((x, _tensor(other)), (_tensor(other), x)):
            with _refused(TypeError, "mse_loss", other.dtype.name):
                F.mse_loss(*pair)
    for shape in ((2, 4), (3, 2), (0,)):
        with _refused(ValueError, "mse_loss", str(shape)):
            F.mse_loss(x, _tensor(np.ones(shape, np.float32)))


# ------------------------------------------------------------------------------------------------ vector_norm(-inf)

@pytest.mark.parametrize("dtype", ["float16", "bfloat16", "float32"])
@pytest.mark.parametrize("size", FULL)
def test_the_smallest_magnitude(size, dtype):
    """Exactly min(|x|): no power, no rounding."""
    n = SIZES[size]
    x = np.random.default_rng(3).uniform(0.5, 9, n).astype(np.float32) * np.where(np.arange(n) % 2, -1, 1)
    x = x.astype(np.float16) if dtype == "float16" else x.astype(np.float32)
    if dtype == "bfloat16":
        x = (x.view(np.uint32) & np.uint32(0xFFFF0000)).view(np.float32)
    held = (x.view(np.uint32) >> 16).astype(np.uint16) if dtype == "bfloat16" else x
    got = nt.linalg.vector_norm(_tensor(held, dtype), -math.inf)
    assert got.shape == () and got.to("float32").numpy() == np.abs(x).min()


@pytest.mark.parametrize("dim, keepdim", [(0, False), (1, True), (-1, False), ((0, 1), False), (None, True)])
@pytest.mark.parametrize("shape", [(3, 5), (1031, 7), (5, 4099), (2048, 1025)])
def test_the_smallest_magnitude_along_an_axis(shape, dim, keepdim):
    x = np.random.default_rng(4).standard_normal(shape).astype(np.float32)
    x.flat[1] = math.inf
    x[0, 2], x[2 % shape[0], 1] = math.nan, 0.0
    got = nt.linalg.vector_norm(_tensor(x), -math.inf, dim, keepdim).numpy()
    np.testing.assert_array_equal(got, np.abs(x).min(axis=dim, keepdims=keepdim))       # NumPy's min keeps a NaN


def test_the_smallest_magnitude_at_the_ends():
    """A subnormal is a number, two infinities leave infinity, and no entry at all has no smallest one."""
    for values, want in (([1.0, -1e-40], 1e-40), ([1e-40, -0.0], 0.0), ([math.inf, -math.inf], math.inf),
                         ([math.nan, 0.0], math.nan)):
        got = nt.linalg.vector_norm(_tensor(np.array(values, np.float32)), -math.inf).numpy()
        np.testing.assert_array_equal(got, np.float32(want))
    with pytest.raises(RuntimeError):
        nt.linalg.vector_norm(_tensor(np.zeros(0, np.float32)), -math.inf)
    with pytest.raises(RuntimeError):
        nt.linalg.vector_norm(_tensor(np.zeros((3, 0), np.float32)), -math.inf, 1)
    assert nt.linalg.vector_norm(_tensor(np.zeros((0, 3), np.float32)), -math.inf, 1).shape == (0,)


# ---------------------------------------------------------------------------------------- pixel_shuffle / unshuffle

def _shuffled(x, r):
    *lead, c, h, w = x.shape
    y = x.reshape(*lead, c // (r * r), r, r, h, w)
    d = len(lead)
    return y.transpose(*range(d), d, d + 3, d + 1, d + 4, d + 2).reshape(*lead, c // (r * r), h * r, w * r)


@pytest.mark.parametrize("door", [functional, F], ids=["functional", "nn.functional"])
@pytest.mark.parametrize("shape, r", [((8, 3, 5), 2), ((2, 9, 4, 3), 3), ((2, 3, 4, 3, 5), 2), ((2, 1, 2, 4, 3, 1), 2),
                                      ((5, 3, 2), 1), ((2, 4, 61, 67), 2), ((4, 16, 181, 193), 4),
                                      ((0, 4, 3, 3), 2), ((4, 0, 3), 2), ((2, 4, 3, 0), 2), ((0, 3, 3), 2)])
def test_a_pixel_shuffle_and_its_way_back(shape, r, door):
    x = np.arange(math.prod(shape), dtype=np.float32).reshape(shape)
    want = _shuffled(x, r) if x.size else np.empty((*shape[:-3], shape[-3] // (r * r), shape[-2] * r, shape[-1] * r))
    out = door.pixel_shuffle(_tensor(x), r)
    assert out.shape == want.shape
    np.testing.assert_array_equal(out.numpy(), want)
    back = door.pixel_unshuffle(out, r)
    assert back.shape == shape
    np.testing.assert_array_equal(back.numpy(), x)


def test_a_pixel_shuffle_reads_a_strided_tensor():
    x = np.arange(2 * 5 * 3 * 8, dtype=np.float32).reshape(2, 5, 3, 8)
    strided = _tensor(x).permute(0, 3, 1, 2)
    np.testing.assert_array_equal(F.pixel_shuffle(strided, 2).numpy(), _shuffled(x.transpose(0, 3, 1, 2), 2))


@pytest.mark.parametrize("name", ["pixel_shuffle", "pixel_unshuffle"])
def test_a_pixel_shuffle_refuses_by_name(name):
    door = getattr(F, name)
    for shape in ((), (4,), (4, 4), (0, 4)):
        with _refused(ValueError, name, "three dimensions"):
            door(_tensor(np.zeros(shape, np.float32)), 2)
    for factor in (0, -2, 2.0, 1.5, "2", None, True):
        with _refused(ValueError, name, repr(factor)):
            door(_tensor(np.zeros((4, 4, 4), np.float32)), factor)
    for shape in ((6, 4, 4), (0, 6, 4, 4)) if name == "pixel_shuffle" else ((4, 5, 4), (4, 4, 5), (0, 4, 5, 4)):
        with _refused(ValueError, name, str(shape)):
            door(_tensor(np.zeros(shape, np.float32)), 2)


# ----------------------------------------------------------------------------------- the dtypes an operation refuses

BITWISE = ["bitwise_and", "bitwise_or", "bitwise_left_shift", "bitwise_right_shift"]


@pytest.mark.parametrize("dtype", ["float16", "bfloat16", "float32", "float64", "complex64", "bool"])
def test_bitwise_refuses_by_name(dtype):
    for size in ("small", "empty"):
        whole, other = _some(size, "int32"), _some(size, dtype)
        if dtype != "bool":
            with _refused(TypeError, "bitwise_not", dtype):
                nt.bitwise_not(other)
        for name in BITWISE[2:] if dtype == "bool" else BITWISE:
            for pair in ((whole, other), (other, whole), (other, other)):
                with _refused(TypeError, name, dtype):
                    getattr(nt, name)(*pair)
    number = {"bool": True, "complex64": 1j}.get(dtype, 1.0)
    for name in BITWISE[2:] if dtype == "bool" else BITWISE:
        with _refused(TypeError, name, type(number).__name__):
            getattr(nt, name)(whole, number)


@pytest.mark.parametrize("size", SIZES)
@pytest.mark.parametrize("dtype", ["uint8", "int8", "int16", "int32", "int64"])
def test_bitwise_of_whole_numbers(dtype, size):
    x = np.random.default_rng(5).integers(0, 100, SIZES[size]).astype(dtype)
    y = np.random.default_rng(6).integers(0, 7, SIZES[size]).astype(dtype)
    for name, pick in zip(BITWISE, (np.bitwise_and, np.bitwise_or, np.left_shift, np.right_shift)):
        np.testing.assert_array_equal(getattr(nt, name)(_tensor(x), _tensor(y)).numpy(), pick(x, y), err_msg=name)
        np.testing.assert_array_equal(getattr(nt, name)(_tensor(x), 3).numpy(), pick(x, x.dtype.type(3)), err_msg=name)
    np.testing.assert_array_equal(nt.bitwise_not(_tensor(x)).numpy(), ~x)


@pytest.mark.parametrize("size", SIZES)
def test_bitwise_of_booleans(size):
    x, y = (np.random.default_rng(s).integers(0, 2, SIZES[size]).astype(np.bool_) for s in (7, 8))
    np.testing.assert_array_equal(nt.bitwise_and(_tensor(x), _tensor(y)).numpy(), x & y)
    np.testing.assert_array_equal(nt.bitwise_or(_tensor(x), _tensor(y)).numpy(), x | y)
    np.testing.assert_array_equal(nt.bitwise_or(_tensor(x), True).numpy(), x | True)
    np.testing.assert_array_equal(nt.bitwise_not(_tensor(x)).numpy(), ~x)


def _by_name(name):
    """The operation that has no door of its own in `nn.functional`, by the public `tuning.resolve_op`."""
    def door(x):
        from nbxtensor.tuning import resolve_op
        return resolve_op(name)(x)
    return door


_ALPHA, _SCALE = 1.6732632423543772, 1.0507009873554805
_ERF = np.vectorize(math.erf, otypes=[np.float64])
ACTIVATIONS = {
    "selu": ([F.selu], lambda x: _SCALE * np.where(x > 0, x, _ALPHA * np.expm1(x))),
    "elu": ([F.elu], lambda x: np.where(x > 0, x, np.expm1(x))),
    "celu": ([F.celu], lambda x: np.where(x > 0, x, np.expm1(x))),
    "gelu": ([F.gelu], lambda x: x * 0.5 * (1 + _ERF(x / math.sqrt(2)))),
    "silu": ([F.silu], lambda x: x / (1 + np.exp(-x))),
    "mish": ([F.mish], lambda x: x * np.tanh(np.log1p(np.exp(x)))),
    "sigmoid": ([F.sigmoid, nt.sigmoid], lambda x: 1 / (1 + np.exp(-x))),
    "tanh": ([F.tanh, nt.tanh], np.tanh),
    "softplus": ([F.softplus], lambda x: np.log1p(np.exp(x))),
    "leaky_relu": ([F.leaky_relu], lambda x: np.where(x > 0, x, 0.01 * x)),
    "hardswish": ([_by_name("hardswish")], lambda x: x * np.clip(x + 3, 0, 6) / 6),
    "hardsigmoid": ([_by_name("hardsigmoid")], lambda x: np.clip(x + 3, 0, 6) / 6),
    "log_sigmoid": ([_by_name("log_sigmoid")], lambda x: -np.log1p(np.exp(-x)))}
#: curves that are functions of any number, as exp and sin are: whole numbers and booleans are read in float32
OF_ANY_NUMBER = ("sigmoid", "tanh")


@pytest.mark.parametrize("name", [n for n in ACTIVATIONS if n not in OF_ANY_NUMBER])
def test_an_activation_refuses_what_is_not_a_real_float(name):
    for door in ACTIVATIONS[name][0]:
        for dtype in ("uint8", "int8", "int16", "int32", "int64", "bool"):
            for size in ("small", "empty"):
                with _refused(TypeError, name, dtype):
                    door(_some(size, dtype))


@pytest.mark.parametrize("size", SIZES)
@pytest.mark.parametrize("name", OF_ANY_NUMBER)
def test_whole_numbers_and_booleans_are_read_in_float32(name, size):
    doors, reference = ACTIVATIONS[name]
    whole = np.random.default_rng(11).integers(0, 5, SIZES[size])
    for door in doors:
        for dtype in ("uint8", "int8", "int16", "int32", "int64", "bool"):
            x = whole.astype(dtype)
            got = door(_tensor(x)).numpy()
            assert got.dtype == np.float32 and got.shape == x.shape
            np.testing.assert_allclose(got, reference(x.astype(np.float64)), rtol=0, atol=2e-6, err_msg=dtype)


ELEMENTARY = {
    "exp": np.exp, "exp2": np.exp2, "log": np.log, "log2": np.log2, "log10": np.log10, "sqrt": np.sqrt,
    "rsqrt": lambda x: 1 / np.sqrt(x), "reciprocal": lambda x: 1 / x, "erf": _ERF,
    "sin": np.sin, "cos": np.cos, "tan": np.tan,
}


@pytest.mark.parametrize("size", SIZES)
@pytest.mark.parametrize("name", ELEMENTARY)
def test_an_elementary_function_reads_whole_numbers_and_booleans_in_float32(name, size):
    whole = np.random.default_rng(12).integers(0, 6, SIZES[size])
    for dtype in ("uint8", "int8", "int16", "int32", "int64", "bool"):
        x = whole.astype(dtype)
        got = getattr(nt, name)(_tensor(x)).numpy()
        assert got.dtype == np.float32 and got.shape == x.shape
        with np.errstate(divide="ignore"):
            want = ELEMENTARY[name](x.astype(np.float64))
        np.testing.assert_allclose(got, want, rtol=2e-6, atol=2e-6, err_msg=dtype)


READ_IN_FLOAT32 = "An integer or bool tensor is read in float32."
REFUSED_WHOLE = "Takes a real floating tensor; an integer or bool one is a TypeError."


def test_every_door_says_what_it_does_of_whole_numbers():
    said = {functional: (READ_IN_FLOAT32, [*ELEMENTARY, *OF_ANY_NUMBER]), F: (READ_IN_FLOAT32, OF_ANY_NUMBER)}
    for module, (sentence, names) in said.items():
        for name in names:
            assert sentence in " ".join(getattr(module, name).__doc__.split()), name
    for name in ACTIVATIONS:
        if name not in OF_ANY_NUMBER and hasattr(F, name):
            assert REFUSED_WHOLE in " ".join(getattr(F, name).__doc__.split()), name


@pytest.mark.parametrize("size", SIZES)
@pytest.mark.parametrize("name", ACTIVATIONS)
def test_an_activation_of_floats(name, size):
    doors, reference = ACTIVATIONS[name]
    x = np.random.default_rng(9).uniform(-4, 4, SIZES[size])
    for door in doors:
        for dtype in ("float16", "float32"):
            held = x.astype(dtype)
            got = door(_tensor(held)).numpy()
            assert got.dtype == dtype and got.shape == held.shape
            np.testing.assert_allclose(got, reference(held.astype(np.float64)), rtol=0,
                                       atol=6e-3 if dtype == "float16" else 2e-6)


# ------------------------------------------------------------------------------------ view_as_complex / view_as_real

@pytest.mark.parametrize("size", SIZES)
@pytest.mark.parametrize("dtype", ["float32", "float64"])
def test_two_parts_are_one_complex_number_and_back(dtype, size):
    _needs(dtype)
    x = np.random.default_rng(10).standard_normal((SIZES[size], 2)).astype(dtype)
    z = nt.view_as_complex(_tensor(x))
    want = x[:, 0] + 1j * x[:, 1]
    assert z.shape == want.shape and z.numpy().dtype == want.dtype
    np.testing.assert_array_equal(z.numpy(), want)
    np.testing.assert_array_equal(nt.view_as_real(z).numpy(), x)


def test_half_parts_are_widened():
    x = np.array([[1.5, -2], [0.25, 8]], np.float32)
    for t in (_tensor(x.astype(np.float16)), _tensor((x.view(np.uint32) >> 16).astype(np.uint16), "bfloat16")):
        np.testing.assert_array_equal(nt.view_as_complex(t).numpy(), x[:, 0] + 1j * x[:, 1])


def test_a_complex_view_refuses_by_name():
    for dtype in (np.int32, np.int64, np.uint8, np.bool_, np.complex64):
        for shape in ((3, 2), (0, 2)):
            with _refused(TypeError, "view_as_complex", np.dtype(dtype).name):
                nt.view_as_complex(_tensor(np.zeros(shape, dtype)))
    for shape in ((), (3,), (2, 1), (2, 0), (0, 3)):
        with _refused(RuntimeError, "view_as_complex", str(shape)):
            nt.view_as_complex(_tensor(np.zeros(shape, np.float32)))
    for dtype in (np.float16, np.float32, np.int64, np.bool_):
        for shape in ((3, 2), (0,), ()):
            with _refused(TypeError, "view_as_real", np.dtype(dtype).name):
                nt.view_as_real(_tensor(np.zeros(shape, dtype)))


# ------------------------------------------------------------------------- a NaN, and the two zeros, in every format

FORMATS = {"float16": (np.uint16, np.float16, 0x0400, 0x3C00, 0x7BFF, 0x7C00, 0x7E00),
           "bfloat16": (np.uint16, None, 0x0080, 0x3F80, 0x7F7F, 0x7F80, 0x7FC0),
           "float32": (np.uint32, np.float32, 0x00800000, 0x3F800000, 0x7F7FFFFF, 0x7F800000, 0x7FC00000),
           "float64": (np.uint64, np.float64, 1 << 52, 0x3FF << 52, (0x7FF << 52) - 1, 0x7FF << 52, 0xFFF << 51)}


def _named_bits(dtype):
    """Both signs of 0, the smallest and largest subnormal, the smallest normal, 1, the next, the largest, infinity, a
    quiet NaN and a signalling one."""
    unsigned, _, normal, one, largest, infinity, nan = FORMATS[dtype]
    sign = 1 << (8 * unsigned().itemsize - 1)
    return np.array([b | s for b in (0, 1, normal - 1, normal, one, one + 1, largest, infinity, nan, infinity + 1)
                     for s in (0, sign)], unsigned)


def _bits(size, dtype, seed):
    named = _named_bits(dtype)
    rng, n, top = np.random.default_rng(seed), SIZES[size], int(np.iinfo(named.dtype).max)
    return np.where(rng.integers(0, 2, n) == 0, named[rng.integers(0, len(named), n)],
                    rng.integers(0, top, n, dtype=named.dtype, endpoint=True))


def _value(bits, dtype):
    """Each number exactly, as a float64."""
    with np.errstate(invalid="ignore"):                         # a signalling NaN is quieted
        if dtype == "bfloat16":
            return (bits.astype(np.uint32) << 16).view(np.float32).astype(np.float64)
        return bits.view(FORMATS[dtype][1]).astype(np.float64)


def _picked(x, y, dtype, larger):
    """The bits of the larger or the smaller, -0.0 under +0.0, and where the answer is a NaN."""
    a, b = _value(x, dtype), _value(y, dtype)
    of_x = (a > b) if larger else (a < b)
    zeros = (a == 0) & (b == 0)
    of_x = np.where(zeros, np.signbit(a) < np.signbit(b) if larger else np.signbit(a) > np.signbit(b), of_x)
    return np.where(of_x, x, y), np.isnan(a) | np.isnan(b)


def _on_card(bits, dtype, strided=False):
    held = bits if dtype == "bfloat16" else bits.view(FORMATS[dtype][1])
    if strided:
        return _tensor(np.stack([held, np.ones_like(held)], axis=1), dtype)[:, 0]
    return _tensor(held, dtype)


def _same_bits(ours, want, nan, dtype, label):
    assert ours.nbx_dtype == DType[dtype], label
    got = np.ascontiguousarray(ours.numpy()).view(want.dtype)
    assert got.shape == want.shape, label
    np.testing.assert_array_equal(np.isnan(_value(got, dtype)), nan, err_msg=f"{label}: NaN")
    wrong = np.flatnonzero((got != want) & ~nan)
    assert wrong.size == 0, f"{label}: {wrong.size} differ, the first {got[wrong[0]]:#x} for {want[wrong[0]]:#x}"


@pytest.mark.parametrize("dtype", FORMATS)
@pytest.mark.parametrize("name", ["maximum", "minimum"])
def test_every_named_pair(name, dtype):
    _needs(dtype)
    x, y = (side.reshape(-1).copy() for side in np.meshgrid(*[_named_bits(dtype)] * 2, indexing="ij"))
    for strided in (False, True):
        ours = getattr(nt, name)(_on_card(x, dtype, strided), _on_card(y, dtype, strided))
        _same_bits(ours, *_picked(x, y, dtype, name == "maximum"), dtype, f"{name}, strided {strided}")


@pytest.mark.parametrize("dtype", FORMATS)
@pytest.mark.parametrize("size", SIZES)
def test_the_larger_the_smaller_the_clamped_and_the_positive(size, dtype):
    _needs(dtype)
    x, y = _bits(size, dtype, 1), _bits(size, dtype, 2)
    zero, one = np.zeros_like(x), np.full_like(x, FORMATS[dtype][3])
    minus = one | (one.dtype.type(1) << one.dtype.type(8 * one.dtype.itemsize - 1))
    low, low_nan = _picked(x, minus, dtype, True)
    both, _ = _picked(low, one, dtype, False)
    for strided in (False, True):
        a, b = _on_card(x, dtype, strided), _on_card(y, dtype, strided)
        _same_bits(nt.maximum(a, b), *_picked(x, y, dtype, True), dtype, "maximum")
        _same_bits(nt.minimum(a, b), *_picked(x, y, dtype, False), dtype, "minimum")
        _same_bits(F.relu(a), *_picked(x, zero, dtype, True), dtype, "relu")
        for name in ("clamp", "clip"):
            door = getattr(nt, name)
            _same_bits(door(a, -1.0, 1.0), both, low_nan, dtype, name)
            _same_bits(door(a, min=-1.0), low, low_nan, dtype, f"{name} from below")
            _same_bits(door(a, max=1.0), *_picked(x, one, dtype, False), dtype, f"{name} from above")
            _same_bits(door(a, _on_card(minus, dtype), _on_card(one, dtype)), both, low_nan, dtype, f"{name}, tensors")
            _same_bits(door(a, min=math.nan), x, np.ones(x.shape, bool), dtype, f"{name}, a NaN bound")


@pytest.mark.parametrize("dtype", ["float16", "bfloat16", "float32", "float64"])
def test_the_two_zeros(dtype):
    """-0.0 is under +0.0, whichever side it is on."""
    _needs(dtype)
    plus = np.zeros(3, FORMATS[dtype][0])
    minus = plus | _named_bits(dtype)[1]
    p, m = _on_card(plus, dtype), _on_card(minus, dtype)
    no = np.zeros(3, bool)
    for got, want in ((nt.maximum(m, p), plus), (nt.maximum(p, m), plus), (nt.minimum(m, p), minus),
                      (nt.minimum(p, m), minus), (F.relu(m), plus), (F.relu(p), plus), (nt.maximum(m, m), minus),
                      (nt.clamp(m, min=0.0), plus), (nt.clamp(p, max=-0.0), minus)):
        _same_bits(got, want, no, dtype, "zeros")


@pytest.mark.parametrize("size", SIZES)
@pytest.mark.parametrize("dtype", ["uint8", "int8", "int32", "int64"])
def test_whole_numbers_are_ordered_as_before(dtype, size):
    info = np.iinfo(dtype)
    x, y = (np.random.default_rng(s).integers(info.min, info.max, SIZES[size], dtype=dtype, endpoint=True)
            for s in (1, 2))
    a, b = _tensor(x), _tensor(y)
    np.testing.assert_array_equal(nt.maximum(a, b).numpy(), np.maximum(x, y))
    np.testing.assert_array_equal(nt.minimum(a, b).numpy(), np.minimum(x, y))
    np.testing.assert_array_equal(nt.clamp(a, 3, 90).numpy(), np.clip(x, 3, 90))
    np.testing.assert_array_equal(F.relu(a).numpy(), np.maximum(x, 0))
