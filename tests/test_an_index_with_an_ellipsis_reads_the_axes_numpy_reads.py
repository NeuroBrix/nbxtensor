"""`Tensor.__getitem__` and `Tensor.__setitem__`: Ellipsis expands to as many full axes as are missing (including
zero), None inserts an axis of size 1, NumPy integers index like Python ints, and unsupported key types are refused with their type in the message.

Every view's shape, element offset, element strides, and values are compared against NumPy on 0D to 5D tensors,
without a GPU device."""
from __future__ import annotations

import math

import numpy as np
import pytest

from _no_device import forbid_the_device
from nbxtensor.dtype.convert import bf16_bits_to_f32, f32_to_bf16_bits
from nbxtensor.dtype.nbx_dtype import DType
from nbxtensor.tensor import Tensor


def _np_layout(base: np.ndarray, view: np.ndarray):
    """(shape, element_offset, element_strides) of a NumPy view into `base`."""
    itemsize = base.itemsize
    if view.size == 0:
        return tuple(view.shape), None, tuple(s // itemsize for s in view.strides)
    offset = (view.ctypes.data - base.ctypes.data) // itemsize
    strides = tuple(s // itemsize for s in view.strides)
    return tuple(view.shape), offset, strides


def _assert_matches_numpy(base_np: np.ndarray, t: Tensor, key) -> None:
    expected = base_np[key]
    got = t[key]
    exp_shape, exp_off, exp_strides = _np_layout(base_np, expected)
    assert tuple(got.shape) == exp_shape
    if exp_off is not None:
        assert got._offset == exp_off
    if expected.size > 0:
        # Compare strides on axes with extent > 1 (length-1 axes have arbitrary stride in NumPy/nbxtensor)
        for ax, dim in enumerate(exp_shape):
            if dim > 1:
                assert got._strides[ax] == exp_strides[ax]
    assert np.array_equal(got.numpy(), expected)


@pytest.mark.parametrize("shape, key", [
    # 1D
    ((6,), ...),
    ((6,), (...,)),
    ((6,), (..., slice(1, 4))),
    ((6,), (..., slice(-3, -1))),
    ((6,), (slice(1, 5), ...)),
    ((6,), (2, ...)),
    ((6,), (..., -1)),
    ((6,), ()),
    # 2D: beginning, middle (0 axes), end
    ((3, 5), ...),
    ((3, 5), (..., slice(1, 4))),
    ((3, 5), (..., slice(-3, None))),
    ((3, 5), (..., -1)),
    ((3, 5), (1, ...)),
    ((3, 5), (slice(-2, None), ...)),
    ((3, 5), (1, ..., 2)),
    ((3, 5), (-1, ..., -2)),
    ((3, 5), (slice(0, 2), ..., slice(-3, -1))),
    # 3D: Orpheus pattern + beginning, middle, end, 0 axes
    ((1, 1, 16), (..., slice(4, 12))),
    ((2, 3, 5), ...),
    ((2, 3, 5), (..., slice(1, 4))),
    ((2, 3, 5), (..., slice(-3, -1))),
    ((2, 3, 5), (..., 1, slice(-3, None))),
    ((2, 3, 5), (1, ..., slice(1, 4))),
    ((2, 3, 5), (slice(0, 1), ..., -1)),
    ((2, 3, 5), (1, 2, ...)),
    ((2, 3, 5), (0, 1, ..., 2)),
    ((2, 3, 5), (..., 1, 2, 3)),
    ((2, 3, 5), (..., slice(4, 2))),  # empty slice
    # 4D
    ((2, 3, 4, 5), ...),
    ((2, 3, 4, 5), (..., slice(1, 4), slice(None))),
    ((2, 3, 4, 5), (1, ..., slice(-3, -1))),
    ((2, 3, 4, 5), (slice(None), 1, ..., -2)),
    ((2, 3, 4, 5), (0, 1, ...)),
    ((2, 3, 4, 5), (0, 1, ..., 2, 3)),
    ((2, 3, 4, 5), (..., 0, 1, 2, 3)),
    # 5D
    ((2, 2, 3, 4, 5), ...),
    ((2, 2, 3, 4, 5), (..., slice(-3, None))),
    ((2, 2, 3, 4, 5), (1, ..., slice(1, 3), -1)),
    ((2, 2, 3, 4, 5), (0, 1, ..., -2)),
    ((2, 2, 3, 4, 5), (1, 0, 2, ...)),
    ((2, 2, 3, 4, 5), (0, 1, 2, 3, 4, ...)),
    ((2, 2, 3, 4, 5), (0, 1, ..., 2, 3, 4)),
    # None: alone, first, in the middle, last, several, beside every other key, on no axis at all
    ((), None),
    ((), (None, ..., None)),
    ((6,), None),
    ((6,), (slice(None), None)),
    ((6,), (2, None)),
    ((3, 5), (None, 1)),
    ((3, 5), (slice(None), None, slice(1, 4))),
    ((3, 5), (1, None, 2)),
    ((3, 5), (None, None, slice(4, 2), None)),
    ((3, 5), (slice(None), slice(None), None)),
    ((2, 3, 5), (..., None)),
    ((2, 3, 5), (None, ...)),
    ((2, 3, 5), (..., None, 1)),
    ((2, 3, 5), (1, None, ..., None, slice(1, 4))),
    ((2, 3, 5), (0, 1, 2, None)),
    ((2, 3, 5), (0, None, 1, ..., None, 2)),
    ((2, 3, 4, 5), (slice(None), None, slice(1, 3), None)),
])
def test_ellipsis_read_matches_numpy(monkeypatch, shape, key):
    forbid_the_device(monkeypatch)
    arr = np.arange(int(np.prod(shape)), dtype=np.float32).reshape(shape)
    t = Tensor.from_numpy(arr.copy(), device="cpu")
    _assert_matches_numpy(arr, t, key)


def test_orpheus_exact_shape_and_slice(monkeypatch):
    forbid_the_device(monkeypatch)
    arr = np.arange(47104, dtype=np.float32).reshape(1, 1, 47104)
    t = Tensor.from_numpy(arr.copy(), device="cpu")
    v = t[..., 2048:4096]
    assert tuple(v.shape) == (1, 1, 2048)
    assert v._offset == 2048
    assert tuple(v._strides) == (47104, 47104, 1)
    assert np.array_equal(v.numpy(), arr[..., 2048:4096])


def test_standalone_ellipsis_returns_view_including_0d(monkeypatch):
    forbid_the_device(monkeypatch)
    for shape in ((), (4,), (2, 3), (2, 3, 4)):
        arr = np.arange(max(1, int(np.prod(shape))), dtype=np.float32).reshape(shape)
        t = Tensor.from_numpy(arr.copy(), device="cpu")
        v = t[...]
        assert v is not t
        assert v.shares_storage(t)
        assert tuple(v.shape) == shape
        assert tuple(v._strides) == tuple(t._strides)
        assert v._offset == t._offset
        assert np.array_equal(v.numpy(), arr[...])


def test_an_inserted_axis_is_a_view_a_write_goes_through(monkeypatch):
    forbid_the_device(monkeypatch)
    arr = np.arange(30, dtype=np.float32).reshape(2, 3, 5)
    t = Tensor.from_numpy(arr.copy(), device="cpu")
    v = t[:, None, 1]
    assert v is not t and v.shares_storage(t) and tuple(v.shape) == (2, 1, 5)
    row = np.array([[7.0], [9.0]], dtype=np.float32)
    v[:, 0, None, 2] = Tensor.from_numpy(row.copy(), device="cpu")
    arr[:, None, 1][:, 0, None, 2] = row
    assert np.array_equal(t.numpy(), arr)
    # a value spread over the axes it lacks
    t[None, 0, ..., None] = Tensor.from_numpy(np.arange(5, dtype=np.float32).reshape(5, 1), device="cpu")
    arr[None, 0, ..., None] = np.arange(5, dtype=np.float32).reshape(5, 1)
    assert np.array_equal(t.numpy(), arr)


def test_ellipsis_on_permuted_non_contiguous_tensor(monkeypatch):
    forbid_the_device(monkeypatch)
    arr = np.arange(2 * 3 * 4 * 5, dtype=np.float32).reshape(2, 3, 4, 5)
    t = Tensor.from_numpy(arr.copy(), device="cpu").permute(2, 0, 3, 1)
    arr_p = arr.transpose(2, 0, 3, 1)
    for key in (..., (..., slice(-2, None)), (1, ..., -1), (slice(1, 3), ..., 0), (None, 1, ..., None, slice(1, 3))):
        got = t[key]
        exp = arr_p[key]
        assert tuple(got.shape) == exp.shape
        assert np.array_equal(got.numpy(), exp)


@pytest.mark.parametrize("idx_type", [np.int8, np.int16, np.int32, np.int64, np.uint8, np.uint32])
def test_numpy_integer_keys_work_like_python_int(monkeypatch, idx_type):
    forbid_the_device(monkeypatch)
    arr = np.arange(2 * 3 * 4, dtype=np.float32).reshape(2, 3, 4)
    t = Tensor.from_numpy(arr.copy(), device="cpu")
    _assert_matches_numpy(arr, t, idx_type(1))
    _assert_matches_numpy(arr, t, (idx_type(1), ..., idx_type(2)))
    if np.issubdtype(idx_type, np.signedinteger):
        _assert_matches_numpy(arr, t, idx_type(-1))
        _assert_matches_numpy(arr, t, (idx_type(-1), ..., idx_type(-2)))


@pytest.mark.parametrize("shape, key", [
    ((6,), ...),
    ((6,), (..., slice(1, 4))),
    ((6,), (..., slice(-2, None))),
    ((3, 5), (..., slice(1, 4))),
    ((3, 5), (1, ..., 2)),
    ((3, 5), (-1, ...)),
    ((2, 3, 5), (..., slice(1, 4))),
    ((2, 3, 5), (..., slice(-3, -1))),
    ((2, 3, 5), (1, ..., slice(2, 5))),
    ((2, 3, 5), (0, 1, ..., 2)),
    ((2, 3, 4, 5), (..., slice(1, 3), slice(None))),
    ((2, 3, 4, 5), (1, ..., -1)),
    ((2, 2, 3, 4, 5), (..., slice(-2, None))),
    ((2, 2, 3, 4, 5), (1, ..., slice(1, 3), -2)),
    ((2, 3, 5), (np.int64(1), ..., slice(-2, None))),
    ((6,), None),
    ((3, 5), (slice(None), None, slice(1, 4))),
    ((3, 5), (1, None, 2)),
    ((2, 3, 5), (..., None)),
    ((2, 3, 5), (1, None, ..., slice(1, 4))),
])
def test_ellipsis_write_matches_numpy(monkeypatch, shape, key):
    forbid_the_device(monkeypatch)
    arr = np.arange(int(np.prod(shape)), dtype=np.float32).reshape(shape)
    t = Tensor.from_numpy(arr.copy(), device="cpu")
    target_shape = arr[key].shape
    val_np = (np.arange(max(1, int(np.prod(target_shape))), dtype=np.float32) + 1000.0).reshape(target_shape)
    val_t = Tensor.from_numpy(val_np.copy(), device="cpu")

    arr[key] = val_np
    t[key] = val_t
    assert np.array_equal(t.numpy(), arr)


def test_multiple_ellipses_raise_index_error(monkeypatch):
    forbid_the_device(monkeypatch)
    t = Tensor.from_numpy(np.zeros((2, 3, 4), dtype=np.float32), device="cpu")
    for bad in ((..., ...), (0, ..., 1, ...), (..., slice(None), ...)):
        with pytest.raises(IndexError):
            _ = t[bad]
        with pytest.raises(IndexError):
            t[bad] = Tensor.from_numpy(np.zeros((), dtype=np.float32), device="cpu")


def test_too_many_indices_raise_index_error(monkeypatch):
    forbid_the_device(monkeypatch)
    t2 = Tensor.from_numpy(np.zeros((2, 3), dtype=np.float32), device="cpu")
    for bad in ((0, 1, 2), (slice(None), slice(None), slice(None)), (0, 1, 2, ...), (..., 0, 1, 2),
                (None, 0, 1, 2), (0, None, slice(None), ..., 0)):
        with pytest.raises(IndexError):
            _ = t2[bad]
    t0 = Tensor.from_numpy(np.array(1.0, dtype=np.float32), device="cpu")
    for bad in (0, slice(None), (0,), (0, ...), (None, 0)):
        with pytest.raises(IndexError):
            _ = t0[bad]


@pytest.mark.parametrize("bad_key, expected_type_name", [
    (True, "bool"),
    (False, "bool"),
    (np.bool_(True), type(np.bool_(True)).__name__),
    (np.array([0, 1]), "ndarray"),
    (1.5, "float"),
    ("0", "str"),
])
def test_unsupported_keys_refused_with_type_in_message(monkeypatch, bad_key, expected_type_name):
    forbid_the_device(monkeypatch)
    t = Tensor.from_numpy(np.zeros((2, 3, 4), dtype=np.float32), device="cpu")
    for key in (bad_key, (slice(None), bad_key), (..., bad_key)):
        with pytest.raises(TypeError, match=expected_type_name):
            _ = t[key]
        with pytest.raises(TypeError, match=expected_type_name):
            t[key] = Tensor.from_numpy(np.zeros((1,), dtype=np.float32), device="cpu")


def test_tensor_and_list_keys_refused_with_type_in_message(monkeypatch):
    forbid_the_device(monkeypatch)
    t = Tensor.from_numpy(np.zeros((2, 3, 4), dtype=np.float32), device="cpu")
    idx_t = Tensor.from_numpy(np.array([0, 1], dtype=np.int64), device="cpu")
    for key in (idx_t, (slice(None), idx_t), (..., idx_t)):
        with pytest.raises(TypeError, match="Tensor"):
            _ = t[key]
    for key in ([0, 1], (slice(None), [0, 1]), (..., [0, 1])):
        with pytest.raises(RuntimeError, match="list"):
            _ = t[key]


@pytest.mark.parametrize("src_dt, dst_dt", [
    (DType.float32, DType.bfloat16),
    (DType.float16, DType.bfloat16),
    (DType.bfloat16, DType.float32),
    (DType.bfloat16, DType.float16),
    (DType.float32, DType.float16),
    (DType.float16, DType.float32),
    (DType.bfloat16, DType.bfloat16),
    (DType.int32, DType.int64),
    (DType.int64, DType.float32),
])
@pytest.mark.parametrize("layout", ["contiguous", "strided"])
def test_ellipsis_write_converts_dtypes_via_library_including_bf16(monkeypatch, src_dt, dst_dt, layout):
    forbid_the_device(monkeypatch)
    base_vals = np.array([1.0, -2.5, 3.0, 70000.0], dtype=np.float32)
    if src_dt in (DType.int32, DType.int64):
        src_t = Tensor.from_numpy(np.array([1, -2, 3, 70000], dtype=np.int32 if src_dt == DType.int32 else np.int64), device="cpu")
    else:
        src_t = Tensor.from_numpy(base_vals.copy(), device="cpu").to(src_dt)

    expected_written = src_t.to(dst_dt).to(DType.float32).numpy()
    if dst_dt == DType.float16 and src_dt == DType.float32:
        assert expected_written[-1] == 65504.0  # saturates, never inf

    if layout == "contiguous":
        dst_t = Tensor.from_numpy(np.zeros((2, 4), dtype=np.float32), device="cpu").to(dst_dt)
        dst_t[1, ...] = src_t
        got_full = dst_t.to(DType.float32).numpy()
        assert np.array_equal(got_full[0], np.zeros(4, dtype=np.float32))
        assert np.array_equal(got_full[1], expected_written)
    else:
        dst_t = Tensor.from_numpy(np.zeros((2, 6), dtype=np.float32), device="cpu").to(dst_dt)
        dst_t[..., 1:5] = src_t
        got_full = dst_t.to(DType.float32).numpy()
        assert np.array_equal(got_full[:, 0], np.zeros(2, dtype=np.float32))
        assert np.array_equal(got_full[:, 5], np.zeros(2, dtype=np.float32))
        assert np.array_equal(got_full[0, 1:5], expected_written)
        assert np.array_equal(got_full[1, 1:5], expected_written)


def test_ellipsis_write_overlapping_storage_preserves_source_values(monkeypatch):
    forbid_the_device(monkeypatch)
    # Contiguous overlap: shift right in place
    arr1 = np.arange(6, dtype=np.float32)
    t1 = Tensor.from_numpy(arr1.copy(), device="cpu")
    expected1 = arr1.copy()
    expected1[..., 1:] = arr1[..., :-1]
    t1[..., 1:] = t1[..., :-1]
    assert np.array_equal(t1.numpy(), expected1)

    # Strided destination overlapping contiguous source: in-place transpose via strided view
    arr2 = np.arange(16, dtype=np.float32).reshape(4, 4)
    t2 = Tensor.from_numpy(arr2.copy(), device="cpu")
    t2.permute(1, 0)[...] = t2
    assert np.array_equal(t2.numpy(), arr2.T)


# A number written by index, or by fill_: exact IEEE-754 / fixed-width scalar conversion, or an error naming the type.

DTYPES = ("float16", "bfloat16", "float32", "float64", "int8", "int16", "int32", "int64", "uint8", "bool", "complex64",
          "complex128")
NUMBERS = (0, -0.0, 2, 3.7, 0.1, -1, -1.0, -0.5, -255, -256, 127.5, -128.5, 300, 16777217, 65519.0, 1e5, 3.395e38, 3.5e38,
           1e39, float("inf"), float("-inf"), float("nan"), True, False, 2 ** 40 + 1, 2 ** 63, -2.0 ** 63, 1 + 2j, 3 + 0j,
           complex(-0.0, 1.0), complex(0.0, -0.0), complex(1e39, 0), -7777)


@pytest.fixture
def card():
    """The first card, whose kernels are declared to compute float64 or not, as an application declares it."""
    from nbxtensor.backend import capabilities
    from nbxtensor.backend.device_facts import kernels_carry_fp64
    Tensor.from_numpy(np.ones(1, dtype=np.float32), device=0)
    held = capabilities._BACKEND_HAS_FP64
    capabilities.set_backend_has_fp64(kernels_carry_fp64())
    yield 0
    capabilities._BACKEND_HAS_FP64 = held


OPERANDS = {"float": (0.1, -1.0, 65519.0, 65520.0, 1e5, -1e5, 3.4e38, -3.4028234663852886e38, 1e39, -1e39, float("inf"),
                      float("nan"), 2 ** 40, 300),
            "int": (7, -1, 127, 128, 255, 256, 300, -300, 2 ** 31, 2 ** 40, -2 ** 40, 2 ** 63 - 1, -2 ** 63)}


def _operands(dtype):
    return OPERANDS["float" if "float" in dtype else "int"]


def _on_a_card(dtype):
    from nbxtensor.backend.capabilities import backend_has_fp64
    if dtype in ("float64", "complex128") and not backend_has_fp64():
        pytest.skip("this card's kernels hold no float64")


def _bytes(a, dtype):
    """The bytes of `a`; a half's "not a number" has several spellings, one here."""
    if dtype == "float16":
        a = np.frombuffer(a.tobytes(), dtype=np.uint16)
        a = np.where((a & 0x7fff) > 0x7c00, np.uint16(0x7e00), a)
    return a.tobytes()


_BF16_MAX = float(bf16_bits_to_f32(np.array(0x7F7F, dtype=np.uint16)).item())


def _expected_fill_scalar(dtype, number, how="fill_"):
    """Exact scalar conversion for fill_ / scalar __setitem__, or None when the value must be refused."""
    is_complex_num = isinstance(number, complex)
    if dtype == "bool":
        if how == "index" and isinstance(number, int) and not isinstance(number, bool):
            if number < -(1 << 63) or number >= (1 << 63):
                return None
        return np.bool_(bool(number))
    if dtype in ("complex64", "complex128"):
        r = float(number.real) if is_complex_num else float(number)
        im = float(number.imag) if is_complex_num else 0.0
        if dtype == "complex64":
            f32_max = float(np.finfo(np.float32).max)
            if (math.isfinite(r) and abs(r) > f32_max) or (math.isfinite(im) and abs(im) > f32_max):
                return None
            return np.complex64(complex(np.float32(r), np.float32(im)))
        return np.complex128(complex(r, im))
    if is_complex_num:
        if number.imag != 0.0:
            return None
        val = float(number.real)
    else:
        val = number
    if dtype == "float32":
        fval = float(val)
        if math.isfinite(fval) and abs(fval) > float(np.finfo(np.float32).max):
            return None
        return np.float32(fval)
    if dtype == "float64":
        return np.float64(float(val))
    if dtype == "float16":
        fval = float(val)
        if how == "fill_" and math.isfinite(fval) and abs(fval) > float(np.finfo(np.float16).max):
            return None
        with np.errstate(over="ignore"):
            return np.float16(fval)
    if dtype == "bfloat16":
        fval = float(val)
        if how == "fill_" and math.isfinite(fval) and abs(fval) > _BF16_MAX:
            return None
        with np.errstate(over="ignore"):
            f32 = np.float32(fval)
        return f32_to_bf16_bits(np.array(f32, dtype=np.float32)).item()
    # Integer dtypes
    if isinstance(val, bool):
        return np.dtype(dtype).type(int(val))
    if isinstance(val, int):
        if dtype == "uint8":
            return np.uint8(val & 0xFF) if -255 <= val <= 255 else None
        info = np.iinfo(np.dtype(dtype))
        return np.dtype(dtype).type(val) if info.min <= val <= info.max else None
    fval = float(val)
    if not math.isfinite(fval):
        return None
    if dtype == "int64":
        if fval < -2.0 ** 63 or fval >= 2.0 ** 63:
            return None
        return np.int64(int(math.trunc(fval)))
    info = np.iinfo(np.dtype(dtype))
    if fval < info.min or fval >= info.max + 1:
        return None
    return np.dtype(dtype).type(int(math.trunc(fval)))


def _expected_written(dtype, view, number, how="fill_"):
    """Expected bytes of a 3x8 tensor of ones after `number` is written to it (or columns 1:6); None if refused."""
    scalar = _expected_fill_scalar(dtype, number, how=how)
    if scalar is None:
        return None
    if dtype == "bfloat16":
        arr = f32_to_bf16_bits(np.ones((3, 8), dtype=np.float32))
    else:
        arr = np.ones((3, 8), dtype=np.dtype(dtype))
    if view:
        arr[:, 1:6] = scalar
    else:
        arr[...] = scalar
    return _bytes(arr, dtype)


def _written(dtype, view, number, how, place):
    """The bytes of a 3x8 tensor of ones after `number` is written to it, or to a block of its columns; None if refused."""
    ones = np.ones((3, 8), dtype=dtype if dtype.startswith("complex") else np.uint8)
    t = Tensor.from_numpy(ones, device=place).to(dtype)
    x = t[:, 1:6] if view else t
    try:
        if how == "fill_":
            assert x.fill_(number) is x
        else:
            x[...] = number
    except (RuntimeError, ValueError, OverflowError):
        return None
    return _bytes(t.numpy(), dtype)


def _is_expected(dtype, view, how, ours):
    wrong = [n for n in NUMBERS if _written(dtype, view, n, how, ours) != _expected_written(dtype, view, n, how=how)]
    assert not wrong, f"{dtype}, view {view}, {how}: {wrong}"


@pytest.mark.parametrize("how", ["fill_", "index"])
@pytest.mark.parametrize("view", [False, True])
@pytest.mark.parametrize("dtype", DTYPES)
def test_a_number_written_on_the_host_is_torch_s(dtype, view, how, monkeypatch):
    forbid_the_device(monkeypatch)
    _is_expected(dtype, view, how, "cpu")


@pytest.mark.parametrize("how", ["fill_", "index"])
@pytest.mark.parametrize("view", [False, True])
@pytest.mark.parametrize("dtype", DTYPES)
def test_a_number_written_on_the_card_is_torch_s(dtype, view, how, card):
    _on_a_card(dtype)
    _is_expected(dtype, view, how, card)


@pytest.mark.parametrize("dtype", DTYPES)
def test_a_tensor_of_one_element_fills_as_torch_s(dtype, card):
    """The value beside the tensor, on the host, or on the host into a host tensor."""
    _on_a_card(dtype)
    is_complex = dtype.startswith("complex")
    for value in (np.float32(0.5), np.int64(3), np.bool_(True), np.complex64(2 + 0j), np.complex64(2 + 3j)):
        if value.imag != 0 and not is_complex:
            continue
        scalar = _expected_fill_scalar(dtype, value.item())
        for at, there in ((0, 0), (0, "cpu"), ("cpu", 0), ("cpu", "cpu")):
            for view in (False, True):
                start = np.full((3, 8), 1 + 1j if is_complex else 1, dtype=dtype if is_complex else np.uint8)
                t = Tensor.from_numpy(start, device=at).to(dtype)
                (t[:, 1:6] if view else t).fill_(Tensor.from_numpy(np.array(value), device=there))
                if dtype == "bfloat16":
                    r = f32_to_bf16_bits(np.ones((3, 8), dtype=np.float32))
                else:
                    r = np.full((3, 8), 1 + 1j if is_complex else 1, dtype=np.dtype(dtype))
                if view:
                    r[:, 1:6] = scalar
                else:
                    r[...] = scalar
                assert t.numpy().tobytes() == r.tobytes(), (value, at, there, view)


@pytest.mark.parametrize("number, dtype, stored", [
    (3.0, "float32", 3.0), (-1.5, "int32", -1), (0.25, "bool", True), (-1, "uint8", 255), (0.1, "float64", 0.1),
    (1e5, "float16", np.inf), (-1e5, "float16", -np.inf), (1 - 2j, "complex64", 1 - 2j), (np.float32(0.5), "float16", 0.5),
    (np.int64(7), "int64", 7), (np.bool_(True), "bool", True), (np.float16(2.5), "float64", 2.5),
    (np.complex64(3 + 4j), "complex128", 3 + 4j), (2 ** 53 + 1, "int64", 2 ** 53 + 1)])
def test_a_number_is_written_where_the_index_says_and_nowhere_else(number, dtype, stored, monkeypatch):
    forbid_the_device(monkeypatch)
    expected = np.zeros((2, 3, 4), dtype=dtype)
    t = Tensor.from_numpy(expected.copy(), device="cpu")
    for key in ((..., slice(1, 3)), (1, ..., 0), (0, 2, 3)):
        t[key] = number
        expected[key] = stored
    assert np.array_equal(t.numpy(), expected)


@pytest.mark.parametrize("number", [np.int64(200), np.int16(-3), np.uint8(255), np.int32(70000)])
@pytest.mark.parametrize("dtype", ["int32", "int64", "float32", "float64"])
def test_a_numpy_whole_number_is_written_whole(number, dtype, monkeypatch):
    forbid_the_device(monkeypatch)
    t = Tensor.from_numpy(np.zeros(3, dtype=dtype), device="cpu")
    t[1:] = number
    t[:1].fill_(number)
    assert t.numpy().tolist() == [int(number)] * 3


@pytest.mark.parametrize("wrong", ["a", None, [1.0], (1, 2), np.array([1.0, 2.0]), object()])
def test_what_is_no_number_and_no_tensor_is_refused_with_its_type(wrong, monkeypatch):
    forbid_the_device(monkeypatch)
    t = Tensor.from_numpy(np.ones(3, dtype=np.float32), device="cpu")
    for write in (lambda: t.__setitem__(..., wrong), lambda: t.fill_(wrong), lambda: t.copy_(wrong)):
        with pytest.raises(TypeError, match=type(wrong).__name__):
            write()
    assert np.array_equal(t.numpy(), np.ones(3))


def test_an_asynchronous_move_to_no_known_device_is_refused(monkeypatch):
    class Elsewhere:
        type, index = "nowhere", 0
    forbid_the_device(monkeypatch)
    with pytest.raises(ValueError, match="nowhere"):
        Tensor.from_numpy(np.ones(3, dtype=np.float32), device="cpu").to(Elsewhere(), non_blocking=True)


@pytest.mark.parametrize("at", ["cpu", 0])
@pytest.mark.parametrize("dtype", DTYPES)
def test_item_reads_the_element_of_every_dtype(dtype, at, request):
    if at == "cpu":
        forbid_the_device(request.getfixturevalue("monkeypatch"))
    else:
        request.getfixturevalue("card")
        _on_a_card(dtype)
    kind = dtype if dtype.startswith("complex") else np.float32
    number = {"bool": True, "uint8": 200, "complex64": 1.5 - 2j, "complex128": 1.5 - 2j}.get(
        dtype, -1.5 if "float" in dtype else -7)
    got = Tensor.from_numpy(np.array([0, number], dtype=kind), device=at).to(dtype)[1].item()
    assert got == number and type(got) is type(number)


def _cast_operand_scalar(dtype, number):
    """Exact IEEE-754 float cast (overflowing to +/-inf) or two's-complement low bits of int64."""
    if dtype == "bfloat16":
        with np.errstate(over="ignore"):
            return float(bf16_bits_to_f32(f32_to_bf16_bits(np.array(np.float32(float(number)), dtype=np.float32))).item())
    if dtype.startswith("float"):
        with np.errstate(over="ignore"):
            return float(np.dtype(dtype).type(float(number)))
    return int(np.array(number, dtype=np.int64).astype(np.dtype(dtype)).item())


@pytest.mark.parametrize("dtype", [d for d in DTYPES if d.startswith(("float", "bfloat", "int", "uint"))])
def test_a_number_an_operation_takes_is_torch_s(dtype):
    """The element a number is as an operand: an infinity past a real dtype's range, the low bits of a whole number."""
    from nbxtensor.tensor import _number_for
    for number in _operands(dtype):
        want = _cast_operand_scalar(dtype, number)
        got = _cast_operand_scalar(dtype, _number_for(DType[dtype], number, "operand"))
        assert got == want or (got != got and want != want), (number, got, want)


@pytest.mark.parametrize("dtype", ["int8", "uint8", "int64"])
def test_a_whole_number_no_integer_tensor_holds_is_refused_and_not_wrapped(dtype):
    """Past 64 bits a number is no element whose low bits could be read: `2**70 - booleans` is an error, not -1."""
    from nbxtensor.tensor import _number_for
    for number in (2 ** 63, -2 ** 63 - 1, 2 ** 70):
        with pytest.raises(OverflowError, match=dtype):
            _number_for(DType[dtype], number, "operand")
    low = _number_for(DType[dtype], -2 ** 63, "operand")
    assert low == (-2 ** 63 if dtype == "int64" else 0)


def test_each_part_of_a_complex_operand_past_the_range_is_an_infinity():
    from nbxtensor.tensor import _number_for
    assert _number_for(DType.complex64, complex(1e39, -1e39), "operand") == complex(float("inf"), float("-inf"))
    with pytest.raises(RuntimeError, match="complex64|float32"):
        _number_for(DType.complex64, complex(1e39, 0.0))


def _card_and_ref(dtype, values):
    """The same values on the card and as a NumPy reference array (float32 for bfloat16)."""
    if dtype == "bfloat16":
        host = np.array(values, dtype=np.float32)
        return Tensor.from_numpy(host, device=0).to("bfloat16"), bf16_bits_to_f32(f32_to_bf16_bits(host))
    host = np.array(values, dtype=np.dtype(dtype))
    return Tensor.from_numpy(host, device=0), host


def _same_np(ours, expected, expected_dtype):
    name = ours.nbx_dtype.name.rstrip("_")
    assert name == expected_dtype, (name, expected_dtype)
    got = ours.to("float32").numpy() if name == "bfloat16" else ours.numpy()
    return np.array_equal(got, expected, equal_nan=ours.is_floating_point())


def _where_expected(dtype, here, base_np, number, number_first):
    """Analytical NumPy oracle for where(here, number, t) / where(here, t, number); None when refused."""
    if dtype == "bool":
        if isinstance(number, bool):
            out_dt = "bool"
        elif isinstance(number, int):
            out_dt = "int64"
        else:
            out_dt = "float32"
    elif dtype.startswith(("int", "uint")):
        out_dt = "float32" if isinstance(number, float) else dtype
    else:
        out_dt = dtype
    scalar = _expected_fill_scalar(out_dt, number, how="index")
    if scalar is None:
        return None, out_dt
    if out_dt == "bfloat16":
        t_arr = base_np.astype(np.float32)
        s_val = float(bf16_bits_to_f32(np.array(scalar, dtype=np.uint16)).item())
        out = np.where(here, s_val, t_arr) if number_first else np.where(here, t_arr, s_val)
        return out.astype(np.float32), out_dt
    t_arr = base_np.astype(np.dtype(out_dt))
    out = np.where(here, scalar, t_arr) if number_first else np.where(here, t_arr, scalar)
    return out.astype(np.dtype(out_dt)), out_dt


@pytest.mark.parametrize("dtype", [d for d in DTYPES if not d.startswith("complex")])
def test_where_beside_a_number_is_torch_s(dtype, card):
    """An infinity past a half's range, a refusal past every other's; a whole number beside booleans is an int64."""
    from nbxtensor._impl.ops.index_wrappers import where_wrapper
    _on_a_card(dtype)
    t, r = _card_and_ref(dtype, [1, 0, 1, 1])
    here = np.array([True, False, True, False])
    c = Tensor.from_numpy(here, device=0)
    for number in (*_operands(dtype), 2.5, True):
        for number_first, ours in ((True, lambda: where_wrapper(c, number, t)),
                                   (False, lambda: where_wrapper(c, t, number))):
            want, out_dt = _where_expected(dtype, here, r, number, number_first)
            if want is None:
                with pytest.raises(RuntimeError, match=dtype):
                    ours()
                continue
            assert _same_np(ours(), want, out_dt), number


def _cast_float_arr(arr, dtype):
    with np.errstate(over="ignore"):
        if dtype == "bfloat16":
            return bf16_bits_to_f32(f32_to_bf16_bits(np.asarray(arr, dtype=np.float32)))
        return np.asarray(arr, dtype=np.dtype(dtype))


@pytest.mark.parametrize("name", ["sub", "div", "remainder"])
@pytest.mark.parametrize("dtype", ["float16", "bfloat16", "float32"])
def test_a_first_number_past_the_range_is_an_infinity_as_torch_s(name, dtype, card):
    """An infinity in the operation; the operator `number / tensor` is the reciprocal times the number, which may fit."""
    from nbxtensor import functional
    t, r = _card_and_ref(dtype, [1, 4, -2, 0.5])
    for number in (1e5, -1e5, 65520.0, -3.4028234663852886e38, 1e39, -1e39, float("inf")):
        if dtype != "float16" and abs(number) <= 1e5 or dtype == "float32" and abs(number) < 1e39:
            continue                                         # in range: the operation's own rounding is not this rule
        n_cast = _cast_float_arr(number, dtype)
        with np.errstate(invalid="ignore", divide="ignore", over="ignore"):
            if name == "sub":
                want = _cast_float_arr(n_cast.astype(np.float64) - r.astype(np.float64), dtype)
            elif name == "div":
                want = _cast_float_arr(n_cast.astype(np.float64) / r.astype(np.float64), dtype)
            else:
                want = _cast_float_arr(np.remainder(n_cast.astype(np.float64), r.astype(np.float64)), dtype)
        assert _same_np(getattr(functional, name)(number, t), want, dtype), number
        if name == "div":
            with np.errstate(invalid="ignore", divide="ignore", over="ignore"):
                want_op = _cast_float_arr(np.float32(number) / r.astype(np.float32), dtype)
            assert _same_np(number / t, want_op, dtype), number


@pytest.mark.parametrize("name", ["sub", "bitwise_and", "bitwise_or"])
@pytest.mark.parametrize("dtype", ["int8", "uint8", "int16", "int32"])
def test_a_host_element_past_the_range_keeps_its_low_bits_as_torch_s(name, dtype, card):
    """A 0-d tensor takes the dtype of the tensor beside it; a Python number past it is refused by name (README)."""
    from nbxtensor._impl.ops import elementwise_wrappers as W
    ours = getattr(W, name if name == "sub" else name + "_wrapper")
    t, r = _card_and_ref(dtype, [1, 3, 100, 45])
    for number in _operands(dtype):
        element = np.array(number, dtype=np.int64)
        wrapped = element.astype(np.dtype(dtype))
        with np.errstate(over="ignore"):
            if name == "sub":
                want = (wrapped - r).astype(np.dtype(dtype))
            elif name == "bitwise_and":
                want = np.bitwise_and(wrapped, r).astype(np.dtype(dtype))
            else:
                want = np.bitwise_or(wrapped, r).astype(np.dtype(dtype))
        assert _same_np(ours(Tensor.from_numpy(element, device="cpu"), t), want, dtype), number
    with pytest.raises(OverflowError, match=dtype):
        ours(2 ** 40, t)


@pytest.mark.parametrize("name, torch_name", [("logical_and_wrapper", "logical_and"), ("logical_or_wrapper", "logical_or"),
                                              ("logical_xor_wrapper", "logical_xor")])
@pytest.mark.parametrize("scalar", [0, 0.5, 300, -1, True])
def test_a_logical_operation_reads_whether_its_number_is_zero(name, torch_name, scalar):
    from nbxtensor._impl.ops import elementwise_wrappers as W
    a = np.array([0, 1, 7], dtype=np.uint8)
    got = getattr(W, name)(Tensor.from_numpy(a, device=0), scalar).numpy()
    assert np.array_equal(got, getattr(np, torch_name)(a, scalar))


@pytest.mark.parametrize("dtype", ["int8", "uint8", "bool", "int32", "float16"])
def test_the_unwritten_mark_of_a_selection_fits_every_dtype(dtype, monkeypatch):
    from nbxtensor._impl.ops.index_wrappers import index_select_wrapper
    monkeypatch.setenv("NBX_INDEX_SELECT_SENTINEL", "1")
    a = np.array([[0, 1, 0], [1, 1, 0]], dtype=dtype)
    got = index_select_wrapper(Tensor.from_numpy(a, device=0), 1, Tensor.from_numpy(np.array([2, 1]), device=0))
    assert np.array_equal(got.numpy(), a[:, [2, 1]])


@pytest.mark.parametrize("dtype", ["int8", "uint8", "bool", "int32", "float16"])
def test_the_unwritten_entries_of_a_selection_are_counted(dtype, monkeypatch, caplog):
    """A selection whose kernel writes nothing leaves its mark everywhere, booleans included."""
    from nbxtensor._impl.ops import index_wrappers
    monkeypatch.setenv("NBX_INDEX_SELECT_SENTINEL", "1")

    class Nothing:
        def __getitem__(self, grid):
            return lambda *args, **kwargs: None
    monkeypatch.setattr(index_wrappers, "index_select_kernel", Nothing())
    a = np.array([[0, 1, 0], [1, 1, 0]], dtype=dtype)
    with caplog.at_level("DEBUG", logger=index_wrappers._log.name):
        index_wrappers.index_select_wrapper(Tensor.from_numpy(a, device=0), 1,
                                            Tensor.from_numpy(np.array([2, 1]), device=0))
    assert "4/4 output elements UNWRITTEN" in caplog.text


@pytest.mark.parametrize("dtype", DTYPES)
def test_ones_are_one_in_every_dtype(dtype, card):
    import nbxtensor
    from nbxtensor import tensor
    _on_a_card(dtype)
    from nbxtensor._impl.ops.dispatch import _create_ones, _create_ones_like
    of_library = DType[dtype.replace("bool", "bool_")]
    for made in (nbxtensor.ones((2, 5), dtype=dtype), tensor.ones((2, 5), of_library), _create_ones((2, 5), dtype=dtype),
                 _create_ones_like(nbxtensor.zeros((2, 5), dtype=dtype))):
        host = made.to("float32") if dtype == "bfloat16" else made
        assert np.array_equal(host.numpy(), np.ones((2, 5)))


@pytest.mark.cardless
def test_a_host_without_a_gpu_runtime_gets_one_message_once(tmp_path, monkeypatch):
    """The refusal asks no runtime which cards it shows: the question came back to the refusal, a hundred levels deep."""
    from nbxtensor.backend import install_help
    card = tmp_path / "0000:03:00.0"
    card.mkdir()
    for name, text in (("class", "0x030000"), ("vendor", "0x10de"), ("device", "0x1db4")):
        (card / name).write_text(text + "\n")
    asked = []
    monkeypatch.setattr(install_help, "_loads", lambda names: False)
    monkeypatch.setattr(install_help, "_visible_bus_ids", lambda: asked.append(1) or set())
    message = install_help.no_runtime_message(str(tmp_path))
    assert asked == [] and message.count("No GPU runtime found") == 1 and message.count("install with:") == 1
    install_help.report(str(tmp_path))
    assert asked == [1]                                               # a direct report still asks which cards are shown
