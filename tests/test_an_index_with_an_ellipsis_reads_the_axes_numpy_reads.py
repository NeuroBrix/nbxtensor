"""`Tensor.__getitem__` and `Tensor.__setitem__`: Ellipsis expands to as many full axes as are missing (including
zero), NumPy integers index like Python ints, and unsupported key types are refused with their type in the message.

Every view's shape, element offset, element strides, and values are compared against NumPy on 0D to 5D tensors,
without a GPU device."""
from __future__ import annotations

import numpy as np
import pytest

from _no_device import forbid_the_device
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


def test_ellipsis_on_permuted_non_contiguous_tensor(monkeypatch):
    forbid_the_device(monkeypatch)
    arr = np.arange(2 * 3 * 4 * 5, dtype=np.float32).reshape(2, 3, 4, 5)
    t = Tensor.from_numpy(arr.copy(), device="cpu").permute(2, 0, 3, 1)
    arr_p = arr.transpose(2, 0, 3, 1)
    for key in (..., (..., slice(-2, None)), (1, ..., -1), (slice(1, 3), ..., 0)):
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
    for bad in ((0, 1, 2), (slice(None), slice(None), slice(None)), (0, 1, 2, ...), (..., 0, 1, 2)):
        with pytest.raises(IndexError):
            _ = t2[bad]
    t0 = Tensor.from_numpy(np.array(1.0, dtype=np.float32), device="cpu")
    for bad in (0, slice(None), (0,), (0, ...)):
        with pytest.raises(IndexError):
            _ = t0[bad]


@pytest.mark.parametrize("bad_key, expected_type_name", [
    (None, "NoneType"),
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
