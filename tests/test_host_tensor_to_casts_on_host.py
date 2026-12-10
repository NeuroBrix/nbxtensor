"""Card-less contract tests for `Tensor.to(dtype)` on host (`cpu`) tensors."""
from __future__ import annotations

import ctypes
import numpy as np
import pytest

from nbxtensor.dtype import DType
from nbxtensor.dtype.convert import bf16_bits_to_f32, f32_to_bf16_bits
from nbxtensor.memory.allocator import DeviceAllocator
from nbxtensor.tensor import Tensor


def _host_tensor_from_numpy(arr: np.ndarray, dtype: DType, *, pinned: bool = False) -> Tensor:
    t = Tensor.empty_host(arr.shape, dtype, pinned=pinned)
    if t._nbytes > 0:
        src = np.ascontiguousarray(arr)
        ctypes.memmove(t.data_ptr(), src.ctypes.data, t._nbytes)
    return t


def test_host_tensor_to_casts_contiguous_without_device_launch():
    arr = np.array([[1.25, -2.5], [3.75, 0.0]], dtype=np.float32)
    t = _host_tensor_from_numpy(arr, DType.float32)
    out = t.to(DType.float16)
    assert out._device == "cpu"
    assert out.nbx_dtype == DType.float16
    assert np.allclose(out.numpy(), arr.astype(np.float16))


def test_host_tensor_to_handles_non_contiguous_strided_view():
    arr = np.arange(6, dtype=np.float32).reshape(2, 3)
    t = _host_tensor_from_numpy(arr, DType.float32).transpose(0, 1)
    assert not t.is_contiguous()
    out = t.to(DType.int32)
    assert out._device == "cpu"
    assert out.nbx_dtype == DType.int32
    assert np.array_equal(out.numpy(), arr.T.astype(np.int32))


def test_host_tensor_to_handles_zero_numel_tensor():
    t = Tensor.empty_host((0, 4), DType.float32)
    out = t.to(DType.float16)
    assert out._device == "cpu"
    assert out.nbx_dtype == DType.float16
    assert out.shape == (0, 4)
    assert out._numel == 0


def test_host_tensor_to_bfloat16_round_trip():
    arr = np.array([-1.5, 0.0, 2.25, 128.0], dtype=np.float32)
    t = _host_tensor_from_numpy(arr, DType.float32)
    bf = t.to(DType.bfloat16)
    assert bf._device == "cpu"
    assert bf.nbx_dtype == DType.bfloat16
    raw_u16 = np.ctypeslib.as_array(
        ctypes.cast(bf.data_ptr(), ctypes.POINTER(ctypes.c_uint16)), shape=arr.shape
    ).copy()
    assert np.array_equal(raw_u16, f32_to_bf16_bits(arr))
    back = bf.to(DType.float32)
    assert back._device == "cpu"
    assert np.array_equal(back.numpy(), bf16_bits_to_f32(raw_u16))


def test_host_tensor_to_float16_saturates_finite_and_preserves_nonfinite():
    arr = np.array([-3.39e38, 1.0e38, float("-inf"), float("inf"), float("nan"), 42.5], dtype=np.float32)
    t = _host_tensor_from_numpy(arr, DType.float32)
    out = t.to(DType.float16).numpy()
    assert out[0] == np.float16(-65504.0)
    assert out[1] == np.float16(65504.0)
    assert np.isneginf(out[2])
    assert np.isposinf(out[3])
    assert np.isnan(out[4])
    assert out[5] == np.float16(42.5)


def test_host_tensor_to_bool_conversion():
    arr = np.array([0.0, -3.5, 0.0, 1.0], dtype=np.float32)
    t = _host_tensor_from_numpy(arr, DType.float32)
    b = t.to(DType.bool_)
    assert b._device == "cpu"
    assert b.nbx_dtype == DType.bool_
    assert np.array_equal(b.numpy(), np.array([False, True, False, True], dtype=np.bool_))
    back = b.to(DType.int32)
    assert np.array_equal(back.numpy(), np.array([0, 1, 0, 1], dtype=np.int32))


def test_host_tensor_to_complex_preserves_real_target_and_casts_complex():
    arr = np.array([1.0 + 2.0j, -3.0 + 4.0j], dtype=np.complex64)
    t = _host_tensor_from_numpy(arr, DType.complex64)
    assert t.to(DType.float32) is t
    c128 = t.to(DType.complex128)
    assert c128._device == "cpu"
    assert c128.nbx_dtype == DType.complex128
    assert np.allclose(c128.numpy(), arr.astype(np.complex128))


def test_host_tensor_to_float64_on_host_when_backend_lacks_fp64(monkeypatch):
    monkeypatch.setattr("nbxtensor.tensor._caps.backend_has_fp64", lambda: False)
    arr = np.array([1.25, -777.0], dtype=np.float64)
    t = _host_tensor_from_numpy(arr, DType.float64)
    out = t.to(DType.float32)
    assert out._device == "cpu"
    assert out.nbx_dtype == DType.float32
    assert np.allclose(out.numpy(), arr.astype(np.float32))


def test_host_tensor_to_preserves_pinned_backing(monkeypatch):
    buffers = {}

    def fake_malloc(nbytes: int) -> int:
        buf = (ctypes.c_ubyte * nbytes)()
        ptr = ctypes.addressof(buf)
        buffers[ptr] = buf
        return ptr

    def fake_free(ptr: int) -> None:
        buffers.pop(ptr, None)

    monkeypatch.setattr(DeviceAllocator, "malloc_host_pinned", staticmethod(fake_malloc))
    monkeypatch.setattr(DeviceAllocator, "free_host_pinned", staticmethod(fake_free))

    arr = np.array([1.0, 2.0, 3.0], dtype=np.float32)
    t = _host_tensor_from_numpy(arr, DType.float32, pinned=True)
    out = t.to(DType.float16)
    assert out._device == "cpu"
    assert out._pinned is True
    assert out.nbx_dtype == DType.float16
    assert np.allclose(out.numpy(), arr.astype(np.float16))
