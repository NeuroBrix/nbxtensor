"""Shared NumPy host buffers for Triton's CPU interpreter (`TRITON_INTERPRET=1`) and pure-NumPy IEEE-754 bfloat16 bit
conversions (round-to-nearest-even, independent of `nbxtensor.dtype.convert`)."""
from __future__ import annotations

import numpy as np


def f32_to_bf16_bits(arr: np.ndarray) -> np.ndarray:
    """Pure-NumPy IEEE-754 round-to-nearest-even float32 -> bfloat16 uint16 bit pattern."""
    a = np.asarray(arr, dtype=np.float32)
    u = a.view(np.uint32)
    is_nan = (u & np.uint32(0x7FFFFFFF)) > np.uint32(0x7F800000)
    lsb = (u >> np.uint32(16)) & np.uint32(1)
    rounded = (u + np.uint32(0x7FFF) + lsb) >> np.uint32(16)
    qnan = (u >> np.uint32(16)) | np.uint32(0x0040)
    return np.where(is_nan, qnan, rounded).astype(np.uint16)


def bf16_bits_to_f32(bits: np.ndarray) -> np.ndarray:
    """Pure-NumPy bfloat16 uint16 bit pattern -> float32."""
    u = np.asarray(bits, dtype=np.uint16).astype(np.uint32) << np.uint32(16)
    return u.view(np.float32)


class _InterpStorage:
    def __init__(self, arr: np.ndarray):
        self._arr = arr

    def data_ptr(self) -> int:
        return self._arr.ctypes.data

    def cpu(self):
        return self

    def copy_(self, other) -> None:
        if other._arr is not self._arr:
            np.copyto(self._arr, other._arr)


class _InterpBuffer:
    """NumPy host buffer (contiguous or strided view) exposing the protocol Triton's CPU interpreter expects."""

    def __init__(self, arr: np.ndarray, dtype_name: str | None = None, offset: int = 0,
                 shape=None, strides=None, storage: _InterpStorage | None = None):
        self._arr = arr
        self._dtype_name = dtype_name or str(arr.dtype)
        self._offset = offset
        self._shape = tuple(arr.shape) if shape is None else tuple(shape)
        self._strides = tuple(s // arr.itemsize for s in arr.strides) if strides is None else tuple(strides)
        self._storage = _InterpStorage(arr) if storage is None else storage

    @property
    def dtype(self) -> str:
        return self._dtype_name

    @property
    def shape(self) -> tuple[int, ...]:
        return self._shape

    def dim(self) -> int:
        return len(self._shape)

    def size(self, dim: int | None = None):
        return self._shape if dim is None else self._shape[dim]

    def stride(self, dim: int | None = None):
        return self._strides if dim is None else self._strides[dim]

    def storage_offset(self) -> int:
        return self._offset

    def data_ptr(self) -> int:
        return self._storage.data_ptr() + self._offset * self._arr.itemsize

    def untyped_storage(self) -> _InterpStorage:
        return self._storage

    def new_empty(self, *_a, **_k):
        return _InterpBuffer(self._arr, self._dtype_name, storage=self._storage)

    def set_(self, storage: _InterpStorage, offset: int, size, stride):
        self._arr = storage._arr
        self._storage = storage
        self._offset = offset
        self._shape = tuple(size)
        self._strides = tuple(stride)
        return self

    def numpy(self) -> np.ndarray:
        return self._arr

    def to_f32(self) -> np.ndarray:
        if self._dtype_name == "bfloat16":
            return bf16_bits_to_f32(self._arr).reshape(self._shape)
        return self._arr.astype(np.float32).reshape(self._shape)


def empty_buf(shape, dtype_name: str) -> _InterpBuffer:
    if dtype_name == "bfloat16":
        return _InterpBuffer(np.empty(shape, dtype=np.uint16), "bfloat16")
    return _InterpBuffer(np.empty(shape, dtype=np.dtype(dtype_name)), dtype_name)


def as_buf(arr: np.ndarray, dtype_name: str) -> _InterpBuffer:
    if dtype_name == "bfloat16":
        bits = f32_to_bf16_bits(np.ascontiguousarray(arr, np.float32))
        return _InterpBuffer(np.ascontiguousarray(bits), "bfloat16")
    return _InterpBuffer(np.ascontiguousarray(arr, dtype=np.dtype(dtype_name)), dtype_name)


def as_view(arr: np.ndarray, dtype_name: str, base_storage: _InterpStorage | None = None) -> _InterpBuffer:
    base = np.ascontiguousarray(arr) if base_storage is None else base_storage._arr
    storage = _InterpStorage(base) if base_storage is None else base_storage
    offset = (arr.ctypes.data - base.ctypes.data) // arr.itemsize
    strides = tuple(s // arr.itemsize for s in arr.strides)
    return _InterpBuffer(base, dtype_name, offset=offset, shape=arr.shape, strides=strides, storage=storage)
