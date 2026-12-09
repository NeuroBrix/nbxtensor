"""Public CPU host tensor doors work without a GPU runtime."""
from __future__ import annotations

import numpy as np
import nbxtensor
from nbxtensor import DType, Device, Tensor


def test_nbxtensor_tensor_and_from_numpy_cpu_work_without_gpu_runtime():
    arr = np.arange(6, dtype=np.float32).reshape(2, 3)

    t1 = nbxtensor.tensor(arr, device="cpu")
    assert t1.shape == (2, 3)
    assert t1.nbx_dtype == DType.float32
    assert t1._device == "cpu"
    assert np.array_equal(t1.numpy(), arr)

    t2 = nbxtensor.from_numpy(arr, device="cpu")
    assert t2.shape == (2, 3)
    assert t2.nbx_dtype == DType.float32
    assert t2._device == "cpu"
    assert np.array_equal(t2.numpy(), arr)

    t3 = Tensor.from_numpy(arr, device=Device("cpu", 0))
    assert t3.shape == (2, 3)
    assert t3.nbx_dtype == DType.float32
    assert t3._device == "cpu"
    assert np.array_equal(t3.numpy(), arr)


def test_nbxtensor_from_numpy_cpu_accepts_explicit_bf16_bits():
    bits = np.array([0x3F80, 0x4000], dtype=np.uint16)
    t = nbxtensor.from_numpy(bits, device="cpu", dtype=DType.bfloat16)
    assert t.shape == (2,)
    assert t.nbx_dtype == DType.bfloat16
    assert t._device == "cpu"
    assert t.data_ptr() != 0
