"""Public CPU host tensor doors work without a GPU runtime."""
from __future__ import annotations

import numpy as np
import pytest
import nbxtensor
from nbxtensor import DType, Device, Tensor
from nbxtensor.errors import NoGpuRuntime


def test_nbxtensor_tensor_and_from_numpy_cpu_work_without_gpu_runtime():
    arr = np.arange(6, dtype=np.float32).reshape(2, 3)

    try:
        t1 = nbxtensor.tensor(arr, device="cpu")
        t2 = nbxtensor.from_numpy(arr, device="cpu")
        t3 = Tensor.from_numpy(arr, device=Device("cpu", 0))
    except NoGpuRuntime as exc:
        pytest.fail(f"Unexpected NoGpuRuntime: {exc}")

    for t in (t1, t2, t3):
        assert t.shape == (2, 3)
        assert t.nbx_dtype == DType.float32
        assert t.device == Device("cpu", 0)
        assert np.array_equal(t.numpy(), arr)

    # Probe copy vs shared memory: tensor() copies, from_numpy() shares contiguous host array
    arr[0, 0] = 99.0
    assert t1.numpy()[0, 0] == 0.0
    assert t2.numpy()[0, 0] == 99.0
    assert t3.numpy()[0, 0] == 99.0


def test_nbxtensor_from_numpy_cpu_accepts_explicit_bf16_bits():
    bits = np.array([0x3F80, 0x4000], dtype=np.uint16)
    try:
        t = nbxtensor.from_numpy(bits, device="cpu", dtype=DType.bfloat16)
    except NoGpuRuntime as exc:
        pytest.fail(f"Unexpected NoGpuRuntime: {exc}")
    assert t.shape == (2,)
    assert t.nbx_dtype == DType.bfloat16
    assert t.device == Device("cpu", 0)
    assert t.data_ptr() != 0
