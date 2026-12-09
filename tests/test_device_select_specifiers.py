"""Device selection and memory set_device normalize device specifiers and reject mismatches."""
from __future__ import annotations

import threading

import pytest

from nbxtensor import device as nbx_device
from nbxtensor.backend.level_zero import LevelZeroRuntime
from nbxtensor.memory.allocator import DeviceAllocator
from nbxtensor.memory.device_memory import AbiMemory
from nbxtensor.memory.metal import MetalMemory


class _FakeRt:
    def __init__(self):
        self.selected = []

    def set_device(self, idx):
        self.selected.append(idx)
        return 0

    def cudaSetDevice(self, c_idx):
        self.selected.append(c_idx.value)
        return 0

    def hipSetDevice(self, c_idx):
        self.selected.append(c_idx.value)
        return 0


@pytest.mark.parametrize("spec,expected", [
    (0, 0),
    ("mps", 0),
    ("mps:0", 0),
    ("metal", 0),
    ("metal:0", 0),
    (nbx_device.Device("metal", 0), 0),
])
def test_metal_set_device_accepts_metal_and_mps_specifiers(spec, expected):
    rt = _FakeRt()
    mem = MetalMemory(rt)
    assert mem.set_device(spec) == 0
    assert rt.selected == [expected]


@pytest.mark.parametrize("bad", [
    "cuda:0", "cuda", "rocm:0", "hip:0", "xpu:0", "cpu", "cpu:0",
    "mps:abc", "mps:-1", "", -1, True, "unknown:0",
])
def test_metal_set_device_rejects_mismatched_or_invalid_specifiers(bad):
    mem = MetalMemory(_FakeRt())
    with pytest.raises(ValueError):
        mem.set_device(bad)


def test_ctypes_device_memory_accepts_matching_and_rejects_mismatched():
    rt_cuda = _FakeRt()
    cuda_mem = AbiMemory(rt_cuda, {"set_device": "cudaSetDevice"})
    assert cuda_mem.set_device("cuda:1") == 0
    assert cuda_mem.set_device("cuda") == 0
    assert rt_cuda.selected == [1, 0]
    with pytest.raises(ValueError):
        cuda_mem.set_device("mps:0")

    rt_hip = _FakeRt()
    hip_mem = AbiMemory(rt_hip, {"set_device": "hipSetDevice"})
    assert hip_mem.set_device("rocm:0") == 0
    assert hip_mem.set_device("hip:2") == 0
    assert rt_hip.selected == [0, 2]
    with pytest.raises(ValueError):
        hip_mem.set_device("cuda:0")


def test_level_zero_set_device_accepts_xpu_and_rejects_mismatched():
    l0 = LevelZeroRuntime.__new__(LevelZeroRuntime)
    l0._devices = [object(), object()]
    l0._thread = threading.local()
    assert l0.set_device("xpu:1") == 0
    assert l0._current == 1
    assert l0.set_device("xpu") == 0
    assert l0._current == 0
    with pytest.raises(ValueError):
        l0.set_device("cuda:0")


def test_device_select_and_allocator_normalize_mps_zero(monkeypatch):
    rt = _FakeRt()
    mem = MetalMemory(rt)
    import nbxtensor.memory.allocator as alloc_mod
    monkeypatch.setattr(alloc_mod._rt, "device_memory", lambda: mem)
    monkeypatch.setattr(alloc_mod._rt, "gpu_backend", lambda: "metal")
    nbx_device.select("mps:0")
    DeviceAllocator.set_device("mps")
    assert rt.selected == [0, 0]
