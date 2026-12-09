"""Device.parse, device.select, device.select_for_launch, and DeviceAllocator.set_device normalize specifiers."""
from __future__ import annotations

import pytest

from nbxtensor import device as nbx_device
from nbxtensor.errors import DeviceNotNamed
from nbxtensor.memory.allocator import DeviceAllocator
from nbxtensor.memory.metal import MetalMemory


class _FakeRt:
    def __init__(self):
        self.selected = []

    def set_device(self, idx):
        self.selected.append(idx)
        return 0


@pytest.mark.parametrize("text,kind,index", [
    ("metal", "metal", 0),
    ("metal:0", "metal", 0),
    ("mps", "metal", 0),
    ("mps:0", "metal", 0),
    ("cuda:1", "cuda", 1),
    ("rocm:2", "hip", 2),
    ("hip", "hip", 0),
    ("xpu:0", "xpu", 0),
])
def test_device_parse_accepts_kinds_and_aliases(text, kind, index):
    d = nbx_device.Device.parse(text)
    assert d == nbx_device.Device(kind, index)


@pytest.mark.parametrize("bad", [
    "cuda:abc", "mps:-1", "", "unknown:0", "fgp:cuda:0,cuda:1",
])
def test_device_parse_rejects_invalid_strings(bad):
    with pytest.raises(DeviceNotNamed):
        nbx_device.Device.parse(bad)


def test_select_and_select_for_launch_on_metal_accept_mps_and_refuse_mismatch(monkeypatch):
    rt = _FakeRt()
    mem = MetalMemory(rt)
    import nbxtensor.memory.allocator as alloc_mod
    monkeypatch.setattr(alloc_mod._rt, "device_memory", lambda: mem)
    monkeypatch.setattr(alloc_mod._rt, "gpu_backend", lambda: "metal")
    launched = []
    monkeypatch.setattr(DeviceAllocator, "ensure_launch_device", staticmethod(lambda idx: launched.append(idx)))

    nbx_device.select("mps:0")
    nbx_device.select("mps")
    nbx_device.select(nbx_device.Device("metal", 0))
    nbx_device.select(0)
    DeviceAllocator.set_device("mps:0")
    assert rt.selected == [0, 0, 0, 0, 0]

    nbx_device.select_for_launch("mps:0")
    nbx_device.select_for_launch(0)
    assert launched == [0, 0]

    for bad in ("cuda:1", "rocm:0", "xpu:0", "cpu", "cpu:0", "metal:x", -1, True):
        with pytest.raises(DeviceNotNamed):
            nbx_device.select(bad)
        with pytest.raises(DeviceNotNamed):
            nbx_device.select_for_launch(bad)
