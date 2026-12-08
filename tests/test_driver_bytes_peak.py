"""`nbxtensor.memory.driver_bytes_peak()` reads the max driver-level peak across devices, distinct from `bytes_peak`."""
from __future__ import annotations

import pytest

pytestmark = pytest.mark.cardless

from nbxtensor import memory
from nbxtensor.memory.allocator import DeviceAllocator


def test_driver_bytes_peak_returns_max_across_devices_or_none(monkeypatch) -> None:
    monkeypatch.setattr(DeviceAllocator, "_cuda_peak_bytes", {})
    assert memory.driver_bytes_peak() is None

    monkeypatch.setattr(DeviceAllocator, "_cuda_peak_bytes", {0: 128, 1: 512})
    assert memory.driver_bytes_peak() == 512
