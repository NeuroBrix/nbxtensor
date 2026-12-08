"""A failed allocation whose driver memory read is 0/0 is unreadable / has no context, never a 1-byte OOM."""
from __future__ import annotations

import pytest

pytestmark = pytest.mark.cardless

from nbxtensor.errors import DeviceUnreadable, OutOfDeviceMemory
from nbxtensor.memory.allocator import DeviceAllocator


class _FakeUnreadableDM:
    def __init__(self, rc: int = 0, free_b: int = 0, total_b: int = 0) -> None:
        self._res = (rc, free_b, total_b)

    def mem_get_info(self):
        return self._res


@pytest.mark.parametrize("rc", [0, 100])
def test_oom_with_0_0_driver_read_reports_device_unreadable_no_context(rc: int, monkeypatch) -> None:
    monkeypatch.setattr(DeviceAllocator, "clear_last_error", staticmethod(lambda: None))
    exc = DeviceAllocator._oom(0, 1, 2, _FakeUnreadableDM(rc=rc, free_b=0, total_b=0))
    assert not isinstance(exc, OutOfDeviceMemory), (
        f"0/0 driver read returned {type(exc).__name__} instead of DeviceUnreadable"
    )
    assert isinstance(exc, DeviceUnreadable), f"Expected DeviceUnreadable, got {type(exc).__name__}"
    assert "device unreadable / no context" in str(exc).lower()


class _FakeRaisingDM:
    def mem_get_info(self):
        raise RuntimeError("mem_get_info unavailable")


def test_oom_when_mem_get_info_raises_keeps_device_oom_error(monkeypatch) -> None:
    monkeypatch.setattr(DeviceAllocator, "clear_last_error", staticmethod(lambda: None))
    exc = DeviceAllocator._oom(0, 1024, 2, _FakeRaisingDM())
    assert isinstance(exc, OutOfDeviceMemory)
    assert not isinstance(exc, DeviceUnreadable)
    msg = str(exc)
    assert "GPU malloc failed (error 2) for 1024 bytes" in msg
    assert "driver_free=0MB / driver_total=0MB" in msg
