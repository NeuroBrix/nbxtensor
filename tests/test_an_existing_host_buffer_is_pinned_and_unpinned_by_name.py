"""Page-locking an EXISTING host buffer and giving it back (`nbxtensor.memory.pin_host_buffer` / `unpin_host_buffer`):
every answer is a named result, never an exception, so a caller whose pinning is refused (a Windows WDDM limit, an
overlapping registration) falls back to pageable memory. Checked against driver stand-ins, no device; the last test
runs on a real Apple GPU when this machine has one.
"""

import numpy as np
import pytest

from nbxtensor.backend import runtime as R
from nbxtensor.memory import pin_host_buffer, unpin_host_buffer
from nbxtensor.memory import host_pin as H
from nbxtensor.memory.allocator import DeviceAllocator as DA
from nbxtensor.memory.device_memory import AbiMemory
from nbxtensor.memory.metal import MetalMemory


TABLE = {"host_register": "xHostRegister", "host_unregister": "xHostUnregister", "error_name": "xGetErrorName",
         "get_last_error": "xGetLastError"}


class FakeDriver:
    """A C-ABI runtime that page-locks host ranges: an overlap is refused (712), an unknown range too (713), and
    `refuse` makes every registration fail with that status (a WDDM limit, say)."""

    NAMES = {712: b"xErrorHostMemoryAlreadyRegistered", 713: b"xErrorHostMemoryNotRegistered",
             2: b"xErrorMemoryAllocation"}

    def __init__(self, refuse=0):
        self.refuse, self.ranges, self.calls = refuse, {}, []

    def xHostRegister(self, ptr, size, flags):
        self.calls.append(("register", ptr.value, size.value, flags.value))
        if self.refuse:
            return self.refuse
        lo, hi = ptr.value, ptr.value + size.value
        if any(lo < b + n and b < hi for b, n in self.ranges.items()):
            return 712
        self.ranges[lo] = size.value
        return 0

    def xHostUnregister(self, ptr):
        self.calls.append(("unregister", ptr.value))
        return 0 if self.ranges.pop(ptr.value, None) is not None else 713

    def xGetErrorName(self, rc):
        return self.NAMES.get(rc.value, b"xErrorUnknown")

    def xGetLastError(self):
        self.calls.append(("last_error",))
        return 0


def _install(monkeypatch, name, table, rt, memory):
    monkeypatch.setattr(R, "gpu_backend", lambda: name)
    monkeypatch.setattr(R, "backend_table", lambda: table)
    monkeypatch.setattr(R, "gpu_runtime", lambda: rt)
    monkeypatch.setattr(R, "device_memory", lambda: memory)


@pytest.fixture
def cuda_like(monkeypatch):
    drv = FakeDriver()
    _install(monkeypatch, "cuda", TABLE, drv, AbiMemory(drv, TABLE))
    return drv


def test_a_buffer_is_pinned_accounted_and_unpinned(cuda_like):
    buf = np.arange(4096, dtype=np.uint8)
    live = DA._host_pinned_live_bytes
    pin = pin_host_buffer(buf)
    assert pin.status == H.PINNED and pin.pinned and pin.device_visible
    assert pin.address == buf.ctypes.data and pin.nbytes == 4096 and pin.backend == "cuda"
    assert ("register", buf.ctypes.data, 4096, 0) in cuda_like.calls          # flags 0: the Default (portable, mapped)
    assert DA._host_pinned_live_bytes == live + 4096
    out = unpin_host_buffer(pin)
    assert out.status == H.UNPINNED and not out.pinned
    assert DA._host_pinned_live_bytes == live and not cuda_like.ranges


def test_a_read_only_buffer_and_an_address_are_pinned_too(cuda_like):
    data = bytes(range(256)) * 16
    pin = pin_host_buffer(data)
    assert pin.pinned and pin.nbytes == len(data)
    raw = np.zeros(1024, dtype=np.float32)
    by_address = pin_host_buffer(address=raw.ctypes.data, nbytes=raw.nbytes)
    assert by_address.pinned and by_address.nbytes == 4096
    assert unpin_host_buffer(pin).status == H.UNPINNED
    assert unpin_host_buffer(by_address).status == H.UNPINNED


def test_a_driver_refusal_is_named_and_never_raises(monkeypatch):
    drv = FakeDriver(refuse=2)
    _install(monkeypatch, "cuda", TABLE, drv, AbiMemory(drv, TABLE))
    live = DA._host_pinned_live_bytes
    pin = pin_host_buffer(np.zeros(64, dtype=np.uint8))
    assert pin.status == H.REFUSED and not pin.pinned and not pin.device_visible
    assert pin.code == 2 and "xErrorMemoryAllocation" in pin.reason
    assert ("last_error",) in drv.calls                       # the sticky error is cleared for the next launch check
    assert DA._host_pinned_live_bytes == live
    assert unpin_host_buffer(pin).status == H.NOT_PINNED and not any(c[0] == "unregister" for c in drv.calls)


def test_an_overlapping_registration_is_refused_by_name(cuda_like):
    buf = np.zeros(8192, dtype=np.uint8)
    first = pin_host_buffer(buf)
    second = pin_host_buffer(buf[:4096])
    assert first.pinned and second.status == H.REFUSED and "AlreadyRegistered" in second.reason
    unpin_host_buffer(first)


def test_a_double_unpin_answers_by_name_without_the_driver(cuda_like):
    pin = pin_host_buffer(np.zeros(128, dtype=np.uint8))
    assert unpin_host_buffer(pin).status == H.UNPINNED
    calls = len(cuda_like.calls)
    again = unpin_host_buffer(pin)
    assert again.status == H.NOT_PINNED and "already" in again.reason
    assert len(cuda_like.calls) == calls


def test_a_dropped_pin_gives_its_pages_back(cuda_like):
    buf = np.zeros(256, dtype=np.uint8)
    pin = pin_host_buffer(buf)
    assert cuda_like.ranges
    del pin
    assert not cuda_like.ranges


def test_an_empty_buffer_pins_nothing_and_says_so(cuda_like):
    pin = pin_host_buffer(b"")
    assert pin.status == H.EMPTY and not pin.pinned and not cuda_like.calls


class FakeMetal:
    def __init__(self, unified):
        self.has_unified_memory = unified


def test_unified_memory_is_a_no_op_that_says_so(monkeypatch):
    from nbxtensor.backend.metal_device import METAL_BACKEND
    _install(monkeypatch, "metal", METAL_BACKEND, FakeMetal(True), MetalMemory(FakeMetal(True)))
    live = DA._host_pinned_live_bytes
    pin = pin_host_buffer(np.zeros(64, dtype=np.uint8))
    assert pin.status == H.UNIFIED and not pin.pinned and pin.device_visible
    assert "unified memory" in pin.reason
    assert DA._host_pinned_live_bytes == live
    out = unpin_host_buffer(pin)
    assert out.status == H.NOT_PINNED and "unified memory" in out.reason


def test_a_metal_device_without_unified_memory_is_not_pinned_by_name(monkeypatch):
    from nbxtensor.backend.metal_device import METAL_BACKEND
    _install(monkeypatch, "metal", METAL_BACKEND, FakeMetal(False), MetalMemory(FakeMetal(False)))
    pin = pin_host_buffer(np.zeros(64, dtype=np.uint8))
    assert pin.status == H.UNSUPPORTED and not pin.device_visible and "metal" in pin.reason


def test_level_zero_has_no_call_and_says_which(monkeypatch):
    from nbxtensor.backend.level_zero import XPU_BACKEND
    _install(monkeypatch, "xpu", XPU_BACKEND, object(), AbiMemory(object(), XPU_BACKEND))
    pin = pin_host_buffer(np.zeros(64, dtype=np.uint8))
    assert pin.status == H.UNSUPPORTED and not pin.pinned and not pin.device_visible
    assert pin.reason == f"xpu: {XPU_BACKEND['host_register_absent']}"


def test_no_device_backend_is_a_named_answer(monkeypatch):
    def none():
        raise R.NoGpuRuntime("GPU runtime not found for cuda")
    monkeypatch.setattr(R, "device_memory", none)
    monkeypatch.setattr(R, "gpu_backend", none)
    pin = pin_host_buffer(np.zeros(64, dtype=np.uint8))
    assert pin.status == H.NO_BACKEND and "not found" in pin.reason


def test_a_caller_error_is_not_a_driver_answer():
    with pytest.raises(TypeError):
        pin_host_buffer()
    with pytest.raises(TypeError):
        pin_host_buffer(b"x", address=1, nbytes=1)
    with pytest.raises(TypeError):
        pin_host_buffer(np.zeros((4, 4), dtype=np.uint8)[:, 1])        # not contiguous: no one host range


def _real_metal():
    try:
        from nbxtensor.backend.metal_device import metal_device_available
        return metal_device_available() and R.gpu_backend() == "metal"
    except Exception:
        return False


@pytest.mark.skipif(not _real_metal(), reason="no Apple GPU on this machine")
def test_on_a_real_apple_gpu_a_host_buffer_is_the_named_no_op():
    buf = np.arange(1 << 20, dtype=np.uint8)
    pin = pin_host_buffer(buf)
    assert pin.status == H.UNIFIED and pin.device_visible and not pin.pinned and pin.backend == "metal"
    assert unpin_host_buffer(pin).status == H.NOT_PINNED
    assert int(buf[12345]) == 12345 % 256
