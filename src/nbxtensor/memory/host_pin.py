"""Page-lock (pin) a host buffer the application ALREADY holds, so the device reads it by DMA, and give it back.

One responsibility: answer, by name, what pinning one existing host range did on the backend in force. Never raises on
a backend's or a driver's answer — a refusal (a Windows WDDM limit on page-locked memory, an overlapping registration,
a backend without the call) is a result, so the caller keeps the bytes pageable and goes on.

Contract
  pin_host_buffer(buffer)                  -> HostPin    any C-contiguous buffer (numpy array, bytes, bytearray,
  pin_host_buffer(address=, nbytes=)       -> HostPin    memoryview), or a raw range the caller keeps alive
  unpin_host_buffer(pin)                   -> HostPin    the page-locking given back
  HostPin: status (one of the names below), backend, address, nbytes, code (the runtime's status, 0 none), reason
  (a sentence, "" when pinned); `pinned` (page-locked by this call) and `device_visible` (the device reads the bytes in
  place: pinned, or unified memory). A pin holds its buffer alive and gives its pages back when dropped.
  Refused by exception only: a caller error (no buffer, both forms, a non-contiguous buffer) — TypeError.

Decision (from the backend's own answers, `DeviceMemory.supports`, never a backend name):
  "host_register"  -> the runtime page-locks the range (CUDA cudaHostRegister / HIP hipHostRegister, flags Default:
                      portable and mapped under unified addressing), accounted as pinned by the allocator;
  else, the device shares the host's memory (`device_facts.host_shares_memory_with_device`, the one reader of that
                      fact: Metal on Apple silicon, an integrated card) -> already device-visible, a no-op that says so;
  neither          -> unsupported, with the backend table's `host_register_absent` sentence where it has one
                      (Level Zero: its specification has no such call).
Torch-free.
"""
from __future__ import annotations

import numpy as np

from nbxtensor.backend import runtime as _rt

PINNED = "pinned"                    # page-locked by this call
UNIFIED = "unified_memory"           # nothing to do: the device reads host memory in place
EMPTY = "empty"                      # zero bytes: nothing pinned
REFUSED = "refused"                  # the runtime refused (code and its name in `reason`)
UNSUPPORTED = "unsupported"          # the backend has no call that page-locks existing memory
NO_BACKEND = "no_backend"            # no device backend in this process
UNPINNED = "unpinned"                # given back
NOT_PINNED = "not_pinned"            # nothing to give back (never pinned, or given back already)


class HostPin:
    """What one pin or unpin did. A live pin (`status == PINNED`) keeps its buffer and unpins when dropped."""

    __slots__ = ("status", "backend", "address", "nbytes", "code", "reason", "_owner", "_live")

    def __init__(self, status, backend, address, nbytes, code=0, reason="", owner=None, live=False):
        self.status, self.backend, self.address, self.nbytes = status, backend, int(address), int(nbytes)
        self.code, self.reason, self._owner, self._live = int(code), reason, owner, live

    @property
    def pinned(self) -> bool:
        return self.status == PINNED

    @property
    def device_visible(self) -> bool:
        return self.status in (PINNED, UNIFIED)

    def __repr__(self):
        why = f", {self.reason}" if self.reason else ""
        return f"HostPin({self.status}, {self.backend}, {self.nbytes} bytes at {self.address:#x}{why})"

    def __del__(self):
        if getattr(self, "_live", False):
            try:
                _give_back(self)
            except Exception:       # interpreter shutdown: the runtime may be gone, the process gives the pages back
                pass


def _span(buffer, address, nbytes):
    """(address, nbytes, owner) of the range asked: a buffer's own, or the caller's raw range."""
    if (buffer is None) == (address is None):
        raise TypeError("pin_host_buffer: give a buffer, or address= and nbytes=, not both and not neither")
    if buffer is None:
        if nbytes is None or int(nbytes) < 0:
            raise TypeError("pin_host_buffer: address= needs nbytes= (>= 0)")
        return int(address), int(nbytes), None
    view = memoryview(buffer)
    if not view.c_contiguous:
        raise TypeError("pin_host_buffer: the buffer is not contiguous, so it is not one host range")
    if view.nbytes == 0:
        return 0, 0, buffer
    flat = np.frombuffer(view.cast("B"), dtype=np.uint8)
    return int(flat.__array_interface__["data"][0]), int(view.nbytes), buffer


def _memory():
    """(backend name, its DeviceMemory, its table), or (None, None, the reason there is none)."""
    try:
        return _rt.gpu_backend(), _rt.device_memory(), _rt.backend_table()
    except (RuntimeError, OSError, ImportError) as exc:
        return None, None, f"no device backend in this process: {exc}"


def _shares_host_memory() -> bool:
    """The device's own answer to whether it reads host memory in place (`device_facts.host_shares_memory_with_device`,
    the library's one reader of that fact). A device that cannot answer is not counted as sharing: the pin then answers
    `unsupported` by name."""
    from nbxtensor.backend.device_facts import host_shares_memory_with_device
    try:
        return bool(host_shares_memory_with_device())
    except (RuntimeError, OSError, ImportError, AttributeError):
        return False


def pin_host_buffer(buffer=None, *, address=None, nbytes=None) -> HostPin:
    """Page-lock an existing host buffer for the device in force; the answer is a named `HostPin`, never raised."""
    addr, size, owner = _span(buffer, address, nbytes)
    backend, dm, table = _memory()
    if dm is None:
        return HostPin(NO_BACKEND, "", addr, size, reason=table)
    if size == 0:
        return HostPin(EMPTY, backend, addr, 0, reason="an empty buffer: nothing to page-lock")
    if dm.supports("host_register"):
        from nbxtensor.memory.allocator import DeviceAllocator
        rc = DeviceAllocator.try_register_host_pinned(addr, size)
        if rc == 0:
            return HostPin(PINNED, backend, addr, size, owner=owner, live=True)
        name = dm.error_name(rc)
        return HostPin(REFUSED, backend, addr, size, code=rc,
                       reason=f"{backend}: the runtime refused to page-lock {size} bytes (status {rc}"
                              f"{', ' + name if name else ''}); the buffer stays pageable")
    if _shares_host_memory():
        return HostPin(UNIFIED, backend, addr, size,
                       reason=f"{backend}: unified memory, the device reads host memory in place; nothing page-locked")
    absent = table.get("host_register_absent") or "this backend has no call that page-locks existing host memory"
    return HostPin(UNSUPPORTED, backend, addr, size, reason=f"{backend}: {absent}")


def _give_back(pin: HostPin) -> int:
    from nbxtensor.memory.allocator import DeviceAllocator
    pin._live = False
    pin._owner = None
    return DeviceAllocator.unregister_host_pinned(pin.address)


def unpin_host_buffer(pin: HostPin) -> HostPin:
    """Give back what `pin_host_buffer` page-locked; the answer is a named `HostPin`, never raised. A pin that locked
    nothing (unified memory, a refusal) or was given back already answers NOT_PINNED and calls no driver."""
    if not pin._live:
        why = "given back already" if pin.status == PINNED else f"nothing was page-locked ({pin.status}"
        why += "" if pin.status == PINNED else (f": {pin.reason})" if pin.reason else ")")
        return HostPin(NOT_PINNED, pin.backend, pin.address, pin.nbytes, reason=why)
    rc = _give_back(pin)
    if rc == 0:
        return HostPin(UNPINNED, pin.backend, pin.address, pin.nbytes)
    _backend, dm, _table = _memory()
    name = dm.error_name(rc) if dm is not None else ""
    return HostPin(REFUSED, pin.backend, pin.address, pin.nbytes, code=rc,
                   reason=f"{pin.backend}: the runtime refused to give back the page-locking (status {rc}"
                          f"{', ' + name if name else ''}); the account released it")

__all__ = [
    "PINNED",
    "UNIFIED",
    "EMPTY",
    "REFUSED",
    "UNSUPPORTED",
    "NO_BACKEND",
    "UNPINNED",
    "NOT_PINNED",
    "HostPin",
    "pin_host_buffer",
    "unpin_host_buffer",
]
