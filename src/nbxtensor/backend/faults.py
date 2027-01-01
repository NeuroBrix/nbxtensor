"""The device-fault channel: a kernel on a backend that does not honour `tl.device_assert` reports a contract violation
through a device word, read at the sync points. Cut out of tensor.py (M2, 2026-10-29), unchanged."""
from __future__ import annotations


import ctypes
import functools
import threading
from typing import Optional

from nbxtensor.backend import capabilities as _caps

__all__ = [
    "KERNEL_FAULTS", "DeviceStatusError", "register_device_fault", "device_fault_code", "device_fault_code_cached",
    "fault_channel", "device_fault_code_cached_armed", "device_fault_buffer", "drop_device_fault_buffer",
    "drop_device_fault_buffers", "check_device_faults",
]

#: the driver statuses a KERNEL's own execution raises (CUDA's sticky launch faults: an illegal address, a hardware
#: stack error, an illegal or misaligned instruction or address, an invalid address space or program counter, a
#: launch failure) - what the element-wise tile proof counts as a device fault of a tile, and nothing else
KERNEL_FAULTS = frozenset({700, 714, 715, 716, 717, 718, 719})


class DeviceStatusError(RuntimeError):
    """A device runtime or driver call that answered a non-zero status: the call's name (`call`) and the status
    (`status`) kept as values, so a caller tells a kernel's fault (`KERNEL_FAULTS`) from any other refusal without
    reading the text; the library primitive that made the call (`primitive`) and the backend (`backend`) when known."""

    def __init__(self, message: str, call: str, status: int, *, primitive: str | None = None,
                 backend: str | None = None):
        """The error of `call` answering `status`, said as `message`, made by `primitive` on `backend`."""
        super().__init__(message)
        self.call, self.status = call, int(status)
        self.primitive, self.backend = primitive, backend

    def kernel_fault(self) -> bool:
        """Whether the status is one a kernel's own execution raises (`KERNEL_FAULTS`)."""
        return self.status in KERNEL_FAULTS


# Whether this backend's device memory is directly readable at its own
# `data_ptr()` from the host. The fault channel below reads its status word
# that way - after a flush that has already happened, so no copy and no
# recursion through `memcpy`. Unified memory says yes; a discrete heap does
# not, and must add its row (and a copy path) before the channel is armed
# on it.
_BACKEND_MEMORY_IS_HOST_READABLE = {"cuda": False, "hip": False, "metal": True}


# ============================================================================
# DEVICE-SIDE FAULT CHANNEL
# ============================================================================
#
# The portable half of `tl.device_assert`, for backends that do not honour
# it. A kernel that detects a broken contract stores its fault code into a
# one-word status buffer; the code is a `tl.constexpr`, so on a backend that
# DOES trap the wrapper passes 0 and not one instruction is emitted (the
# CUDA path is unchanged down to the generated PTX bar one unused kernel
# parameter).
#
# Why a device-side word rather than checking the indices on the host:
# measured 2026-09-10 on this machine, a host readback of the index tensor
# costs +0.24 ms (1 id) to +0.29 ms (512 ids) per call against an embedding
# launch of 0.017–0.020 ms - 13x to 17x the op it guards, and flat in the
# number of indices because the cost is the `flush()` a D2H copy performs,
# not the data. That is the same trap the D2D measurement of 2026-09-07
# found (1,086 host-ordered copies in an 8-token decode: 0.007 s -> 4.08 s).
# The status word costs one conditional store on the failing path and a
# 4-byte read at a sync that was already happening.
#
# It is READ where the host observes device results - after `sync_device()`
# and after a copy to the host - which is the sticky-error contract
# `sync_device` already documents: the fault is at or before that point.
_FAULT_MESSAGES: list = []
_FAULT_BUFFERS: dict = {}
_FAULT_LOCK = threading.Lock()
#: whether a bounded kernel has been handed the word: until then a backend whose memory the host cannot read has
#: nothing to copy back at a sync
_BOUND_ARMED = False


def register_device_fault(message: str) -> int:
    """Reserve a fault code for `message`. Called at import by the kernel
    that raises it, so codes are stable within a process and never zero
    (zero is 'clean', and it is what a disarmed kernel is compiled with)."""
    with _FAULT_LOCK:
        if message not in _FAULT_MESSAGES:
            _FAULT_MESSAGES.append(message)
        return _FAULT_MESSAGES.index(message) + 1


def device_fault_code(message: str, *, armed: bool = None) -> int:
    """The code a kernel should be compiled with: its own where the backend
    needs the channel, 0 where the backend traps by itself."""
    if armed is None:
        armed = not _caps.backend_traps_on_device_assert()
    return register_device_fault(message) if armed else 0


@functools.lru_cache(maxsize=None)
def device_fault_code_cached(message: str) -> int:
    """`device_fault_code` memoised per message - it runs at every launch of
    an armed kernel, and the answer cannot change within a process."""
    return device_fault_code(message)


def fault_channel(message: str, spare: 'Tensor') -> tuple:
    """`(fault word, FAULT_CODE)` for a kernel that bounds its indices: ARMED on every backend.

    The bounded kernels (embedding, index_select, index_put, gather, the scatter family, index_add) compile WITHOUT
    `debug=True`: Triton's debug mode keeps `tl.device_assert` but also arms its integer-overflow sanitizer over the
    kernel's index arithmetic, a cost on the hot path (2026-12-03). A lane out of range instead STORES
    its code into this word, predicated on that lane, and is masked off; the word is read at the syncs and the
    device-to-host reads that already happen (`check_device_faults`): directly where the host reads device memory,
    by one 4-byte copy where it does not, and only once one of these kernels has run. `spare` names the device.

    The word is never freed by contract (a frozen replay plan records its raw pointer)."""
    global _BOUND_ARMED
    _BOUND_ARMED = True
    return device_fault_buffer(spare._device_idx), device_fault_code_cached_armed(message)


@functools.lru_cache(maxsize=None)
def device_fault_code_cached_armed(message: str) -> int:
    """The non-zero code of `message`, memoised: it runs at every launch of a bounded kernel."""
    return register_device_fault(message)


def device_fault_buffer(device_idx: int) -> 'Tensor':
    """This device's zeroed one-word status buffer.

    Handed to the kernel as a TENSOR, not as a raw address: the launcher
    binds a tensor as a pointer argument, and a bare int arrives as an
    int64 scalar that `tl.store` refuses.

    Never freed: a kernel launch records this raw pointer, and a frozen
    replay plan may hold it long after the call that produced it - the same
    reason `_INT64_ARRAY_CACHE` is never evicted.
    """
    buf = _FAULT_BUFFERS.get(device_idx)          # hot path: no lock
    if buf is None:
        with _FAULT_LOCK:
            buf = _FAULT_BUFFERS.get(device_idx)
            if buf is None:
                from nbxtensor.dtype.nbx_dtype import DType  # the tensor module imports this one
                from nbxtensor.tensor import Tensor
                import nbxtensor.tensor as _nt
                buf = _nt.zeros((1,), DType.int32, f"cuda:{device_idx}")
                _FAULT_BUFFERS[device_idx] = buf
    return buf


def drop_device_fault_buffers() -> None:
    """Drop every device's status word: the runtime that allocated them is
    being dropped (`metal_device.reset_runtime_for_tests`).

    "Never freed" holds for the life of a runtime, not across one: a word the
    dropped runtime's allocator handed out is an address the next runtime never
    issued, and the first armed launch after the reset would bind it and be
    refused ("lies in no allocation of this Metal runtime"). The next armed
    launch allocates a fresh word on the new runtime."""
    with _FAULT_LOCK:
        _FAULT_BUFFERS.clear()


def drop_device_fault_buffer(device_idx: Optional[int]) -> None:
    """Drop one device's status word, the other devices' kept: that device's context was given back to the driver
    (`DeviceAllocator.retire_device`), and the word's address died with it. The next armed launch on the device
    allocates a fresh word. A device that holds none is left as it is. None: every device's
    (`drop_device_fault_buffers`)."""
    if device_idx is None:
        return drop_device_fault_buffers()
    with _FAULT_LOCK:
        _FAULT_BUFFERS.pop(int(device_idx), None)


def check_device_faults() -> None:
    """Raise if any kernel reported a broken contract since the last check.

    Runs only after a flush (a completed sync, or a device-to-host copy that flushed). Where the host reads device
    memory directly the word is read at its own address; elsewhere (CUDA, HIP) by ONE 4-byte device-to-host copy per
    device word through the runtime's own copy (`DeviceAllocator.memcpy_direct`: no interceptor, no check of its
    own), and only once a bounded kernel has been handed the word (`fault_channel`). The word is cleared as it is
    read, so one violation raises once.
    """
    if not _FAULT_BUFFERS:
        return
    readable = _caps._backend_capability(
        _BACKEND_MEMORY_IS_HOST_READABLE, "_BACKEND_MEMORY_IS_HOST_READABLE",
        "whether the host can read its device memory directly")
    if not readable and not _BOUND_ARMED:
        return
    for device_idx, buf in list(_FAULT_BUFFERS.items()):
        code = _read_and_clear(buf, readable)
        if code:
            message = (_FAULT_MESSAGES[code - 1]
                       if 1 <= code <= len(_FAULT_MESSAGES)
                       else f"unregistered fault code {code}")
            raise RuntimeError(
                f"device-side contract violated on device {device_idx}: "
                f"{message}. The kernel reported it through the fault "
                f"word; the fault is at or before this point.")


def _read_and_clear(buf: 'Tensor', readable: bool) -> int:
    """The word's code, then the word zeroed: in place where the host reads device memory, else one 4-byte copy back
    and a 4-byte device memset."""
    if readable:
        word = ctypes.c_int32.from_address(buf.data_ptr())
        code = word.value
        if code:
            word.value = 0
        return code
    from nbxtensor.memory.allocator import DeviceAllocator
    host = ctypes.c_int32(0)
    DeviceAllocator.memcpy_direct(ctypes.addressof(host), buf.data_ptr(), 4, kind=2)
    if host.value:
        DeviceAllocator.memset_direct(buf.data_ptr(), 0, 4)
    return host.value
