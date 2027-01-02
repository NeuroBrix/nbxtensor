"""Give back to the driver everything this process holds on one device: its context, and with it every allocation,
module and stream the process made there.

One responsibility: a process that is done with a device and will not exit at once (it waits on a child that takes the
device next, say) hands the device back whole, so the memory is free for whoever comes after it. Never raises on a
backend's answer: what happened is a named result.

Contract
  release_device_context(device)  -> ContextRelease   `device`: the ordinal this process sees (its visible numbering)
  ContextRelease: status (one of the names below), backend, device, code (the driver's status, 0 none), reason (a
  sentence, "" when released); `released` (the device's context was given back by this call).

Order (each step the library's own path, then the driver's):
  1. the library's caches on the device go back first - the allocator's free blocks and expandable range chunks
     and the stack the driver grew for a kernel that spills (`DeviceAllocator.return_to_driver`), the cached page-locked host buffers (`pinned_pool.release_host_pinned`);
  2. the device's primary context is reset (CUDA `cuDevicePrimaryCtxReset`, HIP `hipDevicePrimaryCtxReset`): the driver
     frees every allocation, module, stream and event of the process on the device, the runtime's included;
  3. only once the driver has answered the reset with success, the library forgets the device: the allocator retires
     every address it issued there, so a tensor dropped later frees nothing and the pool never hands a dead address
     out (`DeviceAllocator.retire_device`), and with them the buffers the library keeps there from one launch to the
     next (`_drop_tables_on`); the launcher drops the modules it loaded there and its compiled-kernel
     handles (`ModuleDriver.forget_device`, `launcher.reset_caches`). A refused reset leaves the context alive and
     every table of the library as it was ("refused"): the device stays usable, minus the caches step 1 gave back.
A context the process never opened is left alone ("nothing_held", step 1-3 skipped). Where no context can be given back
(Metal, a backend without a reset) step 1 is done on a device the process sees, and every table and live tensor stays.

After a release (the contract of reuse): the device may be used again, which opens a new context, as a first use does.
The release is never refused because tensors are still alive (whoever asks for it cannot know that the collector ran):
the retire moves the device's GENERATION on (`DeviceAllocator.generation`), and every owner of device memory in the
library (a tensor, an arena, a slab, a staging buffer) frees with the generation it allocated in, so the free of an
allocation of the old context is a named no-op (`DeviceAllocator.free_device`) - even when the new context's driver has
handed the same address to a new allocation, which that free never releases, parks or uncounts. The device's live
bytes count exactly what the new context holds.

Backends: CUDA and HIP reset the context (the backend table's `context_reset`); Metal holds no
per-process device context, "nothing_held" after step 1; a backend whose table states no reset is "refused", naming it,
after step 1; a host without a GPU runtime holds nothing at all, "nothing_held".

`release_operation_caches(device)` is the lighter door, between two requests of a process that goes on: the context
stays, only what operations rebuild at their next call goes back (`nbxtensor.memory.release_operation_caches`).
Torch-free.
"""
from __future__ import annotations

import ctypes
from typing import Optional

from nbxtensor.backend import runtime as _rt

RELEASED = "released"                # the device's context was given back to the driver by this call
NOTHING_HELD = "nothing_held"        # this process holds no context on the device: nothing to give back
REFUSED = "refused"                  # the device or the driver refused (the code and the call in `reason`)


class ContextRelease:
    """What one `release_device_context` did."""

    __slots__ = ("status", "backend", "device", "code", "reason")

    def __init__(self, status, backend, device, code=0, reason=""):
        self.status, self.backend, self.device, self.code, self.reason = status, backend, int(device), int(code), reason

    @property
    def released(self) -> bool:
        return self.status == RELEASED

    def __repr__(self):
        why = f", {self.reason}" if self.reason else ""
        return f"ContextRelease({self.status}, {self.backend}, device {self.device}{why})"


def _load_library(table: dict, which: str):
    """The library the reset lives in: the driver library the table names (`driver_libs`, CUDA's driver API, loaded
    and initialised as the expandable range loads it: `memory.vmm.Vmm.load`) or the runtime (`rt_libs`, HIP's)."""
    if which == "rt_libs":
        return _rt.gpu_runtime()
    from nbxtensor.memory.vmm import Vmm
    return Vmm.load(table.get(which))


def _give_back_the_caches(device: int) -> None:
    """Step 1 of the module's order: the library's caches on `device` given back to the driver."""
    from nbxtensor.memory.allocator import DeviceAllocator
    from nbxtensor.memory.pinned_pool import release_host_pinned
    try:
        DeviceAllocator.return_to_driver(device)
    except RuntimeError:
        # a device that refuses its synchronisation (an earlier fault) keeps its cached blocks: the reset frees them
        # with everything else, and the retire after it keeps the library from handing their addresses out again
        DeviceAllocator.clear_last_error()
    release_host_pinned()


#: what the library keeps on a device from one launch to the next, by the module that holds it and the function that
#: forgets one device's: kept across a reset, the next launch would bind an address of the dead context
_TABLES_BY_DEVICE = (
    ("nbxtensor.backend.faults", "drop_device_fault_buffer"),                # the status word of a bounded kernel
    ("nbxtensor.tensor", "_drop_int64_arrays"),                              # the shapes and strides of a strided kernel
    ("nbxtensor.random.device_rng", "drop_device_state"),                    # the random state
    ("nbxtensor._impl.ops.elementwise_wrappers", "clear_bias_caches"),       # the attention masks
    ("nbxtensor._impl.ops.elementwise_wrappers", "_drop_rope_tables"),       # the widened rotary tables
    ("nbxtensor.memory.pointer_tables", "_drop_tables_on"),                  # the experts' address tables
    ("nbxtensor.backend.launcher", "drop_device_buffers"),                   # the bench scratch, the op plans' masks
)

#: the part of them an operation rebuilds at its next call, given back while the context lives
#: (`release_operation_caches`): a table a live frozen plan reads through its pins stays
_OPERATION_RELEASES = (
    ("nbxtensor._impl.ops.elementwise_wrappers", "clear_bias_caches"),
    ("nbxtensor._impl.ops.elementwise_wrappers", "_drop_rope_tables"),
    ("nbxtensor.memory.pointer_tables", "_release_tables_on"),
    ("nbxtensor.backend.launcher", "drop_bench_flush"),                      # the bench's scratch: the next bench's
)


def _give_back_the_caches_if_seen(device: int) -> None:
    """Step 1 alone, where no context can be given back: the library's tables and the live tensors stay valid. A device
    the process does not see is left alone."""
    from nbxtensor.memory.allocator import DeviceAllocator
    try:
        seen = DeviceAllocator.device_count()
    except RuntimeError:                 # the answer to the caller is the backend's, not this count's
        return
    if 0 <= device < seen:
        _give_back_the_caches(device)


def _drop_tables_on(device: Optional[int] = None) -> None:
    """Forget every buffer the library keeps on `device` between launches, the other devices' kept (None: every
    device's); no driver call. The one place for it: `DeviceAllocator.retire_device` calls it, so a released context and
    a retired device both pass here, and so does `metal_device.reset_runtime_for_tests`, whose runtime held them all. A
    module never loaded holds nothing."""
    _forget(_TABLES_BY_DEVICE, device)


def _forget(tables: tuple, device: Optional[int]) -> None:
    import sys
    for module, forget in tables:
        loaded = sys.modules.get(module)
        if loaded is not None:
            getattr(loaded, forget)(device)


def release_operation_caches(device: Optional[int] = None) -> int:
    """`nbxtensor.memory.release_operation_caches` on an ordinal (None: every card this process holds memory on)."""
    import sys
    from nbxtensor.memory.allocator import DeviceAllocator
    launcher = sys.modules.get("nbxtensor.backend.launcher")
    if launcher is not None and launcher._RECORDER is not None:
        raise RuntimeError("memory.release_operation_caches: a frozen plan is being recorded, its launches read these "
                           "caches by address; call it before the recording or after it")
    if device is None:                   # a card never used is not opened to be told it holds nothing
        devices = sorted(d for d, live in DeviceAllocator._cuda_live_bytes.items() if live > 0)
    else:
        devices = [int(device)]
    before = {}
    for dev in devices:                  # every card waited for before a table goes: an error leaves all of them whole
        before[dev] = DeviceAllocator.bytes_in_use(dev)
        if before[dev] > 0:
            DeviceAllocator.device_synchronize(dev)
    for dev in devices:
        _forget(_OPERATION_RELEASES, dev)
    if launcher is not None:             # the replayed launches of single operations hold the masks they point into
        launcher.drop_op_plans()
    for dev in devices:
        if before[dev] > 0:
            DeviceAllocator.return_to_driver(dev)
    return sum(max(0, before[dev] - DeviceAllocator.bytes_in_use(dev)) for dev in devices)


def _forget_the_device(device: int) -> None:
    """Step 3 of the module's order, after a reset the driver answered with success: the library's tables of `device`
    (addresses, slabs, modules, kernel handles) dropped; no driver call, everything they named is gone with the
    context."""
    from nbxtensor.memory.allocator import DeviceAllocator
    DeviceAllocator.retire_device(device)
    import sys
    slab = sys.modules.get("nbxtensor.memory.slab")              # never loaded: no slab carved
    if slab is not None:
        slab.forget_device(device)
    launcher = sys.modules.get("nbxtensor.backend.launcher")      # never loaded: no module, no kernel handle held
    if launcher is not None:
        forget = getattr(launcher._DRIVER, "forget_device", None)
        if forget is not None:
            forget(device)
        launcher.reset_caches()


def release_device_context(device: int) -> ContextRelease:
    """Give back to the driver everything this process holds on `device` (module docstring): a named
    `ContextRelease`, never an exception on a backend's or a driver's answer.

    The device may be used again afterwards (a new context). The frees of the owners still alive at the release are
    no-ops for their dead generation, whoever holds their addresses since; the device's live bytes stay exact."""
    device = int(device)
    try:
        backend = _rt.gpu_backend()
    except _rt.NoGpuRuntime:
        return ContextRelease(NOTHING_HELD, "none", device, reason="no device backend in this process")
    if backend == "metal":
        _give_back_the_caches_if_seen(device)
        return ContextRelease(NOTHING_HELD, backend, device,
                              reason="the Apple GPU holds no per-process device context to give back")
    table = _rt.backend_table()
    calls = table.get("context_reset")
    if not calls:
        _give_back_the_caches_if_seen(device)
        return ContextRelease(REFUSED, backend, device,
                              reason=f"the {backend} backend states no call that resets a device's context")
    from nbxtensor.memory.allocator import DeviceAllocator
    try:
        seen = DeviceAllocator.device_count()
    except RuntimeError as refused:
        return ContextRelease(REFUSED, backend, device, reason=f"the device count was refused: {refused}")
    if seen == 0:
        return ContextRelease(NOTHING_HELD, backend, device, reason="this process sees no device")
    if not 0 <= device < seen:
        return ContextRelease(REFUSED, backend, device, reason=f"device {device}: the process sees {seen} device(s)")
    which, get_name, state_name, reset_name = calls
    lib = _load_library(table, which)
    if lib is None:
        return ContextRelease(REFUSED, backend, device, reason=f"no library of {which} loads: {table.get(which)}")
    handle = ctypes.c_int()
    rc = getattr(lib, get_name)(ctypes.byref(handle), ctypes.c_int(device))
    if rc != 0:
        return ContextRelease(REFUSED, backend, device, rc, f"{get_name}({device}) failed ({rc})")
    flags, active = ctypes.c_uint(), ctypes.c_int()
    rc = getattr(lib, state_name)(handle, ctypes.byref(flags), ctypes.byref(active))
    if rc != 0:
        return ContextRelease(REFUSED, backend, device, rc, f"{state_name}({device}) failed ({rc})")
    if not active.value:
        return ContextRelease(NOTHING_HELD, backend, device, reason="this process never opened a context there")
    _give_back_the_caches(device)
    rc = getattr(lib, reset_name)(handle)
    if rc != 0:                          # the context lives on: the library keeps every table that names it
        return ContextRelease(REFUSED, backend, device, rc,
                              f"{reset_name}({device}) failed ({rc}); the device's context and the library's state "
                              f"there are kept")
    _forget_the_device(device)
    _rt.invalidate_current_device_cache()
    return ContextRelease(RELEASED, backend, device)

__all__ = [
    "RELEASED",
    "NOTHING_HELD",
    "REFUSED",
    "ContextRelease",
    "release_device_context",
    "release_operation_caches",
]
