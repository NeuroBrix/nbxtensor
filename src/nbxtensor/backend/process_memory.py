"""What THIS process holds on a device, as the driver attributes it to our context — never the card's free/total, which
counts every other process (the desktop, a browser, another model) as ours (the maintainer 2026-11-02 09:50: a profile
fact a neighbour can falsify is not a fact; runtime_growth.json for Allegro-TI2V read 7 430 MB with another run on the
card, 654 MB alone).

CUDA: NVML's per-process accounting (`nvmlDeviceGetComputeRunningProcesses_v3`, `usedGpuMemory` of our pid), the device
found by its PCI bus id (`cudaDeviceGetPCIBusId` of the process's ordinal — NVML numbers the physical cards, the runtime
the visible ones). A backend without such an accounting (HIP, Metal) or a driver that does not report it answers None.

For the one-time hardware-profile context measurement (`measure_runtime_context`), per-process NVML is primary whenever
it reports a real figure (Linux, Windows TCC). On Windows WDDM, where NVML reports per-process `usedGpuMemory` as
`NVML_VALUE_NOT_AVAILABLE` (`None`), `measure_runtime_context` falls back to the device-level NVML used-memory delta
(`nvmlDeviceGetMemoryInfo`) immediately before and after CUDA context initialization (`DeviceAllocator.mem_get_info`),
clamping a non-positive delta (concurrent desktop free) to 0 and still returning `None` when even device-level NVML is
unavailable.

ctypes on the driver's management library; no torch, no vendor package.
"""
from __future__ import annotations

import ctypes
import os
from typing import Optional, Tuple

_NVML = None


class _ProcInfo(ctypes.Structure):
    _fields_ = [("pid", ctypes.c_uint), ("usedGpuMemory", ctypes.c_ulonglong),
                ("gpuInstanceId", ctypes.c_uint), ("computeInstanceId", ctypes.c_uint)]


class _MemInfo(ctypes.Structure):
    _fields_ = [("total", ctypes.c_ulonglong), ("free", ctypes.c_ulonglong), ("used", ctypes.c_ulonglong)]


def _nvml(libs):
    global _NVML
    if _NVML is None:
        _NVML = False
        for name in libs or ():
            try:
                lib = ctypes.CDLL(name)
            except OSError:
                continue
            if lib.nvmlInit_v2() == 0:
                _NVML = lib
                break
    return _NVML or None


def _nvml_handle(device: int):
    """Return `(nvml_lib, nvml_device_handle)` for the visible `device` via its PCI bus id (which does not open a
    CUDA context), or `(None, None)` when NVML or the runtime's PCI bus query is unavailable."""
    from nbxtensor.backend import runtime as _rt
    table = _rt.backend_table()
    lib = _nvml(table.get("management_libs"))
    bus_fn = table.get("pci_bus_id")
    if lib is None or not bus_fn:
        return None, None
    bus = ctypes.create_string_buffer(64)
    if getattr(_rt.gpu_runtime(), bus_fn)(bus, 64, int(device)) != 0:
        return None, None
    handle = ctypes.c_void_p()
    if lib.nvmlDeviceGetHandleByPciBusId_v2(bus, ctypes.byref(handle)) != 0:
        return None, None
    return lib, handle


def device_memory_info(device: int) -> Optional[Tuple[int, int, int]]:
    """Device-level `(total, free, used)` bytes from NVML (`nvmlDeviceGetMemoryInfo`) for the visible `device` without
    opening a CUDA context, or None when NVML is unavailable or refuses."""
    lib, handle = _nvml_handle(device)
    if lib is None or handle is None:
        return None
    info = _MemInfo()
    if lib.nvmlDeviceGetMemoryInfo(handle, ctypes.byref(info)) != 0:
        return None
    return int(info.total), int(info.free), int(info.used)


def process_device_bytes(device: int) -> Optional[int]:
    """The bytes the driver attributes to this process on the visible `device`, or None when the backend or the driver
    gives no per-process accounting."""
    lib, handle = _nvml_handle(device)
    if lib is None or handle is None:
        return None
    count = ctypes.c_uint(0)
    rc = lib.nvmlDeviceGetComputeRunningProcesses_v3(handle, ctypes.byref(count), None)
    if rc not in (0, 7):                        # 7: NVML_ERROR_INSUFFICIENT_SIZE, the count is set
        return None
    n = count.value + 8                          # room for processes starting meanwhile
    infos = (_ProcInfo * n)()
    count = ctypes.c_uint(n)
    if lib.nvmlDeviceGetComputeRunningProcesses_v3(handle, ctypes.byref(count), infos) != 0:
        return None
    me = os.getpid()
    for i in range(count.value):
        if infos[i].pid == me:
            used = int(infos[i].usedGpuMemory)
            # NVML_VALUE_NOT_AVAILABLE (all bits set): the driver does not report it (a container without the pid
            # namespace, a WDDM device) — no reading, never a guess
            return None if used >= (1 << 64) - 1 else used
    return 0                                     # no context of ours on that device yet


def measure_runtime_context(device: int) -> Optional[Tuple[int, int]]:
    """Measure `(runtime_total_bytes, runtime_context_bytes)` for the visible `device`.

    Primary (Linux / Windows TCC): exact per-process NVML `usedGpuMemory` after `DeviceAllocator.mem_get_info(device)`
    opens the runtime's context and reports its addressable total.
    Fallback (Windows WDDM, where per-process NVML returns `None` / `NVML_VALUE_NOT_AVAILABLE`): device-level NVML
    `used` delta (`after - before`) taken immediately around `DeviceAllocator.mem_get_info(device)`. A non-positive
    delta caused by concurrent desktop activity freeing memory on WDDM is clamped to 0. Returns `None` when the
    runtime reports no total or when even device-level NVML is unavailable.
    """
    from nbxtensor.memory.allocator import DeviceAllocator

    before = device_memory_info(device)
    _, total = DeviceAllocator.mem_get_info(device)
    if total is None or int(total) <= 0:
        return None
    total_b = int(total)

    own = process_device_bytes(device)
    if own is not None:
        return (total_b, int(own)) if own > 0 else None

    after = device_memory_info(device)
    if before is None or after is None:
        return None
    delta = int(after[2]) - int(before[2])
    return (total_b, max(0, delta))
