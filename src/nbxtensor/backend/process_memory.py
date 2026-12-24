"""What THIS process holds on a device, as the driver attributes it to our context - never the card's free/total, which
counts every other process (the desktop, a browser, another model) as ours (the maintainer 2026-11-02 09:50: a profile
fact a neighbour can falsify is not a fact; runtime_growth.json for Allegro-TI2V read 7 430 MB with another run on the
card, 654 MB alone).

CUDA: NVML's per-process accounting (`nvmlDeviceGetComputeRunningProcesses_v3`, `usedGpuMemory` of our pid), the device
found by its PCI bus id (`cudaDeviceGetPCIBusId` of the process's ordinal - NVML numbers the physical cards, the runtime
the visible ones). A backend without such an accounting (HIP, Metal) or a driver that does not report it answers None.

For the one-time hardware-profile context measurement (`measure_runtime_context`), per-process NVML is primary whenever
it reports a real figure (Linux, Windows TCC). On Windows WDDM, where NVML reports per-process `usedGpuMemory` as
`NVML_VALUE_NOT_AVAILABLE` (`None`), `measure_runtime_context` measures the device-level NVML used-memory delta
(`nvmlDeviceGetMemoryInfo`) around CUDA context initialization (`device.mem_info`) inside a fresh child
Python process that has not yet opened a CUDA context on that device, retrying up to 3 attempts if transient desktop
activity produces a non-positive delta. A non-positive delta is never clamped to 0: if all attempts yield `delta <= 0`
or device-level NVML is unavailable, `measure_runtime_context` returns `None` so the caller refuses by name.

ctypes on the driver's management library; no torch, no vendor package.
"""
from __future__ import annotations

import ctypes
import json
import os
import subprocess
import sys
from typing import Optional, Tuple

__all__ = [
    "driver_release", "device_memory_info", "process_device_bytes", "measure_runtime_context",
]

_NVML = None

_WDDM_CHILD_PROBE = (
    "import json, sys; "
    "from nbxtensor.backend.process_memory import device_memory_info; "
    "from nbxtensor import device as _device; "
    "d = int(sys.argv[1]); "
    "before = device_memory_info(d); "
    "_, total = _device.mem_info(d); "
    "after = device_memory_info(d); "
    "out = None if (before is None or after is None or total is None or int(total) <= 0) "
    "else [int(total), int(after[2]) - int(before[2])]; "
    "print('NBX_WDDM_CTX ' + json.dumps(out))"
)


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


def driver_release() -> Optional[str]:
    """The installed NVIDIA driver's release as NVML names it (`nvmlSystemGetDriverVersion`, e.g. 535.309.01), read
    without a CUDA context; None when NVML is absent or does not answer."""
    from nbxtensor.backend import runtime as _rt
    lib = _nvml(_rt.backend_table().get("management_libs"))
    if lib is None:
        return None
    buf = ctypes.create_string_buffer(96)
    if lib.nvmlSystemGetDriverVersion(buf, 96) != 0:
        return None
    return buf.value.decode() or None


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
            # namespace, a WDDM device) - no reading, never a guess
            return None if used >= (1 << 64) - 1 else used
    return 0                                     # no context of ours on that device yet


def _measure_wddm_delta_in_child(device: int) -> Optional[Tuple[int, int]]:
    """Measure `(runtime_total_bytes, device_used_delta_bytes)` for `device` in a fresh Python child process that has
    not yet opened a CUDA context on that device, or return `None` if the child or NVML query fails."""
    try:
        proc = subprocess.run(
            [sys.executable, "-c", _WDDM_CHILD_PROBE, str(int(device))],
            capture_output=True,
            text=True,
            timeout=60,
        )
    except Exception:
        return None
    if proc.returncode != 0:
        return None
    for line in reversed(proc.stdout.splitlines()):
        if line.startswith("NBX_WDDM_CTX "):
            try:
                payload = json.loads(line[len("NBX_WDDM_CTX "):])
            except Exception:
                return None
            if not isinstance(payload, list) or len(payload) != 2:
                return None
            total_b, delta_b = int(payload[0]), int(payload[1])
            if total_b <= 0:
                return None
            return (total_b, delta_b)
    return None


def measure_runtime_context(device: int, *, _wddm_attempts: int = 3) -> Optional[Tuple[int, int]]:
    """Measure `(runtime_total_bytes, runtime_context_bytes)` for the visible `device`.

    Primary (Linux / Windows TCC): exact per-process NVML `usedGpuMemory` after `device.mem_info(device)`
    opens the runtime's context and reports its addressable total.
    Fallback (Windows WDDM, where per-process NVML returns `None` / `NVML_VALUE_NOT_AVAILABLE`): device-level NVML
    `used` delta (`after - before`) measured in a fresh child Python process with no pre-existing CUDA context on
    `device`, retried up to `_wddm_attempts` times if transient desktop activity yields `delta <= 0`.
    Never clamps `delta <= 0` to 0: returns `None` if all attempts yield `delta <= 0` or NVML is unavailable.
    """
    from nbxtensor import device as _device

    _, total = _device.mem_info(device)
    if total is None or int(total) <= 0:
        return None
    total_b = int(total)

    own = process_device_bytes(device)
    if own is not None:
        return (total_b, int(own)) if own > 0 else None

    if device_memory_info(device) is None:
        return None

    for _ in range(max(1, int(_wddm_attempts))):
        measured = _measure_wddm_delta_in_child(device)
        if measured is None:
            continue
        child_total_b, delta_b = measured
        if delta_b > 0:
            return (child_total_b, delta_b)
    return None
