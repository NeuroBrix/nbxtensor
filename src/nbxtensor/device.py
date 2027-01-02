"""The devices: how many the process sees, the one it works on, the one the next launch runs on, when they drain, and
what each has free (docs/API.md section 5). The application's door to them: each name answers from the module that
holds the mechanism (`memory.allocator.DeviceAllocator` and the runtime table it reads), so an application never
reaches into the allocator for a device question.

Indexes are the runtime's ordinals (0, 1, ...). A refusal of the runtime is raised with its own message, never
replaced by a default.
"""
from nbxtensor._lazy import attach
from nbxtensor.errors import DeviceNotNamed, TargetNotDeclarable
from dataclasses import dataclass
from types import MappingProxyType
from typing import Mapping, Optional, Tuple, Union

_NAMES = {**{n: "nbxtensor.backend.device_facts" for n in ("launch_facts", "memory_gb")},
          **{n: "nbxtensor.backend.metal_backend" for n in ("backend_compiler_class", "is_backend_refusal",
                                                            "metal_target", "selected_metal_backend")},
          "EXTENSION_FACTS": "nbxtensor.backend.level_zero"}
__all__ = ["count", "current", "select", "select_for_launch", "synchronize", "drain", "mem_info", "most_free",
           "target_name", "declare_target", "unified_memory_limit", "gpu_backend", "set_cpu_threads",
           "set_fp64_support", "backend_kernels_read_data_ptr", "device_label", "invalidate_device_cache",
           "is_apple_silicon", "cpu_backend_installed", "prewarm_compiler", "device_facts", "device_files",
           "install_help", "cpu_backend", "metal_backend", "backend_floor", "level_zero", "device_names",
           "process_memory", "device_measure", "install_metal", "runtime",
           "cpu_blas", "host_measure", "frozen_plan", "install_launcher",
           "release_device_context", "Device", "available", "properties", "DeviceProperties", "launcher", *_NAMES]
_attach = attach(__name__, _NAMES, globals())


def __getattr__(name: str):
    """Resolve the names defined by the backend modules at first use: importing opens no runtime."""
    return _attach(name)


def _kinds() -> Tuple[str, ...]:
    """The device kinds the library names: every backend it reads device facts for (`backend.backend_constants`,
    data only: no runtime opened), and the host."""
    from nbxtensor.backend.backend_constants import FACT_SOURCES
    return tuple(FACT_SOURCES) + ("cpu",)


@dataclass(frozen=True)
class Device:
    """A device, as plain data (docs/API.md section 1): its `kind` ("cuda", "hip", "metal", "xpu" - a backend the
    library reads - or "cpu") and its `index`, the runtime's ordinal. Frozen and hashable; printed "kind:index" and
    parsed back from that text (`Device.parse`). Naming a device opens no runtime and asks no driver whether it is
    there (`available` does). A kind or index the library cannot name is refused with `DeviceNotNamed`."""

    kind: str
    index: int

    def __post_init__(self):
        if self.kind not in _kinds():
            raise DeviceNotNamed(f"Device({self.kind!r}, {self.index!r}): {self.kind!r} is not a device kind of the "
                                 f"library; it names {list(_kinds())}")
        if isinstance(self.index, bool) or not isinstance(self.index, int) or self.index < 0:
            raise DeviceNotNamed(f"Device({self.kind!r}, {self.index!r}): the index is the runtime's ordinal, an "
                                 f"integer 0 or above")

    def __str__(self) -> str:
        return f"{self.kind}:{self.index}"

    _KIND_ALIASES = {"mps": "metal", "rocm": "hip"}

    @classmethod
    def parse(cls, text: str) -> "Device":
        """The device "kind:index" names ("metal:0", "cuda:1"); a bare "kind" is its device 0, and aliases
        ("mps" -> "metal", "rocm" -> "hip") are normalized to the library's kind. Text that names more than
        one device (a placement such as "fgp:cuda:0,cuda:1"), an index that is not digits, or a kind the
        library has no backend for is refused with `DeviceNotNamed`, naming the text."""
        s = str(text)
        parts = s.split(":")
        if "," in s or len(parts) > 2:
            raise DeviceNotNamed(f"Device.parse({s!r}): a device is one device, 'kind' or 'kind:index'; this names a "
                                 f"placement over several")
        if not parts[0] or (len(parts) == 2 and not parts[1].isdigit()):
            raise DeviceNotNamed(f"Device.parse({s!r}): a device is written 'kind' or 'kind:index' (index digits)")
        kind = cls._KIND_ALIASES.get(parts[0], parts[0])
        return cls(kind, int(parts[1]) if len(parts) == 2 else 0)

    @classmethod
    def default(cls) -> "Device":
        """The default device read from the runtime's backend facts: the active GPU backend at current()
        when a device is visible, or cpu:0 when no GPU runtime is installed or count() == 0.
        DeviceQueryFailed from count() or current() propagates."""
        from nbxtensor.backend.runtime import NoGpuRuntime, gpu_backend
        try:
            kind = gpu_backend()
        except NoGpuRuntime:
            return cls("cpu", 0)
        if count() == 0:
            return cls("cpu", 0)
        return cls(kind, current())


def _ordinal(device: Union[int, Device], door: str, host_answer: str) -> int:
    """The runtime ordinal `device` names for a device door: an int as given, a `Device` by its index. The host has no
    device memory for such a door: refused naming the door that answers for host memory (`host_answer`)."""
    if isinstance(device, Device):
        if device.kind == "cpu":
            raise DeviceNotNamed(f"{door}({device}): host memory is not a device's; {host_answer} answers for it")
        return device.index
    if isinstance(device, bool) or not isinstance(device, int) or device < 0:
        raise DeviceNotNamed(f"{door}({device!r}): a device is a Device or the runtime's ordinal (an integer 0 or "
                             f"above)")
    return device


def unified_memory_limit(key: str) -> int:
    """One Apple GPU memory limit in bytes ("working_set_bytes" or "max_buffer_bytes"), asked of the device for hardware
    detection (no device selected, no runtime opened), each judged on its own: `backend.metal_device.device_limit`;
    `BackendUnavailable` (its text the reason alone) when it cannot be read."""
    from nbxtensor.backend.metal_device import device_limit
    return device_limit(key)


def _allocator():
    from nbxtensor.memory.allocator import DeviceAllocator
    return DeviceAllocator


def count() -> int:
    """How many devices this process can see (`DeviceAllocator.device_count`): 0 on a host with no GPU runtime or when
    the runtime says it has no device; any other refusal of the runtime raises `DeviceQueryFailed` with its code."""
    return _allocator().device_count()


def current() -> int:
    """The device the runtime works on now (`DeviceAllocator.get_device`)."""
    return _allocator().get_device()


def _select_ordinal(index: Union[int, str, Device], door: str) -> int:
    """Resolve an ordinal, `Device`, or device string (via `Device.parse`) and verify its kind matches the active backend."""
    dev = Device.parse(index) if isinstance(index, str) else index
    if isinstance(dev, Device):
        if dev.kind == "cpu":
            return _ordinal(dev, door, "host")
        from nbxtensor.backend.runtime import NoGpuRuntime, gpu_backend
        try:
            active_kind = gpu_backend()
        except NoGpuRuntime:
            active_kind = None
        if active_kind is not None and dev.kind != active_kind:
            raise DeviceNotNamed(
                f"{door}({index!r}): device kind {dev.kind!r} does not match active backend {active_kind!r}"
            )
    return _ordinal(dev, door, "host")


def select(index: Union[int, str, Device]) -> None:
    """Make `index` (ordinal, `Device`, or `"kind:index"` / `"mps:0"` / `"rocm:0"` string parsed by `Device.parse`)
    the runtime's current device for what follows: allocations, copies, synchronizations. Invalid specifiers, `"cpu"`,
    or a backend mismatch raise `DeviceNotNamed`; an unseen ordinal is refused by name (`DeviceAllocator.set_device`).
    The kernel launcher's own context is not touched: `select_for_launch` does that."""
    _allocator().set_device(_select_ordinal(index, "select"))


def select_for_launch(index: Union[int, str, Device]) -> None:
    """Make `index` (ordinal, `Device`, or `"kind:index"` string) current for the next kernel launch too (the runtime
    and the launcher's context; a no-op when it already is: `DeviceAllocator.ensure_launch_device`)."""
    _allocator().ensure_launch_device(_select_ordinal(index, "select_for_launch"))


def synchronize() -> None:
    """Wait until the current device has finished all it was given, through the interceptor in force if one is
    installed (`DeviceAllocator.sync_device`); a device's earlier failure surfaces here, raised."""
    _allocator().sync_device()


def drain(index: Optional[int] = None) -> None:
    """Wait until every stream of device `index` (None: the current one) has drained; the current device is restored
    after (`DeviceAllocator.device_synchronize`)."""
    _allocator().device_synchronize(index)


def mem_info(index: Optional[int] = None) -> Tuple[int, int]:
    """(free, total) bytes of device `index` (None: the current one), as the runtime reports them
    (`DeviceAllocator._mem_get_info`). On Metal, total is the recommended working set: never read total - free as
    the process's footprint."""
    return _allocator()._mem_get_info(index)


def release_device_context(index: int):
    """Give back to the driver everything this process holds on device `index`: the library's caches and handles
    there first, then the device's context with every allocation, module and stream in it
    (`memory.device_context.release_device_context`). A named `ContextRelease` (`status`: "released",
    "nothing_held" - no context there, Metal, or no device backend - or "refused" with its `reason`), never raised.

    The device may be used again afterwards: that opens a new context, as a first use does. Tensors still alive at the
    release are not refused: their memory went with the old context, and their later frees are no-ops for its dead
    generation, even when the new context has handed their addresses out again - the new allocations there are never
    freed nor parked by them, and the device's live bytes count exactly what the new context holds."""
    from nbxtensor.memory.device_context import release_device_context as release
    return release(index)


def most_free() -> int:
    """The device with the most free memory as the runtime reports it; the current device is restored after
    (`DeviceAllocator.most_free_device`). A device the runtime refuses to describe, or a failed restore, raises
    `DeviceQueryFailed` naming it."""
    return _allocator().most_free_device()


def available(kind: Optional[str] = None) -> bool:
    """Whether this process can run on a device of `kind` (None: of the backend in force) now: the backend the
    runtime detected (`backend.runtime.gpu_backend`) is that kind and the driver counts a device (`count`). No GPU
    runtime on the host (`NoGpuRuntime`) is False; "cpu" is always True. A kind the library has no backend for is
    refused with `DeviceNotNamed`; any other refusal of the runtime is raised, never read as False."""
    if kind is not None:
        Device(kind, 0)                                     # a kind the library names, or refused by name
        if kind == "cpu":
            return True
    from nbxtensor.backend import runtime as _runtime
    try:
        backend = _runtime.gpu_backend()
    except _runtime.NoGpuRuntime:
        return False
    if kind is not None and kind != backend:
        return False
    return count() > 0


@dataclass(frozen=True)
class DeviceProperties:
    """What a device states about itself, read from its driver once (`device.properties`): the `device`, the compile
    `target` its measured settings are keyed by (`target_name`), `facts` the driver answered ({fact: int or bool},
    `backend.device_facts.read`), `documented` the backend's stated constants for facts it has no call for, and
    `refused` {fact: the driver's words} for the facts it would not answer. Read-only mappings."""

    device: Device
    target: str
    facts: Mapping[str, Union[int, bool]]
    documented: Mapping[str, Union[int, bool]]
    refused: Mapping[str, str]

    def unified_memory_limit(self, key: str = "working_set_bytes") -> Optional[int]:
        """Unified-memory limit in bytes for this device (`device.unified_memory_limit`), or None if not unified."""
        if not self.facts.get("unified_memory"):
            return None
        return unified_memory_limit(key)


def properties(index: Optional[int] = None) -> DeviceProperties:
    """The properties of device `index` (None: the current one) of the backend in force, read from its driver now
    (`backend.device_facts.read`; no cache: an application reads them once and keeps them). A device the library
    cannot read is refused whole by `DeviceFactUnreadable`; one fact the driver will not answer is in `refused`."""
    from nbxtensor.backend import device_facts as _facts
    from nbxtensor.backend import runtime as _runtime
    backend = _runtime.gpu_backend()
    read = _facts.read(index)
    return DeviceProperties(
        device=Device(backend, current() if index is None else index),
        target=target_name(),
        facts=MappingProxyType({k: v["value"] for k, v in read["facts"].items()}),
        documented=MappingProxyType({k: v["value"] for k, v in read["documented"].items()}),
        refused=MappingProxyType({k: v["why"] for k, v in read["refused"].items()}))


def target_name() -> str:
    """The name of what this process compiles for, as its measured and certified settings are keyed: the backend and
    the architecture, `<backend>-<arch>` ("cuda-70", "hip-gfx90a", "mps-apple-m4-pro"), read from the launcher's
    compile target (`backend.launcher.target`, `arch_name`). A driver that cannot answer raises its own error."""
    from nbxtensor.backend.launcher import arch_name, target
    t = target()
    return f"{t.backend}-{arch_name(t)}"


# maker -> (compile backend, threads per warp) of a target formed from a capability number
_TARGETS = {"nvidia": ("cuda", 32), "amd": ("hip", 64)}


def declare_target(maker: str, capability: str) -> None:
    """Bind this process's compile target without asking a driver, from what a hardware description states: `maker`
    "nvidia" (backend cuda, 32 threads a warp) or "amd" (hip, 64), `capability` "major.minor" ("7.0" -> 70; "8" ->
    80). `backend.launcher.target()` answers it from then on, and the device description in force is read again
    under it (`backend.device_files.forget`): a derivation that compiles and launches nothing forms the keys the
    launcher forms on that device.

    Refused with `TargetNotDeclarable`, naming what was given, for any other maker (a device whose architecture is a
    name, Apple or Intel, keeps its driver's answer) or a capability that is not digits with at most one dot."""
    m = str(maker).strip().lower()
    cc = str(capability).strip()
    parts = cc.split(".")
    if m not in _TARGETS or not 1 <= len(parts) <= 2 or not all(p.isdigit() for p in parts):
        raise TargetNotDeclarable(f"declare_target({maker!r}, {capability!r}): a target is declared for "
                                  f"{sorted(_TARGETS)} with a capability 'major' or 'major.minor'")
    from triton.backends.compiler import GPUTarget
    from nbxtensor.backend import device_files, launcher
    backend, warp = _TARGETS[m]
    minor = int(parts[1]) if len(parts) == 2 else 0
    launcher.bind_target(GPUTarget(backend, int(parts[0]) * 10 + minor, warp))
    device_files.forget()     # a description resolved before the bind is read again


def gpu_backend() -> str:
    """Return the active GPU backend kind name."""
    from nbxtensor.backend.runtime import gpu_backend as _gpu_backend
    return _gpu_backend()


def set_cpu_threads(threads: Optional[int]) -> None:
    """Set the worker thread count of the CPU backend's pool (an int of 1 or more, else `ValueError`); None restores the
    library's own measurement. The running pool is replaced, and OpenBLAS follows the pool's size."""
    from nbxtensor.backend.cpu.pool import set_threads
    set_threads(threads)


def set_fp64_support(supported: bool) -> None:
    """Declare whether the active device's kernels carry float64 (a bool, else `TypeError`)."""
    from nbxtensor.backend.capabilities import set_backend_has_fp64
    set_backend_has_fp64(supported)


def backend_kernels_read_data_ptr() -> bool:
    """Return whether compiled kernels read raw device data pointers directly."""
    from nbxtensor.backend.capabilities import backend_kernels_read_data_ptr as _fn
    return bool(_fn())


def device_label(index: "Union[int, Device, Tensor, None]" = None) -> str:
    """How a placement reads in a message, "kind:index" under the backend detected ("metal:0", "cuda:1"): the runtime's
    ordinal `index`, a `Device`, the device a tensor is on (`backend.runtime.device_label`), or None, the default device
    (`Device.default`: "cpu:0" on a host with no GPU). An ordinal asks no driver whether the device is there; on a host
    with no GPU runtime it raises `NoGpuRuntime`, and what names no device is refused with `DeviceNotNamed`."""
    from nbxtensor.backend import runtime as _runtime
    from nbxtensor.tensor import Tensor
    if isinstance(index, Tensor):
        return _runtime.device_label(index)
    if index is None:
        return str(Device.default())
    return str(index if isinstance(index, Device) else Device(_runtime.gpu_backend(), index))


def invalidate_device_cache() -> None:
    """Clear the cached current device ordinal."""
    from nbxtensor.backend.runtime import invalidate_current_device_cache
    invalidate_current_device_cache()


def is_apple_silicon() -> bool:
    """Return whether the active host is Apple Silicon."""
    from nbxtensor.backend.metal_backend import is_apple_silicon as _is_apple_silicon
    return bool(_is_apple_silicon())


def cpu_backend_installed() -> bool:
    """Return whether the CPU kernel backend is installed."""
    from nbxtensor.backend.cpu_backend import triton_cpu_installed
    return bool(triton_cpu_installed())


def prewarm_compiler() -> None:
    """Compute in a daemon thread what the process's first compile pays before it can read Triton's disk cache
    (`triton_key()`), while the caller loads its weights."""
    from nbxtensor.backend.launcher import prewarm_compiler as _prewarm
    _prewarm()


def device_facts():
    """Return the device-facts query module."""
    from nbxtensor.backend import device_facts as _device_facts
    return _device_facts


def device_files():
    """Return the device-files query module."""
    from nbxtensor.backend import device_files as _device_files
    return _device_files


def install_help():
    """Return the backend installation diagnostic module."""
    from nbxtensor.backend import install_help as _mod
    return _mod


def cpu_backend():
    """Return the CPU kernel backend module."""
    from nbxtensor.backend import cpu_backend as _mod
    return _mod


def metal_backend():
    """Return the Metal kernel backend module."""
    from nbxtensor.backend import metal_backend as _mod
    return _mod


def backend_floor():
    """Return the backend compiler floor module."""
    from nbxtensor.backend import triton_floor as _mod
    return _mod


def level_zero():
    """Return the Level Zero backend runtime module."""
    from nbxtensor.backend import level_zero as _mod
    return _mod


def device_names():
    """Return the device naming and synchronization helper module."""
    from nbxtensor.backend import device_names as _mod
    return _mod


def process_memory():
    """Return the process device-memory measurement module."""
    from nbxtensor.backend import process_memory as _mod
    return _mod


def device_measure():
    """Return the device bandwidth and FLOP measurement module."""
    from nbxtensor.backend import device_measure as _mod
    return _mod


def install_metal():
    """Return the Metal backend installer helper module."""
    from nbxtensor.backend import install_metal as _mod
    return _mod


def runtime():
    """Return the active backend runtime module."""
    from nbxtensor.backend import runtime as _mod
    return _mod


def cpu_blas():
    """Return the CPU BLAS backend helper module."""
    from nbxtensor.backend.cpu import blas as _mod
    return _mod


def host_measure():
    """Return the host memory/bandwidth measurement module."""
    from nbxtensor.backend import host_measure as _mod
    return _mod


def frozen_plan():
    """Return the frozen device-plan replay module."""
    from nbxtensor.backend import frozen_plan as _mod
    return _mod


def launcher():
    """Return the kernel launcher module."""
    from nbxtensor.backend import launcher as _mod
    return _mod


def install_launcher(force: Optional[bool] = None) -> bool:
    """Route the process's kernel launches through the library's launcher; True once it is in place, False without
    Triton. `NBX_LAUNCHER=triton` keeps Triton's own launcher unless `force` is given."""
    from nbxtensor.backend.launcher import install as _install
    return _install(force)
