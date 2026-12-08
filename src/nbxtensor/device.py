"""The devices: how many the process sees, the one it works on, the one the next launch runs on, when they drain, and
what each has free (docs/API.md section 5). The application's door to them: each name answers from the module that
holds the mechanism (`memory.allocator.DeviceAllocator` and the runtime table it reads), so an application never
reaches into the allocator for a device question.

Indexes are the runtime's ordinals (0, 1, ...). A refusal of the runtime is raised with its own message, never
replaced by a default.
"""
from dataclasses import dataclass
from types import MappingProxyType
from typing import Mapping, Optional, Tuple, Union

__all__ = ["count", "current", "select", "select_for_launch", "synchronize", "drain", "mem_info", "most_free",
           "target_name", "DeviceQueryError", "NoGpuRuntime", "install_shadow", "DevicesVisible", "declare_target",
           "TargetNotDeclarable", "apple_gpu_limit", "MetalUnavailableError", "release_device_context",
           "Device", "DeviceNotNamed", "available", "properties", "DeviceProperties"]


class DeviceNotNamed(ValueError):
    """What was given names no device of the library: a kind it has no backend for (its message names the kinds it
    has), an index that is not a non-negative integer, text that is not "kind" or "kind:index", or a placement over
    several devices."""


def _kinds() -> Tuple[str, ...]:
    """The device kinds the library names: every backend it reads device facts for (`backend.backend_constants`,
    data only: no runtime opened), and the host."""
    from nbxtensor.backend.backend_constants import FACT_SOURCES
    return tuple(FACT_SOURCES) + ("cpu",)


@dataclass(frozen=True)
class Device:
    """A device, as plain data (docs/API.md section 1): its `kind` ("cuda", "hip", "metal", "xpu" — a backend the
    library reads — or "cpu") and its `index`, the runtime's ordinal. Frozen and hashable; printed "kind:index" and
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

    @classmethod
    def parse(cls, text: str) -> "Device":
        """The device "kind:index" names ("metal:0", "cuda:1"); a bare "kind" is its device 0. Text that names more
        than one device (a placement such as "fgp:cuda:0,cuda:1"), an index that is not digits, or a kind the
        library has no backend for is refused with `DeviceNotNamed`, naming the text."""
        s = str(text)
        parts = s.split(":")
        if "," in s or len(parts) > 2:
            raise DeviceNotNamed(f"Device.parse({s!r}): a device is one device, 'kind' or 'kind:index'; this names a "
                                 f"placement over several")
        if not parts[0] or (len(parts) == 2 and not parts[1].isdigit()):
            raise DeviceNotNamed(f"Device.parse({s!r}): a device is written 'kind' or 'kind:index' (index digits)")
        return cls(parts[0], int(parts[1]) if len(parts) == 2 else 0)

    @classmethod
    def default(cls) -> "Device":
        """The default device read from the runtime's backend facts: the active GPU backend at current()
        when a device is visible, or cpu:0 when no GPU runtime is installed or count() == 0.
        DeviceQueryError from count() or current() propagates."""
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


def __getattr__(name):
    """`DeviceQueryError` (the refusal a device question raises) and `NoGpuRuntime` (no GPU runtime on this host),
    read from their modules only when asked: importing the door loads no device runtime."""
    if name == "DeviceQueryError":
        from nbxtensor.memory.allocator import DeviceQueryError
        return DeviceQueryError
    if name == "NoGpuRuntime":                # a host with no GPU runtime: the one refusal that means "no device"
        from nbxtensor.backend.runtime import NoGpuRuntime
        return NoGpuRuntime
    if name == "DevicesVisible":              # `install_shadow` asked with a device in sight
        from nbxtensor.memory.shadow import DevicesVisible
        return DevicesVisible
    if name == "MetalUnavailableError":       # `apple_gpu_limit` asked where the Apple GPU cannot be asked
        from nbxtensor.backend.metal_device import MetalUnavailableError
        return MetalUnavailableError
    raise AttributeError(f"module 'nbxtensor.device' has no attribute {name!r}")


def apple_gpu_limit(key: str) -> int:
    """One Apple GPU memory limit in bytes ("working_set_bytes" or "max_buffer_bytes"), asked of the device for hardware
    detection (no device selected, no runtime opened), each judged on its own: `backend.metal_device.device_limit`;
    `MetalUnavailableError` (its text the reason alone) when it cannot be read."""
    from nbxtensor.backend.metal_device import device_limit
    return device_limit(key)


def _allocator():
    from nbxtensor.memory.allocator import DeviceAllocator
    return DeviceAllocator


def count() -> int:
    """How many devices this process can see (`DeviceAllocator.device_count`): 0 on a host with no GPU runtime or when
    the runtime says it has no device; any other refusal of the runtime raises `DeviceQueryError` with its code."""
    return _allocator().device_count()


def current() -> int:
    """The device the runtime works on now (`DeviceAllocator.get_device`)."""
    return _allocator().get_device()


def select(index: int) -> None:
    """Make `index` the runtime's current device for what follows: allocations, copies, synchronizations. An ordinal
    the process cannot see is refused by name (`DeviceAllocator.set_device`). The kernel launcher's own context is
    not touched: `select_for_launch` does that."""
    _allocator().set_device(index)


def select_for_launch(index: int) -> None:
    """Make `index` current for the next kernel launch too (the runtime and the launcher's context; a no-op when it
    already is: `DeviceAllocator.ensure_triton_device`)."""
    _allocator().ensure_triton_device(index)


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
    (`DeviceAllocator.mem_get_info`). On Metal, total is the recommended working set: never read total - free as
    the process's footprint."""
    return _allocator().mem_get_info(index)


def release_device_context(index: int):
    """Give back to the driver everything this process holds on device `index`: the library's caches and handles
    there first, then the device's context with every allocation, module and stream in it
    (`memory.device_context.release_device_context`). A named `ContextRelease` (`status`: "released",
    "nothing_held" — no context there, Metal, or no device backend — or "refused" with its `reason`), never raised.

    The device may be used again afterwards: that opens a new context, as a first use does. Tensors still alive at the
    release are not refused: their memory went with the old context, and their later frees are no-ops for its dead
    generation, even when the new context has handed their addresses out again — the new allocations there are never
    freed nor parked by them, and the device's live bytes count exactly what the new context holds."""
    from nbxtensor.memory.device_context import release_device_context as release
    return release(index)


def most_free() -> int:
    """The device with the most free memory as the runtime reports it; the current device is restored after
    (`DeviceAllocator.most_free_device`). A device the runtime refuses to describe, or a failed restore, raises
    `DeviceQueryError` naming it."""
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
    the architecture, `<backend>-<arch>` ("cuda-70", "hip-gfx90a", "metal-apple-m4-pro"), read from the launcher's
    compile target (`backend.launcher.target`, `arch_name`). A driver that cannot answer raises its own error."""
    from nbxtensor.backend.launcher import arch_name, target
    t = target()
    return f"{t.backend}-{arch_name(t)}"


def install_shadow(devices: int) -> None:
    """Turn this process into a shadow of `devices` devices, once (a second call changes nothing): no device memory,
    no launch, no value, so an application can run its kernels' dispatch to learn every launch key it forms without a
    card (`memory.shadow.install_shadow`). From then on `count()` answers `devices` and `current()` the device
    `select` named last (0 before any); allocations hand out addresses that address nothing.

    Refused with `DevicesVisible` while the runtime sees a device (with one in sight, a path the shadow does not cover
    would succeed on real hardware in silence), and with `ValueError` for a count below one. Install before the
    kernels are defined."""
    if int(devices) < 1:
        raise ValueError(f"install_shadow({devices!r}): a shadow stands for at least one device; name how many the "
                         f"hardware it stands for has")
    from nbxtensor.memory.shadow import install_shadow as install
    install(int(devices))


class TargetNotDeclarable(ValueError):
    """`declare_target` was given a maker whose compile target is not formed from a capability number, or a capability
    that is not one ("major" or "major.minor")."""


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
