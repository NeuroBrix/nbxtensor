"""Device facts the library reads itself, so it runs with no application around it (API.md section 11).

Each answers from the device or from the backend's own documented capability - never from an application's profile.
An application may still provide its own answer through `nbxtensor.host` (NeuroBrix provides the one its hardware
profile declares); with none provided, the library's reading here is the answer.

- `read(device_index)`: the card's own facts, read from its driver (an application calls it once, at the card's first
  launch, and keeps the answer), keyed by the hardware-profile key each answers - `state_page_granule_bytes`,
  `unified_memory`, `shared_memory_per_block_bytes`, `compute_units`, `vmm_granularity_bytes`,
  `device_memory_budget_bytes`, `max_buffer_bytes` - in THREE maps:
    `facts`: {fact: {"value": int | bool, "source": the driver call}}, what the driver answered now;
    `documented`: {fact: {"value", "source": "documented:<vendor URL> ..."}}, a backend value no driver call answers,
      never mixed with the read facts (`device_files.merged` ranks it below them, with the policies);
    `refused`: {fact: {"why", "source"}}, a fact the backend offers whose call failed here (the HIP cache line on a
      host with no HSA runtime): refused PER FACT, one refusal never drops the others.
  A fact the backend does not offer is in none of them. Only a backend with no reader at all is refused whole
  (`DeviceFactUnreadable`, fact "*"). Never None, never a default. The driver calls are the wrappers the library
  already has (`launcher.CudaDriver` / `HipDriver`, `memory.vmm.Vmm`, `process_memory`, `level_zero`,
  `metal_device.device_answers`, `hsa`); the call behind each fact and the documented values are the backend table's (`backend_constants`). `facts_from` is the decision alone (raw answers -> the three maps), so a
  backend this machine does not have is proven on recorded answers.
  It serves the library and the Triton branch of an application ONLY: a PyTorch branch reads its facts with its own
  framework's calls and never calls nbxtensor (NeuroBrix red line R34).
- `driver_cache_bytes(device_index)`: the largest cache the device's driver reports (CUDA and HIP: the L2 attribute;
  Level Zero: the largest of zeDeviceGetCacheProperties), None where the driver reports none (Metal asks nothing).
  Never the bench flush's size, which is the device file's `memory.last_level_cache_bytes`: the launcher reads it once
  per device to refuse a file that understates the card (`launcher._bench_flush_scratch`).
- `launch_facts(backend)`: how the library launches on the backend (`async_release`), the backend table's.
- `host_shares_memory_with_device()`: the current device's `unified_memory`, through the same reader.
- `kernels_carry_fp64()`: whether the backend's kernels compute float64 - Metal: no (the Metal Shading Language has
  no double type); CUDA and HIP: yes (every NVIDIA and AMD GPU computes it, at whatever rate); XPU (Intel Level
  Zero): resolved dynamically from `profile`, `device_files.in_force()`, or Level Zero `cl_khr_fp64` capability.
- `memory_gb(memory_mb)` / `device_memory_gb(device_idx)`: a card's memory rounded to GB, the size a certified kernel
  setting is proven for (an entry serves only cards of the size it was proven on: a 16 GB and a 32 GB V100 share an
  architecture and not their best tiles under memory pressure). The device's memory is the one an application declared
  (`declare_device_memory`: a census shadow sees no card; a plan made for a profile) or, with none declared, the
  driver's total, read once per device.
- `certified_dir()`: the default store of certified kernel settings: one directory per user in the platform's cache
  (`$XDG_CACHE_HOME`, else `~/.cache`), `nbxtensor/certified/` - empty until the autotune fills it.
"""
from __future__ import annotations

import copy
import os
from pathlib import Path

__all__ = ["read", "facts_from", "launch_facts", "driver_cache_bytes", "DeviceFactUnreadable",
           "host_shares_memory_with_device", "kernels_carry_fp64", "certified_dir", "memory_gb",
           "declare_device_memory", "device_memory_gb",
           "declared_device_memory"]

_FP64 = {"cuda": True, "hip": True, "metal": False}
_DECLARED_MEMORY: dict = {}          # device index -> bytes an application declared
_MEASURED_MEMORY: dict = {}          # device index -> bytes the driver reported, read once


def memory_gb(memory_mb) -> "int | None":
    """Memory in MB, rounded to GB (`round(mb / 1024)`); None when unknown or not positive."""
    try:
        mb = float(memory_mb)
    except (TypeError, ValueError):
        return None
    return int(round(mb / 1024)) if mb > 0 else None


def declare_device_memory(device_idx: int, nbytes) -> None:
    """An application states device `device_idx`'s memory in bytes (None forgets it): a census shadow, which sees no
    card, or a plan made for a profile whose card is not the one in this process."""
    if nbytes is None:
        _DECLARED_MEMORY.pop(int(device_idx), None)
    else:
        _DECLARED_MEMORY[int(device_idx)] = int(nbytes)


def declared_device_memory() -> dict:
    """The declared devices' memory, by index (a copy)."""
    return dict(_DECLARED_MEMORY)


def device_memory_gb(device_idx: int) -> "int | None":
    """Device `device_idx`'s memory in GB: the declared one, else the driver's total (read once); None when neither
    answers (no card visible and none declared)."""
    idx = int(device_idx)
    nbytes = _DECLARED_MEMORY.get(idx)
    if nbytes is None:
        if idx not in _MEASURED_MEMORY:
            from nbxtensor.memory.allocator import DeviceAllocator
            # no card visible at that index (the count is 0 without a runtime): None; a refused read rises
            visible = idx < DeviceAllocator.device_count()
            _MEASURED_MEMORY[idx] = int(DeviceAllocator.device_total_bytes(idx)) if visible else 0
        nbytes = _MEASURED_MEMORY[idx]
    return memory_gb(nbytes / (1 << 20)) if nbytes and nbytes > 0 else None


class DeviceFactUnreadable(RuntimeError):
    """A fact the backend offers and could not answer: `fact`, `backend`, and `why` (the driver's own words)."""

    def __init__(self, fact: str, backend: str, why: str) -> None:
        super().__init__(f"ZERO FALLBACK: the {backend} device fact {fact!r} cannot be read: {why}")
        self.fact, self.backend, self.why = fact, backend, why


#: a reader's answer for a fact the device does not offer (a CUDA card without virtual memory management)
_ABSENT = object()


def _current_ordinal(index):
    """`index`, or the current device's when None (the allocator's one door)."""
    if index is not None:
        return int(index)
    from nbxtensor.memory.allocator import DeviceAllocator
    return int(DeviceAllocator.get_device())


class _CudaAnswers:
    """The CUDA wrappers' raw answers for device `index` (None: the current device)."""

    def __init__(self, index):
        self.index = index

    @staticmethod
    def _driver():
        from nbxtensor.backend.launcher import CudaDriver
        return CudaDriver.instance()

    def integrated(self):
        return self._driver()._attribute(self._driver().CU_DEVICE_ATTRIBUTE_INTEGRATED, self.index)

    def shared_memory_per_block(self):
        return self._driver().max_shared_memory_per_block(self.index)

    def multiprocessor_count(self):
        return self._driver().multiprocessor_count(self.index)

    def cache_size(self):
        return self._driver().l2_cache_size(self.index)

    def vmm_granularity(self):
        """The minimum granularity, or None when the device has no virtual memory management."""
        from nbxtensor.memory.vmm import Vmm
        vmm = Vmm(self._driver().lib, _current_ordinal(self.index))
        if not vmm.supported():
            return None
        rc, granularity = vmm.granularity()
        if rc != 0:
            raise RuntimeError(f"cuMemGetAllocationGranularity failed (status {rc})")
        return granularity

    def total_bytes(self):
        from nbxtensor.backend.process_memory import device_memory_info
        info = device_memory_info(_current_ordinal(self.index))
        return None if info is None else info[0]


class _HipAnswers:
    """The HIP wrappers' raw answers for device `index` (None: the current device)."""

    def __init__(self, index):
        self.index = index

    @staticmethod
    def _driver():
        from nbxtensor.backend.launcher import HipDriver
        return HipDriver.instance()

    def integrated(self):
        return self._driver().integrated(self.index)

    def shared_memory_per_block(self):
        return self._driver().max_shared_memory_per_block(self.index)

    def multiprocessor_count(self):
        return self._driver().multiprocessor_count(self.index)

    def cache_size(self):
        return self._driver().l2_cache_size(self.index)

    def vmm_granularity(self):
        """The minimum granularity, or None when the device has no virtual memory management."""
        return self._driver().vmm_granularity(self.index)

    def cache_line_size(self):
        """The cache line of the HSA agent at the device's PCI location (`backend.hsa`; refused where the host has no
        HSA runtime, as on Windows)."""
        from nbxtensor.backend.hsa import HsaAgents
        return HsaAgents().cacheline_size(self._driver().pci_location(self.index))

    def total_bytes(self):
        from nbxtensor.memory.allocator import DeviceAllocator
        return DeviceAllocator.device_total_bytes(self.index)


class _LevelZeroAnswers:
    """The Level Zero runtime's raw answers for device `index` (None: the current device)."""

    def __init__(self, index):
        self.index = index

    @staticmethod
    def _rt():
        from nbxtensor.backend import level_zero
        return level_zero.runtime()

    def integrated(self):
        from nbxtensor.backend.level_zero import _DEVICE_FLAG_INTEGRATED
        return bool(self._rt().properties(self.index).flags & _DEVICE_FLAG_INTEGRATED)

    def shared_memory_per_block(self):
        return int(self._rt().compute_properties(self.index).maxSharedLocalMemory)

    def multiprocessor_count(self):
        p = self._rt().properties(self.index)
        return int(p.numSlices * p.numSubslicesPerSlice)

    def cache_line_size(self):
        return self._rt().cache_line_size(self.index)

    def cache_size(self):
        return self._rt().cache_size(self.index)

    def vmm_granularity(self):
        return self._rt().vmm_page_size(self.index)

    def max_buffer_bytes(self):
        return int(self._rt().properties(self.index).maxMemAllocSize)

    def total_bytes(self):
        from nbxtensor.backend.level_zero import gpu_facts
        rt = self._rt()
        index = rt.current_device if self.index is None else int(self.index)
        return gpu_facts(rt.lib)[index]["memory_bytes"]


class _MetalAnswers:
    """The Apple GPU's raw answers: Metal has one system device, index 0, asked with no runtime opened; None (the
    current device) asks the runtime in force, the one the process launches on, for whether it shares the host's
    memory."""

    def __init__(self, index):
        self.index = index
        self._answers = None

    def device_answers(self):
        if self.index not in (None, 0):
            raise RuntimeError(f"Metal answers for its one system device (index 0), not device {self.index}")
        if self._answers is None:
            from nbxtensor.backend.metal_device import device_answers
            self._answers = device_answers()
        return self._answers

    def integrated(self):
        if self.index is None:
            from nbxtensor.backend import runtime as _rt
            return bool(_rt.gpu_runtime().has_unified_memory)
        answer = self.device_answers()["has_unified_memory"]
        if isinstance(answer, Exception):
            raise answer
        return answer


#: backend -> its raw answers for one device index
_ANSWERS = {"cuda": _CudaAnswers, "hip": _HipAnswers, "xpu": _LevelZeroAnswers, "metal": _MetalAnswers}


def _driver_plan(a) -> dict:
    """CUDA, HIP and Level Zero: fact -> the call answering it (the calls a backend lacks are not asked)."""
    plan = {"unified_memory": lambda: bool(a.integrated()),
            "shared_memory_per_block_bytes": a.shared_memory_per_block,
            "compute_units": a.multiprocessor_count,
            "device_memory_budget_bytes": a.total_bytes}
    if hasattr(a, "vmm_granularity"):
        plan["vmm_granularity_bytes"] = lambda: _ABSENT if (g := a.vmm_granularity()) is None else g
    if hasattr(a, "cache_line_size"):
        plan["state_page_granule_bytes"] = lambda: _ABSENT if (n := a.cache_line_size()) is None else n
    if hasattr(a, "max_buffer_bytes"):
        plan["max_buffer_bytes"] = a.max_buffer_bytes
    return plan


def _metal_plan(a) -> dict:
    """Metal: one question to the device, each fact one of its answers (an answer the device refused is that fact's
    refusal alone); the heap alignment must be ONE value."""
    asked = {}

    def raw(key):
        if not asked:
            asked.update(a.device_answers())
        value = asked[key]
        if isinstance(value, Exception):
            raise value
        return value

    def granule():
        aligns = raw("heap_aligns")
        if len(set(aligns.values())) != 1:
            raise RuntimeError(f"the shared heap alignment varies with the length ({aligns}): no one page granule")
        return next(iter(aligns.values()))
    return {"unified_memory": lambda: bool(a.integrated()),
            "shared_memory_per_block_bytes": lambda: raw("max_threadgroup_memory"),
            "device_memory_budget_bytes": lambda: raw("working_set_bytes"),
            "max_buffer_bytes": lambda: raw("max_buffer_bytes"),
            "state_page_granule_bytes": granule}


#: backend -> its plan (named strategies; the data they label is `backend_constants`)
_PLANS = {"cuda": _driver_plan, "hip": _driver_plan, "xpu": _driver_plan, "metal": _metal_plan}


def _ask(fact: str, backend: str, call):
    """One fact's answer, judged: a bool, a positive int, or `_ABSENT`; anything else refused by name."""
    try:
        value = call()
    except DeviceFactUnreadable:
        raise
    except Exception as exc:                                        # the driver's words, never swallowed
        raise DeviceFactUnreadable(fact, backend, f"{type(exc).__name__}: {exc}") from exc
    if value is _ABSENT or isinstance(value, bool):
        return value
    if value is None or not isinstance(value, int) or value <= 0:
        raise DeviceFactUnreadable(fact, backend, f"the driver answered {value!r}")
    return int(value)


def _plan_for(backend: str, answers) -> dict:
    if backend not in _PLANS:
        raise DeviceFactUnreadable("*", backend, f"nbxtensor reads the device facts of {sorted(_PLANS)}, not this "
                                                 f"backend's")
    return _PLANS[backend](answers)


def facts_from(backend: str, answers) -> dict:
    """The facts of one device of `backend` from its raw driver answers (`answers`: the backend's wrappers, or a
    recording of them): {"facts", "documented", "refused"} (the module's docstring), each fact judged on its own."""
    from nbxtensor.backend import backend_constants as table
    sources = table.FACT_SOURCES.get(backend, {})
    facts, refused = {}, {}
    for fact, call in _plan_for(backend, answers).items():
        try:
            value = _ask(fact, backend, call)
        except DeviceFactUnreadable as exc:                         # this fact's refusal; the others are still read
            refused[fact] = {"why": exc.why, "source": sources[fact]}
            continue
        if value is not _ABSENT:
            facts[fact] = {"value": value, "source": sources[fact]}
    documented = {fact: copy.deepcopy(entry) for fact, entry in table.DOCUMENTED.get(backend, {}).items()
                  if fact not in facts}                             # what the driver answers is never shadowed
    return {"facts": facts, "documented": documented, "refused": refused}


def read(device_index: "int | None" = 0) -> dict:
    """The facts of device `device_index` (None: the current device) of the backend in force, read from its driver
    now (no cache: an application reads them once, at the card's first launch, and keeps them). Refused whole
    (`DeviceFactUnreadable`, fact "*") only when no backend is in force or the library has no reader for it."""
    from nbxtensor.backend import runtime as _rt
    try:
        backend = _rt.gpu_backend()
    except Exception as exc:                                        # no runtime to read from: said by name
        raise DeviceFactUnreadable("*", "none", f"no GPU backend in force ({type(exc).__name__}: {exc})") from exc
    if backend not in _ANSWERS:
        raise DeviceFactUnreadable("*", backend, f"nbxtensor reads the device facts of {sorted(_ANSWERS)}, not this "
                                                 f"backend's")
    if device_index is None:
        try:
            device_index = 0 if backend == "metal" else _current_ordinal(None)
        except Exception as exc:
            raise DeviceFactUnreadable("*", backend, f"the current device is unknown ({type(exc).__name__}: "
                                                     f"{exc})") from exc
    return facts_from(backend, _ANSWERS[backend](int(device_index)))


def driver_cache_bytes(device_index: int) -> "int | None":
    """The largest cache device `device_index`'s driver reports, in bytes, asked now; None where the backend's driver
    reports none (Metal: no query) or answers 0. A failed call is refused by name with the driver's words."""
    from nbxtensor.backend import runtime as _rt
    backend = _rt.gpu_backend()
    call = getattr(_ANSWERS[backend](int(device_index)), "cache_size", None) if backend in _ANSWERS else None
    if call is None:
        return None
    try:
        value = call()
    except Exception as exc:                                        # the driver's words, never swallowed
        raise DeviceFactUnreadable("cache_size", backend, f"{type(exc).__name__}: {exc}") from exc
    return int(value) if value else None


def launch_facts(backend: "str | None" = None) -> dict:
    """How the library launches on `backend` (None: the backend in force): {"async_release": {"value", "source"},
    "host_reads_device_address": {"value", "source"}}."""
    from nbxtensor.backend import backend_constants as table
    if backend is None:
        from nbxtensor.backend import runtime as _rt
        backend = _rt.gpu_backend()
    if backend not in table.LAUNCH:
        raise DeviceFactUnreadable("async_release", backend, "the library states no launch fact for this backend")
    return copy.deepcopy(table.LAUNCH[backend])


def host_shares_memory_with_device() -> bool:
    """Does the current device draw from the host's memory pool? (`unified_memory`, through the one reader)"""
    from nbxtensor.backend import runtime as _rt
    backend = _rt.gpu_backend()
    if backend not in _ANSWERS:
        raise DeviceFactUnreadable("unified_memory", backend,
                                   "not read by nbxtensor for this backend; provide it "
                                   "(nbxtensor.host.provide('host_shares_memory_with_device', ...))")
    call = _plan_for(backend, _ANSWERS[backend](None))["unified_memory"]
    return bool(_ask("unified_memory", backend, call))


def _profile_kernels_carry_fp64(profile) -> "bool | None":
    """Read `precision.kernels_carry_fp64.triton` (or bool `precision.kernels_carry_fp64`) from `profile`, or None."""
    if profile is None:
        return None
    precision = profile.get("precision") if isinstance(profile, dict) else getattr(profile, "precision", None)
    if not isinstance(precision, dict):
        raw = getattr(profile, "raw", None)
        if isinstance(raw, dict):
            precision = raw.get("precision")
    if not isinstance(precision, dict):
        return None
    entry = precision.get("kernels_carry_fp64")
    if isinstance(entry, bool):
        return entry
    if isinstance(entry, dict) and "triton" in entry and isinstance(entry["triton"], bool):
        return entry["triton"]
    return None


def kernels_carry_fp64(profile=None) -> bool:
    """Do the backend's kernels compute float64? (`profile`: an application's hardware profile; for XPU, resolves
    dynamically from `profile`, `device_files.in_force()`, or Level Zero `cl_khr_fp64` capability.)"""
    from nbxtensor.backend import runtime as _rt
    name = _rt.gpu_backend()
    if name in _FP64:
        return _FP64[name]
    if name == "xpu":
        from_prof = _profile_kernels_carry_fp64(profile)
        if from_prof is not None:
            return from_prof
        from nbxtensor.backend import device_files as _df
        from_df = _profile_kernels_carry_fp64(_df.in_force())
        if from_df is not None:
            return from_df
        from nbxtensor.backend import level_zero as _lz
        try:
            rt = _lz.runtime()
            did = int(rt.properties(None).deviceId)
            exts = _lz.device_extensions(did)
            return _lz.EXTENSION_FACTS["has_fp64"] in exts
        except Exception as exc:
            raise RuntimeError(f"ZERO FALLBACK: cannot resolve XPU float64 capability: {exc}") from exc
    raise RuntimeError(f"ZERO FALLBACK: nbxtensor does not know whether {name!r} kernels compute float64")


def certified_dir() -> Path:
    """The library's own store of certified kernel settings, in the user's cache."""
    base = os.environ.get("XDG_CACHE_HOME") or os.path.join(os.path.expanduser("~"), ".cache")
    return Path(base) / "nbxtensor" / "certified"
