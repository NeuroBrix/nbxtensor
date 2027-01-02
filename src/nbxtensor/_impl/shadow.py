"""The shadow device: the library run with no device in sight, so an application can enumerate every kernel key a
model forms without running it (the engine's launch census) - moved from the engine's census, M2 and the shadow lot.

`install_shadow(devices)` turns the process into a shadow, once: the allocator's direct device operations, streams, events and
queries answer without a driver (`malloc` hands out addresses that address nothing), the launcher launches nothing,
an autotuned kernel's `run` is `shadow_launch` here (nothing), and a value read answers a benign value - or, for a small array
the tensor was made from on the host, its real one. Nothing is installed by itself, and a real run never records
anything here.

Every allocation the shadow hands out is recorded AS a shadow: base -> nbytes, bases sorted. A consumer that must size
an allocation (the Metal pin sizes its whole-allocation wrap) asks `shadow_range` and gets an answer for a recorded
shadow and None for anything else, so an address nobody recorded keeps failing in every run, shadow or not. Measured
2026-09-24: the 76 MoE census failures were the pin asking the allocator about addresses only the shadow had handed
out. Torch-free.
"""
from __future__ import annotations

import bisect
import itertools
from contextlib import contextmanager, nullcontext
from types import SimpleNamespace
from typing import Any, Dict, List, Optional

__all__ = ["malloc", "shadow_range", "install_shadow", "shadow_device", "shadow_launch", "shadowed_card", "DevicesVisible"]

_NEXT = [1 << 40]                       # addresses that address nothing, distinct and aligned
_RANGES: Dict[int, int] = {}
_BASES: List[int] = []


def malloc(nbytes: int, dev_idx: Optional[int] = None, pooled: bool = True) -> int:
    """`DeviceAllocator.malloc_direct` in a shadow, its signature kept whole (`pooled`: a weight arena asks for a block
    outside the pool; a shadow has no pool and answers the same address either way)."""
    ptr = _NEXT[0]
    _NEXT[0] += (int(nbytes) + 255) // 256 * 256 + 256
    _RANGES[ptr] = int(nbytes)
    _BASES.append(ptr)          # monotonic: appending keeps the list sorted
    return ptr


def shadow_range(addr: int) -> Optional[tuple]:
    """(base, nbytes) of the RECORDED shadow allocation containing `addr`, or None.

    None for every address this shadow did not hand out, including every address of a real
    run, where nothing is ever recorded here."""
    addr = int(addr)
    i = bisect.bisect_right(_BASES, addr) - 1
    if i < 0:
        return None
    base = _BASES[i]
    size = _RANGES[base]
    return (base, size) if addr < base + max(size, 1) else None


# --------------------------------------------------------------------------------------------
# The whole shadow: installed once per process (`install_shadow`).
# --------------------------------------------------------------------------------------------

_INSTALLED = [False]
_CURRENT = [0]                          # the device a `set_device` named last
_HOST_VALUES: Dict[int, Any] = {}       # shadow address -> the small host array a tensor was made from
_HOST_VALUE_CAP_BYTES = 1 << 20         # only values a flow reads back (a grid, token ids, a frame count) are kept


class DevicesVisible(RuntimeError):
    """`install_shadow` was asked with a device in sight: a shadow is proven unable to touch a card only when none is
    visible (with one visible, a path the shadow does not cover would succeed on real hardware in silence)."""


def shadow_launch(*_args, **_kwargs) -> None:
    """What stands behind an autotuned kernel's `run` in a shadow: nothing (a launch observer's `shadow_run`)."""
    return None


def shadow_device() -> int:
    """The device the shadow's `set_device` named last (0 before any)."""
    return _CURRENT[0]


def _noop(*_a, **_k):
    return None


def _dtype_name(d) -> str:
    """A dtype read by its NAME, never by `str()` of it: `DType` is an `IntEnum`, and `str()` of one renders
    `DType.bool_` on Python 3.10 and `9` on 3.11 - a match on `"bool" in str(dtype)` holds on one interpreter only."""
    return str(getattr(d, "name", d)).lower()


def _item_value(dtype):
    """The benign scalar a value read (`.item()`) answers for a value the shadow does not know. In a shadow a value
    read is a guard or a size: a bool reads True (a guard's `all(isfinite(x))` reads healthy), an integer reads ONE
    (a size read at zero shapes an empty tensor; a token id 1 runs the shapes 0 runs), anything else 0.0."""
    name = _dtype_name(dtype)
    if "bool" in name:
        return True
    return 1 if "int" in name else 0.0


def _host_of(t):
    try:
        return _HOST_VALUES.get(int(t.data_ptr()))
    except Exception:  # noqa: BLE001 - a tensor without a pointer has no host value
        return None


def install_shadow(
    devices: int = 1,
    *,
    scoped: bool = False,
    device: int = 0,
    live_bytes: Optional[Dict[int, int]] = None,
    cached_bytes: Optional[Dict[int, int]] = None,
    vmm_chunk_bytes: Optional[int] = None,
    vmm_range_bytes: int = 1024 << 20,
):
    """Turn this process into a shadow of `devices` devices: no device memory, no launch, no value. Idempotent.

    Refused (`DevicesVisible`) while the driver sees a device. A runtime installed without its driver (it refuses to
    count, and no driver library of the backend table loads) sees none: the shadow installs. A driver library that
    loads while the runtime refuses is a broken driver: its `DeviceQueryFailed` stands. Install before the kernels are
    defined: an autotuned kernel defined earlier keeps its benchmark (its launch observer reaches `shadow_launch` only
    through the wrapper the library puts on a kernel at its definition).
    When `scoped=True`, install onto the allocator for a bounded scope (with optional VMM and counter overrides) and
    return `(saved, saved_rt_dm, saved_pool_cached, prev_current)` instead of installing process-wide."""
    if int(devices) < 1:
        raise ValueError(f"install_shadow({devices!r}): a shadow stands for at least one device; name how many the "
                         f"hardware it stands for has")
    from nbxtensor.memory.allocator import DeviceAllocator as DA
    if scoped:
        return _shadow_allocator(
            DA,
            int(devices),
            scoped=True,
            device=device,
            live_bytes=live_bytes,
            cached_bytes=cached_bytes,
            vmm_chunk_bytes=vmm_chunk_bytes,
            vmm_range_bytes=vmm_range_bytes,
        )
    if _INSTALLED[0]:
        return
    devices = int(devices)
    from nbxtensor.errors import DeviceQueryFailed
    from nbxtensor.backend import launcher as _launcher
    from nbxtensor.ops.launch_observer import _dry_without_observer
    try:
        visible = DA.device_count()
    except DeviceQueryFailed:
        if _a_driver_loads():
            raise                       # a driver is installed and refuses: a broken driver, never "no device"
        visible = 0                     # the runtime is there without its driver (CUDA error 35): no device in sight
    if visible > 0:
        raise DevicesVisible(f"{visible} device(s) visible")
    _INSTALLED[0] = True
    _shadow_allocator(DA, devices)
    _launcher.launch = lambda kernel, grid, *a, **k: None       # every launch is skipped
    _dry_without_observer(shadow_launch)                        # and no autotuned kernel is measured
    _shadow_values()


def _a_driver_loads() -> bool:
    """Whether a driver library the backend table names (`driver_libs`) loads on this host. A runtime that refuses to
    count its devices with no driver library on the host has no device to show: the shadow's own case. A table that
    names no driver library cannot tell a missing driver from a refusing one, and answers True (the refusal stands)."""
    import ctypes
    from nbxtensor.backend import runtime as _rt
    libs = _rt.backend_table().get("driver_libs") or []
    if not libs:
        return True
    for name in libs:
        try:
            ctypes.CDLL(name)
        except OSError:
            continue
        return True
    return False


_MISSING = object()


def _shadow_allocator(
    DA,
    n_dev: int,
    *,
    scoped: bool = False,
    device: int = 0,
    live_bytes: Optional[Dict[int, int]] = None,
    cached_bytes: Optional[Dict[int, int]] = None,
    vmm_chunk_bytes: Optional[int] = None,
    vmm_range_bytes: int = 1024 << 20,
):
    """The direct device operations (an interceptor installed later, a replay recording, still stands in front of
    them as it does in a real run), and the whole driver surface: syncs, streams, events, peer access, host-pinned
    memory, device queries. A path not listed here fails LOUDLY (no device) - never silently.
    Returns `(saved, saved_rt_dm, saved_pool_cached, prev_current)` read from `vars(DA)` for scoped undo."""
    from nbxtensor.backend import runtime as _rt
    from nbxtensor.memory.pool import SegmentPool

    saved: Dict[str, Any] = {}
    saved_rt_dm = _rt.device_memory
    saved_pool_cached = _MISSING
    prev_current = _CURRENT[0]

    def _set(attr: str, val: Any) -> None:
        if attr not in saved:
            saved[attr] = vars(DA).get(attr, _MISSING)
        setattr(DA, attr, val)

    def _set_if_has(attr: str, val: Any) -> None:
        if hasattr(DA, attr):
            _set(attr, val)

    install_driver = not scoped or vmm_chunk_bytes is not None
    if install_driver:
        if not scoped:
            _set("malloc_direct", staticmethod(malloc))
        for name in ("memset_direct", "memcpy_direct", "memcpy_async", "sync_direct",
                     "ensure_launch_device", "device_synchronize", "stream_synchronize", "event_synchronize",
                     "record_event", "stream_wait_event", "destroy_stream", "destroy_event",
                     "reset_bytes_peak", "print_alloc_stats", "_maybe_init_pool", "free_host_pinned"):
            _set_if_has(name, staticmethod(_noop))
        if not scoped:
            _set_if_has("free_direct", staticmethod(_noop))
        _set("device_count", staticmethod(lambda: n_dev))
        _set("set_device", staticmethod(lambda device_id: _CURRENT.__setitem__(0, int(device_id))))
        _set("get_device", staticmethod(shadow_device))
        _handles = [0]

        def _handle(*_a, **_k):
            _handles[0] += 1
            return _handles[0]
        for name in ("create_stream", "create_event"):
            _set_if_has(name, staticmethod(_handle))
        _set_if_has("hold_stream", staticmethod(lambda *a, **k: nullcontext(SimpleNamespace(expired=False))))
        for name, value in (("clear_last_error", 0), ("event_elapsed_ms", 0.0),
                            ("can_access_peer", False), ("ensure_peer_access", False),
                            ("enable_peer_access", False), ("most_free_device", 0),
                            ("device_free_bytes", -1), ("device_total_bytes", -1),
                            ("_mem_get_info", (0, 0)), ("visible_device_memory", []),
                            ("holds", False)):
            _set_if_has(name, staticmethod(lambda *a, _v=value, **k: _v))
        if not scoped:
            for name, value in (("release_cached", 0), ("_pool_flush", 0)):
                _set_if_has(name, staticmethod(lambda *a, _v=value, **k: _v))
        _set_if_has("malloc_host_pinned", staticmethod(malloc))
        _set_if_has("free_memory_mb", staticmethod(lambda index=0: None))

    if scoped and vmm_chunk_bytes is not None:
        _CURRENT[0] = int(device)
        _rt.device_memory = _shadow_device_memory
        _set("sync_device", staticmethod(_noop))
        _set("restore_device", staticmethod(_noop))
        for name in ("_cuda_live_bytes", "_cuda_peak_bytes", "_cuda_ptr_size", "_cuda_ptr_device",
                     "_cuda_ptr_epoch", "_range_size", "_windows", "_window_starts"):
            _set(name, {})
        _set("_range_bases", [])
        _set("_VMM", {int(device): _shadow_vmm(vmm_chunk_bytes, vmm_range_bytes)})
        _set("_POOL", SegmentPool(on_block=DA._block_reported))
        # The pool states its expandable ranges from the start (none mapped yet): every native fast path stands aside
        # of a pool that has them, so no block the process parked for the real card is served inside the shadow.
        DA._POOL.ranges[int(device)] = []
        _set("_pool_enabled", True)
        _set("_pool_enabled_init", True)
        _set("_stashed_hardware_profile", staticmethod(lambda: None))
    if live_bytes is not None:
        _set("_cuda_live_bytes", dict(live_bytes))
    if cached_bytes is not None:
        if getattr(DA, "_POOL", None) is None:
            _set("_POOL", SegmentPool(on_block=DA._block_reported))
        saved_pool_cached = DA._POOL.state_parked(cached_bytes)
    return saved, saved_rt_dm, saved_pool_cached, prev_current


def _shadow_values() -> None:
    """A value born on the HOST is known to the shadow: `from_numpy` keeps a small array beside the tensor (in a table
    keyed by the shadow address: the tensor class carries no spare attribute), and every host read answers from it;
    any other value read answers its benign value (`_item_value`)."""
    from nbxtensor.tensor import Tensor as T
    _FROM_NUMPY[0] = T.from_numpy
    T.from_numpy = staticmethod(_from_numpy_shadow)
    T.item = _item_shadow
    T.numpy = _numpy_shadow
    if hasattr(T, "tolist"):
        T.tolist = _tolist_shadow
    # A host copy of a strided view reads its bytes (numpy over the pointer): in a shadow a value parked on the host
    # is a shadow address, never memory to read (a segmentation fault, 2026-10-28). Answered unread, as every value.
    setattr(T, "_contiguous_cpu", lambda self: T.empty_host(self._shape, self._dtype, pinned=self._pinned))


_FROM_NUMPY: List[Any] = [None]         # the real `from_numpy`, wrapped by the shadow's


def _from_numpy_shadow(arr, dtype=None, device=None):
    t = _FROM_NUMPY[0](arr, dtype, device)
    try:
        import numpy as np
        a = np.asarray(arr)
        if a.nbytes <= _HOST_VALUE_CAP_BYTES:
            _HOST_VALUES[int(t.data_ptr())] = np.array(a, copy=True)
    except Exception:  # noqa: BLE001 - a value without a pointer is a device value
        pass
    return t


def _item_shadow(self):
    h = _host_of(self)
    if h is not None and h.size == 1:
        v = h.reshape(-1)[0]
        return bool(v) if "bool" in str(h.dtype) else (int(v) if "int" in str(h.dtype) else float(v))
    return _item_value(self._dtype)


def _numpy_shadow(self):
    import numpy as np
    h = _host_of(self)
    if h is not None and h.size == int(np.prod(self._shape)):
        return h.reshape(tuple(self._shape))
    # integer reads answer ONES for the reason `_item_value` does; float reads zero
    if "int" in _dtype_name(self._dtype):
        return np.ones(tuple(self._shape), dtype=np.int64)
    return np.zeros(tuple(self._shape), dtype=np.float32)


def _tolist_shadow(self):
    import numpy as np
    h = _host_of(self)
    if h is not None and h.size == np.prod(self._shape):
        return h.reshape(tuple(self._shape)).tolist()
    return np.ones(tuple(self._shape), dtype=np.int64).tolist()


def _shadow_vmm(chunk_bytes: int, range_bytes: int) -> SimpleNamespace:
    va = itertools.count(1 << 40, 1 << 32)
    handles = itertools.count(1)
    return SimpleNamespace(
        chunk=int(chunk_bytes),
        range_bytes=int(range_bytes),
        supported=lambda: True,
        reserve=lambda _nbytes: (0, next(va)),
        create=lambda _nbytes: (0, next(handles)),
        map=lambda _va, _nbytes, _h: 0,
        unmap=lambda _va, _nbytes: 0,
        release=lambda _h: 0,
    )


def _shadow_device_memory() -> SimpleNamespace:
    return SimpleNamespace(
        supports=lambda _what: False,
        set_device=lambda idx: (_CURRENT.__setitem__(0, int(idx)), 0)[1],
        get_device=lambda: (0, shadow_device()),
        malloc=lambda nbytes: (0, malloc(nbytes, shadow_device())),
        free=lambda _ptr: 0,
        mem_get_info=lambda: (0, 0, 0),
    )


@contextmanager
def shadowed_card(
    *,
    device: int = 0,
    live_bytes: Optional[Dict[int, int]] = None,
    cached_bytes: Optional[Dict[int, int]] = None,
    vmm_chunk_bytes: Optional[int] = None,
    vmm_range_bytes: int = 1024 << 20,
):
    """Temporarily stand the shadow in for allocator counters, pool cache, or a VMM-backed card."""
    from nbxtensor.backend import runtime as _rt
    from nbxtensor.memory.allocator import DeviceAllocator as DA

    saved, saved_rt_dm, saved_pool_cached, prev_current = install_shadow(
        1,
        scoped=True,
        device=device,
        live_bytes=live_bytes,
        cached_bytes=cached_bytes,
        vmm_chunk_bytes=vmm_chunk_bytes,
        vmm_range_bytes=vmm_range_bytes,
    )
    try:
        yield int(device)
    finally:
        _CURRENT[0] = prev_current
        if saved_pool_cached is not _MISSING and getattr(DA, "_POOL", None) is not None:
            DA._POOL.cached = saved_pool_cached
        for key, orig in saved.items():
            if orig is _MISSING:
                if hasattr(DA, key):
                    delattr(DA, key)
            else:
                setattr(DA, key, orig)
        _rt.device_memory = saved_rt_dm
