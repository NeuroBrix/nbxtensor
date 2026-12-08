"""Public inspection doors for shadow-device simulation and virtual-memory replay probes."""
from __future__ import annotations

from contextlib import contextmanager
from typing import Dict, Optional, Sequence

__all__ = [
    "DevicesVisible",
    "allocation_bytes",
    "enable_shadow_devices",
    "first_vmm_replay",
    "measure_vmm_chunk",
    "shadowed_card",
    "vmm_granularity",
    "without_pool",
]


def enable_shadow_devices(device_count: int = 1) -> None:
    """Turn this process into a shadow of `device_count` devices: no device memory, no launch, no value. Idempotent.

    Refused (`DevicesVisible`) while the driver sees a device. A runtime installed without its driver (it refuses to
    count, and no driver library of the backend table loads) sees none: the shadow installs. A driver library that
    loads while the runtime refuses is a broken driver: its `DeviceQueryFailed` stands. Install before the kernels are
    defined: an autotuned kernel defined earlier keeps its benchmark (its launch observer reaches `shadow_launch` only
    through the wrapper the library puts on a kernel at its definition).
    """
    from nbxtensor._impl.shadow import install_shadow
    install_shadow(device_count)


def vmm_granularity(device: int) -> Optional[int]:
    """Return the virtual-memory allocation granularity in bytes for `device`, or None."""
    from nbxtensor._impl.trace_replay import vmm_granularity as _vmm_granularity
    return _vmm_granularity(device)


def first_vmm_replay(device: int):
    """Return the `(replay_s, child_s)` timing pair for `device`'s initial chunk probe."""
    from nbxtensor._impl.trace_replay import first_replay
    return first_replay(device)


def measure_vmm_chunk(
    device: int,
    granularity: int,
    ks: Sequence[int],
    reps: int,
    off_first: Optional[float] = None,
):
    """Replay recorded allocations across candidate chunk multiples and return `(chunk, times)`."""
    from nbxtensor._impl.trace_replay import chunk_by_replay
    return chunk_by_replay(device, granularity, ks, reps, off_first=off_first)


@contextmanager
def without_pool():
    """Temporarily disable the device allocator block pool for the current scope."""
    from nbxtensor.memory.allocator import DeviceAllocator as DA

    _MISSING = object()
    prev_enabled = getattr(DA, "_pool_enabled", _MISSING)
    prev_init = getattr(DA, "_pool_enabled_init", _MISSING)
    DA._pool_enabled = False
    DA._pool_enabled_init = True
    try:
        yield
    finally:
        if prev_enabled is _MISSING:
            if hasattr(DA, "_pool_enabled"):
                delattr(DA, "_pool_enabled")
        else:
            DA._pool_enabled = prev_enabled
        if prev_init is _MISSING:
            if hasattr(DA, "_pool_enabled_init"):
                delattr(DA, "_pool_enabled_init")
        else:
            DA._pool_enabled_init = prev_init


def shadowed_card(
    *,
    device: int = 0,
    live_bytes: Optional[Dict[int, int]] = None,
    cached_bytes: Optional[Dict[int, int]] = None,
    vmm_chunk_bytes: Optional[int] = None,
    vmm_range_bytes: int = 1024 << 20,
):
    """Temporarily stand the shadow in for allocator counters, pool cache, or a VMM-backed card."""
    from nbxtensor._impl.shadow import shadowed_card as _shadowed_card

    return _shadowed_card(
        device=device,
        live_bytes=live_bytes,
        cached_bytes=cached_bytes,
        vmm_chunk_bytes=vmm_chunk_bytes,
        vmm_range_bytes=vmm_range_bytes,
    )


def allocation_bytes(obj) -> int:
    """Return the recorded device allocation byte span for a `Tensor` or `HostPin`."""
    if isinstance(obj, int):
        raise TypeError("allocation_bytes expects a Tensor or HostPin, not a raw int pointer")
    from nbxtensor.memory.host_pin import HostPin
    from nbxtensor.tensor import Tensor

    if isinstance(obj, HostPin):
        return int(obj.nbytes)
    if not isinstance(obj, Tensor):
        raise TypeError(f"allocation_bytes expects a Tensor or HostPin, got {type(obj).__name__}")
    from nbxtensor._impl.shadow import shadow_range
    from nbxtensor.memory.allocator import DeviceAllocator as DA

    ptr = int(obj.data_ptr())
    size = DA._cuda_ptr_size.get(ptr)
    if size is not None:
        return int(size)
    sr = shadow_range(ptr)
    if sr is not None:
        return int(sr[1])
    raise KeyError(f"no recorded allocation for {type(obj).__name__} at {ptr:#x}")


def __getattr__(name: str):
    """Lazily expose `DevicesVisible` without opening any backend runtime at import."""
    if name == "DevicesVisible":
        from nbxtensor._impl.shadow import DevicesVisible
        globals()[name] = DevicesVisible
        return DevicesVisible
    raise AttributeError(f"module 'nbxtensor.inspect' has no attribute {name!r}")
