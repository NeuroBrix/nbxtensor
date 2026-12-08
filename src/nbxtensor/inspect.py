"""Public inspection doors for shadow-device simulation and virtual-memory replay probes."""
from __future__ import annotations

from typing import Optional, Sequence

__all__ = [
    "DevicesVisible",
    "enable_shadow_devices",
    "first_vmm_replay",
    "measure_miss_copy",
    "measure_vmm_chunk",
    "vmm_granularity",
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


def measure_miss_copy(nbytes: int, reps: int, blocks, warps, experts: int) -> dict:
    """Benchmark host-to-device miss-copy configurations and return `{block, warps, gbps, grid}` with every candidate's rate in `grid`."""
    from nbxtensor.ops.moe_device_residency import measure_miss_copy as _measure_miss_copy
    return _measure_miss_copy(nbytes, reps, blocks, warps, experts)


def __getattr__(name: str):
    """Lazily expose `DevicesVisible` without opening any backend runtime at import."""
    if name == "DevicesVisible":
        from nbxtensor._impl.shadow import DevicesVisible
        globals()[name] = DevicesVisible
        return DevicesVisible
    raise AttributeError(f"module 'nbxtensor.inspect' has no attribute {name!r}")
