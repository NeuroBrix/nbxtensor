"""The doors of the other namespaces and the methods of `Tensor` and `Device` (`_door_core.py` says how a record is
written)."""
from __future__ import annotations

import dataclasses

import numpy as np
import pytest

import nbxtensor as nt
from nbxtensor import dtype, memory
from nbxtensor.errors import OutOfDeviceMemory

from _door_core import DoorInfo

_MIB = 1 << 20


def _allocator_stats(device):
    before = memory.stats(device)
    assert isinstance(before, memory.AllocatorStats)
    assert [f.name for f in dataclasses.fields(before)] == ["device", "live", "peak", "pool_cached", "host_pinned",
                                                            "host_pinned_peak"]
    with pytest.raises(dataclasses.FrozenInstanceError):
        before.live = 0
    held = nt.Tensor.from_numpy(np.ones(_MIB, np.float32), device=device)
    after = memory.stats(device)
    assert all(type(v) is int for v in dataclasses.astuple(after)), after
    assert after.device == device
    assert after.live >= held.nbytes() and after.peak >= after.live >= after.pool_cached >= 0
    assert after.host_pinned_peak >= after.host_pinned >= 0
    assert (after.live, after.pool_cached) == (memory.bytes_in_use(device), memory.pool_cached_bytes(device))


def _set_allocator_limit(device):
    with pytest.raises(ValueError, match="set_allocator_limit"):
        memory.set_allocator_limit(-1, device)
    memory.release_cached(device)
    memory.set_allocator_limit(memory.bytes_in_use(device) + 8 * _MIB, device)
    try:
        nt.empty((_MIB,), dtype="float32", device=device)                       # 4 MiB, inside the bound
        with pytest.raises(OutOfDeviceMemory, match="set_allocator_limit"):
            nt.empty((64 * _MIB,), dtype="float32", device=device)              # 256 MiB, past it
    finally:
        memory.set_allocator_limit(None, device)
    assert nt.empty((64 * _MIB,), dtype="float32", device=device).numel() == 64 * _MIB
    memory.release_cached(device)


def _compute(device):
    kept = dtype.Compute()
    assert dataclasses.asdict(kept) == {"dtype": None, "native_bf16": True, "hardware_profile": None,
                                        "decode_rows_full_precision": None, "graph_dtype": None}
    with pytest.raises(dataclasses.FrozenInstanceError):
        kept.native_bf16 = False
    before = dtype.set_compute(native_bf16=False)
    try:
        assert isinstance(before, dtype.Compute)
        during = dtype.set_compute(native_bf16=True)
        assert during == dataclasses.replace(before, native_bf16=False)
    finally:
        dtype.set_compute(**dataclasses.asdict(before))


TABLE = (
    DoorInfo.contract("nbxtensor.memory", "AllocatorStats", _allocator_stats, requires_device=True),
    DoorInfo.contract("nbxtensor.memory", "set_allocator_limit", _set_allocator_limit, requires_device=True),
    DoorInfo.contract("nbxtensor.dtype", "Compute", _compute),
)
