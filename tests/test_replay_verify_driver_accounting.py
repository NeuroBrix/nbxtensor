"""Cardless unit tests for Replay verify_bytes driver accounting and deferred post-verify graph capture."""
from __future__ import annotations

from types import SimpleNamespace

import nbxtensor.backend.frozen_plan as fp
import nbxtensor.backend.replay_graph as rg
from nbxtensor.memory.allocator import DeviceAllocator
from nbxtensor.memory.slab import SlabInterceptor


def test_measure_accounts_driver_delta_while_keeping_logical_own(monkeypatch):
    """(a) VMM/pool rounding inflates verify_bytes, measure() pre-flushes pool, and open_measurement() resets state."""
    live = {0: 100 << 20}
    flushed = []
    monkeypatch.setattr(DeviceAllocator, "_cuda_live_bytes", live)
    monkeypatch.setattr(DeviceAllocator, "get_device", staticmethod(lambda: 0))
    monkeypatch.setattr(DeviceAllocator, "return_to_driver", staticmethod(lambda d: flushed.append(int(d))))
    monkeypatch.setattr(DeviceAllocator._POOL, "parks", lambda d: d == 0)
    monkeypatch.setattr(DeviceAllocator, "pool_cached_bytes", staticmethod(lambda d: 0))   # given back, not a neighbour's
    monkeypatch.setattr(fp.STATE, "measuring", False)

    def _run_big():
        def _direct(nbytes, dev_idx, pooled):
            d = 0 if dev_idx is None else int(dev_idx)
            live[d] = live.get(d, 0) + (32 << 20)
            return 0x1000
        fp.STATE.malloc(_direct, 1 << 20, 0, True)

    own, others, verify_bytes = fp.measure(_run_big, 0)
    assert flushed == [0]
    assert own == (1 << 20)
    assert others == {}
    assert verify_bytes == (32 << 20)

    # A second measurement with smaller driver growth (4 MiB) must NOT inherit the prior 32 MiB high water
    def _run_small():
        def _direct(nbytes, dev_idx, pooled):
            d = 0 if dev_idx is None else int(dev_idx)
            live[d] = live.get(d, 0) + (4 << 20)
            return 0x2000
        fp.STATE.malloc(_direct, 1 << 20, 0, True)

    own2, others2, verify_bytes2 = fp.measure(_run_small, 0)
    assert own2 == (1 << 20)
    assert others2 == {}
    assert verify_bytes2 == (4 << 20)


def test_unmeasured_allocations_do_not_inflate_verify_bytes(monkeypatch):
    """(b) Measured -> unmeasured (held live) -> measured: verify_bytes counts only measured driver growth."""
    live = {0: 50 << 20}
    monkeypatch.setattr(DeviceAllocator, "_cuda_live_bytes", live)
    monkeypatch.setattr(DeviceAllocator, "get_device", staticmethod(lambda: 0))

    si = SlabInterceptor()
    si.measuring = True

    def _make_direct(driver_delta, ptr):
        def _direct(nbytes, dev_idx, pooled):
            d = 0 if dev_idx is None else int(dev_idx)
            live[d] = live.get(d, 0) + driver_delta
            return ptr
        return _direct

    # 1. Measured alloc: +16 MiB driver delta
    si.malloc(_make_direct(16 << 20, 0x2000), 1 << 20, 0, True)
    assert si.driver_high_water_by_dev[0] == (16 << 20)

    # 2. Unmeasured alloc (autotune sweep): +512 MiB held in driver, must NOT leak into next measured alloc
    si.unmeasured += 1
    try:
        si.malloc(_make_direct(512 << 20, 0x3000), 8 << 20, 0, True)
    finally:
        si.unmeasured -= 1
    assert si.driver_high_water_by_dev[0] == (16 << 20)

    # 3. Subsequent measured alloc: +16 MiB driver delta -> total measured growth is 32 MiB (not 544 MiB)
    si.malloc(_make_direct(16 << 20, 0x4000), 1 << 20, 0, True)
    assert si.driver_high_water_by_dev[0] == (32 << 20)


def test_frozen_plan_replay_defers_graph_capture_past_verify_and_flushes_pool(monkeypatch):
    """(c) 1st replay (VERIFY) runs _direct_actions without capture; 2nd replay flushes all plan cards and captures."""
    captured = []
    launched = []
    direct_calls = []
    flushed = []

    class _FakeGraph:
        def __init__(self, recs, dev_idx):
            captured.append((len(recs), dev_idx))
            self.launches = len(recs)
            self.stretches = 1

        def launch(self):
            launched.append(True)

    monkeypatch.setattr(rg, "capable", lambda: True)
    monkeypatch.setattr(rg, "CapturedPlan", _FakeGraph)
    monkeypatch.setattr(DeviceAllocator, "return_to_driver", staticmethod(lambda d: flushed.append(int(d))))
    monkeypatch.setattr(DeviceAllocator._POOL, "parks", lambda d: d in (0, 2))

    slab = SimpleNamespace(device=0)
    plan = fp.FrozenPlan([], slab, [], ())
    plan.other_slabs = {2: SimpleNamespace(device=2)}
    monkeypatch.setattr(fp.FrozenPlan, "_scan_bound", lambda self, _a: 0)
    monkeypatch.setattr(fp.FrozenPlan, "_scan_extra", lambda self, _a: 0)
    monkeypatch.setattr(fp.FrozenPlan, "_direct_actions", lambda self, *_a: direct_calls.append(True))
    monkeypatch.setattr(fp.FrozenPlan, "hand_out_outputs", lambda self, _a: None)
    arena = SimpleNamespace(restore_from=lambda _s: None)

    # 1st replay (VERIFY): must run _direct_actions without capturing or flushing
    plan.replay(arena)
    assert len(direct_calls) == 1
    assert captured == []
    assert launched == []
    assert flushed == []

    # 2nd replay (post-VERIFY): must flush cached pool blocks on primary + other_slabs, capture once, and launch
    plan.replay(arena)
    assert len(direct_calls) == 1
    assert flushed == [0, 2]
    assert captured == [(0, None)]
    assert launched == [True]

    # 3rd replay: reuses captured graph without re-capturing
    plan.replay(arena)
    assert captured == [(0, None)]
    assert launched == [True, True]


def test_vmm_mapped_cached_bytes_excludes_unmapped_chunks(monkeypatch):
    """VMM unmapped range chunks are excluded from mapped_cached_bytes, pool_cached_bytes, device_free_bytes, and _oom."""
    from nbxtensor.memory.pool import SegmentPool, range_add

    pool = SegmentPool()
    base = 0x1000_0000_0000
    chunk = 64 << 20
    r = range_add(pool, 0, base, 256 << 20, chunk)
    # Chunk 0 [0, 64 MiB) is mapped; chunks 1, 2, 3 are unmapped.
    r.mapped = {0}
    # Partial-chunk block [32 MiB, 96 MiB) (64 MiB: 32 MiB mapped + 32 MiB unmapped)
    # plus unmapped block [128 MiB, 256 MiB) (128 MiB: 0 MiB mapped).
    pool.free[0] = {
        64 << 20: [base + (32 << 20)],
        128 << 20: [base + (128 << 20)],
    }
    pool.cached[0] = (64 << 20) + (128 << 20)

    monkeypatch.setattr(DeviceAllocator, "_POOL", pool)
    monkeypatch.setattr(DeviceAllocator, "_pool_enabled", True)
    monkeypatch.setattr(DeviceAllocator, "get_device", staticmethod(lambda: 0))
    driver_free = 2000 << 20
    monkeypatch.setattr(DeviceAllocator, "_mem_get_info", staticmethod(lambda d=None: (driver_free, 32 << 30)))

    assert pool.mapped_cached_bytes(0) == (32 << 20)
    assert DeviceAllocator.pool_cached_bytes(0) == (32 << 20)
    assert DeviceAllocator.pool_cached_bytes() == (32 << 20)
    assert DeviceAllocator.device_free_bytes(0) == driver_free + (32 << 20)

    # Coexistence with a non-VMM (_native) cached block preserves the _native cached bytes
    pool.free[0][16 << 20] = [0x2000_0000]
    pool.cached[0] += 16 << 20
    assert pool.mapped_cached_bytes(0) == (48 << 20)
    assert DeviceAllocator.pool_cached_bytes(0) == (48 << 20)
    assert DeviceAllocator.device_free_bytes(0) == driver_free + (48 << 20)

    dm = SimpleNamespace(mem_get_info=lambda: (0, driver_free, 32 << 30))
    err = DeviceAllocator._oom(0, 1 << 30, 2, dm)
    assert "pool_cached=48MB (3 blocks)" in str(err)


def test_measure_adds_mapped_before_and_room_for_rounds_large_slab_to_vmm_chunk(monkeypatch):
    """fp.measure adds mapped_before to driver_peak (0 on no-alloc), and fp.room_for rounds LARGE slabs to v.chunk."""
    from nbxtensor.memory.pool import SegmentPool, range_add

    pool = SegmentPool()
    base = 0x1000_0000_0000
    chunk = 64 << 20
    r = range_add(pool, 0, base, 256 << 20, chunk)
    r.mapped = {0}
    pool.free[0] = {64 << 20: [base]}
    pool.cached[0] = 64 << 20

    live = {0: 100 << 20}
    monkeypatch.setattr(DeviceAllocator, "_POOL", pool)
    monkeypatch.setattr(DeviceAllocator, "_pool_enabled", True)
    monkeypatch.setattr(DeviceAllocator, "_cuda_live_bytes", live)
    monkeypatch.setattr(DeviceAllocator, "get_device", staticmethod(lambda: 0))
    monkeypatch.setattr(DeviceAllocator, "return_to_driver", staticmethod(lambda d: 0))
    monkeypatch.setattr(fp.STATE, "measuring", False)

    def _run_alloc():
        def _direct(nbytes, dev_idx, pooled):
            d = 0 if dev_idx is None else int(dev_idx)
            live[d] = live.get(d, 0) + (16 << 20)
            return 0x1000
        fp.STATE.malloc(_direct, 1 << 20, 0, True)

    _own, _others, verify_peak = fp.measure(_run_alloc, 0)
    assert verify_peak == ((16 + 64) << 20)

    # Zero allocations in run(): verify_peak must be 0 even with mapped_before == 64 MiB
    _own0, _others0, verify_peak0 = fp.measure(lambda: None, 0)
    assert verify_peak0 == 0

    # room_for: driver_free = 22013 MiB, mapped_before = 1920 MiB -> free = 23933 MiB
    pool2 = SegmentPool()
    r2 = range_add(pool2, 0, base, 2048 << 20, chunk)
    r2.mapped = set(range(30))  # 30 * 64 MiB = 1920 MiB mapped
    pool2.free[0] = {1920 << 20: [base]}
    pool2.cached[0] = 1920 << 20
    monkeypatch.setattr(DeviceAllocator, "_POOL", pool2)
    monkeypatch.setattr(DeviceAllocator, "_range_vmm", staticmethod(lambda d: SimpleNamespace(chunk=chunk)))
    monkeypatch.setattr(DeviceAllocator, "_mem_get_info", staticmethod(lambda d=None: (22013 << 20, 32 << 30)))

    ok, free = fp.room_for(0, 16709 << 20, 9555 << 20)
    assert (ok, free) == (False, 23933 << 20)

    # Boundary: unrounded 16709 + 7224 == 23933 <= 23933, but chunk-rounded 16768 + 7224 == 23992 > 23933 -> False
    ok_boundary, free_boundary = fp.room_for(0, 16709 << 20, 7224 << 20)
    assert (ok_boundary, free_boundary) == (False, 23933 << 20)
