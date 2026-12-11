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
    monkeypatch.setitem(DeviceAllocator._POOL.free, 0, {1: [0x100]})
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
    monkeypatch.setitem(DeviceAllocator._POOL.free, 0, {1: [0x100]})
    monkeypatch.setitem(DeviceAllocator._POOL.free, 2, {1: [0x200]})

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
