"""Cardless unit tests for Replay verify_bytes driver accounting and deferred post-verify graph capture."""
from __future__ import annotations

from types import SimpleNamespace

import nbxtensor.backend.frozen_plan as fp
import nbxtensor.backend.replay_graph as rg
from nbxtensor.memory.allocator import DeviceAllocator
from nbxtensor.memory.slab import SlabInterceptor


def test_measure_accounts_driver_delta_while_keeping_logical_own(monkeypatch):
    """(a) VMM/pool segment rounding inflates verify_bytes (3rd element) without inflating own."""
    live = {0: 100 << 20}
    monkeypatch.setattr(DeviceAllocator, "_cuda_live_bytes", live)
    monkeypatch.setattr(DeviceAllocator, "get_device", staticmethod(lambda: 0))
    monkeypatch.setattr(fp.STATE, "measuring", False)

    def _direct(nbytes, dev_idx, pooled):
        # Logical alloc is 1 MiB, but driver segment mapping grows by 32 MiB
        d = 0 if dev_idx is None else int(dev_idx)
        live[d] = live.get(d, 0) + (32 << 20)
        return 0x1000

    def _run():
        fp.STATE.malloc(_direct, 1 << 20, 0, True)

    own, others, verify_bytes = fp.measure(_run, 0)
    assert own == (1 << 20)
    assert others == {}
    assert verify_bytes == (32 << 20)


def test_unmeasured_allocations_do_not_inflate_verify_bytes(monkeypatch):
    """(b) Allocations inside unmeasured scope are excluded from driver_high_water_by_dev."""
    live = {0: 50 << 20}
    monkeypatch.setattr(DeviceAllocator, "_cuda_live_bytes", live)
    monkeypatch.setattr(DeviceAllocator, "get_device", staticmethod(lambda: 0))

    si = SlabInterceptor()
    si.measuring = True

    def _direct(nbytes, dev_idx, pooled):
        d = 0 if dev_idx is None else int(dev_idx)
        live[d] = live.get(d, 0) + (16 << 20)
        return 0x2000

    # Measured alloc: +16 MiB driver delta
    si.malloc(_direct, 1 << 20, 0, True)
    assert si.driver_high_water_by_dev[0] == (16 << 20)

    # Unmeasured alloc (autotune sweep): +16 MiB in driver, must NOT update driver_high_water_by_dev
    si.unmeasured += 1
    try:
        si.malloc(_direct, 8 << 20, 0, True)
    finally:
        si.unmeasured -= 1

    assert si.driver_high_water_by_dev[0] == (16 << 20)


def test_frozen_plan_replay_defers_graph_capture_past_verify_and_flushes_pool(monkeypatch):
    """(c) 1st replay (VERIFY) runs _direct_actions without capture; 2nd replay flushes pool and captures."""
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

    slab = SimpleNamespace(device=0)
    plan = fp.FrozenPlan([], slab, [], ())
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

    # 2nd replay (post-VERIFY): must flush cached pool blocks, capture once, and launch
    plan.replay(arena)
    assert len(direct_calls) == 1
    assert flushed == [0]
    assert captured == [(0, None)]
    assert launched == [True]

    # 3rd replay: reuses captured graph without re-capturing
    plan.replay(arena)
    assert captured == [(0, None)]
    assert launched == [True, True]
