"""`backend.launcher.do_bench` spends about `rep` milliseconds on its timed repetitions, whatever each repetition's
flush and timing cost beside the kernel: the count is sized from one whole repetition.

Before (trial M of 0.6.13, 2026-11-12): sized from the kernel's own time, a 0.01 ms kernel got 10 000 repetitions,
each behind a 256 MB clear; a new user's first long request on Metal (kernel configurations measured once) ran past
10 minutes.

What this test does if the code is wrong: with a fast kernel and a slow flush, thousands of repetitions run instead
of a few - red. The clock is the test's own, moved by what each step is said to cost: the count is exact and a busy
machine changes nothing.

Run: python -m pytest nbxtensor/tests/test_a_benchmark_spends_its_time_budget_not_more.py
"""
import time

import pytest


def test_a_fast_kernel_behind_a_slow_flush_runs_within_the_budget(monkeypatch):
    from nbxtensor.backend import launcher as L
    from nbxtensor.memory.allocator import DeviceAllocator

    class Flush:
        _nbytes = 4

        def data_ptr(self):
            return 0
    now, clears = [0.0], []

    def passes(ms, answer=None):
        now[0] += ms / 1000.0
        return answer
    monkeypatch.setattr(L, "_time_ms", lambda fn, n: passes(0.01 * n, 0.01))   # a 0.01 ms kernel, launched n times
    monkeypatch.setattr(DeviceAllocator, "stream_synchronize", staticmethod(lambda *a: None))
    monkeypatch.setattr(DeviceAllocator, "fill_device_bytes",
                        staticmethod(lambda *a: (clears.append(now[0]), passes(2.0))))    # a 2 ms clear
    import nbxtensor.tensor as T
    monkeypatch.setattr(T, "empty", lambda *a, **k: Flush())
    monkeypatch.setattr(L, "_BENCH_FLUSH", {})                                  # this test's own scratch
    monkeypatch.setattr(DeviceAllocator, "get_device", staticmethod(lambda: 0))      # no device asked
    from nbxtensor.backend import device_facts
    monkeypatch.setattr(device_facts, "driver_cache_bytes", lambda index: None)     # no driver asked
    from nbxtensor.backend import completion_bound as CB
    monkeypatch.setattr(CB, "timed_interval", lambda: (1.0, 256))               # 100 launches an interval, 1 ms
    with monkeypatch.context() as clock:
        clock.setattr(time, "perf_counter", lambda: now[0])
        L.do_bench(lambda: None, warmup=1, rep=100, budget_ms=1e9)
    assert len(clears) == 33, f"{len(clears)} repetitions of 2 + 1 ms in 100 ms: not sized from a whole repetition"
    assert 1000 * (now[0] - clears[0]) == pytest.approx(99.0), "the repetitions ran past the 100 ms budget"


def test_a_certification_keeps_the_count_it_has_always_used(monkeypatch):
    """Certification sizes its repetitions from the kernel's time (`size_repetitions_by="kernel"`, passed by name by
    `ops.autotune_harness`): its tables stay comparable with every one certified before (the coordinator's decision,
    2026-11-12)."""
    import inspect
    from nbxtensor.backend import launcher as L
    from nbxtensor.memory.allocator import DeviceAllocator
    from nbxtensor.ops import autotune_harness as H

    class Flush:
        _nbytes = 4

        def data_ptr(self):
            return 0
    clears = []
    timed = []
    monkeypatch.setattr(L, "_time_ms", lambda fn, n: (timed.append(n), 0.5)[1])      # a 0.5 ms kernel
    monkeypatch.setattr(DeviceAllocator, "stream_synchronize", staticmethod(lambda *a: None))
    monkeypatch.setattr(DeviceAllocator, "fill_device_bytes", staticmethod(lambda *a: clears.append(1)))
    import nbxtensor.tensor as T
    monkeypatch.setattr(T, "empty", lambda *a, **k: Flush())
    monkeypatch.setattr(L, "_BENCH_FLUSH", {})                                  # this test's own scratch
    monkeypatch.setattr(DeviceAllocator, "get_device", staticmethod(lambda: 0))      # no device asked
    from nbxtensor.backend import device_facts
    monkeypatch.setattr(device_facts, "driver_cache_bytes", lambda index: None)     # no driver asked
    from nbxtensor.backend import completion_bound as CB
    monkeypatch.setattr(CB, "timed_interval", lambda: (1.0, 256))
    L.do_bench(lambda: None, warmup=1, rep=100, budget_ms=1e9, size_repetitions_by="kernel")
    assert timed[-len(clears):] == [2] * 100, "100 ms of a 0.5 ms kernel: 200 launches, two in each 1 ms interval"
    src = inspect.getsource(H)
    assert src.count('size_repetitions_by="kernel"') == src.count("L.do_bench("), "a certification timer lost its count"
