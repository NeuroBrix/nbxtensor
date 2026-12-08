"""On Metal, `synchronize()` on an idle queue answers at once; after an event's signal or wait it returns only once
that buffer has retired.

Before (the reference Apple Silicon host, 2026-12-09): `MetalRuntime.sync` committed an empty command buffer and
waited on it after its `flush`, every call, whatever the queue held: 19 us per idle call on the M4 Pro, against
0.8 us for torch's whole `empty` + `mps.synchronize`. Every benchmark row that synchronises per repetition paid it
(the allocation row read 31 us, 5 us of which were the allocation).

What this test does if the code is wrong:
- the idle cell fails when a `synchronize()` with nothing committed asks the allocator's queue for a command buffer;
- the signal cell fails when `synchronize()` returns before the event signal last committed on that queue has
  completed, or keeps it for the next call.

Run: python -m pytest tests/test_an_idle_metal_synchronize_makes_no_gpu_round_trip.py
"""
import sys

import pytest

if sys.platform != "darwin":
    pytest.skip("Metal only", allow_module_level=True)

from nbxtensor import device as D  # noqa: E402
from nbxtensor.backend.metal_device import runtime  # noqa: E402


class _CountingQueue:
    """The allocator's queue, its `commandBuffer()` calls counted (every other attribute the queue's own)."""

    def __init__(self, queue):
        self._q, self.asked = queue, 0

    def commandBuffer(self):
        self.asked += 1
        return self._q.commandBuffer()

    def __getattr__(self, name):
        return getattr(self._q, name)


@pytest.fixture
def counted(monkeypatch):
    rt = runtime()
    D.synchronize()                                    # whatever an earlier cell left: retired before counting
    q = _CountingQueue(rt._queue)
    monkeypatch.setattr(rt, "_queue", q)
    return rt, q


def test_an_idle_synchronize_commits_no_buffer(counted):
    rt, q = counted
    for _ in range(5):
        D.synchronize()
    assert q.asked == 0, f"an idle synchronize asked the queue for {q.asked} command buffer(s)"


def test_a_synchronize_waits_for_the_last_event_signal_on_its_queue(counted):
    rt, q = counted
    import ctypes
    handle = ctypes.c_uint64(0)
    assert rt.event_create(ctypes.byref(handle)) == 0
    try:
        assert rt.event_record(handle.value, 0) == 0
        signal = rt._last_signal
        assert signal is not None, "an event recorded on the allocator's queue is not kept for synchronize"
        D.synchronize()
        assert int(signal.status()) == 4, f"synchronize returned with the signal's buffer in status {signal.status()}"
        assert rt._last_signal is None, "the signal waited on is kept for the next synchronize"
        asked = q.asked
        D.synchronize()
        assert q.asked == asked, "the synchronize after the signal's asked the queue for a buffer"
    finally:
        rt.event_destroy(handle.value)
