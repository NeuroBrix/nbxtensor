"""A launch is timed on the device alone: the stream is held until everything is submitted (`backend.stream_hold`).

Before: the start event was over before the kernel was submitted, so a time held the host's submission. On an M4 Pro an
18 us `sum` read 0.13 ms and its settings, 109 % apart, read 12 % apart; on a V100 the winner of a sweep changed from one
sweep to the next. A host made slower must not move the time read."""
import time

import numpy as np
import pytest

from nbxtensor.backend import completion_bound as CB
from nbxtensor.backend import launcher as L
from nbxtensor.backend import runtime as RT
from nbxtensor.backend import stream_hold as SH

card = pytest.mark.usefixtures("needs_device")


def test_a_hold_opens_by_itself_and_says_so():
    hold = SH.Hold(0.01)
    hold.wait()
    assert hold.expired
    ended = SH.Hold(10.0)
    ended.end()
    ended.wait()
    assert not ended.expired


def test_the_host_function_waits_for_the_hold_it_is_given():
    hold = SH.Hold(0.01)
    SH._HELD[id(hold)] = hold
    SH._WAIT(id(hold))                      # what the driver calls from the stream
    assert hold.expired and id(hold) not in SH._HELD
    SH._WAIT(0)                             # no hold of that name: nothing to wait for


@pytest.mark.parametrize("ms, launches", [(0.0077, 130), (0.4, 3), (1.0, 1), (30.0, 1), (0.0001, 256)])
def test_an_interval_lasts_a_millisecond_or_holds_what_a_queue_can(monkeypatch, ms, launches):
    from nbxtensor.backend import completion_bound as CB
    monkeypatch.setattr(CB, "timed_interval", lambda: (1.0, 256))
    monkeypatch.setattr(L, "_time_ms", lambda fn, n: ms)
    n, one = L._launches_an_interval(lambda: None, ms)
    assert (n, one) == (launches, ms)
    asked = []
    monkeypatch.setattr(L, "_time_ms", lambda fn, n: (asked.append(n), ms)[1])
    L._timed_repetitions(lambda: None, lambda: None, 5, n, one, "kernel")
    assert set(asked) == {launches}


def test_what_an_interval_costs_at_its_ends_does_not_shorten_it(monkeypatch):
    """A 4 us kernel behind 0.13 ms of ends reads 0.134 ms alone: counted from that, a 10 ms interval lasted 0.4 ms."""
    from nbxtensor.backend import completion_bound as CB
    monkeypatch.setattr(CB, "timed_interval", lambda: (10.0, 4096))
    monkeypatch.setattr(L, "_time_ms", lambda fn, n: 0.13 / n + 0.004)
    n, one = L._launches_an_interval(lambda: None, L._time_ms(None, 1))
    assert n * one >= 9.0 and abs(one / 0.004 - 1) < 0.02


@pytest.fixture
def short_launch(needs_device):
    pytest.importorskip("triton")
    import nbxtensor as nt
    x = nt.tensor(np.ones((64, 64), np.float32))
    out = nt.mul(x, 2.0)
    from nbxtensor._impl.ops import elementwise_wrappers as EW
    return lambda: EW.add_inplace_nbx(out, x)


@card
def test_a_slow_host_does_not_move_the_time(short_launch):
    def slow():
        time.sleep(0.002)
        short_launch()
    short_launch()
    quick = min(L._time_ms(short_launch, 8) for _ in range(5))
    late = min(L._time_ms(slow, 8) for _ in range(5))
    assert late < quick + 0.5, f"2 ms of host before each launch: {late:.3f} ms read for a {quick:.3f} ms launch"


@card
def test_a_candidate_that_waits_for_the_device_is_refused_by_its_name(short_launch, monkeypatch):
    from nbxtensor.memory.allocator import DeviceAllocator as DA

    def waits():
        short_launch()
        DA.stream_synchronize(0)
    monkeypatch.setattr(CB, "bound_s", lambda: 0.2)
    with pytest.raises(CB.CandidateWaitedForTheDevice, match="waits.*waited for the device while it was submitted"):
        L._time_ms(waits, 1)
    assert L._time_ms(short_launch, 4) >= 0          # the stream goes on


def test_a_hold_carries_more_launches_than_a_queue_holds_buffers(short_launch):
    """Metal, 2026-12-23: 16 dispatches a buffer, 32 buffers in flight; the 513th launch waited for the first, which waited
    for the hold, until the driver ended it with an error and ignored the process's work from then on."""
    n = 256 if RT.gpu_backend() != "metal" else 2000
    assert L._time_ms(short_launch, n) > 0
    assert L._time_ms(short_launch, 4) > 0          # the device still takes work


def test_a_wait_of_the_host_opens_the_hold_at_once(short_launch):
    from nbxtensor.memory.allocator import DeviceAllocator
    if RT.gpu_backend() != "metal":
        pytest.skip("CUDA and HIP wait inside the driver: the bound opens the hold")
    began = time.perf_counter()
    with DeviceAllocator.hold_stream(0, 60.0) as hold:
        short_launch()
        DeviceAllocator.stream_synchronize(0)
    assert hold.expired and time.perf_counter() - began < 5
