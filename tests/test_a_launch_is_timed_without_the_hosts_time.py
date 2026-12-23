"""A launch is timed on the device alone: the stream is held until everything is submitted (`backend.stream_hold`).

Before: the start event was over before the kernel was submitted, so a time held the host's submission. On an M4 Pro an
18 us `sum` read 0.13 ms and its settings, 109 % apart, read 12 % apart; on a V100 the winner of a sweep changed from one
sweep to the next. A host made slower must not move the time read."""
import contextlib
import threading
import time
import types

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


class _Clock:
    """The allocator's stream primitives, recording what a timed interval asks of them; the device's answer is 12 ms."""

    def __init__(self, monkeypatch, expired=False):
        from nbxtensor.memory.allocator import DeviceAllocator as DA
        self.log, self.made = [], 0

        def create(timing=False):
            self.made += 1
            self.log.append(("create", self.made, timing))
            return self.made

        @contextlib.contextmanager
        def hold(stream, bound):
            self.log.append(("hold", bound))
            state = SH.Hold(bound)
            state.expired = expired
            try:
                yield state
            finally:
                self.log.append(("release",))
        for name, fn in (("create_event", create), ("hold_stream", hold),
                         ("record_event", lambda e, s: self.log.append(("record", e))),
                         ("event_synchronize", lambda e: self.log.append(("wait", e))),
                         ("event_elapsed_ms", lambda a, b: (self.log.append(("elapsed", a, b)), 12.0)[1]),
                         ("destroy_event", lambda e: self.log.append(("destroy", e)))):
            monkeypatch.setattr(DA, name, staticmethod(fn))
        monkeypatch.setattr(CB, "bound_s", lambda: 7.0)


def test_a_time_is_one_launchs_share_of_the_held_interval(monkeypatch):
    clock = _Clock(monkeypatch)
    assert L._time_ms(lambda: clock.log.append("run"), 3) == 4.0
    assert clock.log == [("create", 1, True), ("create", 2, True), ("hold", 7.0), ("record", 1), "run", "run", "run",
                         ("record", 2), ("release",), ("wait", 2), ("elapsed", 1, 2), ("destroy", 1), ("destroy", 2)]


def test_a_time_under_an_opened_hold_is_refused_and_an_error_frees_what_it_took(monkeypatch):
    clock = _Clock(monkeypatch, expired=True)
    with pytest.raises(CB.CandidateWaitedForTheDevice):
        L._time_ms(lambda: None, 1)
    assert clock.log[-2:] == [("destroy", 1), ("destroy", 2)]
    clock = _Clock(monkeypatch)

    def broken():
        raise ValueError("the candidate's own")
    with pytest.raises(ValueError, match="own"):
        L._time_ms(broken, 2)
    assert clock.log[-3:] == [("release",), ("destroy", 1), ("destroy", 2)]


def _backend(monkeypatch, table, name="hip", rc=0):
    """A backend of that table whose every entry is recorded; a host function runs in a thread, as a stream runs it."""
    log = []

    class Runtime:
        def __getattr__(self, entry):
            if entry == "batch":
                raise AttributeError(entry)

            def call(*args):
                log.append(entry)
                if entry == "launch_host_func" and rc == 0:
                    ran = threading.Thread(target=args[1], args=(args[2],))
                    ran.start()
                    log.append(ran)
                return rc
            return call
    monkeypatch.setattr(RT, "backend_table", lambda: table)
    monkeypatch.setattr(RT, "gpu_runtime", lambda: Runtime())
    monkeypatch.setattr(RT, "gpu_backend", lambda: name)
    monkeypatch.delenv("CUDA_LAUNCH_BLOCKING", raising=False)
    monkeypatch.delenv("HIP_LAUNCH_BLOCKING", raising=False)
    return log


def test_a_host_function_holds_the_stream_until_the_context_ends_even_on_an_error(monkeypatch):
    log = _backend(monkeypatch, {"stream_host_func": "launch_host_func"})
    with pytest.raises(ValueError):
        with SH.held(0, 30.0) as hold:
            stream = log[1]
            assert stream.is_alive()
            raise ValueError
    stream.join(5)
    assert not stream.is_alive() and not hold.expired and not SH._HELD
    log = _backend(monkeypatch, {"stream_host_func": "launch_host_func"}, rc=1)
    monkeypatch.setattr("nbxtensor.memory.allocator.DeviceAllocator.clear_last_error", staticmethod(lambda: None))
    with pytest.raises(Exception, match="hold_stream"):
        with SH.held(0, 30.0):
            pass
    assert not SH._HELD, "a hold the driver refused is kept"


def test_an_event_holds_the_stream_until_the_context_ends_even_on_an_error(monkeypatch):
    log = _backend(monkeypatch, {"stream_hold": "stream_hold", "stream_release": "stream_release"}, "xpu")
    with pytest.raises(ValueError):
        with SH.held(0, 30.0) as hold:
            assert log == ["stream_hold"]
            raise ValueError
    assert log == ["stream_hold", "stream_release"] and not hold.expired and not SH._ON_EVENTS
    with SH.held(0, 30.0) as hold:
        SH.host_waits()
    assert hold.expired


def test_a_driver_told_to_block_every_launch_is_not_held(monkeypatch, caplog):
    log = _backend(monkeypatch, {"stream_host_func": "launch_host_func"}, "cuda")
    monkeypatch.setenv("CUDA_LAUNCH_BLOCKING", "1")
    monkeypatch.setattr(SH, "_SAID", set())
    for _ in range(2):
        with SH.held(0, 30.0) as hold:
            pass
    assert not log and not hold.expired
    assert [r.getMessage().split("]")[0] for r in caplog.records] == ["[TIMED_WITH_THE_HOST"]


def test_the_warm_up_ends_with_its_time(monkeypatch):
    """A kernel of 1 us that takes the host 2 ms to submit: 20 ms of warm-up are ten launches, not 20 000."""
    from nbxtensor.memory.allocator import DeviceAllocator as DA
    runs = []
    monkeypatch.setattr(CB, "bound_s", lambda: None)
    monkeypatch.setattr(CB, "timed_interval", lambda: (1.0, 1))
    monkeypatch.setattr(L, "_time_ms", lambda fn, n: 0.001)
    monkeypatch.setattr(L, "_bench_flush_scratch", lambda: types.SimpleNamespace(data_ptr=lambda: 0, _nbytes=4))
    monkeypatch.setattr(DA, "stream_synchronize", staticmethod(lambda *a: None))
    monkeypatch.setattr(DA, "fill_device_bytes", staticmethod(lambda *a: None))
    L.do_bench(lambda: (runs.append(1), time.sleep(0.002)), warmup=20, rep=1, budget_ms=1e9)
    assert 2 <= len(runs) <= 14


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


def test_a_queue_filled_under_a_hold_opens_it(short_launch):
    """Metal: past the buffers a queue may hold committed, the library waits for the oldest with the runtime's lock taken;
    the hold's release must not need it."""
    if RT.gpu_backend() != "metal":
        pytest.skip("Metal's own bookkeeping")
    from nbxtensor.memory.allocator import DeviceAllocator
    runtime = RT.gpu_runtime()
    began = time.perf_counter()
    with DeviceAllocator.hold_stream(0, 60.0) as hold:
        for _ in range(runtime._cap() + 3):
            short_launch()
            runtime.close_stream(0)
    assert hold.expired and time.perf_counter() - began < 5
    assert L._time_ms(short_launch, 4) > 0
