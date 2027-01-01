"""A runtime sweep that runs inside a measured step is not the step's memory.

A replay slab is sized from the watermark of the step's first run (`backend.frozen_plan.measure`, counted by
`memory.slab.SlabInterceptor`). That first run is also where a kernel with no certified setting sweeps: its candidates,
its screening copies and `do_bench`'s flush scratch are allocated inside the sweep and given back to the driver before
the launch returns (`_configs._sweep`). Counted in the watermark, they became part of every slab
recorded after a sweep and were HELD for the plan's life: a frozen lm_head plan measured 269 MB under a triton with no
certificate (every key swept) against 1 MB under one with certificates, and the four plans of a served model held
1.08 GB of sweep scratch on a card left with 38 MB free, where the next request's sweep asked 256 MB and failed.

The rule checked here: allocations made inside a sweep (`slab.unmeasured()`, entered by `_configs.run_with_notice` when
the launch sweeps) are neither counted in the watermark nor in the extent a slab is sized from; what the step allocates
around the sweep is, and a step tensor freed inside the sweep still leaves the count. Nor does the sweep show in the
caller's peaks, take from a plan's slab, or enter a plan being recorded: the key is measured with the recording
suspended, and the setting kept is then launched once, recorded, on the state the caller gave. Fakes for the direct
operations and for the tuner - no device.

What this test would do if the code were wrong: the sweep's flush counted in `high_water` (the slab 256 MiB too big,
held for the plan's life) -> red; the scratch still held, or its bytes in the caller's peak, after the launch -> red;
the screening's copies in a recorded plan, its launch recorded twice or never, a kernel that updates its input in place
run twice on it -> red; a step tensor freed inside the sweep kept in the count -> red; a launch that serves a
cached setting (no sweep) leaving the count -> red."""
import pytest

from nbxtensor.memory import slab as S
from nbxtensor.memory.allocator import DeviceAllocator as DA

MIB = 1 << 20
FLUSH = 256 * MIB          # a sweep scratch allocated and freed in the sweep (the size `do_bench` once took per call)


@pytest.fixture
def fake_direct(monkeypatch):
    """Direct operations replaced by fakes handing out distinct pointers; nothing installed after the test."""
    nxt = {"p": 1 << 40}

    def malloc(nbytes, dev_idx=None, pooled=True):
        p = nxt["p"]
        nxt["p"] += int(nbytes) + MIB
        return p

    monkeypatch.setattr(DA, "malloc_direct", staticmethod(malloc))
    monkeypatch.setattr(DA, "free_direct", staticmethod(lambda ptr, *owner: None))
    monkeypatch.setattr(DA, "get_device", staticmethod(lambda: 0))
    monkeypatch.setattr(DA, "_interceptor", None)
    monkeypatch.setattr(S, "ACTIVE_SLABS", [])


class Measurer(S.SlabInterceptor):
    def slab_refused(self, reason):
        raise AssertionError(reason)

    def open(self):
        self.measuring = True
        self.live = self.high_water = 0
        self.measured, self.measured_dev = {}, {}
        self.live_by_dev, self.high_water_by_dev = {}, {}
        self.events_by_dev, self._key_of_ptr = {}, {}


@pytest.fixture
def measurer(fake_direct):
    m = Measurer()
    DA.install_interceptor(m)
    m.open()
    yield m
    DA.remove_interceptor(m)


def _sweep():
    """What a sweep does with memory: a screening copy and the flush scratch, both freed before it returns."""
    copy = DA.alloc_device(8 * MIB, 0)
    flush = DA.alloc_device(FLUSH, 0)
    DA.free_device(flush)
    DA.free_device(copy)


def test_the_sweeps_allocations_are_not_counted_in_the_steps_watermark(measurer):
    a = DA.alloc_device(1 * MIB, 0)                     # the step's own tensor
    with S.unmeasured():
        _sweep()
    b = DA.alloc_device(2 * MIB, 0)
    DA.free_device(a)
    DA.free_device(b)
    assert measurer.high_water == 3 * MIB, (
        f"the watermark is {measurer.high_water / MIB:.0f} MiB: the sweep's scratch was counted as the step's memory")
    assert S.first_fit_extent(measurer.events_by_dev[0]) == 3 * MIB
    assert measurer.live == 0


def test_a_step_tensor_freed_inside_the_sweep_leaves_the_count(measurer):
    a = DA.alloc_device(4 * MIB, 0)
    with S.unmeasured():
        DA.free_device(a)
    assert measurer.live == 0 and measurer.live_by_dev[0] == 0


def test_outside_a_measurement_or_without_a_slab_interceptor_it_changes_nothing(fake_direct):
    with S.unmeasured():                               # no interceptor in force
        p = DA.alloc_device(MIB, 0)
    DA.free_device(p)


def test_an_interceptor_that_counts_is_told_a_sweep_is_running(fake_direct):
    from nbxtensor.memory.allocator import AllocatorInterceptor

    class Counts(AllocatorInterceptor):
        own, swept = 0, 0

        def malloc(self, direct, nbytes, dev_idx, pooled):
            if self.unmeasured:
                self.swept += nbytes
            else:
                self.own += nbytes
            return direct(nbytes, dev_idx, pooled)
    door = Counts()
    DA.install_interceptor(door)
    try:
        DA.free_device(DA.alloc_device(MIB, 0))
        with S.unmeasured():
            _sweep()
        DA.free_device(DA.alloc_device(MIB, 0))
    finally:
        DA.remove_interceptor(door)
    assert (door.own, door.swept, door.unmeasured) == (2 * MIB, FLUSH + 8 * MIB, 0)


# --------------------------------------------------------------------------- the sweep's own door

def _wired_tuner(monkeypatch, *, cached: bool, on_run=lambda *a: None, fails=None, **declared):
    """A tuner wrapped by `_configs._announce_first_sweep`, its certified directory and replay cache stubbed: its
    `run` sweeps (allocates and frees what `_sweep` does, then stores the key) unless the key is already cached, then
    calls `on_run(swept, *args)`; `fails` is raised by the sweep, `declared` is set on the tuner."""
    from nbxtensor._impl.ops import _configs as C
    from nbxtensor.ops import autotune_cache as atc
    from nbxtensor.ops import autotune_certified as cert
    key = ("k",)
    monkeypatch.setattr(C, "_seed", lambda tuned: None)
    monkeypatch.setattr(atc, "key_of", lambda tuned, a, k: key)
    monkeypatch.setattr(atc, "capture", lambda: None)
    monkeypatch.setattr(atc, "note_timings", lambda *a, **k: None)
    monkeypatch.setattr(atc, "qual_of", lambda tuned: "fake_kernel")
    monkeypatch.setattr(cert, "certified_only", lambda: False)
    monkeypatch.setattr(cert, "executing_memory_gb", lambda args: 32)
    monkeypatch.setattr(cert, "apply", lambda *a, **k: False)
    monkeypatch.setattr(cert, "lookup_keys", lambda *a, **k: [])
    monkeypatch.setattr(cert, "reseed_evicted", lambda *a, **k: False)
    monkeypatch.setattr(cert, "announce_missing", lambda *a, **k: None)
    monkeypatch.setattr(C, "_SWEEP_ANNOUNCED", [True])

    class Tuner:
        def __init__(self):
            self.cache = {key: "seated"} if cached else {}

        def run(self, *args, **kwargs):
            swept = key not in self.cache
            if swept:
                _sweep()
                if fails is not None:
                    raise fails
                self.cache[key] = "seated"
            on_run(swept, *args)
            return "launched"

    t = Tuner()
    for name, value in declared.items():
        setattr(t, name, value)
    return C._announce_first_sweep(t)


def test_a_launch_that_sweeps_keeps_the_sweep_out_of_the_measured_step(measurer, monkeypatch):
    tuned = _wired_tuner(monkeypatch, cached=False)
    a = DA.alloc_device(1 * MIB, 0)
    assert tuned.run() == "launched"
    DA.free_device(a)
    assert measurer.high_water == 1 * MIB, (
        f"the watermark is {measurer.high_water / MIB:.0f} MiB after a launch that swept: the sweep's scratch "
        f"would size the replay slab and be held for the plan's life")


def test_a_launch_served_from_the_cache_is_measured_as_it_is(measurer, monkeypatch):
    tuned = _wired_tuner(monkeypatch, cached=True)
    assert tuned.run() == "launched"
    assert measurer.high_water == 0


# --------------------------------------------------------------------------- what a sweep leaves behind

@pytest.fixture
def books(fake_direct, monkeypatch):
    """Card 0 on paper: 5 MiB live, a peak of 6, one open window at 7, a flush scratch; what goes to the driver noted."""
    from nbxtensor.backend import launcher as L
    given = []
    monkeypatch.setattr(DA, "_cuda_live_bytes", {0: 5 * MIB})
    monkeypatch.setattr(DA, "_cuda_peak_bytes", {0: 6 * MIB})
    monkeypatch.setattr(DA, "_windows", {0: {1: 7 * MIB}})
    monkeypatch.setattr(DA, "return_to_driver", classmethod(lambda cls, dev: given.append((dev, dict(L._BENCH_FLUSH)))))
    monkeypatch.setattr(L, "_BENCH_FLUSH", {0: "scratch", 1: "another card's"})
    return given


def _takes(nbytes):
    """What the allocator notes when `nbytes` more are held, then freed."""
    top = DA._cuda_live_bytes[0] + nbytes
    DA._cuda_peak_bytes[0] = max(DA._cuda_peak_bytes[0], top)
    DA._windows[0][1] = max(DA._windows[0][1], top)


@pytest.mark.parametrize("fails", [None, ValueError("no candidate")])
def test_a_sweep_gives_back_its_scratch_and_leaves_the_peaks_as_they_were(books, monkeypatch, fails):
    if fails is not None:
        monkeypatch.setattr("nbxtensor._impl.ops._configs.every_candidate_refused", lambda *a: None)
    tuned = _wired_tuner(monkeypatch, cached=False, fails=fails)
    monkeypatch.setitem(globals(), "_sweep", lambda: _takes(FLUSH))
    if fails is None:
        assert tuned.run() == "launched"
    else:
        with pytest.raises(ValueError, match="no candidate"):
            tuned.run()
    assert books == [(0, {1: "another card's"})], "the scratch dropped first, then the card's free blocks returned, once"
    assert DA._cuda_peak_bytes[0] == 6 * MIB and DA._windows[0][1] == 7 * MIB


def test_what_a_launch_leaves_held_after_its_sweep_is_in_the_peak(books, monkeypatch):
    def keeps(swept):
        DA._cuda_live_bytes[0] += 4 * MIB
    _wired_tuner(monkeypatch, cached=False, on_run=keeps).run()
    assert DA._cuda_peak_bytes[0] == DA._windows[0][1] == 9 * MIB


def test_a_launch_served_from_the_cache_gives_nothing_back(books, monkeypatch):
    _wired_tuner(monkeypatch, cached=True, on_run=lambda swept: _takes(3 * MIB)).run()
    assert books == [] and DA._cuda_peak_bytes[0] == 8 * MIB


def test_a_sweep_takes_nothing_from_a_plans_slab(measurer):
    class Slab:
        asked = []

        def malloc(self, nbytes):
            self.asked.append(nbytes)
            return 1 << 50
    measurer.measuring, measurer.stab_slab = False, Slab()
    with S.unmeasured():
        assert measurer.malloc(lambda *a: 77, MIB, 0, True) == 77
    assert Slab.asked == []
    assert measurer.malloc(lambda *a: 77, MIB, 0, True) == 1 << 50


def test_what_the_driver_holds_for_the_run_is_counted_from_what_the_sweep_leaves(measurer, monkeypatch):
    monkeypatch.setattr(DA, "_cuda_live_bytes", {0: 10})
    measurer.driver_base_by_dev = {0: 10}
    with S.unmeasured():
        measurer.driver_base_by_dev[0] = 500            # the base moves with what the sweep takes
        DA._cuda_live_bytes[0] = 13
    assert measurer.driver_base_by_dev == {0: 13}


class _State:
    """A tensor the kernel updates in place."""

    def __init__(self, value):
        self.value = value

    def clone(self):
        return _State(self.value)

    def copy_(self, other):
        self.value = other.value


def test_a_key_met_while_recording_is_measured_outside_and_launched_once_inside(fake_direct, monkeypatch):
    from nbxtensor.backend import frozen_plan as FP
    from nbxtensor.backend import launcher as L
    monkeypatch.setattr(L, "_RECORDER", None)
    monkeypatch.setattr(FP.STATE, "recording", True)
    FP.arm_launch_recorder(True)
    seen = []

    def adds_one(swept, state):
        seen.append((swept, FP.STATE.recording, L._RECORDER is not None))
        state.value += 1
    tuned = _wired_tuner(monkeypatch, cached=False, on_run=adds_one, arg_names=["state"], restore_value=["state"])
    state = _State(10)
    assert tuned.run(state) == "launched"
    assert seen == [(True, False, False), (False, True, True)], "the sweep off the record, one launch on it"
    assert state.value == 11, "the recorded launch starts from the state the caller gave"
    assert tuned.run(state) == "launched" and seen[2:] == [(False, True, True)] and state.value == 12


def test_a_sweep_that_fails_leaves_the_recording_open(fake_direct, monkeypatch):
    from nbxtensor.backend import frozen_plan as FP
    from nbxtensor.backend import launcher as L
    monkeypatch.setattr(L, "_RECORDER", None)
    monkeypatch.setattr(FP.STATE, "recording", True)
    monkeypatch.setattr("nbxtensor._impl.ops._configs.every_candidate_refused", lambda *a: None)
    with pytest.raises(ValueError, match="no candidate"):
        _wired_tuner(monkeypatch, cached=False, fails=ValueError("no candidate")).run()
    assert FP.STATE.recording and L._RECORDER is not None
