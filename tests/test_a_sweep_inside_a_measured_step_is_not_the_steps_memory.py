"""A runtime sweep that runs inside a measured step is not the step's memory.

A replay slab is sized from the watermark of the step's first run (`backend.frozen_plan.measure`, counted by
`memory.slab.SlabInterceptor`). That first run is also where a kernel with no certified setting sweeps: its candidates,
its screening copies and `do_bench`'s 256 MiB flush scratch are allocated and freed inside the sweep, and the sweep
releases them when it ends (`launcher.screen_configs`). Counted in the watermark, they became part of every slab
recorded after a sweep and were HELD for the plan's life: a frozen lm_head plan measured 269 MB under a triton with no
certificate (every key swept) against 1 MB under one with certificates, and the four plans of a served model held
1.08 GB of sweep scratch on a card left with 38 MB free, where the next request's sweep asked 256 MB and failed.

The rule checked here: allocations made inside a sweep (`slab.unmeasured()`, entered by `_configs.run_with_notice` when
the launch sweeps) are neither counted in the watermark nor in the extent a slab is sized from; what the step allocates
around the sweep is, and a step tensor freed inside the sweep still leaves the count. Fakes for the direct operations
and for the tuner - no device.

What this test would do if the code were wrong: the sweep's flush counted in `high_water` (the slab 256 MiB too big,
held for the plan's life) -> red; a step tensor freed inside the sweep kept in the count -> red; a launch that serves a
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


# --------------------------------------------------------------------------- the sweep's own door

def _wired_tuner(monkeypatch, *, cached: bool):
    """A tuner wrapped by `_configs._announce_first_sweep`, its certified directory and replay cache stubbed: its
    `run` sweeps (allocates and frees what `_sweep` does, then stores the key) unless the key is already cached."""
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
            if key not in self.cache:
                _sweep()
                self.cache[key] = "seated"
            return "launched"

    t = Tuner()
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
