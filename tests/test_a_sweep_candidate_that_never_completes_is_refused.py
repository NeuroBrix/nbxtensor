"""A sweep candidate whose launch does not complete within the device file's bound is refused by name and the sweep
goes on (`backend/completion_bound.py`); a device that never drains what it left is a named error, never a hang.

Before (alias gate, M4 Pro, 2026-12-05, variant 231): a build with no certificate swept the MoE routing's align stages
at runtime at n = 229 376; the host sat in Metal's `waitUntilCompleted` (0 % CPU) for each candidate's first launch,
with no bound at all: the stage-3 candidates took 0.3 to 4.5 s per launch, 250 s for the stage, and a candidate that
never completed would have held the user's run for ever. Device-free: the device's completion is a fake that never
arrives (or arrives late).

Red on the base: `completion_bound` does not exist and `do_bench` waits on the first launch without a bound."""
import pathlib
import threading

import pytest
import yaml

import nbxtensor
from nbxtensor.backend import completion_bound as CB


def _never():
    threading.Event().wait()                     # a command buffer whose completion never arrives


def _late(released: threading.Event):
    return lambda: released.wait()


def test_a_launch_that_does_not_complete_is_refused_with_its_name_and_bound():
    with pytest.raises(CB.CandidateDidNotComplete, match=r"moe_align_stage3_kernel BLKT: 64.*did not complete within 0\.2 s"):
        CB.wait(_never, 0.2, "moe_align_stage3_kernel BLKT: 64, BN: 128")
    CB.forget_pending()


def test_a_launch_that_completes_passes_and_a_null_bound_waits_in_place():
    seen = []
    CB.wait(lambda: seen.append("bounded"), 5.0, "k")
    CB.wait(lambda: seen.append("unbounded"), None, "k")
    assert seen == ["bounded", "unbounded"]


def test_the_device_s_own_error_is_raised_as_it_is():
    def fails():
        raise RuntimeError("event synchronize failed (error 2)")
    with pytest.raises(RuntimeError, match="error 2"):
        CB.wait(fails, 5.0, "k")


def test_the_sweep_refuses_that_candidate_by_name_and_continues():
    """Three candidates; the middle one's first launch completes only after the bound (a late command buffer): it is
    scored out with its name, the device is drained before the next one, and the third is measured."""
    from nbxtensor.ops import autotune_refusals as R
    said, measured = [], []
    released = threading.Event()

    def bench_for(name):
        def bench():
            if name == "B":
                threading.Timer(0.6, released.set).start()      # after the bound, within the drain, 0.4 s to spare
                CB.wait(_late(released), 0.5, name)
            measured.append(name)
            return [1.0, 1.0, 1.0]
        return bench
    out = [R.exclude_slow_candidates(bench_for(n), say=said.append, candidate=f"kernel {n}")() for n in "ABC"]
    assert out[0] == [1.0] * 3 and out[2] == [1.0] * 3
    assert out[1] == [float("inf")] * 3
    assert measured == ["A", "C"]
    assert len(said) == 1 and "[AUTOTUNE_DID_NOT_COMPLETE]" in said[0] and "kernel B" in said[0] and "0.5 s" in said[0]


def test_a_device_that_never_drains_is_a_named_error_not_a_hang():
    from nbxtensor.ops import autotune_refusals as R

    def bench():
        CB.wait(_never, 0.1, "B")
    with pytest.raises(CB.DeviceDidNotDrain, match="kernel B"):
        R.exclude_slow_candidates(bench, say=lambda line: None, candidate="kernel B")()
    CB.forget_pending()


def test_do_bench_bounds_the_first_launch_by_the_device_file(monkeypatch):
    from nbxtensor.backend import launcher as L
    from nbxtensor.memory.allocator import DeviceAllocator
    monkeypatch.setattr(CB, "bound_s", lambda: 0.1)
    monkeypatch.setattr(DeviceAllocator, "stream_synchronize", staticmethod(lambda *a: _never()))
    with pytest.raises(CB.CandidateDidNotComplete, match="did not complete within 0.1 s"):
        L.do_bench(lambda: None, warmup=1, rep=1, budget_ms=1e9)
    CB.forget_pending()


def test_a_device_file_without_the_bound_takes_its_family_profile_s(monkeypatch):
    """A card's own file that states no bound is not refused: its family profile (the covering prefix, as the
    resolver serves an unknown card) gives it; `null` is an explicit unbounded; nothing on the chain is refused."""
    from nbxtensor._impl.ops import _configs
    from nbxtensor.backend import device_files
    m4 = device_files.describe("apple", "apple_m4_pro")
    m4["autotune"].pop("completion_bound_s")
    m4.update({"_vendor": "apple", "_profile": "apple_m4_pro"})
    monkeypatch.setattr(_configs, "active_vendor_profile", lambda: dict(m4))
    family = device_files.describe("apple", "apple_silicon")["autotune"]["completion_bound_s"]
    assert CB.bound_s() == float(family)
    monkeypatch.setattr(_configs, "active_vendor_profile", lambda: {"autotune": {"completion_bound_s": None}})
    assert CB.bound_s() is None
    monkeypatch.setattr(_configs, "active_vendor_profile",
                        lambda: {"_vendor": "nowhere", "_profile": "x", "autotune": {"compile_bound_s": 120}})
    with pytest.raises(CB.CompletionBoundUndeclared, match="autotune.completion_bound_s"):
        CB.bound_s()


def test_every_device_file_states_its_completion_bound():
    files = sorted((pathlib.Path(nbxtensor.__file__).parent / "backend" / "devices").rglob("*.yml"))
    assert files
    missing = [f.name for f in files if "completion_bound_s" not in (yaml.safe_load(f.read_text()).get("autotune") or {})]
    assert not missing, f"no autotune.completion_bound_s in {missing}"
    lengths = {f.name: (yaml.safe_load(f.read_text())["autotune"].get("timed_interval") or {}) for f in files}
    assert not [n for n, v in lengths.items() if not (v.get("ms", 0) > 0 and v.get("launches", 0) >= 1)]



def test_an_unbound_do_bench_runs_and_is_bounded_by_the_library_generic_entry(monkeypatch):
    """With no device file in force, nothing is refused: the bound is the library's ONE generic entry (sourced,
    marked uncertified), and do_bench's first launch is bounded by it."""
    from nbxtensor._impl.ops import _configs
    from nbxtensor.backend import device_files
    generic = device_files.unbound()
    assert generic.get("uncertified") is True
    for none in ({}, None):
        monkeypatch.setattr(_configs, "active_vendor_profile", lambda none=none: none)
        assert CB.bound_s() == float(generic["autotune"]["completion_bound_s"])
    seen = {}
    real_wait = CB.wait
    def spy(sync, bound, what):
        seen["bound"] = bound
        return real_wait(sync, bound, what)
    monkeypatch.setattr(CB, "wait", spy)
    from nbxtensor.backend import launcher
    from nbxtensor.memory.allocator import DeviceAllocator
    import nbxtensor.tensor as T

    class Flush:
        _nbytes = 4

        def data_ptr(self):
            return 0
    monkeypatch.setattr(launcher, "_time_ms", lambda fn, n: 0.01)
    monkeypatch.setattr(DeviceAllocator, "stream_synchronize", staticmethod(lambda *a: None))
    monkeypatch.setattr(DeviceAllocator, "fill_device_bytes", staticmethod(lambda *a: None))
    monkeypatch.setattr(T, "empty", lambda *a, **k: Flush())
    monkeypatch.setattr(launcher, "_BENCH_FLUSH", {})                           # this test's own scratch
    monkeypatch.setattr(DeviceAllocator, "get_device", staticmethod(lambda: 0))      # no device asked
    from nbxtensor.backend import device_facts
    monkeypatch.setattr(device_facts, "driver_cache_bytes", lambda index: None)     # no driver asked
    launcher.do_bench(lambda: None, warmup=1, rep=1, budget_ms=1e9)
    assert seen.get("bound") == float(generic["autotune"]["completion_bound_s"])
