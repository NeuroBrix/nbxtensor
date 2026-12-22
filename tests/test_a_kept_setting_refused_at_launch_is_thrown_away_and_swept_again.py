"""A setting kept from an earlier sweep and refused at launch for its width is thrown away, said, and its key swept
again: a user whose replay cache held the wrapped winner of before the refusal (`LaunchTooWide`) would else be refused
at every launch, for ever.

What this does if the code is wrong: the launch raises instead of answering; the replay file still names the refused
setting, so the next process meets it again; Triton's own file of timings hands the refused setting back; a certificate
is thrown away in silence; a launch that nothing fits is asked without end. Triton's real autotuner, a kernel that only
notes its launches; no card."""
from __future__ import annotations

import json
import logging
from types import SimpleNamespace

import pytest

triton = pytest.importorskip("triton")
from triton.runtime.autotuner import Autotuner  # noqa: E402

from nbxtensor._impl.ops import _configs  # noqa: E402
from nbxtensor.backend import compile_bound, launcher  # noqa: E402
from nbxtensor.errors import LaunchTooWide  # noqa: E402
from nbxtensor.ops import autotune_cache as AC, autotune_certified as CERT, autotune_refusals as AR  # noqa: E402

WIDE = 1 << 24                                   # rows whose one-row programs of 256 threads wrap a 32-bit counter
ONE, MANY = (triton.Config({"ROWS": rows}, num_warps=8, num_stages=1) for rows in (1, 64))
QUAL = "kept_setting_probe"


def _kernel(N, ROWS):
    raise AssertionError("never called: the stand-in below launches")


class _Launches:
    """The kernel under the tuner: asks the library's own width rule, then notes the launch."""

    def __init__(self):
        self.fn, self.done, self.asked = _kernel, [], 0

    def run(self, N, *, ROWS, num_warps, num_stages, **_options):
        self.asked += 1
        launcher.refuse_a_wide_grid(SimpleNamespace(name=QUAL), (-(-N // ROWS), 1, 1), (32 * num_warps, 1, 1),
                                    SimpleNamespace(grid_count_bits=None, grid_item_bits=32))
        self.done.append(ROWS)
        return ROWS


@pytest.fixture
def tuner(monkeypatch, tmp_path):
    """A tuner whose one-row setting is the fastest wherever it launches, with a replay cache of its own."""
    monkeypatch.delenv("NBX_AUTOTUNE_CERTIFIED_ONLY", raising=False)
    monkeypatch.setattr(compile_bound, "precompile", lambda *a, **k: None)
    monkeypatch.setattr(AC, "_artifact_path", lambda: str(tmp_path / "replay.json"))
    monkeypatch.setattr(AC, "_STORED", [None])
    monkeypatch.setattr(AC, "_STORED_BY_QUAL", [None])
    monkeypatch.setattr(CERT, "apply", lambda *a, **k: False)
    monkeypatch.setattr(CERT, "lookup_keys", lambda *a, **k: [])
    AR.reset_announcements()
    AR.install()
    launches = _Launches()

    def bench(call, quantiles):
        call()
        return [1.0 if launches.done[-1] == 1 else 2.0] * 3
    at = Autotuner(launches, ["N", "ROWS"], [ONE, MANY], ["N"], None, None, do_bench=bench)
    at.__kernel_name__ = QUAL
    monkeypatch.setattr(AC, "_autotuners", lambda: iter([(QUAL, at)]))
    at._nbx_no_hooks = True
    at = _configs._announce_first_sweep(at)
    at.launches, at.file = launches, tmp_path / "replay.json"
    return at


def _stored(at):
    return {k: v["kwargs"]["ROWS"] for k, v in json.loads(at.file.read_text()).items()}


def _keep(at, rows=WIDE, config=ONE):
    """The user's replay cache as an earlier library left it."""
    at.file.write_text(json.dumps({f"{QUAL}::{(rows,)!r}": AC.config_to_dict(config)}))


def test_a_refused_setting_of_the_replay_cache_is_replaced_there_too(tuner, library_log, caplog):
    _keep(tuner)
    assert tuner.run(WIDE, grid=None) == 64
    assert tuner.cache[(WIDE,)].kwargs == {"ROWS": 64}
    assert _stored(tuner) == {f"{QUAL}::{(WIDE,)!r}": 64}
    warned = [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING]
    assert sum("thrown away" in m for m in warned) == 1        # shown to the user, once
    said = library_log()
    assert "is refused at launch and thrown away" in said and "16777216 groups of 256 threads" in said
    asked = tuner.launches.asked
    assert tuner.run(WIDE, grid=None) == 64 and tuner.launches.asked == asked + 1       # the next launch is one launch


def test_a_setting_that_fits_is_kept_and_nothing_is_swept(tuner):
    _keep(tuner, rows=1024)
    assert tuner.run(1024, grid=None) == 1
    assert tuner.launches.done == [1] and _stored(tuner) == {f"{QUAL}::{(1024,)!r}": 1}


def test_a_setting_swept_in_this_process_is_replaced_the_same_way(tuner):
    """Two shapes of one key: the winner of the smaller does not fit the larger."""
    tuner.keys = []
    assert tuner.run(1024, grid=None) == 1
    assert tuner.run(WIDE, grid=None) == 64
    assert _stored(tuner) == {f"{QUAL}::()": 64}


def test_triton_s_own_file_of_timings_never_hands_the_refused_setting_back(tuner, monkeypatch):
    def from_file(key, configs, bench):
        tuner.cache[key], tuner.configs_timings = ONE, {ONE: [1.0] * 3, MANY: [2.0] * 3}
        return True
    monkeypatch.setattr(tuner, "check_disk_cache", from_file)
    tuner.cache_results = True
    assert tuner.run(WIDE, grid=None) == 64
    assert tuner.cache_results is True


def test_a_certificate_is_never_thrown_away_its_refusal_names_it(tuner, monkeypatch):
    def certified(_qual, at, key, **_k):
        at.cache[key] = ONE
        return True
    monkeypatch.setattr(CERT, "apply", certified)
    with pytest.raises(LaunchTooWide, match="the setting is the certified one of kept_setting_probe"):
        tuner.run(WIDE, grid=None)
    assert tuner.launches.done == []


def test_a_confirmation_run_never_sweeps_for_it(tuner, monkeypatch):
    monkeypatch.setenv("NBX_AUTOTUNE_CERTIFIED_ONLY", "1")
    tuner.cache[(WIDE,)] = ONE
    with pytest.raises((LaunchTooWide, RuntimeError)):
        tuner.run(WIDE, grid=None)
    assert tuner.launches.done == [] and tuner.cache[(WIDE,)] is ONE


def test_a_launch_that_no_setting_fits_is_refused_once(tuner):
    rows = WIDE * 64
    _keep(tuner, rows=rows)
    with pytest.raises(RuntimeError, match="every candidate of _kernel"):
        tuner.run(rows, grid=None)
    assert tuner.launches.done == [] and tuner.launches.asked == 4      # kept, each candidate once, Triton's pick


def test_a_sweep_just_run_that_nothing_fits_is_not_run_twice(tuner, library_log):
    rows = WIDE * 64
    with pytest.raises(RuntimeError, match="every candidate of _kernel"):
        tuner.run(rows, grid=None)
    assert tuner.launches.asked == 3 and "thrown away" not in library_log()      # each candidate once, Triton's pick


def test_another_failure_of_a_kept_setting_throws_nothing_away(tuner, monkeypatch):
    _keep(tuner)

    def broken(*_a, **_k):
        raise ValueError("a fault of the kernel")
    monkeypatch.setattr(tuner.launches, "run", broken)
    with pytest.raises(ValueError, match="a fault of the kernel"):
        tuner.run(WIDE, grid=None)
    assert tuner.cache[(WIDE,)].kwargs == {"ROWS": 1} and _stored(tuner) == {f"{QUAL}::{(WIDE,)!r}": 1}


def test_a_twin_tuner_imported_later_is_not_handed_the_refused_setting(tuner, monkeypatch):
    """The copy of the replay file read in memory, and its index by kernel, forget it with the file."""
    monkeypatch.setattr(AC, "_SEEDED_TUNERS", set())
    _keep(tuner)
    assert AC._stored_by_qual()[QUAL]                                  # the file is read, its index built
    assert AC.forget(QUAL, (WIDE,)) is True
    twin = SimpleNamespace(cache={}, configs=[ONE, MANY], __kernel_name__=QUAL)
    monkeypatch.setattr(AC, "qual_of", lambda _at: QUAL)
    assert AC.seed_late(twin) == 0 and twin.cache == {}
    assert f"{QUAL}::{(WIDE,)!r}" not in AC._stored()


def test_a_dry_run_throws_nothing_away(tuner, monkeypatch, library_log):
    from nbxtensor.ops import launch_observer as LO

    def shadow(*_a, **_k):
        raise LaunchTooWide("refused in the dry run")
    observer = SimpleNamespace(active=lambda: True, shadow_run=shadow)
    monkeypatch.setattr(LO, "launch_observer", lambda: observer)
    monkeypatch.setattr(_configs, "_resolve_key", lambda *_a: (WIDE,))
    del tuner.run                                                      # wrapped again, under this observer
    _configs._announce_first_sweep(tuner)
    tuner.cache[(WIDE,)] = ONE
    with pytest.raises(RuntimeError, match="refused in the dry run"):
        tuner.run(WIDE, grid=None)
    assert tuner.cache[(WIDE,)] is ONE and tuner.launches.asked == 0 and "thrown away" not in library_log()


def test_the_new_sweep_is_not_the_step_s_memory(tuner, monkeypatch):
    """Inside a measured step, only the sweep's launches are `unmeasured`."""
    from contextlib import contextmanager
    inside, seen = [0], []

    @contextmanager
    def unmeasured():
        inside[0] += 1
        try:
            yield
        finally:
            inside[0] -= 1
    monkeypatch.setattr(_configs._slab, "unmeasured", unmeasured)
    _keep(tuner)
    real = tuner.launches.run
    monkeypatch.setattr(tuner.launches, "run", lambda *a, **k: (seen.append(inside[0]), real(*a, **k))[1])
    AC.seed_late(tuner)
    assert tuner.run(WIDE, grid=None) == 64
    assert seen[0] == 0 and len(seen) > 1 and set(seen[1:]) == {1}


def test_the_one_setting_of_a_tuner_is_refused_without_a_word_of_a_sweep(tuner, library_log):
    tuner.configs = [ONE]
    tuner.cache[(WIDE,)] = ONE
    with pytest.raises(RuntimeError, match="16777216 groups of 256 threads"):
        tuner.run(WIDE, grid=None)
    assert tuner.launches.asked == 1 and "thrown away" not in library_log()


def test_the_one_setting_left_by_the_prune_is_not_a_kept_one(tuner, library_log):
    """The timings of the sweep before are still on the tuner; the one the prune left was not timed by them."""
    assert tuner.run(1024, grid=None) == 1
    asked = tuner.launches.asked
    tuner.prune_configs = lambda _kwargs: setattr(tuner, "_nbx_pruned", [ONE]) or [ONE]
    with pytest.raises(LaunchTooWide, match="16777216 groups of 256 threads"):
        tuner.run(WIDE, grid=None)
    assert tuner.launches.asked == asked + 1 and "thrown away" not in library_log()
