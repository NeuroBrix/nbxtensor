"""`backend.compile_pool`: a screen's candidates compile in up to N compile-only children at once, each under the
profile's `autotune.compile_bound_s` counted from the moment a child takes it, and every outcome is settled in
`compile_bound`'s memo, which the screen and the timer read as before.

- N is the smaller of the cores and the free host memory over one compile child's peak, never above the jobs, 1 while
  the peak is unknown; one core is the serial path, nothing started.
- An overrun or a refusal settles that candidate only; a child's death is raised; the jobs run side by side.
- A compile child that resolved a device driver is refused by name.
Host only: the children are stand-ins, except where a test says so."""
import os
import threading
import time
import types

import pytest

from nbxtensor.backend import compile_bound as CB
from nbxtensor.backend import compile_pool as P
from nbxtensor._impl.ops import ew_proof_child as E

MB = 1 << 20


@pytest.mark.parametrize("jobs, peak, n_cores, free, n", [
    (24, None, 12, 64 << 30, 1),          # the peak is not known yet: alone
    (24, 100 * MB, 12, 64 << 30, 12),     # the cores bound it
    (24, 100 * MB, 64, 450 * MB, 4),      # the memory bounds it: 450 MB over 100 MB a child
    (3, 100 * MB, 12, 64 << 30, 3),       # never above the jobs
    (24, 100 * MB, 12, 50 * MB, 1),       # not even one child's room: still one, the serial path
    (1, 100 * MB, 12, 64 << 30, 1),
])
def test_the_width_is_the_least_of_the_cores_the_memory_and_the_jobs(jobs, peak, n_cores, free, n, monkeypatch):
    monkeypatch.setattr(P, "_PEAK", None)        # no compile of this run read yet (an earlier test's compile sets it)
    assert P.width(jobs, peak=peak, n_cores=n_cores, free=free) == n


def test_an_unreadable_host_memory_is_refused_by_name(monkeypatch):
    from nbxtensor.backend import host_memory
    monkeypatch.setattr(host_memory, "memory_state", lambda: types.SimpleNamespace(available_mb=None))
    with pytest.raises(P.CompilePoolUndeclared, match="available memory"):
        P.free_host_bytes()


def test_one_core_is_the_serial_path_and_starts_nothing(monkeypatch):
    monkeypatch.setattr(P, "cores", lambda: 1)
    made = []
    assert P.settle(object(), (), [{}, {}, {}], child=lambda: made.append(1)) == 1
    assert made == []


class _Child:
    """A stand-in compile child: answers each job after `delay` s, as `outcome(spec name)` says."""
    def __init__(self, outcome, delay=0.0, log=None):
        self.outcome, self.delay, self.log = outcome, delay, log if log is not None else []

    def ask(self, job, timeout=None):
        import pickle
        name = pickle.load(open(os.path.join(job["where"], "compile.pkl"), "rb"))["name"]
        self.log.append((name, timeout, threading.get_ident()))
        time.sleep(self.delay)
        what = self.outcome(name)
        if what == "refused":
            open(os.path.join(job["where"], CB._REFUSED), "w").write("a triton refusal")
        return {"ok": (0, ""), "refused": (0, ""), "overrun": (E.TIMED_OUT, "timed out"),
                "dies": (1, "Traceback: a fault")}[what]


def _jobs(names):
    jobs = []
    for nm in names:
        spec = __import__("pickle").dumps({"name": nm})
        jobs.append((types.SimpleNamespace(__name__=nm, params=()), {}, spec, (spec, "cache")))
    return jobs


def test_each_candidate_is_settled_by_its_own_outcome_under_its_own_bound(monkeypatch):
    monkeypatch.setattr(CB, "_SETTLED", {})
    log = []
    rule = {"a": "ok", "b": "overrun", "c": "refused", "d": "ok"}.get
    pool = P._Pool(2, child=lambda: _Child(rule, log=log))
    jobs = _jobs("abcd")
    pool.run(jobs, 7.0)
    outcomes = [CB.settled(key) for _k, _kw, _s, key in jobs]
    assert outcomes[0] is True and outcomes[3] is True
    assert isinstance(outcomes[1], CB.CompileUnbounded) and isinstance(outcomes[2], CB.CompileRefused)
    assert sorted(n for n, _t, _i in log) == list("abcd") and all(t == 7.0 for _n, t, _i in log)


def test_a_child_s_death_is_raised_never_settled(monkeypatch):
    monkeypatch.setattr(CB, "_SETTLED", {})
    pool = P._Pool(2, child=lambda: _Child(lambda n: "dies" if n == "b" else "ok"))
    jobs = _jobs("ab")
    with pytest.raises(CB.CompileWorkerDied):
        pool.run(jobs, 7.0)
    assert CB.settled(jobs[1][3]) is None


def test_the_jobs_run_side_by_side(monkeypatch):
    monkeypatch.setattr(CB, "_SETTLED", {})
    log = []
    pool = P._Pool(4, child=lambda: _Child(lambda n: "ok", delay=0.3, log=log))
    t0 = time.perf_counter()
    pool.run(_jobs("abcdefgh"), 7.0)
    took = time.perf_counter() - t0
    assert took < 8 * 0.3 / 2                  # serial would take 2.4 s; four at once about 0.6 s
    assert len({i for _n, _t, i in log}) == 4


def test_the_run_s_children_are_kept_and_reused(monkeypatch):
    monkeypatch.setattr(CB, "_SETTLED", {})
    kept, made = [], []
    def child():
        made.append(1)
        return _Child(lambda n: "ok")
    P._Pool(3, child, kept).run(_jobs("abc"), 7.0)
    P._Pool(2, child, kept).run(_jobs("de"), 7.0)
    P._Pool(4, child, kept).run(_jobs("fghi"), 7.0)
    assert len(made) == 4 and len(kept) == 4


def test_a_compile_child_that_resolved_a_driver_is_refused_by_name(monkeypatch, tmp_path):
    from nbxtensor.backend import launcher
    from nbxtensor._impl.ops.softmax import softmax_forward_kernel
    kernel = CB.jit_of(softmax_forward_kernel)
    spec, _key = CB.spec_of(kernel, (0, 0, 300), {"BLOCK_SIZE_FEAT": 512})
    (tmp_path / "compile.pkl").write_bytes(spec)
    monkeypatch.setattr(launcher, "compile_only", lambda *a: None)
    monkeypatch.setenv(CB.COMPILE_CHILD, "1")
    monkeypatch.setattr(launcher, "_DRIVER", object())
    with pytest.raises(CB.CompileChildOpenedADevice, match="must never ask the card"):
        CB.compile_in_worker(str(tmp_path))
    monkeypatch.setattr(launcher, "_DRIVER", None)
    CB.compile_in_worker(str(tmp_path))
    assert int((tmp_path / CB.PEAK).read_text()) > 0     # the child's own peak, for the width
