"""A job the parent stops waiting for (a test's timeout, a signal) takes its worker with it: the job's late end never
answers the next job. Before, the 240 s timeout of one test left its proof job running, and the next test's compile was
answered by that job's death ("compile worker died (exit 77)", no text)."""
import selectors
import subprocess
import sys
import tempfile

import pytest

from nbxtensor._impl.ops import ew_proof_child as E

# reads one job, answers it late, then reads and answers the next at once
_LATE = ("import sys, time\n"
         "sys.stdin.readline(); time.sleep(1.5); print('{}', flush=True)\n"
         "sys.stdin.readline(); print('{}', flush=True)\n")


class Interrupted(Exception):
    pass


def _worker():
    w = E._Worker()
    w.proc = subprocess.Popen([sys.executable, "-c", _LATE], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                              text=True)
    w.err = tempfile.TemporaryFile("w+")
    return w


def test_an_interrupted_wait_kills_and_reaps_the_worker(monkeypatch):
    w = _worker()
    proc = w.proc

    def interrupted(self, timeout=None):
        raise Interrupted("the test's timeout")
    monkeypatch.setattr(selectors.DefaultSelector, "select", interrupted)
    with pytest.raises(Interrupted):
        w._ask({"mode": "compile", "where": "/nowhere", "start": 0}, timeout=30)
    assert proc.poll() is not None, "the worker kept running the abandoned job"
    assert w.proc is None and w.err is None


def test_the_next_job_never_reads_the_abandoned_jobs_reply(monkeypatch):
    w = _worker()
    first = w.proc
    real = selectors.DefaultSelector.select
    calls = []

    def interrupted_once(self, timeout=None):
        calls.append(timeout)
        if len(calls) == 1:
            raise Interrupted("the test's timeout")
        return real(self, timeout=timeout)
    monkeypatch.setattr(selectors.DefaultSelector, "select", interrupted_once)
    with pytest.raises(Interrupted):
        w._ask({"mode": "compile", "where": "/nowhere", "start": 0}, timeout=30)
    started = []
    monkeypatch.setattr(E._Worker, "_start", lambda self: started.append(1) or setattr(self, "proc", None)
                        or (_ for _ in ()).throw(Interrupted("a fresh worker is started")))
    with pytest.raises(Interrupted, match="fresh worker"):
        w._ask({"mode": "compile", "where": "/nowhere", "start": 0}, timeout=30)
    assert started == [1] and first.poll() is not None


@pytest.mark.parametrize("code, says", [(E.UNRUN_EXIT, "proof job that could not run"),
                                        (E.DEVICE_EXIT, "device fault"), (E.IDLE_EXIT, "idle bound"),
                                        (-9, "signal 9"), (1, "uncaught exception")])
def test_an_exit_code_is_said_by_its_meaning(code, says):
    assert says in E.exit_meaning(code)
