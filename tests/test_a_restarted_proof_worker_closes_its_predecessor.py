"""A proof worker that ended on its idle bound is closed and reaped before the next one starts: its stdin (holding the
job line that could not reach it) is not left for the garbage collector to flush into a dead pipe, and its stderr file
is closed (no descriptor leaks per restart)."""
import gc
import time
import subprocess
import sys

from nbxtensor.memory.allocator import DeviceAllocator
from nbxtensor._impl.ops import ew_proof_child

_REAL_POPEN = subprocess.Popen


def test_a_worker_restart_leaves_nothing_to_the_garbage_collector(monkeypatch):
    children = [
        # the first worker has already ended on its idle bound when the job is sent
        # (its stdin already closed, its exit a moment later: the job line cannot reach it)
        [sys.executable, "-c",
         f"import os, sys, time; os.close(0); time.sleep(1); sys.exit({ew_proof_child.IDLE_EXIT})"],
        # the fresh one answers the job
        [sys.executable, "-c", "import sys; sys.stdin.readline(); print('{}', flush=True)"],
    ]

    def popen(_argv, **kw):
        return _REAL_POPEN(children.pop(0), **kw)

    monkeypatch.setattr(subprocess, "Popen", popen)
    monkeypatch.setattr(ew_proof_child, "proof_device", lambda: (-1, -1))
    monkeypatch.setattr(ew_proof_child, "_metal", lambda: False)
    monkeypatch.setattr(DeviceAllocator, "device_count", staticmethod(lambda: 1))
    unraisable = []
    monkeypatch.setattr(sys, "unraisablehook", lambda u: unraisable.append(u))

    w = ew_proof_child._Worker()
    w._start()
    first, first_err = w.proc, w.err
    time.sleep(0.5)                               # its stdin is closed, it has not exited yet
    assert first.poll() is None

    assert w.ask({"mode": "run", "where": "", "start": 0}, timeout=30) == (0, "")
    # the ended worker was closed and reaped when the fresh one started (on every Python: from 3.15 on, a stdin left
    # to the collector re-flushes the undelivered line into the dead pipe, "Exception ignored ... BrokenPipeError")
    assert first.stdin.closed and first.stdout.closed
    assert first.returncode == ew_proof_child.IDLE_EXIT
    assert first_err.closed, "the ended worker's stderr file is closed at the restart"
    del first
    gc.collect()
    assert not [u for u in unraisable if isinstance(u.exc_value, BrokenPipeError)], \
        [repr(u.exc_value) for u in unraisable]
    assert w.proc.stdin.closed is False
    w._reap()
    assert w.proc is None
