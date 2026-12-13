"""The wait for a worker's reply (and the worker's wait for its next job) reads a pipe without `select`: on Windows
`select` takes sockets only and the proof worker died with WinError 10038 (`select` on the subprocess's stdout).
What this test does if the code is wrong:
1. `select` or `selectors` back in the wait (the mutant): red, the source names it;
2. a reply that came is not returned, or a silent worker is not reported as None after the limit: red;
3. a worker that ended answers '' (end of file), never None: red.
4. a descendant of the worker (a compiler on its inherited stdout) outlives it and holds the reply pipe (the
   descriptor move removed): reaping waits for it, red.
No device. Run: python -m pytest tests/test_the_worker_wait_never_selects_on_a_pipe.py"""
import inspect
import subprocess
import sys
import time

from nbxtensor._impl.ops import ew_proof_child as E


def _child(code):
    return subprocess.Popen([sys.executable, "-c", code], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)


def test_the_module_never_waits_with_select_or_selectors():
    src = inspect.getsource(E)
    code = "\n".join(ln for ln in src.splitlines() if not ln.lstrip().startswith("#"))
    for banned in ("import select\n", "import selectors", "select.select(", "DefaultSelector"):
        assert banned not in code, banned


def test_a_line_that_comes_is_returned():
    p = _child("print('{}', flush=True)")
    try:
        assert E._line_within(p.stdout, 10) == "{}\n"
    finally:
        p.kill(); p.wait(); p.stdout.close(); p.stdin.close()


def test_a_silent_worker_is_none_after_the_limit_and_its_death_frees_the_reader():
    p = _child("import time; time.sleep(30)")
    t0 = time.monotonic()
    assert E._line_within(p.stdout, 0.3) is None
    assert 0.25 <= time.monotonic() - t0 < 5
    p.kill(); p.wait()
    assert p.stdout.readline() == ""
    p.stdout.close(); p.stdin.close()


def test_a_worker_that_ended_is_an_empty_line_not_a_timeout():
    p = _child("pass")
    p.wait()
    try:
        assert E._line_within(p.stdout, 10) == ""
    finally:
        p.stdout.close(); p.stdin.close()


def test_a_timed_out_ask_reports_the_timeout_and_reaps(monkeypatch):
    import tempfile
    w = E._Worker()
    w.proc = _child("import sys, time; sys.stdin.readline(); time.sleep(30)")
    w.err = tempfile.TemporaryFile("w+")
    code, text = w._ask({"mode": "compile", "where": "/nowhere", "start": 0}, timeout=0.5)
    assert code == E.TIMED_OUT and "timed out after 0.5" in text
    assert w.proc.poll() is not None


_WITH_A_GRANDCHILD = ("import subprocess, sys, time\n"
                      "from nbxtensor._impl.ops import ew_proof_child as E\n"
                      "proto = E._take_protocol_stream()\n"
                      "sys.stdin.readline()\n"
                      "subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(6)'])   # a compiler run\n"
                      "time.sleep(60)\n")


def test_a_descendant_of_the_worker_does_not_hold_the_wait_after_the_worker_dies():
    """The worker started a child that inherits its stdout (ptxas in a compile) and hangs: the timeout kills the
    worker, and reaping it must return at once, not when the child ends."""
    import tempfile
    w = E._Worker()
    w.proc = subprocess.Popen([sys.executable, "-c", _WITH_A_GRANDCHILD], stdin=subprocess.PIPE,
                              stdout=subprocess.PIPE, text=True)
    w.err = tempfile.TemporaryFile("w+")
    code, _text = w._ask({"mode": "compile", "where": "/nowhere", "start": 0}, timeout=1.0)
    assert code == E.TIMED_OUT
    t0 = time.monotonic()
    w.kill()
    assert time.monotonic() - t0 < 2.0, "reaping waited for the worker's descendant"
