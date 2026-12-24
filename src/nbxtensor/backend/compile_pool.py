"""A screen's candidates compile side by side: every candidate of one key not yet settled in this process is compiled
in up to N compile-only child processes at once, each under the profile's `autotune.compile_bound_s` counted from the
moment a child takes it, and its outcome is settled in `compile_bound`'s memo. The screen and the timer then ask
`compile_bound.precompile` per candidate as before and are answered from the memo: their order, the consensus and the
timing are unchanged, so the winners are those of the serial screen.

- `width(jobs)` decides N: the smaller of the cores this process may run on and the free host memory over ONE compile
  child's peak resident memory, never above the jobs. The peak exists nowhere: the run's first compile is done alone
  and its child's peak is read (`compile_bound.PEAK`), said once and kept for the run. N = 1 is the serial path.
- A child sees NO device (`CUDA_VISIBLE_DEVICES` empty), binds the compile target the parent hands it (the profile's
  data, never a driver query) and refuses by name if its compile resolved a driver
  (`compile_bound.CompileChildOpenedADevice`): no card memory per child.
- An overrun or a refusal settles that candidate only (excluded, as in the serial path); a child that dies is this
  library's fault and is raised.
"""
from __future__ import annotations

import os
import shutil
import sys
import tempfile
import threading
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from nbxtensor.backend import compile_bound as CB

__all__ = [
    "CompilePoolUndeclared", "COMPILE_IDLE_SECONDS", "cores", "free_host_bytes", "width", "compile_target",
    "child", "settle",
]


class CompilePoolUndeclared(RuntimeError):
    """A host fact the pool's width needs (free host memory) could not be read: refused by name, never guessed."""


#: A compile child's idle bound (s): it holds no device context, so the 2 s bound of the proof worker
#: (`ew_proof_child.IDLE_SECONDS`, which gives a context back to the card) does not apply; it costs only its host memory
#: (one compile's peak, said in the width line). Kept alive across a run's screens: a fresh child per screen paid its
#: start (the library's import) for every handful of compiles (cold lse on the Apple M4 Pro, 2026-12-08: 125 children
#: started for 151 compiles of about 0.1 s each, and no wall time saved).
COMPILE_IDLE_SECONDS = 30.0
#: the run's compile children, reused by every screen (grown to the width a screen asks)
_CHILDREN: List[Any] = []

#: one compile child's peak resident bytes, read from the run's first compile (None until then)
_PEAK: Optional[int] = None
_SAID = False


def cores() -> int:
    """The cores this process may run on (its affinity where the OS has one), read now."""
    if hasattr(os, "sched_getaffinity"):
        return len(os.sched_getaffinity(0))
    return int(os.cpu_count() or 1)


def free_host_bytes() -> int:
    """The host's available memory now (`host_memory.memory_state`); refused by name when unreadable."""
    from nbxtensor.backend.host_memory import memory_state
    mb = memory_state().available_mb
    if mb is None:
        raise CompilePoolUndeclared("compile_pool: the host's available memory cannot be read on this platform, so "
                                    "the number of compile children cannot be sized")
    return int(mb) * 1024 * 1024


def width(jobs: int, peak: Optional[int] = None, n_cores: Optional[int] = None, free: Optional[int] = None) -> int:
    """N for `jobs` candidates: 1 while one child's peak is unknown; else min(cores, free // peak, jobs), at least 1."""
    peak = _PEAK if peak is None else peak
    if jobs <= 1 or not peak:
        return 1
    n_cores = cores() if n_cores is None else n_cores
    free = free_host_bytes() if free is None else free
    return max(1, min(int(n_cores), int(free) // int(peak), int(jobs)))


def _say_width(n: int) -> None:
    """The width line, once per run: a slow screen on a user's machine says its N and why."""
    global _SAID
    if not _SAID:
        _SAID = True
        print(f"[COMPILE_POOL] width {n}: cores {cores()}, free host MB {free_host_bytes() // 2 ** 20}, one compile's "
              f"peak MB {(_PEAK or 0) // 2 ** 20}", file=sys.stderr)


class _CompileChild:
    """`ew_proof_child`'s worker process started for compiles only: no visible device, flagged a compile child."""

    def __init__(self) -> None:
        from nbxtensor._impl.ops.ew_proof_child import _Worker
        self.worker = _Worker(idle=COMPILE_IDLE_SECONDS)
        self.target = None
        self.worker._start = self._start

    def _start(self) -> None:
        import subprocess
        from nbxtensor._impl.ops import ew_proof_child as E
        w = self.worker
        w._reap()
        w.err = tempfile.TemporaryFile("w+")
        env = dict(os.environ)
        env["CUDA_VISIBLE_DEVICES"] = ""          # the child can open no card, whatever it calls
        env[CB.COMPILE_CHILD] = "1"
        w.proc = subprocess.Popen([sys.executable, "-m", "nbxtensor._impl.ops.ew_proof_child", "serve", repr(w.idle)],
                                  env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=w.err, text=True)
        E._Worker.started += 1

    def ask(self, job: dict, timeout: float = None) -> Tuple[int, str]:
        """The job sent with the compile target the child binds (it sees no device), read once from the profile."""
        if self.target is None:
            self.target = list(compile_target())
        return self.worker.ask(dict(job, target=self.target), timeout=timeout)

    def _reap(self) -> None:
        self.worker._reap()

    def close(self) -> None:
        self.worker._reap()


class _Pool:
    """N children, each owned by one thread that takes the next candidate, asks its child under the candidate's own
    bound and settles the outcome. `child` makes a child (a test hands its own)."""

    def __init__(self, n: int, child: Callable[[], Any] = _CompileChild, kept: Optional[List[Any]] = None) -> None:
        """`kept`: the run's children, grown to `n` and reused (None: `n` fresh ones, closed with the pool)."""
        if kept is None:
            self.children, self.owned = [child() for _ in range(n)], True
        else:
            kept.extend(child() for _ in range(n - len(kept)))
            self.children, self.owned = kept[:n], False

    def run(self, jobs: Sequence[Tuple[Any, Dict[str, Any], bytes, tuple]], bound: float) -> None:
        """Every job (kernel, kwargs, spec, key) settled; the first library fault (a child's death) raised."""
        queue = list(jobs)
        lock = threading.Lock()

        def serve(child) -> None:
            while True:
                with lock:
                    if not queue:
                        return
                    kernel, kwargs, spec, key = queue.pop(0)
                where = tempfile.mkdtemp(prefix="nbx_compile_")
                try:
                    CB.ask_and_settle(where, kernel, kwargs, spec, key, bound, child)
                except (CB.CompileUnbounded, CB.CompileRefused):
                    pass                          # settled: the screen reads it
                finally:
                    _read_peak(where)
                    shutil.rmtree(where, ignore_errors=True)

        with ThreadPoolExecutor(len(self.children)) as ex:
            for f in [ex.submit(serve, c) for c in self.children]:
                f.result()                        # a child's death is raised here

    def close(self) -> None:
        """Close the children the pool made for itself; the run's kept ones stay until their idle bound."""
        if self.owned:
            for c in self.children:
                getattr(c, "close", lambda: None)()


def _read_peak(where: str) -> None:
    """Keep the largest compile child's peak a job reported (the first one sizes the width)."""
    global _PEAK
    path = os.path.join(where, CB.PEAK)
    if os.path.exists(path):
        peak = int(open(path).read().strip() or 0)
        _PEAK = max(_PEAK or 0, peak)


def compile_target() -> Tuple[str, Any, int]:
    """The compile target handed to a child (it sees no device): the profile's, as (backend, arch, warp size)."""
    from nbxtensor.backend.launcher import target
    t = target()
    return t.backend, t.arch, int(t.warp_size)


def child():
    """The run's first compile child (made at the first ask, kept to its idle bound): what one bounded compile asks."""
    if not _CHILDREN:
        _CHILDREN.append(_CompileChild())
    return _CHILDREN[0]


def settle(kernel, args: tuple, kwargs_list: Sequence[Dict[str, Any]], child: Callable[[], Any] = _CompileChild) -> int:
    """Every candidate (`kwargs_list`, one per candidate) of `kernel` at these arguments compiled and settled, N at a
    time; answers N (1 = nothing done here: the serial path asks each candidate itself)."""
    if not kwargs_list or cores() <= 1:
        return 1                                  # one core or no candidates: the serial path as it is
    kernel_jit = kernel
    while not hasattr(kernel_jit, "params") and hasattr(kernel_jit, "values") and hasattr(kernel_jit, "fn"):
        kernel_jit = kernel_jit.fn
    if not hasattr(kernel_jit, "params"):
        # no Triton kernel (a host stand-in): nothing to compile here, so no bound is read; each candidate's own ask
        # (`precompile`) passes a stand-in that says it compiles nothing and refuses any other, in the serial order
        return 1
    bound = CB.bound_s()
    if bound is None or not CB._named(kernel_jit):
        return 1                      # nothing bounded here: each candidate's own ask decides (the serial path)
    jobs = []
    for kw in kwargs_list:
        k, kw = CB.through_heuristics(kernel, args, kw)
        spec, key = CB.spec_of(k, args, kw)
        if CB.settled(key) is None:
            jobs.append((k, kw, spec, key))
    if len(jobs) < 2:
        return 1
    kept = _CHILDREN if child is _CompileChild else None
    if _PEAK is None:                             # the run's first compile, alone: its child's peak sizes the width
        first = _Pool(1, child, kept)
        try:
            first.run(jobs[:1], bound)
        finally:
            first.close()
        jobs = jobs[1:]
    n = width(len(jobs))
    _say_width(n)
    if n <= 1:
        return 1
    pool = _Pool(n, child, kept)
    try:
        pool.run(jobs, bound)
    finally:
        pool.close()
    return n
