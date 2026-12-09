"""The CPU uses every core it is given (host work left on one core idled the rest of the machine): one thread pool, and a loop that cuts a large array
into contiguous pieces run in parallel, on the model of ggml.

numpy's element-wise ops, reductions and conversions run on one core; their inner loops release the GIL. So an op over
a large array is cut into contiguous pieces, each piece run by a pool thread with the same numpy call on its slice:
the pieces run on as many cores as the pool holds. Under a size threshold the threads cost more than they save, and
the op runs inline; the threshold is MEASURED (inline against split, on this machine, per kind of work), never written
by hand.

- `threads()`: the pool's size. Default: what this library measures of the machine — on Apple silicon its performance
  cores (`hw.perflevel0.physicalcpu`: an efficiency core in a parallel region holds every other thread at its barrier),
  else the physical cores the process may run on (Linux: its CPU affinity and `/sys` topology; macOS:
  `hw.physicalcpu`). An application sets its own (`set_threads`), e.g. from its hardware profile.
- `parallel_for(n, run, kind)`: `run(start, stop)` over contiguous pieces of `[0, n)`, inline under the measured
  threshold of `kind`; returns the pieces' results in order.
- the threshold search is bounded by the call that asks it: it probes only sizes up to the call's `n` (its memory is
  that of work the caller already holds); where no such size splits faster, the call runs inline and a later, larger
  call resumes from the next size. `set_probe_seconds(s)` caps the whole search of a kind with the time the
  application gives (e.g. from its hardware profile; none given, no time cap). A threshold
  measured here is handed once to `on_measured(fn)`, for the application to keep and give back with
  `set_split_threshold` in its next process; the library writes nothing.
- the BLAS numpy calls: as many threads as the pool outside it, one per piece inside `parallel_for` — no
  oversubscription (`backend.cpu.blas`).
- `numa_nodes()`: the NUMA nodes and their CPUs (Linux `/sys/devices/system/node`), `{}` where the machine has none to
  report.
"""
from __future__ import annotations

import concurrent.futures
import logging
import os
import platform
import subprocess
import threading
import time
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

__all__ = ["threads", "set_threads", "measured_threads", "numa_nodes", "pieces", "parallel_for",
           "split_threshold", "set_split_threshold", "set_probe_seconds", "on_measured"]

_LOCK = threading.Lock()
_STATE: Dict[str, object] = {}          # "threads": int set by an application; "pool": the executor; "pool_size"
_THRESHOLDS: Dict[str, int] = {}        # kind -> elements under which the work runs inline
_INLINE_UP_TO: Dict[str, int] = {}      # kind -> the largest size probed where splitting did not win (a lower bound)
_PROBE_SPENT: Dict[str, float] = {}     # kind -> seconds its search has taken so far
_SEARCH: Dict[str, object] = {"seconds": None, "observer": None}   # set by the application
_FIRST_PROBE = 1 << 12


def _sysctl_int(name: str) -> Optional[int]:
    r = subprocess.run(["sysctl", "-n", name], capture_output=True, text=True)
    out = r.stdout.strip()
    return int(out) if r.returncode == 0 and out.isdigit() else None


def _linux_physical_cores() -> Optional[int]:
    allowed = os.sched_getaffinity(0)
    cores = set()
    for cpu in allowed:
        topo = Path(f"/sys/devices/system/cpu/cpu{cpu}/topology")
        try:
            cores.add((int((topo / "physical_package_id").read_text()), int((topo / "core_id").read_text())))
        except (OSError, ValueError):
            return None
    return len(cores) or None


def _windows_physical_cores() -> Optional[int]:
    """Count physical processor cores via Win32 GetLogicalProcessorInformationEx(RelationProcessorCore)."""
    import ctypes
    from ctypes import wintypes

    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    buf_len = wintypes.DWORD(0)
    # RelationProcessorCore == 0; first call gets required buffer size (ERROR_INSUFFICIENT_BUFFER = 122).
    kernel32.GetLogicalProcessorInformationEx(0, None, ctypes.byref(buf_len))
    if buf_len.value == 0:
        return None
    buf = (ctypes.c_ubyte * buf_len.value)()
    if not kernel32.GetLogicalProcessorInformationEx(0, ctypes.byref(buf), ctypes.byref(buf_len)):
        return None
    raw = bytes(buf[: buf_len.value])
    cores = 0
    off = 0
    while off + 8 <= len(raw):
        rel = int.from_bytes(raw[off : off + 4], "little")
        sz = int.from_bytes(raw[off + 4 : off + 8], "little")
        if sz < 8 or off + sz > len(raw):
            break
        if rel == 0:
            cores += 1
        off += sz
    return cores or None


def measured_threads() -> int:
    """The compute cores this machine gives this process, as the library reads them (see the module's docstring).
    Refused by name where no reading exists: the count is never guessed."""
    system = platform.system()
    if system == "Darwin":
        n = _sysctl_int("hw.perflevel0.physicalcpu") or _sysctl_int("hw.physicalcpu")
    elif system == "Linux":
        n = _linux_physical_cores()
    elif system == "Windows":
        n = _windows_physical_cores()
    else:
        n = None
    if not n:
        raise RuntimeError(f"ZERO FALLBACK: nbxtensor reads no physical core count on {system!r}; set the pool's size "
                           f"(nbxtensor.backend.cpu.pool.set_threads)")
    return int(n)


def numa_nodes() -> Dict[int, Tuple[int, ...]]:
    """{node: CPUs} from Linux's `/sys/devices/system/node`; `{}` where the machine reports none."""
    root = Path("/sys/devices/system/node")
    nodes: Dict[int, Tuple[int, ...]] = {}
    for d in sorted(root.glob("node[0-9]*")) if root.is_dir() else ():
        cpus: List[int] = []
        for part in (d / "cpulist").read_text().strip().split(","):
            if part:
                lo, _, hi = part.partition("-")
                cpus.extend(range(int(lo), int(hi or lo) + 1))
        nodes[int(d.name[4:])] = tuple(cpus)
    return nodes


def threads() -> int:
    """The pool's size: the application's (`set_threads`), else the library's measurement of the machine."""
    n = _STATE.get("threads")
    return int(n) if n is not None else measured_threads()


def set_threads(n: Optional[int]) -> None:
    """Set the pool's size (an int >= 1); `None` restores the library's measurement. The running pool is replaced."""
    if n is not None and (not isinstance(n, int) or n < 1):
        raise ValueError(f"set_threads: {n!r} — a pool holds one thread or more")
    with _LOCK:
        if n is None:
            _STATE.pop("threads", None)
        else:
            _STATE["threads"] = n
        pool = _STATE.pop("pool", None)
        _STATE.pop("pool_size", None)
    if pool is not None:
        pool.shutdown(wait=True)
    from nbxtensor.backend.cpu.blas import blas, set_blas_threads
    if blas()[0] == "openblas":                       # the process's BLAS count follows the pool's size
        set_blas_threads(threads())


def _pool(size: int) -> concurrent.futures.ThreadPoolExecutor:
    with _LOCK:
        if _STATE.get("pool_size") != size:
            old = _STATE.pop("pool", None)
            if old is not None:
                old.shutdown(wait=False)
            _STATE["pool"] = concurrent.futures.ThreadPoolExecutor(max_workers=size, thread_name_prefix="nbx-cpu",
                                                                   initializer=_one_blas_thread_here)
            _STATE["pool_size"] = size
        return _STATE["pool"]


def _one_blas_thread_here() -> None:
    """A pool thread runs its BLAS single-threaded (Accelerate's setting is per thread; OpenBLAS's count is the
    process's and is lowered by `parallel_for` itself)."""
    from nbxtensor.backend.cpu.blas import blas, set_blas_threads
    if blas()[0] == "accelerate":
        set_blas_threads(1)


def pieces(n: int, parts: int) -> List[Tuple[int, int]]:
    """`[0, n)` cut into at most `parts` contiguous, non-empty pieces of sizes differing by one at most, in order."""
    if n < 0 or parts < 1:
        raise ValueError(f"pieces: n={n}, parts={parts}")
    parts = min(parts, n) or 1
    base, extra = divmod(n, parts)
    out, start = [], 0
    for i in range(parts):
        stop = start + base + (1 if i < extra else 0)
        if stop > start:
            out.append((start, stop))
        start = stop
    return out


def split_threshold(kind: str, probe: Optional[Callable[[int], Callable[[int, int], object]]] = None, *,
                    up_to: Optional[int] = None) -> int:
    """Elements of work of `kind` under which a split costs more than it saves: set (`set_split_threshold`), else
    MEASURED with `probe(n)` (which builds the work on `n` elements: a callable of (start, stop)) by timing inline
    against split at growing sizes, never above `up_to` (the asking call's size, required for a search) nor past the
    seconds the application gave (`set_probe_seconds`). Where no size up to `up_to` splits faster, `up_to + 1` (the
    call runs inline) and the search resumes above it on a larger call. A kind never set nor probed is refused by
    name, a search with no bound too."""
    if kind in _THRESHOLDS:
        return _THRESHOLDS[kind]
    if probe is None:
        raise KeyError(f"split_threshold: kind {kind!r} has no threshold set and no probe to measure it")
    if up_to is None:
        raise ValueError(f"split_threshold: the search of kind {kind!r} is bounded by the call that asks it: pass up_to")
    size = threads()
    n = max(_FIRST_PROBE, 2 * _INLINE_UP_TO.get(kind, 0))
    cap = _SEARCH["seconds"]
    while n <= up_to:
        if cap is not None and _PROBE_SPENT.get(kind, 0.0) >= cap:
            return _settle(kind, n, f"its search reached the {cap} s the application gave")
        t0 = time.perf_counter()
        run = probe(n)
        inline = _best_of(lambda: run(0, n))
        split = _best_of(lambda: [f.result() for f in [_pool(size).submit(run, a, b) for a, b in pieces(n, size)]])
        del run
        _PROBE_SPENT[kind] = _PROBE_SPENT.get(kind, 0.0) + time.perf_counter() - t0
        if split < inline:
            return _settle(kind, n, None)
        _INLINE_UP_TO[kind] = n
        n <<= 1
    return up_to + 1               # no size up to the call split faster: this call runs inline


def _settle(kind: str, n: int, why: Optional[str]) -> int:
    """`n` becomes `kind`'s threshold, handed once to the application's observer; `why` said once if the search was
    stopped rather than concluded."""
    _THRESHOLDS[kind] = n
    if why is not None:
        logging.getLogger(__name__).info("cpu pool: kind %r splits from %d elements: %s", kind, n, why)
    observer = _SEARCH["observer"]
    if observer is not None:
        observer(kind, n)
    return n


def set_probe_seconds(seconds: Optional[float]) -> None:
    """The seconds the threshold search of each kind may take (the application's, e.g. from its hardware profile),
    or `None` for no time cap (the search is then bounded by the asking call alone)."""
    if seconds is not None and (isinstance(seconds, bool) or not isinstance(seconds, (int, float)) or seconds <= 0):
        raise ValueError(f"set_probe_seconds: {seconds!r} (a positive number of seconds, or None)")
    _SEARCH["seconds"] = None if seconds is None else float(seconds)


def on_measured(observer: Optional[Callable[[str, int], object]]) -> None:
    """`observer(kind, n)` is called once per kind whose threshold this process settles (measured, or stopped at the
    time given); `None` removes it. One observer."""
    if observer is not None and not callable(observer):
        raise ValueError(f"on_measured: {observer!r} is not callable")
    _SEARCH["observer"] = observer


def _best_of(fn, repeat: int = 5) -> float:
    best = float("inf")
    for _ in range(repeat):
        t = time.perf_counter()
        fn()
        best = min(best, time.perf_counter() - t)
    return best


def set_split_threshold(kind: str, n: Optional[int]) -> None:
    """Set (or with `None` forget, to measure again from the start) the threshold of `kind`."""
    if n is None:
        _THRESHOLDS.pop(kind, None)
        _INLINE_UP_TO.pop(kind, None)
        _PROBE_SPENT.pop(kind, None)
    elif not isinstance(n, int) or n < 1:
        raise ValueError(f"set_split_threshold: {n!r}")
    else:
        _THRESHOLDS[kind] = n


def parallel_for(n: int, run: Callable[[int, int], object], kind: str,
                 probe: Optional[Callable[[int], Callable[[int, int], object]]] = None) -> Sequence[object]:
    """`run(start, stop)` over contiguous pieces of `[0, n)`: inline (one piece) under `kind`'s threshold or on a pool
    of one thread, else one piece per pool thread. The pieces' results, in order."""
    size = threads()
    if size == 1 or n < split_threshold(kind, probe, up_to=n):
        return [run(0, n)]
    from nbxtensor.backend.cpu.blas import blas, set_blas_threads
    process_wide = blas()[0] == "openblas"           # a count for the whole process: 1 while the pieces run
    if process_wide:
        set_blas_threads(1)
    try:
        futures = [_pool(size).submit(run, a, b) for a, b in pieces(n, size)]
        return [f.result() for f in futures]
    finally:
        if process_wide:
            set_blas_threads(size)
