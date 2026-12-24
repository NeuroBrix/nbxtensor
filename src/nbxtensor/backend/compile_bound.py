"""A sweep candidate is compiled under a bound: a candidate whose compile does not end within it is EXCLUDED and
recorded with its text, never a hang of the user's run (project lead 23/11/2026).

The Volta V100, base def527d: `moe_route_kernel`'s softmax-topk key at T=2 fp32 never returned from Triton's
make_llir for three of its twelve candidates (BLOCK_H 64 at 2 warps, 128 at 2 and 4); the compile time doubled with
each doubling of BLOCK_H / warps (4.2 s at 2, 4.6-5.1 at 4, 6.9-7.3 at 8, 13.9-14.7 at 16) and left the scale at 32
and 64 - the lanes each thread carries, the quantity of the PixArt-XL fault the same day (4096 lanes over 2 warps).
Triton's compile runs in-process and cannot be interrupted, so each candidate is compiled FIRST in the run's proof
worker (`ops/ew_proof_child`, one process for a burst of jobs, gone after its idle bound or a kill): the worker writes
Triton's on-disk cache, the parent's own compile is then a cache hit; a worker that does not answer within the bound is
killed and the candidate excluded.

The bound is the device file's `autotune.compile_bound_s` (a value of the device file, never chosen here), stated in
every device file (C20); a file that states none is refused by name; `null` is a class's explicit "unbounded".

Three answers, never confused (C16, the reference GPU host leg of 23/11: every "did not end within 120 s" of moe_route_kernel was a
worker that died at once on an AttributeError, read as a timeout): a compile that ENDS is a cache hit for the parent;
one that does not end within the bound is EXCLUDED (`CompileUnbounded`); a candidate Triton's compiler REFUSES (its own
error, e.g. out of resources) is reported as the in-process compile reports it (`CompileRefused`, counted as a
candidate that could not run); a worker that DIES on anything else is an ERROR of this library, raised with the
worker's own text (`CompileWorkerDied`), never an exclusion.

The compile runs in a compile child of the run (`compile_pool`): a process that sees NO device and binds the
profile's compile target, so a full card never refuses it (before, the run's proof worker compiled, and on a nearly
full card its context was refused: the V100-32GB certify run of 2026-12-04). Every first compile of a specialisation
goes through it (`launcher.prepare`), a sweep candidate's as a kernel's first launch; a process that is itself a worker
never asks another (`IN_WORKER`).
"""
from __future__ import annotations

import logging
import os
import pickle
import shutil
import sys
import tempfile
from typing import Any, Dict, Optional, Tuple

__all__ = [
    "CompileUnbounded", "CompileRefused", "CompileTargetUnknown", "CompileWorkerDied", "IN_WORKER",
    "CompileBoundUndeclared", "peak_rss_bytes", "bound_s", "jit_of_or_none", "candidate_text",
    "through_heuristics", "precompile", "spec_of", "settled", "ask_and_settle", "compile_worker", "jit_of", "PEAK",
    "COMPILE_CHILD", "CompileChildOpenedADevice", "compile_in_worker",
]

_log = logging.getLogger(__name__)


class CompileUnbounded(RuntimeError):
    """A candidate whose compile did not end within the profile's bound: excluded, with its text."""


class CompileRefused(RuntimeError):
    """A candidate Triton's compiler refused in the worker (its own error, e.g. out of resources): the candidate
    cannot run, as an in-process compile that raises."""


class CompileTargetUnknown(TypeError):
    """What a sweep handed to be compiled holds no Triton kernel, even past its `triton.heuristics` wrappers, and does
    not declare `compiles_nothing` (a host stand-in's own word): a fault of this library, refused by the object's type,
    never a candidate left to compile in-process with no bound."""


class CompileWorkerDied(RuntimeError):
    """The worker died on the compile for a reason that is not the candidate's (a fault of this library): raised with
    the worker's text, never read as an exclusion."""


#: the file the worker writes when Triton's compiler refuses the candidate
_REFUSED = "refused.txt"

#: True in a process that is itself a worker (a compile child, a proof child): its launches never ask another
IN_WORKER = False


_SAID = [False]


class CompileBoundUndeclared(RuntimeError):
    """The device file in force states no `autotune.compile_bound_s`: a missing value is added at its source, never
    read as "no bound"."""


def peak_rss_bytes() -> int:
    """The process's peak resident memory in bytes: `getrusage` on Unix (bytes on macOS, KiB on Linux, getrusage(2)),
    the working-set peak of `GetProcessMemoryInfo` on Windows, which has no `resource` module."""
    if sys.platform == "win32":
        import ctypes
        from ctypes import wintypes

        class _Counters(ctypes.Structure):
            _fields_ = [("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD),
                        ("PeakWorkingSetSize", ctypes.c_size_t), ("WorkingSetSize", ctypes.c_size_t),
                        ("QuotaPeakPagedPoolUsage", ctypes.c_size_t), ("QuotaPagedPoolUsage", ctypes.c_size_t),
                        ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t), ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                        ("PagefileUsage", ctypes.c_size_t), ("PeakPagefileUsage", ctypes.c_size_t)]

        counters = _Counters()
        counters.cb = ctypes.sizeof(_Counters)
        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel32.GetCurrentProcess.restype = wintypes.HANDLE
        # The export is K32GetProcessMemoryInfo in kernel32 (GetProcessMemoryInfo lives in psapi.dll)
        kernel32.K32GetProcessMemoryInfo.argtypes = [wintypes.HANDLE, ctypes.POINTER(_Counters), wintypes.DWORD]
        kernel32.K32GetProcessMemoryInfo.restype = wintypes.BOOL
        if not kernel32.K32GetProcessMemoryInfo(kernel32.GetCurrentProcess(), ctypes.byref(counters), counters.cb):
            raise ctypes.WinError(ctypes.get_last_error())
        return int(counters.PeakWorkingSetSize)
    import resource
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return int(peak if sys.platform == "darwin" else peak * 1024)


def bound_s() -> Optional[float]:
    """The device file's compile bound in seconds. Every device file states it at its source (C20, review 1278-2 and
    C12-2); an explicit `compile_bound_s: null` is a class's own statement that it compiles in-process, unbounded
    (said once). A file that states nothing, or no file in force, is refused by name; a read error is raised as it is,
    never read as "no bound" (qa C12-1)."""
    from nbxtensor._impl.ops._configs import active_vendor_profile
    autotune = active_vendor_profile().get("autotune")
    if not isinstance(autotune, dict) or "compile_bound_s" not in autotune:
        raise CompileBoundUndeclared(
            "ZERO FALLBACK: the device file in force states no autotune.compile_bound_s (backend/devices/<vendor>/"
            "<class>.yml): a sweep candidate's compile bound is a value of the device file, added at its source")
    value = autotune["compile_bound_s"]
    if value is None and not _SAID[0]:
        _SAID[0] = True
        print("[autotune] this device file declares compile_bound_s: null: sweep candidates compile in-process, "
              "unbounded", file=sys.stderr)
    return float(value) if value is not None else None


def _describe(value: Any) -> Tuple[str, Any]:
    """An argument as the worker rebuilds it for a compile: a pointer by its dtype and 16-byte alignment (what the
    binary is specialised on), anything else as it is."""
    if hasattr(value, "data_ptr") and hasattr(value, "dtype"):
        return ("ptr", (value.dtype, int(value.data_ptr()) % 16 == 0))
    return ("val", value)


def _launch_only(kernel) -> set:
    """The keywords a launch takes and a compile does not: the keyword-only parameters of the kernel's own `run`
    (`grid`, `warmup` in Triton 3.x - an autotuner's launch hands them on), read from its signature, never listed
    here; a compile handed `grid` refuses it ("Keyword argument grid was specified but unrecognised", the reference Apple Silicon host 23/11,
    the second fault the dead worker of C16 had hidden)."""
    try:
        cached = kernel.__dict__.get("_nbx_launch_only")
        if cached is not None:
            return cached
    except AttributeError:
        pass
    import inspect
    run = getattr(type(kernel), "run", None)
    if run is None:                         # a stand-in that launches nothing: it takes no launch keyword either
        result = set()
    else:
        result = {n for n, p in inspect.signature(run).parameters.items() if p.kind is p.KEYWORD_ONLY}
    try:
        kernel.__dict__["_nbx_launch_only"] = result
    except AttributeError:
        pass
    return result


_UNNAMED_SAID: set = set()


def _named(kernel) -> bool:
    """Whether the worker can find `kernel` by its module and name, as `compile_in_worker` will: the module importable
    (never `__main__`, which is another program in the worker) and its attribute of that name holding this very
    function. A kernel written outside a module (a test's inline kernel renamed into `nbxtensor.tests`) cannot be
    handed to a worker: it is compiled in-process, unbounded, said once by name - never a worker sent to die on a
    module it cannot import (C16)."""
    try:
        cached = kernel.__dict__.get("_nbx_named")
        if cached is not None:
            return cached
    except AttributeError:
        pass
    import importlib.util
    module = kernel.fn.__module__
    try:
        found = module != "__main__" and importlib.util.find_spec(module) is not None
    except (ImportError, ValueError):
        found = False
    named = found and jit_of_or_none(getattr(sys.modules.get(module), kernel.__name__, None)) is kernel
    if not named and kernel.__name__ not in _UNNAMED_SAID:
        _UNNAMED_SAID.add(kernel.__name__)
        print(f"[autotune] {kernel.__name__}: its module {module!r} does not name it for a worker: its candidates "
              f"compile in-process, unbounded", file=sys.stderr)
    try:
        kernel.__dict__["_nbx_named"] = named
    except AttributeError:
        pass
    return named


def jit_of_or_none(obj):
    """`jit_of(obj)`, or None when `obj` holds no @triton.jit function."""
    try:
        return jit_of(obj) if obj is not None else None
    except TypeError:
        return None


def candidate_text(kernel, kwargs: Dict[str, Any]) -> str:
    """The candidate a line names: the kernel's constexpr settings and the launch options, as `name=value` (the
    pointers, sizes and strides left out: they are the launch's, not the candidate's)."""
    constexprs = {p.name for p in getattr(kernel, "params", ()) if getattr(p, "is_constexpr", False)}
    shown = [f"{k}={v}" for k, v in kwargs.items() if k in constexprs or k in ("num_warps", "num_stages", "num_ctas")]
    return " ".join(shown) or "(no setting)"


def through_heuristics(kernel, args: tuple, kwargs: Dict[str, Any]) -> Tuple[Any, Dict[str, Any]]:
    """The function a launch of `kernel` compiles and the keywords it compiles with: each `triton.heuristics` wrapper on
    the way adds its constexprs exactly as its own `run` does (from the positional arguments by name and the keywords),
    then hands on to what it wraps. An autotuned kernel under `@triton.heuristics` reaches the screen as the wrapper:
    read as a stand-in, its candidates compiled in-process with no bound and nothing said (softmax, 2026-12-08)."""
    kwargs = dict(kwargs)
    while not hasattr(kernel, "params") and hasattr(kernel, "values") and hasattr(kernel, "fn"):
        for name, rule in kernel.values.items():
            kwargs[name] = rule({**dict(zip(kernel.arg_names, args)), **kwargs})
        kernel = kernel.fn
    return kernel, kwargs


def precompile(kernel, args: tuple, kwargs: Dict[str, Any]) -> None:
    """Compile `kernel` for this launch in the run's worker, under the profile's bound; raise CompileUnbounded when it
    does not end in time. A no-op where the profile declares no bound. A `triton.heuristics` wrapper is followed to
    the kernel it wraps, its constexprs added (`through_heuristics`)."""
    if IN_WORKER:
        return                              # a worker's own launches: the process is itself bounded by its asker
    kernel, kwargs = through_heuristics(kernel, args, kwargs)
    if not hasattr(kernel, "params") and getattr(kernel, "compiles_nothing", False):
        return                              # a host stand-in that SAYS it compiles nothing (a test's): nothing to bound
    if not hasattr(kernel, "params"):
        raise CompileTargetUnknown(
            f"a sweep candidate's compile was asked of a {type(kernel).__name__}, which holds no Triton kernel (not a "
            f"@triton.jit function, nor a triton.heuristics wrapper around one): it cannot be compiled under the bound")
    bound = bound_s()
    if bound is None or not _named(kernel):
        return
    where = tempfile.mkdtemp(prefix="nbx_compile_")
    try:
        _compile_in(where, kernel, args, kwargs, bound)
    finally:
        shutil.rmtree(where, ignore_errors=True)        # the spec directory is removed on success and on failure (C6-1)


def spec_of(kernel, args: tuple, kwargs: Dict[str, Any]) -> Tuple[bytes, tuple]:
    """The compile spec a worker rebuilds the launch from (pickled) and the key its outcome is settled under: an outcome
    holds for the on-disk cache the compile filled, nothing wider."""
    launch_only = _launch_only(kernel)
    spec = {"module": kernel.fn.__module__, "name": kernel.__name__, "args": [_describe(a) for a in args],
            "path": [p or os.getcwd() for p in sys.path],        # where this process finds the kernel's module
            "kwargs": {k: _describe(v) for k, v in kwargs.items() if k not in launch_only}}
    blob = pickle.dumps(spec)
    return blob, (blob, os.environ.get("TRITON_CACHE_DIR"))


def settled(key: tuple) -> Any:
    """What this process settled for the spec key (`spec_of`): True, the candidate's exclusion, or None (not asked)."""
    return _SETTLED.get(key)


def ask_and_settle(where, kernel, kwargs: Dict[str, Any], spec: bytes, key: tuple, bound: float, worker) -> None:
    """The spec written in `where`, `worker` asked under `bound`, the outcome settled under `key`; raises the
    candidate's exclusion (settled) or the worker's death (never settled: a fault of this library)."""
    with open(os.path.join(where, "compile.pkl"), "wb") as fh:      # read back only by the worker asked
        fh.write(spec)
    try:
        _ask_worker(where, kernel, kwargs, bound, worker)
    except (CompileUnbounded, CompileRefused) as exc:
        _SETTLED[key] = exc                 # the candidate's own outcome: never waited on twice
        raise
    _SETTLED[key] = True


def compile_worker():
    """The run's compile child every bounded compile asks (`compile_pool.child`): no device, the profile's target."""
    from nbxtensor.backend import compile_pool
    return compile_pool.child()


def _compile_in(where, kernel, args: tuple, kwargs: Dict[str, Any], bound: float) -> None:
    """`precompile`'s work inside its spec directory `where`: the spec written, the run's compile child asked, its
    answer read; a candidate already settled in this process (the screen's own pool, `compile_pool`, or an earlier ask)
    answers from the memo."""
    spec, blob = spec_of(kernel, args, kwargs)
    settled = _SETTLED.get(blob)
    if settled is not None:                 # this very compile was asked already in this process: its outcome again
        if isinstance(settled, BaseException):
            raise settled
        return
    ask_and_settle(where, kernel, kwargs, spec, blob, bound, compile_worker())


#: (compile spec, Triton cache directory) this process has already settled -> True (compiled) or the candidate's
#: exclusion: the screen and the timer ask the same candidate one after the other (`precompile` in both), and the
#: second asking must cost nothing.
_SETTLED: Dict[tuple, Any] = {}


def _ask_worker(where, kernel, kwargs: Dict[str, Any], bound: float, worker) -> None:
    """`worker` asked to compile the spec written in `where`, its answer read; raises the candidate's exclusion."""
    from nbxtensor._impl.ops import ew_proof_child
    job = {"mode": "compile", "where": where, "start": 0}
    code, text = worker.ask(job, timeout=bound)
    if code not in (0, ew_proof_child.TIMED_OUT):
        # A worker that died on this candidate is asked once more, on a fresh process (the pool starts one at the next
        # ask): a heap fault inside the compiler (a served first restore died on "double free or corruption", signal
        # 6, in one of dozens of candidates that compiled alone at once, 2026-12-13) is not a property of the
        # candidate. The first death is said; a second is the candidate's own and raises below, never an exclusion.
        _log.warning("%s %s: the compile worker died (exit %s: %s); asking a fresh one once more: %s", kernel.__name__,
                     candidate_text(kernel, kwargs), code, ew_proof_child.exit_meaning(code), text.strip()[-300:])
        code, text = worker.ask(job, timeout=bound)
    if code == ew_proof_child.TIMED_OUT:
        raise CompileUnbounded(f"{kernel.__name__} {candidate_text(kernel, kwargs)}: the candidate's compile did not end "
                               f"within {bound:g} s (autotune.compile_bound_s) - excluded")
    if code != 0:
        said = text.strip()[-1500:] or "the worker wrote nothing on its stderr for this job"
        raise CompileWorkerDied(f"{kernel.__name__} {candidate_text(kernel, kwargs)}: the compile worker died (exit "
                                f"{code}: {ew_proof_child.exit_meaning(code)}) - not a timeout, not an "
                                f"exclusion: {said}")
    refused = os.path.join(where, _REFUSED)
    if os.path.exists(refused):
        raise CompileRefused(f"{kernel.__name__} {candidate_text(kernel, kwargs)}: Triton's compiler refused the "
                             f"candidate: {open(refused).read()}")


def jit_of(obj):
    """The `@triton.jit` function a module-level name holds: itself, or the one an autotuner or heuristics wrapper
    holds as `.fn`, followed to the end (`moe_route_kernel` is an `Autotuner` around it). Refused by name when there is
    none: the worker then dies with that text, an error, never an exclusion."""
    seen = obj
    while not hasattr(obj, "params"):
        if not hasattr(obj, "fn"):
            raise TypeError(f"compile_bound: {seen!r} holds no @triton.jit function (no .params, no .fn)")
        obj = obj.fn
    return obj


#: what a compile child (`compile_pool`) writes after its compile: its own peak resident bytes, for the pool's width
PEAK = "peak.txt"
#: the environment flag of a compile child: it sees no device, binds the target it is handed, and asserts it opened none
COMPILE_CHILD = "NBX_COMPILE_CHILD"


class CompileChildOpenedADevice(RuntimeError):
    """A compile child (no visible device) resolved a device driver: its compile asked the card, which it must never."""


def compile_in_worker(where: str, target=None) -> None:
    """The worker's side: rebuild the arguments (pointers at an address of the same alignment) and compile; a refusal
    by Triton's compiler (an exception of a `triton` module) is written for the parent, anything else kills the
    worker with its traceback. The compile only fills Triton's on-disk cache (`launcher.compile_only`): nothing is
    loaded, no device is seen (`COMPILE_CHILD`: resolving a driver is refused by name)."""
    import importlib
    from nbxtensor.backend import launcher
    from nbxtensor._impl.ops.ew_proof_child import _View
    if target is not None:
        from triton.backends.compiler import GPUTarget
        launcher.bind_target(GPUTarget(target[0], target[1], int(target[2])))
    spec = pickle.load(open(os.path.join(where, "compile.pkl"), "rb"))
    sys.path.extend(p for p in spec["path"] if p not in sys.path)   # a kernel beside the caller's own script is found
    kernel = jit_of(getattr(importlib.import_module(spec["module"]), spec["name"]))
    rebuild = lambda d: (_View(0x10000 if d[1][1] else 0x10004, d[1][0], (), (), 0)  # noqa: E731
                         if d[0] == "ptr" else d[1])
    try:
        launcher.compile_only(kernel, tuple(rebuild(d) for d in spec["args"]),
                              {k: rebuild(d) for k, d in spec["kwargs"].items()})
    except Exception as exc:
        if not type(exc).__module__.startswith("triton"):
            raise
        with open(os.path.join(where, _REFUSED), "w") as fh:
            fh.write(f"{type(exc).__name__}: {exc}"[:2000])
    if os.environ.get(COMPILE_CHILD):
        if launcher._DRIVER is not None:
            raise CompileChildOpenedADevice(
                f"{spec['name']}: the compile child resolved the {type(launcher._DRIVER).__name__}: a compile with its "
                f"target handed in must never ask the card")
        with open(os.path.join(where, PEAK), "w") as fh:
            fh.write(str(peak_rss_bytes()))
