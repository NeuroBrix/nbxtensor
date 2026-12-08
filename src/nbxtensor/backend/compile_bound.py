"""A sweep candidate is compiled under a bound: a candidate whose compile does not end within it is EXCLUDED and
recorded with its text, never a hang of the user's run (project lead 23/11/2026).

The Volta V100, base def527d: `moe_route_kernel`'s softmax-topk key at T=2 fp32 never returned from Triton's
make_llir for three of its twelve candidates (BLOCK_H 64 at 2 warps, 128 at 2 and 4); the compile time doubled with
each doubling of BLOCK_H / warps (4.2 s at 2, 4.6-5.1 at 4, 6.9-7.3 at 8, 13.9-14.7 at 16) and left the scale at 32
and 64 — the lanes each thread carries, the quantity of the PixArt-XL fault the same day (4096 lanes over 2 warps).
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

A fourth answer (the V100-32GB certify run of 2026-12-04): a worker the DEVICE refuses for lack of memory
(`CompileWorkerNoContext`). The worker compiles without loading (`launcher.compile_only`: Triton's compile writes its
on-disk cache and needs device attributes only, never a context), so a full card no longer reaches it through a
module load; a device call that still answers out of memory is written for the parent, never a death. The parent
then releases what it holds parked (`memory_pool.release_flow_memory`: the pool a finished key left behind), restarts
the worker and asks ONCE more; a second refusal is `CompileWorkerNoContext`, recoverable: the sweep records the
candidate as unable to compile for lack of device memory and goes on with the next candidate and the next key.
Before, the worker died on `cuDevicePrimaryCtxRetain failed (2: out of memory)` and every later key of the campaign,
the smallest included, failed the same way.
"""
from __future__ import annotations

import os
import pickle
import shutil
import sys
import tempfile
from typing import Any, Dict, Optional, Tuple


class CompileUnbounded(RuntimeError):
    """A candidate whose compile did not end within the profile's bound: excluded, with its text."""


class CompileRefused(RuntimeError):
    """A candidate Triton's compiler refused in the worker (its own error, e.g. out of resources): the candidate
    cannot run, as an in-process compile that raises."""


class CompileWorkerNoContext(RuntimeError):
    """The device refused the worker the memory its compile needs (a context, an out-of-memory status), even after the
    parent released what it held parked: the candidate cannot be compiled on this card now. Recoverable: the sweep
    records it and goes on; never read as a fault of the candidate nor of this library."""


class CompileTargetUnknown(TypeError):
    """What a sweep handed to be compiled holds no Triton kernel, even past its `triton.heuristics` wrappers, and does
    not declare `compiles_nothing` (a host stand-in's own word): a fault of this library, refused by the object's type,
    never a candidate left to compile in-process with no bound."""


class CompileWorkerDied(RuntimeError):
    """The worker died on the compile for a reason that is not the candidate's (a fault of this library): raised with
    the worker's text, never read as an exclusion."""


#: the file the worker writes when Triton's compiler refuses the candidate
_REFUSED = "refused.txt"

#: the file the worker writes when the device refuses it memory (`answer_no_context`)
_NO_CONTEXT = "no_context.txt"

#: the driver status of a refusal for lack of device memory (CUDA_ERROR_OUT_OF_MEMORY)
_OUT_OF_MEMORY = 2


def answer_no_context(where: str, text: str) -> None:
    """The worker's answer when the device refuses it memory: written for the parent, read as `CompileWorkerNoContext`."""
    with open(os.path.join(where, _NO_CONTEXT), "w") as fh:
        fh.write(text[:2000])


def _release_parked() -> None:
    """What this process holds parked given back to the driver before the worker is asked again: the pool a finished
    key left behind (`memory_pool.release_flow_memory`)."""
    from nbxtensor.memory.memory_pool import release_flow_memory
    release_flow_memory()


_SAID = [False]


class CompileBoundUndeclared(RuntimeError):
    """The device file in force states no `autotune.compile_bound_s`: a missing value is added at its source, never
    read as "no bound"."""


def bound_s() -> Optional[float]:
    """The device file's compile bound in seconds. Every device file states it at its source (C20, review 1278-2 and
    C12-2); an explicit `compile_bound_s: null` is a class's own statement that it compiles in-process, unbounded
    (said once). A file that states nothing, or no file in force, is refused by name; a read error is raised as it is,
    never read as "no bound" (qa C12-1)."""
    from nbxtensor.ops._configs import active_vendor_profile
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
        return ("ptr", (value.dtype, int(value.data_ptr()) % 16 == 0, tuple(int(d) for d in value.shape),
                        tuple(int(s) for s in value.stride()), int(value.element_size())))
    return ("val", value)


def _launch_only(kernel) -> set:
    """The keywords a launch takes and a compile does not: the keyword-only parameters of the kernel's own `run`
    (`grid`, `warmup` in Triton 3.x — an autotuner's launch hands them on), read from its signature, never listed
    here; a compile handed `grid` refuses it ("Keyword argument grid was specified but unrecognised", the reference Apple Silicon host 23/11,
    the second fault the dead worker of C16 had hidden)."""
    import inspect
    run = getattr(type(kernel), "run", None)
    if run is None:                         # a stand-in that launches nothing: it takes no launch keyword either
        return set()
    return {n for n, p in inspect.signature(run).parameters.items() if p.kind is p.KEYWORD_ONLY}


_UNNAMED_SAID: set = set()


def _named(kernel) -> bool:
    """Whether the worker can find `kernel` by its module and name, as `compile_in_worker` will: the module importable
    and its attribute of that name holding this very function. A kernel written outside a module (a test's inline
    kernel renamed into `nbxtensor.tests`) cannot be handed to a worker: it is compiled in-process, unbounded, said
    once by name — never a worker sent to die on a module it cannot import (C16)."""
    import importlib.util
    module = kernel.fn.__module__
    try:
        found = importlib.util.find_spec(module) is not None
    except (ImportError, ValueError):
        found = False
    named = found and jit_of_or_none(getattr(sys.modules.get(module), kernel.__name__, None)) is kernel
    if not named and kernel.__name__ not in _UNNAMED_SAID:
        _UNNAMED_SAID.add(kernel.__name__)
        print(f"[autotune] {kernel.__name__}: its module {module!r} does not name it for a worker: its candidates "
              f"compile in-process, unbounded", file=sys.stderr)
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
    from nbxtensor.ops import ew_proof_child
    where = tempfile.mkdtemp(prefix="nbx_compile_")
    try:
        _compile_in(where, kernel, args, kwargs, bound, ew_proof_child)
    finally:
        shutil.rmtree(where, ignore_errors=True)        # the spec directory is removed on success and on failure (C6-1)


def _compile_in(where, kernel, args: tuple, kwargs: Dict[str, Any], bound: float, ew_proof_child) -> None:
    """`precompile`'s work inside its spec directory `where`: the spec written, the worker asked, its answer read."""
    launch_only = _launch_only(kernel)
    spec = {"module": kernel.fn.__module__, "name": kernel.__name__, "args": [_describe(a) for a in args],
            "kwargs": {k: _describe(v) for k, v in kwargs.items() if k not in launch_only}}
    blob = pickle.dumps(spec)
    # an outcome holds for the on-disk cache the compile filled (the process's one worker writes there), nothing wider
    blob = (blob, os.environ.get("TRITON_CACHE_DIR"))
    settled = _SETTLED.get(blob)
    if settled is not None:                 # this very compile was asked already in this process: its outcome again
        if isinstance(settled, BaseException):
            raise settled
        return
    with open(os.path.join(where, "compile.pkl"), "wb") as fh:      # read back only by the worker this process starts
        fh.write(blob[0])
    try:
        _ask_worker(where, kernel, kwargs, bound, ew_proof_child)
    except (CompileUnbounded, CompileRefused) as exc:
        _SETTLED[blob] = exc                # the candidate's own outcome: never waited on twice
        raise
    _SETTLED[blob] = True


#: (compile spec, Triton cache directory) this process has already settled -> True (compiled) or the candidate's
#: exclusion: the screen and the timer ask the same candidate one after the other (`precompile` in both), and the
#: second asking must cost nothing.
_SETTLED: Dict[tuple, Any] = {}


def _ask_worker(where, kernel, kwargs: Dict[str, Any], bound: float, ew_proof_child) -> None:
    """The worker asked to compile the spec written in `where`, its answer read; raises the candidate's exclusion."""
    job = {"mode": "compile", "where": where, "start": 0}
    code, text = ew_proof_child._WORKER.ask(job, timeout=bound)
    no_context = os.path.join(where, _NO_CONTEXT)
    if code == 0 and os.path.exists(no_context):
        # the card is full: release what this process holds parked, a fresh worker, asked once more
        os.remove(no_context)
        _release_parked()
        reap = getattr(ew_proof_child._WORKER, "_reap", None)
        if reap is not None:
            reap()
        code, text = ew_proof_child._WORKER.ask(job, timeout=bound)
        if code == 0 and os.path.exists(no_context):
            raise CompileWorkerNoContext(
                f"{kernel.__name__} {candidate_text(kernel, kwargs)}: no device memory for the compile worker, even "
                f"after the pool was released ({open(no_context).read().strip()[-300:]}) — the candidate could not "
                f"be compiled on this card now")
    if code == ew_proof_child.TIMED_OUT:
        raise CompileUnbounded(f"{kernel.__name__} {candidate_text(kernel, kwargs)}: the candidate's compile did not end "
                               f"within {bound:g} s (autotune.compile_bound_s) — excluded")
    if code != 0:
        said = text.strip()[-1500:] or "the worker wrote nothing on its stderr for this job"
        raise CompileWorkerDied(f"{kernel.__name__} {candidate_text(kernel, kwargs)}: the compile worker died (exit "
                                f"{code}: {ew_proof_child.exit_meaning(code)}) — not a timeout, not an "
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


def compile_in_worker(where: str) -> None:
    """The worker's side: rebuild the arguments (pointers at an address of the same alignment) and compile; a refusal
    by Triton's compiler (an exception of a `triton` module) is written for the parent, anything else kills the
    worker with its traceback. The compile only fills Triton's on-disk cache (`launcher.compile_only`): nothing is
    loaded, no context is opened; a device call that answers out of memory is written for the parent
    (`answer_no_context`), never a death."""
    import importlib
    from nbxtensor.backend import launcher
    from nbxtensor.backend.faults import DeviceStatusError
    from nbxtensor.ops.ew_proof_child import _View
    spec = pickle.load(open(os.path.join(where, "compile.pkl"), "rb"))
    kernel = jit_of(getattr(importlib.import_module(spec["module"]), spec["name"]))
    rebuild = lambda d: (_View(0x10000 if d[1][1] else 0x10004, d[1][0], d[1][2], d[1][3], d[1][4])  # noqa: E731
                         if d[0] == "ptr" else d[1])
    try:
        launcher.compile_only(kernel, tuple(rebuild(d) for d in spec["args"]),
                              {k: rebuild(d) for k, d in spec["kwargs"].items()})
    except DeviceStatusError as exc:
        if exc.status != _OUT_OF_MEMORY:
            raise
        answer_no_context(where, str(exc))
    except Exception as exc:
        if not type(exc).__module__.startswith("triton"):
            raise
        with open(os.path.join(where, _REFUSED), "w") as fh:
            fh.write(f"{type(exc).__name__}: {exc}"[:2000])
