"""A backend refusal for one candidate config costs that config, not the run.

Triton's autotuner already has this semantics: `_bench` catches
`OutOfResources`, `CompileTimeAssertionFailure` and `PTXASError`, scores that
config `inf`, and carries on. A backend refusal says the same thing -- this
config cannot be compiled here -- but a backend's refusal type descends from
`RuntimeError` rather than `TritonError`, so nothing catches it and it ends
the run.

This module names NO backend and NO vendor: it asks the Metal seam
(`triton.metal_backend`) whether an exception is a backend refusal. The seam is
the only place an implementation is named, because this file is shared -- the
CUDA rack runs it too, where the answer is simply False.

Measured 2026-09-12: hat-s-x4 and real-esrgan-x2 both died inside the sweep on

    Refusing a tt.dot with tile dim 128 (> 64) on the generic per-thread path

while `conv2d_forward_kernel` declares eighteen configs of which eleven have
every dimension at 64 or below. Eleven servable choices, and the run died on
the first of the seven that refuse.

The refusal itself is right and stays: that path is validated only to 64 and
says so. What this changes is where it lands.

Two rules, and the second is what keeps an exclusion from becoming a silent
narrowing:

  * only a REFUSAL is excluded. An out-of-memory, a kernel bug, a driver
    fault must end the run exactly as before -- scoring those `inf` would turn
    every failure into a shape that is merely slower.
  * the exclusion is SAID, once per reason. A tuner that quietly drops configs
    leaves a shape slow for a cause nobody can find.
"""
from __future__ import annotations

from typing import Callable, Dict, Iterable, List
import logging
import sys
import weakref

__all__ = ["reset_announcements", "exclude_refused_configs", "all_refused", "begin_sweep",
           "note_sweep_swap_baseline", "sweep_grew_the_swap", "mark_sweep_unmeasured", "current_budget_ms",
           "note_candidate_time", "exclude_slow_candidates", "config_footprint_fits", "exclude_over_footprint",
           "install"]
_log = logging.getLogger(__name__)

#: Reasons already announced this process, so a sweep of eighteen configs
#: prints one line rather than eighteen identical ones.
_ANNOUNCED: set = set()

_INF: List[float] = [float("inf"), float("inf"), float("inf")]


def reset_announcements() -> None:
    """Forget what has been said. For tests, which must not depend on order.

    The "once per process" above is deliberate product behaviour and stays;
    without a reset it also makes the behaviour order-dependent, so the second
    test to use a reason sees nothing and cannot tell that from a bug.
    """
    _ANNOUNCED.clear()


def _is_backend_refusal(exc: BaseException) -> bool:
    """Is this the backend saying it cannot compile this config correctly?

    Asked by class, not by message: matching on the text would make every
    reworded refusal a run-ending error again, silently.

    This SHARED module names NO backend vendor: it asks the Metal seam
    (`triton.metal_backend.is_backend_refusal`), which knows the selectable
    backends (the bledden fork, triton-ext). On a machine with no Metal backend
    - the reference GPU host on CUDA - the seam returns False, exactly as this did when it
    imported one vendor by name. One seam decides which backend runs; the engine
    does not branch to a vendor, here or anywhere else.
    """
    from nbxtensor.errors import LaunchTooWide
    if isinstance(exc, LaunchTooWide):          # the library's own refusal of a grid the dispatch would wrap
        return True
    try:
        from nbxtensor.backend.metal_backend import is_backend_refusal
    except Exception:                      # the seam is not importable here
        return False
    return is_backend_refusal(exc)


def _bounded_bench(original, tuner, args, config, kwargs):
    """Triton's own timing of one candidate, its compile first under the profile's bound in the run's worker
    (`compile_bound.precompile`, a cost of nothing when the screen compiled it): every path to the timer is bounded,
    not only the full screen's (a windowed or unscreened key, a shape whose screen was already run, handed its
    candidates to the timer, which compiled them in-process with no bound). A candidate whose compile did not end,
    that the compiler refused scores `inf`, said once by its text."""
    from nbxtensor.backend import compile_bound as CB
    try:
        CB.precompile(tuner.fn, args, {**kwargs, **(config.all_kwargs() if config is not None else {})})
    except (CB.CompileUnbounded, CB.CompileRefused) as exc:
        reason = str(exc).strip().splitlines()[0][:300]
        if reason not in _ANNOUNCED:
            _ANNOUNCED.add(reason)
            print(f"[AUTOTUNE_BENCH] excluded from the timing: {reason}", file=sys.stderr)
        if getattr(tuner, "_nbx_pruned", None) is not None:
            tuner._nbx_excluded.append(config)    # never launched: `_refuse_an_excluded_choice` reads it
        return list(_INF)
    return original(tuner, *args, config=config, **kwargs)


def _refuse_an_excluded_choice(tuner, config, timing) -> None:
    """Each timing of a sweep noted; once the last candidate the prune left is timed, Triton's own choice is replayed
    (`builtins.min` over the timings, in the prune's order) and when it lands on a candidate the bound excluded, the
    kernel is refused by name HERE, before Triton launches it and compiles it in-process with no bound: every candidate
    excluded (qa probe, 2026-12-08: both excluded, then BLOCK=32 launched anyway), or the rest scored `inf` for another
    reason and the tie falls on an excluded one."""
    from nbxtensor.backend import compile_bound as CB
    pruned = getattr(tuner, "_nbx_pruned", None)
    if pruned is None:
        return                                    # timed outside a run of the tuner (a harness's own call): no sweep
    tuner._nbx_timings.append((config, timing))
    if len(tuner._nbx_timings) < len(pruned):
        return
    timings = dict(tuner._nbx_timings)
    choice = min(timings, key=timings.get)
    if any(choice is e for e in tuner._nbx_excluded):
        raise CB.CompileUnbounded(
            f"{getattr(tuner.base_fn, '__name__', tuner)}: no candidate the timer can launch compiles within the bound "
            f"(autotune.compile_bound_s): {len(tuner._nbx_excluded)} of the {len(pruned)} were excluded and Triton's "
            f"choice over the timings falls on one of them, so none is launched")


def _bounded_prune(original, tuner, kwargs):
    """Triton's prune, and what it leaves noted for the sweep (`_refuse_an_excluded_choice`). When it leaves ONE config,
    Triton launches it with no timing, so with no `_bench` and no bounded compile: that one compiles under the bound
    here first, and a candidate that overruns or that the compiler refuses is
    refused by name, never launched."""
    from nbxtensor.backend import compile_bound as CB
    pruned = original(tuner, kwargs)
    tuner._nbx_pruned, tuner._nbx_excluded, tuner._nbx_timings = list(pruned), [], []
    if len(pruned) == 1:
        named = getattr(tuner, "nargs", None) or {}
        given = [n in named for n in tuner.arg_names]
        k = given.index(False) if False in given else len(given)
        if any(given[k:]):
            raise ValueError(f"{getattr(tuner.fn, '__name__', '?')}: the launch's arguments skip "
                             f"{tuner.arg_names[k]!r}, so they cannot be handed to the bounded compile by position")
        args = tuple(named[n] for n in tuner.arg_names[:k])
        CB.precompile(tuner.fn, args, {**kwargs, **pruned[0].all_kwargs()})
    return pruned


def exclude_refused_configs(bench: Callable, say: Callable[[str], None] | None = None):
    """Wrap a per-config benchmark so a refusal scores `inf` instead of raising."""
    def _say(line: str) -> None:
        if say is not None:
            say(line)
        else:
            _log.debug("%s", line)

    def _run(*args, **kwargs):
        try:
            return bench(*args, **kwargs)
        except BaseException as exc:
            if not _is_backend_refusal(exc):
                raise
            reason = str(exc).strip().splitlines()[0][:160]
            if reason not in _ANNOUNCED:
                _ANNOUNCED.add(reason)
                _say(f"[AUTOTUNE_REFUSED] a candidate config is not servable on "
                     f"this backend and was excluded from the sweep: {reason}")
            return list(_INF)
    return _run


def all_refused(timings: Dict) -> bool:
    """Did EVERY config score infinite?

    `min` over all-inf returns an arbitrary config, which then refuses at
    launch with a message about that one config -- hiding that every config
    refused. A caller that can ask this can say the true thing instead.
    """
    values: Iterable = timings.values() if hasattr(timings, "values") else timings
    values = list(values)
    if not values:
        return False
    return all(all(x == float("inf") for x in (v if isinstance(v, (list, tuple)) else [v]))
               for v in values)


# ── the per-candidate time budget ──────────────────────────────────────────
#
# A third species of candidate, measured 2026-09-12 on a bf16 matmul sweep at
# M=1500: neither refused nor wrong, but PATHOLOGICALLY SLOW -- one launch of
# 2.5 minutes, which the five-launch estimate multiplied past twelve. Neither
# the refusal exclusion above nor the oracle sees it; only a campaign-level
# timeout reaped it, killing the whole run without naming the candidate.
#
# The budget is DERIVED, never a constant:
#   * first candidate of a sweep: R0 x the fp64 oracle's own CPU time for the
#     key it just computed (the one number measured before any candidate) --
#     a GPU configuration slower than the CPU float64 of the same mathematics
#     is not a configuration;
#   * later candidates: R x the fastest single-launch time completed so far
#     in the same sweep (the winner sets the scale).
#
# The ratios themselves come from measurement, and until they are measured
# they are None and the watchdog is DISARMED -- it must never guess. When the
# measurement lands, its numbers are written beside the values.
_BUDGET_RATIOS = {"first_vs_oracle_cpu": None, "later_vs_best": None}

#: The most recent oracle CPU time, in ms. The screen computes the oracle for
#: a key immediately before Triton benches that key's candidates, and sweeps
#: are serialised in-process, so "most recent" IS this sweep's key. That
#: serialisation is an assumption this module states rather than hides; a
#: parallel sweep would need the key joined explicitly.
_SWEEP: dict = {"best_ms": None, "budget_ms": None, "tuner": None, "token": None}


def _key_for_cache(at, args, kwargs):
    """The key exactly as `Autotuner.run` files it in `at.cache`, so the
    unmeasured mark lands on the same identity `capture()` will walk."""
    try:
        from nbxtensor.ops import autotune_cache as atc
        return tuple(atc.key_of(at, args, kwargs))
    except Exception:                                  # noqa: BLE001
        return None


def begin_sweep() -> None:
    """Reset the per-sweep state. Called when a new key's bench begins."""
    _SWEEP["best_ms"] = None
    _SWEEP["budget_ms"] = None
    _SWEEP["swap0_mb"] = None
    _SWEEP["swap_said"] = False


def note_sweep_swap_baseline() -> None:
    """Snapshot swap usage at the sweep's start, from our own authority."""
    try:
        from nbxtensor.backend.host_memory import memory_state   # the library's own reading of the host
        _SWEEP["swap0_mb"] = memory_state().swap_used_mb
    except Exception:                                  # noqa: BLE001
        _SWEEP["swap0_mb"] = None


def sweep_grew_the_swap() -> int:
    """MB of swap growth since the sweep's baseline, 0 when unknown or quiet.

    The threshold is ZERO -- the identity, not a tuned constant -- because the
    costs are asymmetric: a false mark (a daemon moved the swap) only skips
    persistence and the key re-sweeps another day, while a missed mark
    persists a choice timed against the swap, which keeps deciding on machines
    and days it knows nothing about. Reproduced 2026-09-13: a 5.9 GB sweep
    passed the pre-gate at 6.5 GB available, saturated the machine, and the
    FOLLOWING key crawled in `waitUntilCompleted` with swap at 7621/8192 MB --
    the round-9 shape, whose own arguments were 11 MB and innocent.
    """
    base = _SWEEP.get("swap0_mb")
    if base is None:
        return 0
    try:
        from nbxtensor.backend import device_facts as _facts, host_memory as _hm   # the library's own readings
        host_shares_memory_with_device, memory_state = _facts.host_shares_memory_with_device, _hm.memory_state
        if not host_shares_memory_with_device():
            return 0                                   # discrete memory: host swap is not the bench
        now = memory_state().swap_used_mb
    except Exception:                                  # noqa: BLE001
        return 0
    if now is None:
        return 0
    return max(0, int(now) - int(base))


def mark_sweep_unmeasured(at, key, grew_mb: int, say=None) -> None:
    """Mark this sweep's choice as timed against the swap, and SAY it once."""
    from nbxtensor.ops import autotune_cache as atc

    atc.mark_unmeasured(at, key)
    if not _SWEEP.get("swap_said"):
        _SWEEP["swap_said"] = True
        line = (f"[AUTOTUNE_SWAP] the swap grew by {grew_mb} MB during this "
                f"sweep: its timings measured the swap, not the kernels. The "
                f"choice stands for this run and will NOT be persisted.")
        (say or (lambda l: _log.warning("%s", l)))(line)


def current_budget_ms():
    """The budget the bench should enforce for the CURRENT candidate, or None.

    Read by the launcher's `do_bench` when its caller passed none: Triton's
    `_bench -> self.do_bench(kernel_call, quantiles=...)` chain is not ours to
    re-sign, so the wrapper publishes here and the bench consults it. Explicit
    coupling, documented at both ends.
    """
    return _SWEEP.get("budget_ms")


def _compute_budget():
    later = _BUDGET_RATIOS["later_vs_best"]
    first = _BUDGET_RATIOS["first_vs_oracle_cpu"]
    if _SWEEP["best_ms"] is not None:
        return None if later is None else later * _SWEEP["best_ms"]
    if first is None:
        return None
    try:
        from nbxtensor._impl.ops.screen_oracle import _ORACLE_MS
        if _ORACLE_MS:
            return first * next(reversed(_ORACLE_MS.values()))
    except Exception:                                  # noqa: BLE001
        pass
    return None


def note_candidate_time(single_launch_ms: float) -> None:
    """Feed a completed candidate's probe time back into the sweep state."""
    best = _SWEEP.get("best_ms")
    if best is None or single_launch_ms < best:
        _SWEEP["best_ms"] = float(single_launch_ms)


def exclude_slow_candidates(bench, say=None, candidate: str = "a candidate"):
    """Wrap a per-config benchmark so an over-budget candidate scores `inf`.

    Same shape as `exclude_refused_configs`, same two rules: only the
    dedicated exception is caught -- everything else propagates -- and the
    exclusion is SAID with both of its numbers, because a candidate scored
    out for time without its time is a silent narrowing.

    A candidate whose first launch did not complete within the device file's
    bound (`backend.completion_bound`, alias gate 2026-12-05) is scored out
    the same way, named by `candidate`, once its work has drained
    (`DeviceDidNotDrain` ends the run by name if it never does).
    """
    def _say(line):
        (say or (lambda l: _log.debug("%s", l)))(line)

    def _run(*args, **kwargs):
        from nbxtensor.backend.launcher import CandidateOverTimeBudget
        from nbxtensor.backend import completion_bound as CB

        _SWEEP["budget_ms"] = _compute_budget()
        try:
            out = bench(*args, **kwargs)
        except CB.CandidateDidNotComplete as exc:
            CB.drain(exc, candidate)
            (say or (lambda l: _log.warning("%s", l)))(
                f"[AUTOTUNE_DID_NOT_COMPLETE] {candidate}: its first launch did not complete within "
                f"{exc.bound_s:g} s (the device file's autotune.completion_bound_s); excluded from the sweep, "
                f"which continues")
            return list(_INF)
        except CandidateOverTimeBudget as exc:
            _say(f"[AUTOTUNE_SLOW] a candidate took {exc.took_ms:.1f} ms for "
                 f"ONE launch against a budget of {exc.budget_ms:.1f} ms "
                 f"derived from this sweep's own measurements; excluded from "
                 f"the sweep, which continues")
            return list(_INF)
        finally:
            _SWEEP["budget_ms"] = None
        return out
    return _run


# ── the per-config memory footprint door ───────────────────────────────────
#
# `bench_would_swap` (launcher) refuses to bench a KEY whose ARGUMENTS alone
# exceed available memory. But a sweep tries CONFIGS, and a config allocates
# more than the arguments: the bench's flush scratch (sized from the device
# file's last-level cache, allocated once per device) plus the compiled kernel's own global/profile
# scratch. A config whose full footprint exceeds what remains is caught only
# AFTER it has run and grown the swap. This door estimates the footprint and
# excludes such a config BEFORE the spend -- the threadgroup-budget door
# (codegen refuses an over-budget tile) transposed to unified memory.
#
# The limit is read from `core.host_memory` -- the SAME source Prism plans
# against, never `Pages free` -- and live, because pressure is a state of the
# moment. The estimate is a LOWER bound made honest by a margin: undercounting
# would let a swapping config through, so unknown scratch is treated as its
# declared size and a safety margin is added, never subtracted.

#: A fraction of available kept free so the estimate's own slack cannot tip
#: the machine over. Not a tuned magic number -- a headroom, stated.
_FOOTPRINT_MARGIN = 0.10


def config_footprint_fits(arg_bytes: int, config_scratch_bytes: int = 0,
                          available_mb: "float | None" = None):
    """(fits, available_mb, footprint_mb) for one candidate config.

    footprint = arguments + the kernel's own scratch + the bench flush scratch
    still to allocate (`launcher.bench_flush_to_allocate`, the size `do_bench` allocates).
    Compared to available memory less a margin. `available_mb` defaults to the
    live `core.host_memory` reading (Prism's source). An unreadable platform
    (None) fits everything and says nothing -- it adds no policy of its own.
    """
    if available_mb is None:
        try:
            from nbxtensor.backend import host_memory as _hm   # the library's own reading of the host
            memory_state = _hm.memory_state
            available_mb = memory_state().available_mb
        except Exception:                              # noqa: BLE001
            available_mb = None
    if available_mb is None:
        return True, None, None
    from nbxtensor.backend.launcher import bench_flush_to_allocate
    footprint = int(arg_bytes) + int(config_scratch_bytes) + bench_flush_to_allocate()
    usable = available_mb * (1.0 - _FOOTPRINT_MARGIN) * 2 ** 20
    return footprint <= usable, available_mb, footprint / 2 ** 20


def exclude_over_footprint(bench, arg_bytes, config_scratch_bytes=0, say=None):
    """Wrap a per-config bench so an over-footprint config scores `inf` without
    running -- excluded BEFORE the spend, and SAID with its numbers."""
    def _say(line):
        (say or (lambda l: _log.debug("%s", l)))(line)

    def _run(*args, **kwargs):
        fits, avail, fp_mb = config_footprint_fits(arg_bytes, config_scratch_bytes)
        if not fits:
            _say(f"[AUTOTUNE_FOOTPRINT] a candidate config needs ~{fp_mb:.0f} MB "
                 f"(args + scratch + bench buffer) against {avail:.0f} MB "
                 f"available; excluded BEFORE running it, so the sweep neither "
                 f"swaps nor measures the swap. The sweep continues.")
            return list(_INF)
        return bench(*args, **kwargs)
    return _run


def install() -> bool:
    """Wrap `Autotuner._bench` so a refused config is excluded, once.

    Installed by the launcher beside the screen oracle. Returns False when the
    autotuner is not importable, so a caller can say so rather than assume it
    took.
    """
    try:
        from triton.runtime.autotuner import Autotuner
    except Exception:
        return False
    if getattr(Autotuner._bench, "_nbx_excludes_refusals", False):
        return True
    original = Autotuner._bench

    def _bench(self, *args, config=None, **kwargs):
        # A sweep boundary is a change of (tuner, live-arg key): Triton
        # benches one key's candidates consecutively, so the first _bench of
        # a new pair is the first candidate of a new sweep. Detected HERE
        # because nothing upstream of _bench is ours to hook -- and without
        # this call, `begin_sweep` would be machinery with no caller, the
        # register's own vacuous form.
        try:
            from nbxtensor.ops import autotune_cache as _atc
            self.nargs = dict(zip(self.arg_names, args))
            _token = str(_atc.key_of(self, args, kwargs))
        except Exception:                              # noqa: BLE001
            _token = None
        _last = _SWEEP["tuner"]                        # weak: an id would be handed on to the next tuner built
        if _last is None or _last() is not self or _SWEEP["token"] != _token:
            begin_sweep()
            _SWEEP["tuner"], _SWEEP["token"] = weakref.ref(self), _token
            note_sweep_swap_baseline()
        _out = exclude_slow_candidates(exclude_refused_configs(
            lambda: _bounded_bench(original, self, args, config, kwargs)),
            candidate=f"{getattr(self.base_fn, '__name__', '?')} {config}")()
        _refuse_an_excluded_choice(self, config, _out)
        _grew = sweep_grew_the_swap()
        if _grew:
            mark_sweep_unmeasured(self, _key_for_cache(self, args, kwargs), _grew)
        return _out

    _bench._nbx_excludes_refusals = True
    Autotuner._bench = _bench
    _wrap_prune(Autotuner)
    return True


def _wrap_prune(Autotuner) -> None:
    """`Autotuner.prune_configs` wrapped once by `_bounded_prune`, in the ONE chain of wrappers every reader walks: the
    new wrapper carries the markers of the one it wraps (`_nbx_screened`: the launcher's screen is below it) and points
    `_nbx_upstream` at it, so `autotune_harness.candidate_configs` still reaches Triton's own pruning and a second
    wiring wraps nothing twice."""
    original_prune = Autotuner.prune_configs
    if getattr(original_prune, "_nbx_bounds_prune", False):
        return

    def prune_configs(self, kwargs, *rest):
        return _bounded_prune(lambda t, k: original_prune(t, k, *rest), self, kwargs)

    prune_configs._nbx_bounds_prune = True
    prune_configs._nbx_screened = getattr(original_prune, "_nbx_screened", False)
    prune_configs._nbx_upstream = original_prune
    Autotuner.prune_configs = prune_configs


def upstream_prune(prune):
    """Triton's own `prune_configs` below every wrapper of this library (each points at the one it wraps by
    `_nbx_upstream`)."""
    while getattr(prune, "_nbx_upstream", None) is not None:
        prune = prune._nbx_upstream
    return prune
