"""Shared autotune configurations for Triton kernels.

V100 safety: _safe_num_stages() clamps num_stages to 2 on pre-Ampere GPUs.
V100 (sm_70) lacks cp.async - Triton's software pipelining with num_stages > 2
emits async copy instructions that cause CUDA_ERROR_MISALIGNED_ADDRESS on Volta.
"""
from __future__ import annotations


import contextlib
import inspect
import sys
from typing import Dict, List, Optional

from pathlib import Path

import logging

from nbxtensor.memory import slab as _slab
from nbxtensor import errors as _errors


def next_power_of_2(n: int) -> int:
    """Smallest power of 2 >= n (matches triton.next_power_of_2 without eagerly importing triton)."""
    n = int(n)
    return 1 if n <= 1 else 1 << (n - 1).bit_length()
_log = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Autotune compatibility across Triton versions
# ---------------------------------------------------------------------------

def _kernel_name(fn) -> str:
    """The qualified name of the kernel a tuning decorator is applied to: its module and its qualified name, through
    a `JITFunction`'s `fn` when it is one."""
    inner = getattr(fn, "fn", fn)
    module = getattr(inner, "__module__", None)
    name = getattr(inner, "__qualname__", None) or getattr(inner, "__name__", None) or repr(fn)
    return f"{module}.{name}" if module else name


def nbx_autotune(*args, **kwargs):
    """`triton.autotune`, with the library's timer and without Triton's own on-disk cache; any other keyword the
    installed Triton lacks is refused by name, the kernel's qualified name with it.

    The installed Triton's autotuner must take every keyword a kernel passes. A keyword it lacks used to be dropped
    with a warning, which hid a change of result: `restore_value` and `reset_to_zero` decide what each measured
    configuration starts from, and a Triton without them would tune an overwriting or accumulating kernel on its
    previous configuration's output. Refused, the kernel names what is missing and the Triton in force.
    """
    import triton

    try:
        supported = set(inspect.signature(triton.autotune).parameters)
    except (TypeError, ValueError) as e:
        raise TypeError(f"triton.autotune of Triton {getattr(triton, '__version__', '?')} exposes no signature to "
                        f"check the keywords {sorted(kwargs)} against: {e}") from e
    # Triton's own on-disk autotune cache (`cache_results`) keys its files by
    # `make_backend(driver.active.get_current_target()).hash()` - the driver
    # probe that imports torch (R33, universal since 2026-09-05). The library
    # persists its sweeps itself (ops/autotune_cache.py seeds the tuner's
    # cache from the replay cache), so the upstream file cache is
    # dropped here: same results, one persistence, no probe.
    kwargs.pop("cache_results", None)
    if "do_bench" in supported and "do_bench" not in kwargs:
        # The sweep's timing through the library's runtime (CUDA events via
        # the allocator), not Triton's benchmarker, which asks torch for its
        # events and its flush buffer (R33, universal since 2026-09-05).
        from nbxtensor.backend.launcher import do_bench as _nbx_do_bench
        kwargs["do_bench"] = _nbx_do_bench

    unsupported = sorted(k for k in kwargs if k not in supported)
    decorator = None if unsupported else triton.autotune(*args, **kwargs)

    def announce_then_decorate(fn):
        if unsupported:
            raise TypeError(f"{_kernel_name(fn)}: triton.autotune of Triton {getattr(triton, '__version__', '?')} "
                            f"does not take {unsupported}: a kernel's tuning keyword is never dropped (it can "
                            f"change what each configuration is measured from)")
        tuner = decorator(fn)
        tuner._nbx_no_hooks = (
            kwargs.get("pre_hook") is None
            and kwargs.get("post_hook") is None
            and not kwargs.get("reset_to_zero")
            and not kwargs.get("restore_value")
        )
        return _announce_first_sweep(tuner)

    return announce_then_decorate


# Said once per process, the first time the autotuner actually measures.
_SWEEP_ANNOUNCED = [False]

_SWEEP_NOTICE = (
    "First run for these tensor shapes on this machine: measuring kernel configurations once "
    "(kept for later runs, which skip it)."
)


def _seed(tuned) -> None:
    """Lazily seed the machine's stored settings into `tuned` on its first launch, the certified directory first."""
    if getattr(tuned, "_nbx_seeded", False):   # set by `seed_late` and `seed`; read here first to spare the imports
        if "_nbx_seeded_dir" not in vars(tuned):
            return
        try:
            _atc_mod = sys.modules.get("nbxtensor.ops.autotune_cache")
            if _atc_mod is None:
                from nbxtensor.ops import autotune_cache as _atc_mod
            if tuned._nbx_seeded_dir == _atc_mod._dir():
                return
        except Exception:                      # the replay cache is an optimisation, never a failure source
            return
        tuned._nbx_seeded = False
    from nbxtensor.ops import autotune_cache as _atc
    from nbxtensor.ops import autotune_certified as _cert_mode
    try:
        _n = _atc.seed_late(tuned)
        if _n:
            _cert_mode.note_local(_n)
            _cert_mode.override_seeded([(_atc.qual_of(tuned), tuned)])  # the directory first, even on a warm machine
    except Exception:                      # the replay cache is an optimisation, never a failure source
        pass


def _resolve_key(tuned, args, kwargs, census, confirm):
    """The launch key of a call, and the certified (or the machine's own earlier) configuration for it put in the
    tuner's cache when there is one - no sweep, no launch. The key is offered to the census; a key nothing serves is
    announced (and refused in a confirmation run). Shared by the tuner's run and `certified_config`."""
    from nbxtensor.ops import autotune_cache as _atc
    cache = tuned.cache
    if not confirm:
        _seed(tuned)
    # The certified directory (owner directive 2026-09-06, the engine
    # component): a shape the directory certifies for the profile in
    # force, this kernel and its dtype is applied here - no sweep, no
    # screen. A shape it does not know sweeps at runtime with the
    # consensus screen, is said in clear, and lands in the local replay
    # cache, never in the directory.
    try:
        key = _atc.key_of(tuned, args, kwargs)
    except Exception as exc:
        # A key that cannot be formed cannot be looked up: in a confirmation run that is a refusal,
        # never the autotuner's sweep behind a skipped lookup (the certified-only door, 2026-11-03)
        if confirm:
            qual = _atc.qual_of(tuned)
            raise _errors.KeyNotCertified(f"CERTIFIED-ONLY: the launch key of {qual} cannot be formed "
                                        f"({type(exc).__name__}: {exc}) - nothing to look up, never a sweep") from exc
        key = None
    # THE KEY RECORD (2026-09-21, the census doctrine): every key this call forms - served
    # from the directory, swept, or replayed - written as the certifier reads it, one door
    # for the live proof target and for the shadow census. NBX_KEY_RECORD=<path>.
    if key is not None:
        census.record(tuned, key)     # every launch offers its key; the observer of this call
    if key is not None and key not in cache:
        from nbxtensor.ops import autotune_certified as _cert
        qual = _atc.qual_of(tuned)
        try:
            # the card this launch executes on: its tensor's device, read in
            # the Prism profile - its memory class's own proof is served
            # first, the profile's other class's otherwise (`lookup`)
            mcls = _cert.executing_memory_gb(args)
            # its own key; then an operand widened on load keyed by its computed dtype, or the kernel's
            # certified default (a q < Tk flash: the square key) - never a sweep for a served shape
            applied = _cert.apply(qual, tuned, key, memory_gb=mcls) or any(
                _cert.apply(qual, tuned, key, lookup_key=k, memory_gb=mcls)
                for k in _cert.lookup_keys(qual, tuned, key, kwargs))
        except Exception as exc:            # the directory is an optimisation, never a failure source -
            if confirm:                    # except in a confirmation run, where it is the only source
                raise _errors.KeyNotCertified(f"CERTIFIED-ONLY: the certified lookup failed for {qual} "
                                            f"at {key}: {exc}") from exc
            _log.warning(f"[autotune] certified lookup failed for {qual}: {exc}")
            applied = False
        if applied:
            _cert.served_evicted(qual, key)  # a seed evicted at seed time, now served certified for this card
        elif _cert.reseed_evicted(qual, tuned, key):
            applied = True                  # the machine's own earlier sweep, put back for this card
        if not applied:
            if confirm:
                _cert.refuse_missing(qual, tuned, key)   # raises KeyNotCertified: never a sweep
            _cert.announce_missing(qual, tuned, key)
    return key


def certified_config(tuned, args, kwargs):
    """The configuration `tuned` would launch with for these arguments - from its cache, the certified directory, the
    machine's own earlier sweep, or the tuner's only candidate - WITHOUT launching, or None when none of them has it
    (the caller then lets the tuner sweep, by launching it). A launch of another kernel that takes the tile of this
    one's certified key (`gemv_vec`'s rows kernel) asks here, so it is served the same certificate and sweeps nothing
    of its own."""
    from nbxtensor.ops.launch_observer import launch_observer
    key = _resolve_key(tuned, args, kwargs, launch_observer(), False)
    if len(tuned.configs) == 1:             # one candidate: Triton launches it as it is and files nothing under the key
        return tuned.configs[0]
    return None if key is None else tuned.cache.get(key)


def _announce_first_sweep(tuned):
    """Say, once, that the engine is tuning rather than hung.

    A first `whisper-large-v3-turbo` transcription spends **247 seconds**
    autotuning before it produces a word, and said nothing at all while it did
    - measured 2026-09-03,
    `validation_outputs/audio_launch_census_2026_09_03/VERDICT.md`. The second
    run of the same command takes 7.9 s. A user whose first run looks hung for
    four minutes concludes the engine is broken, and they are not being
    unreasonable: nothing on screen distinguished it from a hang.

    The cost is not a defect - it buys ~12 % throughput per the autotune policy
    and it is paid once per shape per machine. Being silent about it was.

    The wrapper REMOVES ITSELF once it has spoken, restoring the class method,
    so the warm path (the overwhelming majority of launches) pays nothing for
    an announcement that has already happened.
    """
    cache = getattr(tuned, "cache", None)
    if cache is None:                 # not an Autotuner - nothing to watch
        return tuned
    launch = tuned.run
    from nbxtensor.ops.launch_observer import launch_observer
    from nbxtensor.ops import autotune_cache as _atc
    from nbxtensor.ops import autotune_certified as _cert_mode

    def run_with_notice(*args, **kwargs):
        _census = launch_observer()             # the application's launch observer (dry run), if any
        original = _census.shadow_run if _census.active() else launch
        _confirm = _cert_mode.certified_only() and not _census.active()
        key = _resolve_key(tuned, args, kwargs, _census, _confirm)
        before = len(cache)
        # A launch whose key the tuner does not hold sweeps first: nothing of the sweep is the caller's (`_sweep`).
        sweeps = key is None or key not in cache
        try:
            if sweeps:
                result = original(*args, **kwargs) if _census.active() else _sweep(tuned, launch, args, kwargs)
            elif (not _census.active()
                  and getattr(tuned, "_nbx_no_hooks", False)
                  and "grid" in kwargs):
                cfg = cache[key]
                merged = dict(kwargs)
                merged.update(cfg.kwargs)
                merged["num_warps"] = cfg.num_warps
                merged["num_stages"] = cfg.num_stages
                if getattr(cfg, "num_ctas", 1) != 1:
                    merged["num_ctas"] = cfg.num_ctas
                inner = tuned.fn
                named = None
                if hasattr(inner, "values") and hasattr(inner, "fn"):
                    named = dict(zip(getattr(inner, "arg_names", ()), args))
                    named.update(merged)
                    for k, heur in inner.values.items():
                        val = heur(named)
                        merged[k] = val
                        named[k] = val
                    inner = inner.fn
                if callable(merged["grid"]):
                    if named is None:
                        named = dict(zip(getattr(inner, "arg_names", ()), args))
                        named.update(merged)
                    merged["grid"] = merged["grid"](named)
                result = inner.run(*args, **merged)
            else:
                result = original(*args, **kwargs)
        except Exception as exc:
            if not _census.active() and not _confirm and _kept_setting_refused(tuned, key, exc, sweeps):
                before, sweeps = _forget_refused(tuned, key, exc, args, kwargs, _census), True
                result = _sweep_again(tuned, key, launch, args, kwargs)
            else:
                refused = every_candidate_refused(tuned, key, exc)
                if refused is not None:
                    raise refused from exc
                raise
        if sweeps and len(cache) > before:
            if _census.active():
                # THE DOOR: a shadow benches nothing, so a grown tuner cache here means a
                # kernel was defined before the census installed and ran a bench on events
                # that answer 0 ms - its config must never reach the machine's live replay
                # cache. Refused, never captured.
                raise RuntimeError(
                    "census shadow: the autotuner cache grew during a shadow run - a kernel "
                    f"defined before kernels/census.py installed ({_atc.qual_of(tuned)!r}); "
                    "nothing is captured. Install the census before the engine imports.")
            if key is not None:
                try:                       # the bench this call just ran: best, second-best, margin
                    _atc.note_timings(tuned, key, getattr(tuned, "configs_timings", None))
                except Exception:
                    pass
            if not _SWEEP_ANNOUNCED[0]:
                _SWEEP_ANNOUNCED[0] = True
                _log.info(_SWEEP_NOTICE)
            try:
                _atc.capture()
            except Exception:
                pass
        return result

    tuned.run = run_with_notice
    return tuned


def _sweep(tuned, launch, args, kwargs):
    """The launch of a key the tuner does not hold: measured, then run, and nothing of the measure left to the caller.

    Its memory is not the step's: kept out of the watermark a replay slab is sized from (`memory.slab.unmeasured`) and
    out of the caller's peaks (`DeviceAllocator._watermarks_kept`), and given back before the launch returns, the
    bench's flush scratch with it (a certification benches outside this door and keeps its scratch from key to key).

    Its launches are not the plan's: a recording is suspended while the key is measured (the screening reads buffers
    back, which breaks a plan), then the kept setting is launched once, recorded, from the state the caller gave - a
    kernel that writes over an input it reads (`restore_value`, `reset_to_zero`) has already run on it."""
    from nbxtensor.memory.allocator import DeviceAllocator
    _launcher = sys.modules.get("nbxtensor.backend.launcher")
    if _launcher is not None:
        _launcher._note_autotune_sweep()
    plan = sys.modules.get("nbxtensor.backend.frozen_plan")        # never loaded: nothing records
    recorded = plan is not None and plan.STATE.recording
    with (plan.recording_suspended() if recorded else contextlib.nullcontext()), \
            DeviceAllocator._watermarks_kept(), _slab.unmeasured():
        given = _state_given(tuned, args, kwargs) if recorded else []
        try:
            result = launch(*args, **kwargs)
            while given:
                written, before = given.pop()
                written.copy_(before)
                del written, before
        except BaseException:
            given.clear()
            with contextlib.suppress(Exception):       # the sweep's own error is the one to tell
                _give_back_the_sweeps_memory()
            raise
        _give_back_the_sweeps_memory()
    return launch(*args, **kwargs) if recorded else result


def _state_given(tuned, args, kwargs) -> list:
    """(tensor, its copy) of each argument the kernel writes over and declares so, before it runs."""
    names = [*(getattr(tuned, "restore_value", None) or ()), *(getattr(tuned, "reset_to_zero", None) or ())]
    named = {**dict(zip(getattr(tuned, "arg_names", ()), args)), **kwargs} if names else {}
    return [(named[n], named[n].clone()) for n in names if named.get(n) is not None]


def _give_back_the_sweeps_memory() -> None:
    """The bench's flush scratch and the blocks the sweep left in the pool, back to the driver on the card swept."""
    from nbxtensor.memory.allocator import DeviceAllocator
    launcher = sys.modules.get("nbxtensor.backend.launcher")
    if launcher is None or not any(DeviceAllocator._cuda_live_bytes.values()):
        return                                         # no card holds anything: none is opened to be told so
    device = DeviceAllocator.get_device()
    launcher.drop_bench_flush(device)
    DeviceAllocator.return_to_driver(device)


def _kept_setting_refused(tuned, key, exc: BaseException, swept: bool) -> bool:
    """Whether the launch just refused for its width (`LaunchTooWide`) took a setting KEPT from before - the user's
    replay cache, Triton's own file, a smaller launch of the same key in this process - and not the outcome of a sweep
    just run, which excludes such a candidate itself: when that one is refused, every candidate is. `swept`: the key was
    not held when the call began."""
    from nbxtensor.ops.autotune_refusals import all_refused
    if not isinstance(exc, _errors.LaunchTooWide) or key is None or key not in tuned.cache or len(tuned.configs) < 2:
        return False
    if not swept:
        return True
    only_one = len(getattr(tuned, "_nbx_pruned", None) or ()) == 1
    timings = getattr(tuned, "configs_timings", None)
    return not only_one and bool(timings) and not all_refused(timings)


def _forget_refused(tuned, key, exc: BaseException, args, kwargs, census) -> int:
    """The kept setting of `key`, refused at launch, thrown away - from the tuner and from the user's replay cache -
    and said. The directory is asked again: a setting it serves for the key IS the certificate, never thrown away, and
    its refusal is raised by name. The number of keys the tuner holds without it."""
    from nbxtensor.ops import autotune_cache as _atc
    kept = tuned.cache.pop(key)
    qual = _atc.qual_of(tuned)
    _atc.forget(qual, key)
    _resolve_key(tuned, args, kwargs, census, False)
    if key in tuned.cache:
        raise _errors.LaunchTooWide(f"{exc} - the setting is the certified one of {qual} at key {key} ({kept}): the "
                                    f"certificate does not fit this launch") from exc
    _log.warning(f"[autotune] {qual} at key {key}: the kept setting ({kept}) is refused at launch and thrown away, the "
                 f"key is swept again. {exc}")
    return len(tuned.cache)


def _sweep_again(tuned, key, launch, args, kwargs):
    """The launch of a key whose kept setting was thrown away: measured on this very launch, never read back from
    Triton's own file of timings, which holds the refused setting as the fastest."""
    reads_file, tuned.cache_results = getattr(tuned, "cache_results", False), False
    try:
        return _sweep(tuned, launch, args, kwargs)
    except Exception as exc:
        refused = every_candidate_refused(tuned, key, exc)
        if refused is not None:
            raise refused from exc
        raise
    finally:
        tuned.cache_results = reads_file


def every_candidate_refused(tuned, key, exc: BaseException):
    """The named refusal to raise when the sweep just run scored EVERY candidate infinite (each refused by the backend:
    out of shared memory, a compile assertion, ...) and the launch of the one Triton then picked failed - or None when
    the failure is something else. Triton takes `min` over all-infinite timings and launches an arbitrary config, whose
    own error names that one config and hides that none runs here (the matrix-unit split flash at head dim 192 on a
    V100: each tile over the 96 KB of shared memory once compiled, 2026-10-30)."""
    from nbxtensor.ops.autotune_refusals import all_refused, _is_backend_refusal
    from nbxtensor.backend import triton_floor
    try:
        triton_floor.ensure()
        from triton.runtime.errors import OutOfResources, PTXASError
        from triton.compiler.errors import CompileTimeAssertionFailure
    except ImportError as imp_exc:
        raise ImportError(
            f"Failed to import Triton runtime error classes ({imp_exc}). {triton_floor.install_hint()}."
        ) from imp_exc
    # the classes Triton's own bench scores infinite (autotuner._bench), and the Metal seam's refusals
    refusal = isinstance(exc, (OutOfResources, CompileTimeAssertionFailure, PTXASError)) or _is_backend_refusal(exc)
    name = getattr(getattr(tuned, "base_fn", None), "__name__", None) or getattr(tuned, "__name__", "?")
    timings = getattr(tuned, "configs_timings", None)
    if timings and all_refused(timings):
        tried = f"{len(timings)} of {len(timings)}"
    elif refusal and len(getattr(tuned, "configs", None) or []) >= 1 and not timings:
        # Triton benches nothing when the prune leaves one config: it launches it, and that one was refused
        tried = "the only one the prune kept"
    else:
        return None
    return RuntimeError(f"autotune: every candidate of {name} at key {key} was refused by the backend "
                        f"({tried}; the launch failed with {type(exc).__name__}: {exc}) - no configuration of this "
                        f"kernel runs on this device at this key")


def _safe_num_stages(n: int) -> int:
    """Clamp num_stages to the executing architecture's pipelining budget.

    The budget is a HARDWARE CAPABILITY and is read from
    `config/vendors/<vendor>/<arch>.yml` `pipelining.max_num_stages`
    (R23/R24) - never decided in code, never queried from the driver in a
    hot path. Volta's 2 is measured: sm_70 has no cp.async, and Triton's
    pipelining above 2 stages emits async copies that fault with
    CUDA_ERROR_MISALIGNED_ADDRESS in any kernel using tl.dot. Ampere and
    Hopper carry a cap above the widest config space, so it never binds.
    The CDNA profiles carry a conservative 2 pending first light.

    Fallback path - a bare process with no hardware profile (unit tests):
    the driver is the only signal available. Note that
    `get_device_capability()` on ROCm returns the *gfx* version
    (gfx90a -> (9, 0)), which is not an NVIDIA compute capability and must
    never be compared against 8 - doing so silently cleared unvalidated
    pipelining on every CDNA card. ROCm is clamped explicitly instead.
    """
    try:
        from nbxtensor._impl.ops.wrappers import _arch_param, get_hardware_profile
        if get_hardware_profile() is not None:
            cap = _arch_param("pipelining", "max_num_stages", None)
            if cap:
                return min(n, int(cap))
    except Exception:
        pass

    # Ask the TRITON target, not torch. This module is imported by every
    # triton kernel (rmsnorm, softmax, conv2d, matmul, baddbmm,
    # depthwise_conv2d), so a module-level `import torch` here pulled torch
    # into the process on the branch that exists to contain none - the widest
    # torch surface under kernels/ (R33 inventory, 2026-09-03). The same
    # question is answerable from the Triton runtime, which is the documented
    # bootstrap mechanism already used by `matmul._detect_arch_configs`.
    try:
        from nbxtensor.backend.launcher import arch_name as _nbx_arch  # engine data, no driver probe (R33)
        arch = _nbx_arch()
    except Exception:
        return n                       # no runtime to ask: change nothing
    if isinstance(arch, int):
        # NVIDIA: Triton reports compute capability x 10 (sm_70 -> 70).
        return n if arch >= 80 else min(n, 2)
    # AMD ("gfx90a") and any other string-arch target: conservative, since
    # cp.async does not exist there and their pipelining is unvalidated.
    return min(n, 2)


# ---------------------------------------------------------------------------
# SHARED-MEMORY BUDGET - the physical limit on which autotune tiles can run
# ---------------------------------------------------------------------------
#
# Every vendor profile has declared `memory.max_shared_memory_per_block` since
# the profiles were written, and until 2026-09-03 NOTHING read it. The autotune
# config space was instead chosen by an architecture NAME, with the reasoning
# that anything unrecognised should take "the Volta subset, which fits the
# smallest budget". That reasoning is false on Apple: Volta declares 96 KB and
# an Apple GPU has 32 KB, so a BM=64/BN=128/BK=64 tile at 3 stages wants 72 KB
# and cannot run there at all. The same silence sent every CDNA card into the
# Volta space by coincidence rather than by decision, which the arch-selection
# docstring already flagged as a first-light task.
#
# The budget is a hardware parameter, so it comes from the profile (R23/R24).
# Resolution is data, not a mapping table: each profile declares a
# `compute_capability` in exactly the form the Triton target reports it
# ("7.0" / "gfx90a" / "apple9"), so the right file is found by matching, and a
# new architecture is a new YAML rather than a new branch.


def smem_bytes_for_config(config, dtype_bytes: int = 2) -> int:
    """Shared memory one matmul-class tile needs, in bytes.

    A blocked matmul stages an `[BLOCK_M, BLOCK_K]` slab of A and a
    `[BLOCK_K, BLOCK_N]` slab of B per pipeline stage. That working set is what
    saturates and spills - the measured Phase 1.5 collapse to 98-145 ms on
    Volta was this quantity exceeding 96 KB.

    Returns 0 for a config that names no tile (element-wise spaces), which the
    filter reads as "no constraint to check".
    """
    kw = getattr(config, "kwargs", {}) or {}
    m, n, k = kw.get("BLOCK_M"), kw.get("BLOCK_N"), kw.get("BLOCK_K")
    if not (m and n and k):
        return 0
    stages = max(1, int(getattr(config, "num_stages", 1) or 1))
    return (m * k + k * n) * dtype_bytes * stages


def _profiles_for(wanted: str, facts=None, backend=None):
    """Match the hardware profiles against one arch string.

    `facts` (with `backend`): the read facts (`backend.device_facts.read`) of the card whose arch `wanted` is: a file
    that describes that card is resolved through `device_files.merged` with them (stated > read > ... ), so a key the
    file leaves unstated is the card's read answer. None: the files as stated (an arch asked without its card).

    Lifted verbatim out of `arch_smem_budget` on 2026-09-17 so that the
    profile can be resolved from an arch ALONE. It used to be reachable
    only through `launcher.target()`, which also builds the selected Metal
    backend's NAME - and the Metal seam reads its own declaration out of
    the profile. Profile needs target, target needs backend, backend needs
    profile: on a cold process the declaration therefore could not be read,
    and the seam fell through to 'the single installed backend' and
    INFERRED what it was supposed to be told. It agreed with the
    declaration only while exactly one backend was installed.

    The cycle was spurious: a profile is matched on the ARCH, and the arch
    is the device's, not the backend's.
    """
    import yaml

    # NVIDIA reports capability x 10 (sm_70 -> 70); the profiles spell it
    # "7.0". AMD and Apple report the profile's string form directly.

    from nbxtensor.backend import device_files      # the library's device files, merged with the application's

    exact, same_family, major_base, via = None, None, None, None
    _UNDOCUMENTED.pop(wanted, None)
    for vendor, name, path in device_files.names():
        try:
            cfg = device_files.merged((vendor, name))    # a key written in both halves is refused, never skipped
        except yaml.YAMLError:                            # pragma: no cover - an unparsable file describes nothing
            continue
        declared = str(cfg.get("compute_capability", "")).strip().lower()
        if not declared:
            continue
        cfg = _for_capability(cfg, wanted)
        if facts is not None and _describes(declared, wanted, cfg):
            cfg = device_files.merged(cfg, facts, backend=backend)
        budget = (cfg.get("memory") or {}).get("max_shared_memory_per_block")
        if not budget:
            continue
        _remember_profile(declared, wanted, cfg, path)
        if declared == wanted:
            exact = int(budget)
        elif (declared.split(".")[0] == wanted.split(".")[0]
                and "." in declared and "." in wanted):
            # Several files may share a major (volta 7.0 and turing 7.5, ampere 8.0 and ada 8.9): the one that
            # stands for the major is its base, the lowest minor declared (x.0 where it exists), as the engine's
            # detector maps a major to its base architecture. Chosen by that rule, never by the order the files
            # are read in. A minor reads a file of its major ONLY where that file documents it, in
            # `memory.by_capability` with its own figures (`_for_capability`); a minor no file of its major
            # documents is REFUSED by name (`fits_shared_memory`), never handed the base's figures (Table 34 has
            # 10.7 at 327 KB per block where 10.0 holds 227).
            if wanted not in ((cfg.get("memory") or {}).get("by_capability") or {}):
                _UNDOCUMENTED.setdefault(wanted, []).append(f"{path.name} ({declared})")
                continue
            rank = int(declared.split(".")[1]) if declared.split(".")[1].isdigit() else 99
            if major_base is not None and rank >= major_base[0]:
                continue
            major_base = (rank, cfg, path)
            # Falling back to the major mirrors Prism's runtime detection (`_NVIDIA_ARCH_MAP`: "8" -> ampere);
            # that map is not imported here on purpose: `autodetect` pulls torch, and this module is imported by
            # every Triton kernel (R33). The profiles carry the same fact.
            same_family, via = int(budget), "documented"
            _remember_major_base(cfg, path)
        elif any(wanted.startswith(prefix) for prefix in
                 (str(m).strip().lower()
                  for m in (cfg.get("compute_capability_matches") or []))):
            # A profile may also declare the target strings it covers, as
            # prefixes. Needed because not every backend reports a family:
            # the Triton Metal target reports the Metal DEVICE NAME
            # ("apple-m4-pro"), so no Apple profile could ever match on
            # `compute_capability` alone and the budget resolved to None on
            # every real Mac - the 32 KB filter silently not applying.
            #
            # It stays DATA: the prefixes live in the profile beside the
            # budget they select, so a new chip family is a YAML line rather
            # than a branch here. Profiles that declare none are unaffected,
            # which is every NVIDIA and AMD profile - their exact and
            # major-family matches are reached before this and are unchanged.
            same_family, via = int(budget), "prefix"
    if exact is None and same_family is not None:
        _announce_family_fallback(wanted, via)
    if exact is not None or same_family is not None:
        _UNDOCUMENTED.pop(wanted, None)
    return exact if exact is not None else same_family


def _describes(declared: str, wanted: str, cfg: dict) -> bool:
    """Whether a file declaring `declared` (its `compute_capability_matches` in `cfg`) is one `_profiles_for` may
    choose for `wanted`: the same capability, the same major, or a declared prefix of it."""
    if declared == wanted:
        return True
    if "." in declared and "." in wanted and declared.split(".")[0] == wanted.split(".")[0]:
        return True
    return any(wanted.startswith(str(m).strip().lower()) for m in (cfg.get("compute_capability_matches") or []))


#: the facts of the card the process launches on, as the picker read them once (`device_files.forget` clears):
#: {"backend", "answer"}; an answer refused whole is kept as {"refused": {"*": {"why", "source"}}}
_DEVICE_FACTS: dict = {}


def _device_facts():
    """(backend, the current card's `device_facts.read` answer), read once per process - only when no device file
    states what the picker needs (a file that states it is never second-guessed by a driver call here)."""
    if "answer" not in _DEVICE_FACTS:
        from nbxtensor.backend import device_facts
        try:
            from nbxtensor.backend import runtime
            backend = runtime.gpu_backend()
            answer = device_facts.read(None)
        except device_facts.DeviceFactUnreadable as exc:
            backend, answer = None, {"facts": {}, "documented": {}, "refused": {"*": {"why": str(exc),
                                                                                     "source": "device_facts.read"}}}
        _DEVICE_FACTS.update(backend=backend, answer=answer)
    return _DEVICE_FACTS["backend"], _DEVICE_FACTS["answer"]


def _read_budget(wanted: str) -> Optional[int]:
    """The shared memory per block of the card in force when no device file states it for `wanted`: its file resolved
    with the card's read facts, else - a card no file covers, or a minor no file of its major documents - the card's
    own read answer (`device_files.merged({}, facts)`), said once. None when the driver answered nothing (its refusal
    kept for `fits_shared_memory` to name)."""
    from nbxtensor.backend import device_files
    backend, answer = _device_facts()
    if not answer.get("facts"):
        return None
    budget = _profiles_for(wanted, answer, backend)
    if budget is not None:
        return budget
    own = device_files.merged({}, answer, backend=backend)
    budget = (own.get("memory") or {}).get("max_shared_memory_per_block")
    if budget:
        _UNDOCUMENTED.pop(wanted, None)
        source = answer["facts"]["shared_memory_per_block_bytes"]["source"]
        if wanted not in _READ_ANNOUNCED:
            _READ_ANNOUNCED.add(wanted)
            _log.warning(f"[PROFILE] {wanted!r}: no device file states its shared memory per block; read from its "
                         f"driver: {budget} ({source}). A device file of its own is what makes it optimal.")
        return int(budget)
    return None


#: capabilities whose budget was said read from the driver, once per process
_READ_ANNOUNCED: set = set()


#: {capability: [the files of its major that do not document it]} - the reason a budget resolved to None. Kept per
#: capability: `fits_shared_memory`'s refusal names only the capability in force (`_IN_FORCE`), never another one a
#: process resolved earlier.
_UNDOCUMENTED: dict = {}
#: the capability `arch_smem_budget` last resolved: the executing device's
_IN_FORCE: dict = {}


def vendor_profile_for_arch(arch) -> dict:
    """The hardware profile for an arch string, resolved WITHOUT a Triton
    target - so a caller the target itself depends on can still read it.

    The Metal seam is that caller: it must read `metal_backend:` out of the
    profile, and building the target asks the seam which backend is in
    force. Added 2026-09-17 with `_profiles_for`, which see.
    """
    _profiles_for(str(arch).strip().lower())
    return dict(_ACTIVE_PROFILE)


def fits_shared_memory(nbytes: int) -> bool:
    """Whether a block of `nbytes` a kernel stages in shared (threadgroup) memory fits the device's
    `memory.max_shared_memory_per_block` (the profile in force): the prune of a config space whose widest block a
    cross-warp reduction stages there. A config past it is not only slower: Metal's emitter aborts the process
    ("threadgroup memory past the hardware limit", 2026-11-04), so it is pruned before any compile. A profile that
    declares no budget is refused by name."""
    budget = arch_smem_budget()
    if budget is None:
        c = _IN_FORCE.get("capability")
        files = _UNDOCUMENTED.get(c)
        why = (f"capability {c} is documented by no file of its major ({', '.join(files)}: not in their "
               f"memory.by_capability)") if files else ""
        refused = ((_DEVICE_FACTS.get("answer") or {}).get("refused") or {})
        said = refused.get("shared_memory_per_block_bytes") or refused.get("*")
        if said:
            why = (why + "; " if why else "") + f"the driver did not answer it: {said['why']}"
        raise RuntimeError("ZERO FALLBACK: a config space is pruned by memory.max_shared_memory_per_block, which the "
                           "hardware profile in force does not declare" + (f" ({why})" if why else ""))
    return int(nbytes) <= int(budget)


def arch_smem_budget() -> Optional[int]:
    """`memory.max_shared_memory_per_block` for the executing hardware.

    A hardware limit is resolved in one order (`backend.device_files.merged`):
    STATED in the device file wins (a value measured on a real card of that
    family); otherwise READ from the card's driver (`backend.device_facts.read`,
    asked once per process and only when no file states it: `_read_budget`), so
    a card no device file covers runs on its own answer; otherwise None, which
    `fits_shared_memory` refuses by name (with the driver's refusal). The caller
    must then leave the config space alone rather than guess a budget:
    filtering on an invented number would silently delete working configs.
    """
    # yaml FIRST, before anything touches the launcher. Measured 2026-09-16 on
    # M4 Pro: resolving the target imports the Metal backend's compiler, which is
    # re-entrant with Triton's backend discovery ("Found 0 concrete subclasses of
    # BaseBackend in triton_msl.backend.compiler") and leaves partially
    # (that string is quoted from the 2026-09-16 measurement, on the fork that
    # was archived on 2026-09-17; the ORDERING it describes is a property of
    # resolving the target, not of that backend, and still holds)
    # initialised modules behind; a LATER `import yaml` then dies inside the
    # libyaml C extension with "partially initialized module 'yaml' has no
    # attribute 'error'". That exception is not an ImportError, so it escaped the
    # guard below, `arch_smem_budget` returned nothing and `_ACTIVE_PROFILE` was
    # CACHED EMPTY - the Apple profile's `metal_backend`,
    # `autotune_screen_max_bytes` and smem budget silently unread, and
    # `selected_metal_backend()` inferring the backend instead of reading the
    # declaration. Importing yaml first removes the order dependency outright.
    try:
        import yaml
    except ImportError:                                   # pragma: no cover
        return None

    _IN_FORCE.pop("capability", None)                     # set again below once the device's arch is read
    try:
        from nbxtensor.backend.launcher import arch_name as _nbx_arch  # engine data, no driver probe (R33)
        arch = _nbx_arch()
    except Exception as exc:
        # A machine with no Triton target has no profile, and None says so.
        # But a DELIBERATE refusal is not that, and swallowing it here is how a
        # loud correct stop became a quiet wrong answer: measured 2026-09-17,
        # the moment the Apple profile declared a backend this venv did not
        # have, the Metal seam's refusal was caught here, the whole profile
        # resolved EMPTY and was cached empty - smem budget, screen bytes and
        # the declared backend all silently unread - and the seam's next
        # refusal then reported "the profile declares none" about a profile
        # that declares one. A circle of silence, each half explaining the
        # other.
        #
        # Asked BY TYPE, never by message: the seam names its refusal
        # (`metal_backend.BackendSelectionRefused`) precisely so this does not
        # become text matching. Inert on CUDA and on any machine without a
        # Metal backend - the import below fails there and the old behaviour
        # stands exactly as it was.
        try:
            from nbxtensor.backend.metal_backend import BackendSelectionRefused
        except Exception:                                 # pragma: no cover
            return None
        if isinstance(exc, BackendSelectionRefused):
            raise
        return None

    wanted = (f"{arch // 10}.{arch % 10}" if isinstance(arch, int)
              else str(arch).strip().lower())
    _IN_FORCE["capability"] = wanted
    budget = _profiles_for(wanted)
    return budget if budget is not None else _read_budget(wanted)


#: (target, profile) pairs already announced, so the notice is said once per
#: process and not once per kernel compile.
_FALLBACK_ANNOUNCED: set = set()


def _announce_family_fallback(wanted: str, via: str = "prefix") -> None:
    """Say, out loud and once, which profile a chip without a file of its own reads, and how.

    `via` "documented": the file of its major lists the capability in `memory.by_capability` with its own figures
    (an A10's 8.6 in ampere.yml) - the chip reads its own documented numbers, said once at info level, no fallback.
    `via` "prefix": the profile declares a prefix that covers the chip - what follows.

    An unknown chip must RUN - correctly if not optimally - because refusing
    would contradict a cascade that never refuses. But running on a family
    profile is a different fact from running on the chip's own, and the
    difference shows up as performance nobody can explain later. It is said
    here rather than left to be inferred from a number.
    """

    profile = _ACTIVE_PROFILE.get("_profile")
    key = (wanted, profile)
    if profile is None or key in _FALLBACK_ANNOUNCED:
        return
    _FALLBACK_ANNOUNCED.add(key)
    if via == "documented":
        _log.info(f"[PROFILE] {wanted!r} reads {profile!r}, which documents it in memory.by_capability: its own "
                  f"figures, not its major's.")
        return
    _log.warning(f"[PROFILE] {wanted!r} has no profile of its own; falling back to "
                 f"{profile!r}, which declares a prefix that covers it. The engine "
                 f"will run correctly, not optimally - a per-variant profile is what "
                 f"makes it optimal.")


#: The vendor profile the last `arch_smem_budget()` resolution matched, by
#: the same exact / same-family / declared-prefix rules. Kept beside that
#: function rather than re-resolved so the engine cannot end up reading its
#: shared-memory budget from one profile and its attention tiles from another.
_ACTIVE_PROFILE: dict = {}


def _remember_profile(declared: str, wanted: str, cfg: dict, path=None) -> None:
    """Record the best profile seen so far, exact match winning. The profile's
    NAME is its file's - `<vendor>/<profile>.yml` - kept as `_vendor` and
    `_profile`, the only names the certified autotune directory is allowed to
    use (nothing there names a backend)."""
    names = {"_vendor": path.parent.name, "_profile": path.stem} if path is not None else {}
    if declared == wanted:
        _ACTIVE_PROFILE.clear()
        _ACTIVE_PROFILE.update(cfg)
        _ACTIVE_PROFILE.update(names)
        _ACTIVE_PROFILE["_exact"] = True
    elif not _ACTIVE_PROFILE.get("_exact"):
        matches = [str(m).strip().lower()
                   for m in (cfg.get("compute_capability_matches") or [])]
        if any(wanted.startswith(m) for m in matches):   # a same-major file is remembered by `_remember_major_base`
            _ACTIVE_PROFILE.clear()
            _ACTIVE_PROFILE.update(cfg)
            _ACTIVE_PROFILE.update(names)


def _remember_major_base(cfg: dict, path=None) -> None:
    """Record the base file of the wanted capability's major (`_profiles_for` chose it), unless an exact match
    is already recorded."""
    if _ACTIVE_PROFILE.get("_exact"):
        return
    _ACTIVE_PROFILE.clear()
    _ACTIVE_PROFILE.update(cfg)
    if path is not None:
        _ACTIVE_PROFILE.update({"_vendor": path.parent.name, "_profile": path.stem})


def _for_capability(cfg: dict, wanted: str) -> dict:
    """The device file as the capability `wanted` reads it: the figures its `memory.by_capability[wanted]`
    writes replace the file's own. A file stands for every minor of its major, and some minors hold less
    (sm_86 99 KB of shared memory per block where sm_80 holds 163; a Tegra sm_53 32 K registers per block
    where sm_50 holds 64 K): each such figure is written once, with its source, beside the base's. A
    capability the block does not name reads the file unchanged."""
    over = ((cfg.get("memory") or {}).get("by_capability") or {}).get(wanted)
    if not over:
        return cfg
    out = dict(cfg)
    out["memory"] = {**cfg["memory"], **over}
    return out


def active_vendor_profile() -> dict:
    """The hardware profile in force, or `{}` when none matched."""
    if not _ACTIVE_PROFILE:
        arch_smem_budget()          # resolves and records, cached upstream
    return dict(_ACTIVE_PROFILE)


def sdpa_block_ceiling(seqlen_q: int, head_dim: int):
    """`(block_m, block_n)` the hardware profile allows here, or `(None, None)`.

    A CEILING, not an instruction. The wrapper's own cascade stays the
    proposer - it carries measurements the profiles do not, notably that
    BLOCK_M=64 is the floor of CORRECTNESS on Volta at head_dim<128 while
    volta.yml declares 128 - and this only clamps what it proposes.

    Why it exists: the cascade decides between a 128-row and a 64-row Q tile
    on `Compute.native_bf16`, which distinguishes Volta from Ampere and
    means nothing off CUDA. On an Apple GPU it therefore took the Ampere
    branch and asked for BLOCK_M=128 - four times what
    `apple_silicon.yml` declares (32) for this shape, and more than the
    Metal backend will lower at all. The profile has said 32 since the file
    was written; nothing read it.

    Clamping rather than replacing is what keeps CUDA byte-identical:
    min(64, 128) is Volta's measured 64, min(128, 128) is Hopper's 128.
    Measured 2026-09-06: no NVIDIA tile changes.

    Thresholds are read in file order, first match wins, exactly as the
    profiles are written (decode rows before prefill rows).
    """
    profile = active_vendor_profile()
    for row in profile.get("sdpa_thresholds") or []:
        if "seqlen_q_le" in row and seqlen_q > row["seqlen_q_le"]:
            continue
        if "head_dim_ge" in row and head_dim < row["head_dim_ge"]:
            continue
        if "head_dim_lt" in row and head_dim >= row["head_dim_lt"]:
            continue
        return row.get("block_m"), row.get("block_n")
    return None, None


def sdpa_launch_meta(seqlen_q: int, head_dim: int) -> dict:
    """The flash launch's `num_warps`, and its `qk_chunk` where the row states one (the row of an arch whose
    dot lowers to scalar FMA), from the hardware profile row matching this shape; `{}` when no row matches.
    Same row order and match rule as `sdpa_block_ceiling`. A matching row that states no `num_warps` is an
    error naming it: the launch never takes Triton's hidden default (maintainer 2026-10-08 00:05).

    Until 2026-10-08 `num_warps` was read only beside `qk_chunk`: every other row's stated warps were
    ignored, and the M4 Pro's head_dim-128 attention ran at 4 warps where 8 is 41-43 % faster."""
    profile = active_vendor_profile()
    for i, row in enumerate(profile.get("sdpa_thresholds") or []):
        if "seqlen_q_le" in row and seqlen_q > row["seqlen_q_le"]:
            continue
        if "head_dim_ge" in row and head_dim < row["head_dim_ge"]:
            continue
        if "head_dim_lt" in row and head_dim >= row["head_dim_lt"]:
            continue
        if "num_warps" not in row:
            raise ValueError(f"sdpa_thresholds row {i} {row} matches seqlen_q={seqlen_q} head_dim={head_dim} "
                             f"but states no num_warps; every row states the warps its flash launch runs at")
        return {k: int(row[k]) for k in ("num_warps", "qk_chunk") if k in row}
    return {}


def matrix_unit_flash_tile(head_dim: int, unit: Optional[dict] = None) -> Optional[dict]:
    """The first `flash` row of `unit` (the profile's `matrix_unit`, or its `fp32_split`) holding `head_dim`
    (every row names its `head_dim_le`: `matrix_unit()` refuses one that does not), or None (no unit declared, or a
    head dim beyond its measured rows: the kernel keeps tl.dot). `block_k` is the split rows' field alone."""
    from nbxtensor._impl.ops import matrix_units      # the one decision point, read at the call (a test may replace it)
    for row in (matrix_units.matrix_unit() if unit is None else unit).get("flash") or []:
        if head_dim > row["head_dim_le"]:
            continue
        return {f: int(row[f]) for f in ("block_m", "block_n", "warps_m", "block_k") if f in row}
    return None


def matrix_unit_mm_tile(M: int, N: int, unit: Optional[dict] = None) -> Optional[dict]:
    """The first `matrix_unit.mm` row whose tile fits inside an M x N output (rows are listed largest
    first), else the last row; None when the profile declares no mm rows (the GEMM keeps tl.dot)."""
    from nbxtensor._impl.ops import matrix_units      # the one decision point, read at the call (a test may replace it)
    rows = (matrix_units.matrix_unit() if unit is None else unit).get("mm") or []
    for row in rows:
        if int(row["block_m"]) <= M and int(row["block_n"]) <= N:
            return {k: int(v) for k, v in row.items()}
    return {k: int(v) for k, v in rows[-1].items()} if rows else None


def largest_tile_within_smem(candidates, cost, budget: Optional[int]):
    """The first candidate the hardware can hold, or the smallest if none fits.

    `candidates` are ordered largest-first, as the caller wants them. `cost` is
    a callable returning the shared memory a candidate needs, in bytes; it is
    INJECTED rather than computed here because an analytic formula for a Triton
    kernel's shared memory is a guess, and the note on
    `configs_within_smem_budget` applies with the same force: pruning on a
    guessed budget silently deletes configurations that work.

    `budget=None` means the hardware did not say. The caller's proposal is then
    returned untouched - the same rule, for the same reason.

    Why this exists. A user running 0.5.3 on two A40s (sm_86) could not start a
    single language model on the Triton branch: the flash kernel asked for
    164 352 bytes of shared memory per block against a limit of 101 376, the
    same number in both Triton modes and unmoved by sequence length. The tile
    was chosen at `wrappers.py` on `Compute.native_bf16`, a flag that
    separates Volta from Ampere and nothing else, so sm_86 took the branch
    written for sm_80 - 163 KB of shared memory against its own 99. The engine
    had already written `compute_capability: '8.6'` into the profile it
    generated by itself for that card. The information was present and unused.

    Nothing is ever refused into an empty selection: when no candidate fits,
    the smallest is returned. A tile that spills is measurable and reports
    itself; a selection with nothing in it is a crash at launch.
    """
    ordered = list(candidates)
    if not ordered:
        raise ValueError("largest_tile_within_smem: no candidate offered")
    if budget is None:
        return ordered[0]
    for cand in ordered:
        if cost(cand) <= budget:
            return cand
    return min(ordered, key=cost)


def flash_tile_within_bound(candidates, compiled_shared, budget: Optional[int], say=None):
    """(tile, {tile: shared bytes, or None for a tile that did not compile}): the largest of `candidates` whose compile
    ends within the profile's bound and whose shared memory, read from the compiler by `compiled_shared(tile)`, fits
    `budget` (`largest_tile_within_smem`). A tile whose compile overruns or is refused does not fit; a choice that still
    falls on one (none compiled) is `CompileUnbounded` by name, never launched. A probe that fails otherwise changes
    nothing and says so (`say`): the first candidate stands."""
    from nbxtensor.backend import compile_bound as CB
    read, over = {}, set()

    def cost(tile):
        try:
            read[tuple(tile)] = int(compiled_shared(tile))
        except (CB.CompileUnbounded, CB.CompileRefused):
            read[tuple(tile)] = None
            over.add(tuple(tile))
            return budget + 1
        return read[tuple(tile)]

    ordered = list(candidates)
    try:
        sel = largest_tile_within_smem(ordered, cost, budget)
    except Exception as exc:                       # noqa: BLE001 - a probe that cannot run, said
        (say or _log.debug)(f"[flash] shared-memory probe unavailable ({type(exc).__name__}: {exc}); "
                            f"the tile is not checked against the device")
        return ordered[0], read
    if tuple(sel) in over:
        raise CB.CompileUnbounded(
            f"flash attention: no tile of {ordered} compiles within the bound (autotune.compile_bound_s) and fits "
            f"the card; {sorted(over)} did not compile, so none is launched")
    return sel, read


def configs_within_smem_budget(configs, budget: Optional[int],
                               dtype_bytes: int = 2):
    """Drop the tiles that cannot physically fit in `budget` bytes.

    `budget=None` (no profile matched) returns the space untouched: removing
    configs on a guessed budget is worse than exploring a few that spill,
    because the autotuner measures spilling configs and rejects them, whereas
    a config that was never offered can never be chosen.

    The smallest tile is always kept even if it exceeds the budget, so the
    space is never emptied - an empty autotune list is an import-time crash,
    and a wrong-but-present config is a slow kernel.
    """
    if not budget:
        return configs
    fitting = [c for c in configs
               if smem_bytes_for_config(c, dtype_bytes) <= budget]
    if fitting:
        return fitting
    return [min(configs, key=lambda c: smem_bytes_for_config(c, dtype_bytes))]


def element_wise_configs() -> List[triton.Config]:
    """Autotune configs for element-wise (1D) kernels."""
    import triton
    return [
        triton.Config({'BLOCK_SIZE': 64}, num_warps=2),
        triton.Config({'BLOCK_SIZE': 128}, num_warps=2),
        triton.Config({'BLOCK_SIZE': 256}, num_warps=4),
        triton.Config({'BLOCK_SIZE': 512}, num_warps=4),
        triton.Config({'BLOCK_SIZE': 1024}, num_warps=4),
    ]


def warps_configs() -> List[triton.Config]:
    """Autotune configs sweeping warp counts (for row-wise kernels)."""
    import triton
    return [triton.Config({}, num_warps=2**i) for i in range(6)]


#: The widest feature tile one program of a row reduction holds at once. A reduction that sized its
#: tile to the whole row (`next_power_of_2(feat_dim)`) kept every element in registers: at 4 warps a
#: 224 640-element row is 2 048 fp32 values per thread, which spill to local memory - and the driver
#: reserves local memory for EVERY thread the card can hold, outside any allocator: +2 062 MB on a
#: V100 for one such sum (op-level probe, 2026-10-03), +4.3 GB at Wan2.1-I2V's CFG batch, the memory
#: its 480x832 run lacked at SDPA::0. 4 096 elements is 32 fp32 values per thread at 4 warps - inside
#: the register file on every NVIDIA and AMD part - and the cap `batch_norm`'s spatial tile already
#: uses. A row wider than one tile is walked in tiles; a row that fits one tile is reduced exactly as
#: before (one tile, no added term), so its bytes do not move.
REDUCTION_FEAT_TILE = 4096


def reduction_feat_tile(args: Dict) -> int:
    """The feature tile of a looped row reduction: the row, rounded up, at most one tile."""
    return min(next_power_of_2(args['feat_dim']), REDUCTION_FEAT_TILE)


def row_program_configs() -> List[triton.Config]:
    """The candidates the certifier proves for a row kernel holding its whole padded row (softmax, layer norm, RMS
    norm - certified per key since 2026-10-19 instead of a hand table): rows per program x warps. The configuration such a kernel ran before
    it was certified is among them (`batch_block_heuristic`: 1 row for a row of 64 or more, up to 128 rows for a short
    one; 4 warps) - a certified winner equal to it changes no bit. Rows per program partition independent rows and
    change no bit; the warps split a row's reduction and can."""
    import triton
    return [triton.Config({'BLOCK_SIZE_BATCH': rows}, num_warps=warps)
            for rows in (1, 2, 4, 8, 16, 32, 64, 128) for warps in (1, 2, 4, 8)]


def fits_thread_registers(elements: int, num_warps: int) -> bool:
    """Whether a program holding `elements` (rows x padded row) over `num_warps` warps keeps at most the profile's
    `memory.max_registers_per_thread` elements per thread (an element a register, as the block bound counts it). A
    profile that declares no per-thread bound (Apple: its lowering's own bound is `reduced_extent_max`) bounds
    nothing here. Measured 2026-10-26: one warp over a 16 384-wide fp16 row (512 elements a thread) compiled for
    over 30 minutes in LLVM and stalled the certification of the fp16 contract's softmax keys."""
    from nbxtensor._impl.ops.wrappers import _arch_param
    per = _arch_param("memory", "max_registers_per_thread", None)
    if per is None:
        return True
    warp = _arch_param("memory", "warp_size", None)
    if warp is None:
        raise RuntimeError("ZERO FALLBACK: the profile declares memory.max_registers_per_thread but no memory.warp_size")
    return int(elements) <= int(per) * int(warp) * int(num_warps)


def prune_row_programs(configs, named_args, **kwargs):
    """A program holds rows x the padded row: one row whatever its length, more only while the tile stays within the
    backend's reduce-tile cap (`nbx_tensor.reduce_tile_max`, where the lowering refuses beyond) AND within the
    registers of one block (`memory.max_registers_per_block` of the profile: an fp32 element a register) - a tile past
    them spills and its compile alone ran tens of minutes per config (the first norm certification, 2026-10-22: no key
    done in 94 min on two cards); never more rows than exist."""
    from nbxtensor.backend.capabilities import reduce_tile_max
    from nbxtensor._impl.ops.wrappers import _arch_param
    regs = _arch_param("memory", "max_registers_per_block", None)
    if regs is None:
        raise RuntimeError("ZERO FALLBACK: the hardware profile declares no memory.max_registers_per_block - the row "
                           "programs' tile has no bound")
    feat = next_power_of_2(int(named_args['feat_dim']))
    rows = int(named_args['batch_dim'])
    cap = min(reduce_tile_max(), int(regs))
    keep = [c for c in configs
            if c.kwargs['BLOCK_SIZE_BATCH'] * feat <= max(cap, feat)
            and c.kwargs['BLOCK_SIZE_BATCH'] <= max(1, rows)
            and fits_thread_registers(c.kwargs['BLOCK_SIZE_BATCH'] * feat, c.num_warps)]
    return keep or [max(configs, key=lambda c: c.num_warps)]


def gemv_vec_configs() -> List[triton.Config]:
    """The candidates the certifier proves for the SIMT GEMV (`gemv_vec_kernel`, the decode projection of every
    language model - workstream 1, small-M GEMM): output rows per program x K chunk x warps x stages. The tiles it
    ran before it was certified are among them (8 x 256, 4 warps, 1 stage; Apple's 8 x 128). Every config reduces all
    of K inside one program in a fixed chunk order - no split-K, no atomics: the chunk width moves the summation
    order and so can move bits, rows per program cannot."""
    import triton
    return [triton.Config({'BLOCK_N': bn, 'BLOCK_K': bk}, num_warps=w, num_stages=st)
            for bn in (4, 8, 16, 32) for bk in (128, 256, 512, 1024) for w in (2, 4, 8) for st in (1, 2)]


def prune_gemv_vec(configs, named_args, **kwargs):
    """A program's tile is BLOCK_N x BLOCK_K: at most the backend's reduce-tile cap (`nbx_tensor.reduce_tile_max`,
    where its lowering refuses beyond - Metal's 1024-thread threadgroup) and, on a backend that stages the reduce one
    element per thread, a K chunk within the program's threads (`nbx_tensor.reduced_extent_max`); never a chunk wider
    than K's next power of two nor more rows than N's but the smallest candidate."""
    from nbxtensor.backend.capabilities import reduce_tile_max, reduced_extent_max
    cap = reduce_tile_max()
    k = next_power_of_2(int(named_args['K']))
    n = next_power_of_2(int(named_args['N']))
    bk_min = min(c.kwargs['BLOCK_K'] for c in configs)
    bn_min = min(c.kwargs['BLOCK_N'] for c in configs)
    keep = [c for c in configs
            if c.kwargs['BLOCK_N'] * c.kwargs['BLOCK_K'] <= cap
            and c.kwargs['BLOCK_K'] <= max(k, bk_min) and c.kwargs['BLOCK_N'] <= max(n, bn_min)]
    keep = [c for c in keep if reduced_extent_max(c.num_warps) is None
            or c.kwargs['BLOCK_K'] <= reduced_extent_max(c.num_warps)]
    if not keep:
        raise ValueError(f"ZERO FALLBACK: no GEMV tile fits the backend's reduce tile of {cap} (N={named_args['N']}, "
                         f"K={named_args['K']})")
    return keep


def addmv_configs() -> List[triton.Config]:
    """The candidates the certifier proves for `addmv_kernel` (the decode projection WITH a bias, `addmm` at M <= 4):
    output rows x reduction tile x warps. The kernel keeps a BLOCK_N x BLOCK_M fp32 accumulator and reduces it after
    the loop. The tiles it ran before (64 x 256, 4 warps; Apple's 8 x 128 at 32 warps) are among them."""
    import triton
    return [triton.Config({'BLOCK_N': bn, 'BLOCK_M': bm}, num_warps=w)
            for bn in (8, 16, 32, 64) for bm in (128, 256, 512) for w in (4, 8, 32)]


def prune_addmv(configs, named_args, **kwargs):
    """The accumulator tile BLOCK_N x BLOCK_M within the backend's reduce-tile cap (`reduce_tile_max`), never a tile
    wider than M's next power of two nor more rows than N's but the smallest candidate; on a backend that stages the
    reduce one element per thread, a reduction tile within the program's threads (`nbx_tensor.reduced_extent_max`;
    Metal, measured 2026-09-07: 64 x 256 against a 128-thread group refused)."""
    from nbxtensor.backend.capabilities import reduce_tile_max, reduced_extent_max
    cap = reduce_tile_max()
    m = next_power_of_2(int(named_args['M']))
    n = next_power_of_2(int(named_args['N']))
    bm_min = min(c.kwargs['BLOCK_M'] for c in configs)
    bn_min = min(c.kwargs['BLOCK_N'] for c in configs)
    keep = [c for c in configs
            if c.kwargs['BLOCK_N'] * c.kwargs['BLOCK_M'] <= cap
            and c.kwargs['BLOCK_M'] <= max(m, bm_min) and c.kwargs['BLOCK_N'] <= max(n, bn_min)]
    keep = [c for c in keep if reduced_extent_max(c.num_warps) is None
            or c.kwargs['BLOCK_M'] <= reduced_extent_max(c.num_warps)]
    if not keep:
        raise ValueError(f"ZERO FALLBACK: no addmv tile fits the backend's reduce tile of {cap} (N={named_args['N']}, "
                         f"M={named_args['M']})")
    return keep


def row_reduce_configs() -> List[triton.Config]:
    """The candidates the certifier proves for a looped row reduction (sum, mean, amax - chantier 1): rows per program x
    the feature tile the row is walked by x warps. What such a kernel ran before it was certified is among them
    (`batch_block_heuristic` rows, `reduction_feat_tile` tile, 4 warps)."""
    import triton
    return [triton.Config({'BLOCK_SIZE_BATCH': rows, 'BLOCK_SIZE_FEAT': tile}, num_warps=warps)
            for rows in (1, 2, 4, 8, 16, 32, 64, 128) for tile in (64, 256, 1024, 4096) for warps in (2, 4, 8)]


def prune_row_reduce(configs, named_args, **kwargs):
    """No more rows than exist, no tile wider than the padded row (it only masks), and a rows x tile block within the
    backend's reduce-tile cap (`nbx_tensor.reduce_tile_max`), the registers of one block (`memory.max_registers_per_
    block`: an fp32 element a register - a 128 x 4 096 block spilled and ptxas took minutes per candidate, the c1rest
    certification, 2026-10-23 17:57) and the per-thread bound (`reduced_extent_max`)."""
    from nbxtensor.backend.capabilities import reduce_tile_max, reduced_extent_max
    from nbxtensor._impl.ops.wrappers import _arch_param
    regs = _arch_param("memory", "max_registers_per_block", None)
    if regs is None:
        raise RuntimeError("ZERO FALLBACK: the hardware profile declares no memory.max_registers_per_block - the row "
                           "reductions' block has no bound")
    rows, feat = int(named_args['batch_dim']), next_power_of_2(max(1, int(named_args['feat_dim'])))
    cap = min(reduce_tile_max(), int(regs))
    keep = []
    for c in configs:
        r, t = c.kwargs['BLOCK_SIZE_BATCH'], c.kwargs['BLOCK_SIZE_FEAT']
        per = reduced_extent_max(c.num_warps)
        if r <= max(1, rows) and t <= max(64, feat) and r * t <= cap and (per is None or t <= per):
            keep.append(c)
    return keep or [min(configs, key=lambda c: c.kwargs['BLOCK_SIZE_BATCH'] * c.kwargs['BLOCK_SIZE_FEAT'])]


def batch_block_heuristic(args: Dict) -> int:
    """Heuristic for batch block size in softmax/norm kernels.

    For small feature dims (< 64) and large batch, processes multiple rows
    per program for efficiency.
    """
    return (min(max(1, next_power_of_2(args['batch_dim'] // 2 ** 10)), 128)
            if args['feat_dim'] < 64 else 1)


def reduction_configs() -> List[triton.Config]:
    """Autotune configs for row-wise reduction kernels (BLOCK_M x BLOCK_N)."""
    import triton
    return [
        triton.Config({'BLOCK_M': 8, 'BLOCK_N': 1024}, num_warps=8),
        triton.Config({'BLOCK_M': 8, 'BLOCK_N': 2048}, num_warps=8),
        triton.Config({'BLOCK_M': 16, 'BLOCK_N': 512}, num_warps=4),
        triton.Config({'BLOCK_M': 16, 'BLOCK_N': 1024}, num_warps=8),
        triton.Config({'BLOCK_M': 32, 'BLOCK_N': 256}, num_warps=4),
        triton.Config({'BLOCK_M': 32, 'BLOCK_N': 512}, num_warps=4),
    ]


def matmul_configs() -> List[triton.Config]:
    """Autotune configs for matmul kernels (CUDA).

    num_stages clamped to 2 on V100 via _safe_num_stages().
    """
    import triton
    return [
        triton.Config({'BLOCK_M': 128, 'BLOCK_N': 256, 'BLOCK_K': 64, 'GROUP_M': 8},
                      num_stages=_safe_num_stages(3), num_warps=8),
        triton.Config({'BLOCK_M': 64, 'BLOCK_N': 256, 'BLOCK_K': 32, 'GROUP_M': 8},
                      num_stages=_safe_num_stages(4), num_warps=4),
        triton.Config({'BLOCK_M': 128, 'BLOCK_N': 128, 'BLOCK_K': 32, 'GROUP_M': 8},
                      num_stages=_safe_num_stages(4), num_warps=4),
        triton.Config({'BLOCK_M': 128, 'BLOCK_N': 64, 'BLOCK_K': 32, 'GROUP_M': 8},
                      num_stages=_safe_num_stages(4), num_warps=4),
        triton.Config({'BLOCK_M': 64, 'BLOCK_N': 128, 'BLOCK_K': 32, 'GROUP_M': 8},
                      num_stages=_safe_num_stages(4), num_warps=4),
        triton.Config({'BLOCK_M': 128, 'BLOCK_N': 32, 'BLOCK_K': 32, 'GROUP_M': 8},
                      num_stages=_safe_num_stages(4), num_warps=4),
        triton.Config({'BLOCK_M': 64, 'BLOCK_N': 32, 'BLOCK_K': 32, 'GROUP_M': 8},
                      num_stages=_safe_num_stages(5), num_warps=2),
        triton.Config({'BLOCK_M': 32, 'BLOCK_N': 64, 'BLOCK_K': 32, 'GROUP_M': 8},
                      num_stages=_safe_num_stages(5), num_warps=2),
    ]


# --- R33: identify the backend before any kernel module asks Triton --------
#
# `matmul.py` calls `triton.runtime.driver.active.get_current_target()` at
# MODULE IMPORT to choose its autotune space. That question makes Triton probe
# every registered backend, and upstream's AMD probe runs `import torch`
# inside its own `is_active()` - so importing a kernel module pulled torch
# into the process, on a CUDA box as much as on a Mac.
#
# `gpu_backend()` answers the same question with three torch-free
# probes and records the result in `TRITON_DEFAULT_BACKEND`, after which
# Triton resolves straight to that backend and probes nothing else. Doing it
# here, in the module every kernel imports before it asks anything, is what
# makes the ordering reliable rather than accidental.
#
# Wrapped: on a machine with no GPU at all this raises, and a kernel module
# must still be importable - the refusal belongs at the call site, not at
# import.
try:                                          # pragma: no cover - env-dependent
    from nbxtensor.backend.runtime import gpu_backend as _r33_pin_backend

    _r33_pin_backend()
except Exception:
    pass
