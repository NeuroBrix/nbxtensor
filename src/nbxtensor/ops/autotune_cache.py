"""E2-full - persistable autotune-config artifact (scoping §Phase 4a.4).

Triton's own disk cache (`cache_results=True`) persists autotune
selections keyed by SOURCE HASH - any kernel-file edit invalidates it
and the next run re-benches (the battery kernel-edit false-RED class,
and a run-to-run timing-variance surface). This module captures the
SELECTED configs keyed by OUR fingerprint - (kernel qualname,
autotune-key literal, arch) - and seeds them back into the Autotuner
in-memory caches, immune to source-hash invalidation:

  capture()  after a warmed pass (the replay recording pass), walk the
             five sanctioned Autotuner kernels (mm/bmm/addmm/conv2d/
             depthwise - the Phase 1.5 scope) and merge their selected
             configs into the artifact.
  seed_late() lazily on first launch per kernel, insert stored configs
             into that Autotuner's cache: a hit means run() never benches
             (`seed()` remains for `tuning.py`'s public API).

R33: imports triton + stdlib only. The artifact is an optimization,
never a failure source - every I/O error degrades to "no seed".
Storage: <replay cache directory>/autotune_configs_<arch>-<generator>-e<bits epoch>.json; the directory is the application's to give
(`set_replay_cache_dir`), see `_dir`.
"""

import ast
import json
import os
from typing import Callable, Dict, Iterator, List, Optional, Tuple
import logging
import re
from nbxtensor._impl.kernel_identity import name_of as _name_of

__all__ = ["set_replay_cache_dir", "arch_fingerprint", "register_kernel_module_prefix", "config_to_dict",
           "config_from_dict", "COMPILE_DID_NOT_END", "record_compile_timeout", "compile_timed_out",
           "record_screen_exclusions", "screen_exclusions", "mark_unmeasured", "is_unmeasured", "capture",
           "forget", "seed_late", "seed", "key_of", "qual_of", "note_timings", "artifact_path"]
_log = logging.getLogger(__name__)

# The machine's replay cache (the producer's accumulation across models, and
# the correctness screen's exclusions). NEUROBRIX_REPLAY_CACHE relocates it -
# a gate that needs a truly cold sweep per arm gives every arm its own, else
# sweep mode seeds the autotuners from here and no arm sweeps (2026-09-06:
# a screened arm reported "checked 0 key(s)" for exactly this reason).
_REPLAY_DIR: list = [None]      # what the application gave (`set_replay_cache_dir`): a path, or a callable returning one
_HOME_REPLAY_DIR = os.path.join(os.path.expanduser("~"), ".neurobrix", "replay_cache")


def set_replay_cache_dir(where) -> None:
    """The application gives the library the directory of its replay cache: a path, or a callable returning one (read
    when used, never frozen); None forgets it. The library holds no application's name or path: the directory is the
    caller's to give, and what it gives wins over every default below."""
    if where is not None and not (callable(where) or isinstance(where, (str, os.PathLike))):
        raise TypeError("set_replay_cache_dir: a path, a callable returning a path, or None")
    _REPLAY_DIR[0] = where


def _dir() -> str:
    """Where the local replay cache lives, read WHEN USED: the directory the application gave
    (`set_replay_cache_dir`), else, UNTIL THE ENGINE GIVES ITS OWN, the one the engine's own environment variable and
    home name (kept only so the engine keeps its cache where it is; removed with the engine's call, see the changelog).

    Read at each call: the directory given (a callable is called again) and `NEUROBRIX_REPLAY_CACHE`. Computed once, when
    this module is imported: `_HOME_REPLAY_DIR`, the default under the home directory - a `HOME` changed later does not
    move it.

    The whole answer was once a module global computed at import time. A value frozen at import
    from an environment variable is the same class of defect as a literal
    standing in for a runtime value: whoever imports the module first decides it
    for the whole process. Measured 2026-09-17 - a test redirecting
    the cache to a tmp path imported this module inside its own
    body, froze the tmp path, and a later test in the same process asserting on
    the real directory failed. monkeypatch restored the env; it could not
    restore a constant already computed from it.
    """
    given = _REPLAY_DIR[0]
    if given is not None:
        return str(given() if callable(given) else given)
    return os.environ.get("NEUROBRIX_REPLAY_CACHE") or _HOME_REPLAY_DIR


#: The directory as it stood AT IMPORT. Kept as a real attribute because
#: `importlib.reload` is how the relocation test observes it, and a module
#: __getattr__ does not survive that cleanly. Everything INSIDE this module
#: calls `_dir()` instead, so a process that changes the environment after
#: import writes where the environment now says - which is what a test
#: redirecting it to a tmp path needs, and what a later test reading the real
#: directory needs too.
_DIR = _dir()

# The sanctioned autotune surface (Phase 1.5 doctrine: mm/bmm/addmm/
# conv2d only) - explicit list, not a gc walk. A new autotuned kernel
# is added here the day its autotune exception is granted. maintainer
# ruling 2026-08-16: NO autotuner lives outside this regime (the one
# historical candidate outside it, the FlagGems kernels/utils remnant,
# was dead code and was removed 2026-08-17). Since the owner directive of
# 2026-09-06 the regime is the CERTIFIED DIRECTORY (`kernels/
# autotune_certified.py`, `config/autotune/<vendor>/<profile>/`): a shape it
# holds is applied at load; a shape it lacks sweeps at runtime with the
# consensus screen and lands HERE, the machine's local replay cache.
_KERNEL_SITES = (
    ("nbxtensor._impl.ops.matmul", "matmul_kernel"),
    ("nbxtensor._impl.ops.matmul", "addmm_kernel"),
    ("nbxtensor._impl.ops.baddbmm_op", "baddbmm_kernel"),
    ("nbxtensor._impl.ops.conv2d", "conv2d_forward_kernel"),
    ("nbxtensor._impl.ops.depthwise_conv2d", "depthwise_conv2d_kernel"),
    # workstream 1: certified per key like the five above (the softmax's module is imported with the wrappers; the
    # matrix-unit flash's only when an attention takes it - a certification before any attention found no tuner)
    ("nbxtensor._impl.ops.softmax", "softmax_forward_kernel"),
    ("nbxtensor._impl.ops.flash_attention_m8n8k4", "flash_attention_m8n8k4_kernel"),
    # C3: the tl.dot flash's tile, certified where the profile declares no hand table (`sdpa_thresholds`)
    ("nbxtensor._impl.ops.flash_attention", "flash_attention_certified_kernel"),
)


def arch_fingerprint() -> Optional[str]:
    """The architecture key a measured or calibrated record is filed under: `device.target_name()`
    (`<backend>-<arch>`, "cuda-70", "mps-apple-m4-pro"). None when the driver query fails - no fingerprint means NO
    artifact (capture/seed no-op), never a shared cross-arch bucket
    (an sm_80 config seeded onto sm_70 fails at compile inside a user
    run)."""
    try:
        from nbxtensor.device import target_name  # no driver probe (R33)
        return target_name()
    except Exception:
        return None


def _running_generator() -> Optional[str]:
    """The code generator about to run, as the certified directory's proofs record it
    (`kernels.autotune_certified.running_generator`: the Triton distribution, the target, and the
    out-of-tree backend's source hash where one generates the code). None when it cannot be named."""
    try:
        from nbxtensor.ops.autotune_certified import running_generator
        return running_generator()
    except Exception:
        return None


def _generator_tag() -> Optional[str]:
    """A file-safe tag of the running generator: its backend hash's short id where the backend is
    out of tree (`msl-v0.1-42e` -> `42e`), else the whole identity flattened."""
    gen = _running_generator()
    if not gen:
        return None
    import re as _re
    m = _re.search(r"msl-v[\d.]+-([0-9a-f]{3,})", gen)   # the proof records the short id (`msl-v0.1-42e`)
    tag = m.group(1) if m else _re.sub(r"[^0-9A-Za-z.]+", "_", gen).strip("_")
    return tag[:40] or None


def artifact_path():
    """Return the `Path` of the process replay artifact that `seed()` and `capture()` read and write, or `None`."""
    from pathlib import Path
    p = _artifact_path()
    return None if p is None else Path(p)


def _artifact_path() -> Optional[str]:
    """The replay artifact of THIS backend, arch AND code generator. A configuration is a property
    of the compiler that produced it (the certified directory's generator door, 2026-09-06): a
    sweep made under one generator is never seeded under another. Before 2026-09-28 the file was
    named by arch alone, and on the reference Apple Silicon host the two "served" gates of the triton-ext bump took 545 of
    their 1 400 key uses from sweeps the retired compiler had made. No generator name, no artifact.

    And by the library's BITS EPOCH (`autotune_certified.BITS_EPOCH`): a configuration was chosen
    against the bits of the library that swept it, so after an upgrade that moves the bits the older
    artifact is never read and its keys autotune again - the replay artifact is no back door around
    the certificate's epoch refusal."""
    arch = arch_fingerprint()
    if arch is None:
        return None
    gen = _generator_tag()
    if gen is None:
        return None
    from nbxtensor.ops.autotune_certified import BITS_EPOCH
    return os.path.join(_dir(), f"autotune_configs_{arch}-{gen}-e{BITS_EPOCH}.json")


_KERNEL_MODULE_PREFIXES: Tuple[str, ...] = ("nbxtensor._impl.ops.",)


def register_kernel_module_prefix(prefix: str) -> None:
    """An application that keeps Triton kernels of its own names the module prefix they live under (`"app.kernels."`):
    every autotuned kernel of a module loaded under it is then captured, seeded and certified like the library's. The
    library holds no application's prefix; with none registered only `nbxtensor._impl.ops.` is walked. Idempotent; a prefix
    ends in a dot (one is added)."""
    global _KERNEL_MODULE_PREFIXES
    if not isinstance(prefix, str) or not prefix.strip("."):
        raise ValueError(f"register_kernel_module_prefix: a module prefix such as 'app.kernels.', not {prefix!r}")
    p = prefix if prefix.endswith(".") else prefix + "."
    if p not in _KERNEL_MODULE_PREFIXES:
        _KERNEL_MODULE_PREFIXES = _KERNEL_MODULE_PREFIXES + (p,)


def _one_tuner_per_name(named: Dict[str, object], tuner) -> str:
    """The tuner's declared name; a second tuner over one name would file its records under the other's, refused."""
    name = _name_of(tuner)
    held = named.setdefault(name, tuner)
    if held is not tuner:
        from nbxtensor._impl.kernel_identity import KernelNameTaken
        raise KernelNameTaken(f"two tuners are filed under the kernel name {name!r}: each tuner's kernel declares "
                              "its own name")
    return name


def _autotuners() -> Iterator[Tuple[str, object]]:
    """Every Autotuner the process has loaded from the kernel library - the
    five sanctioned sites first (imported on demand), then every other kernel
    module already in sys.modules under the library's own prefix (`nbxtensor._impl.ops.`) or one the application registered
    (`register_kernel_module_prefix`). Since 2026-09-05
    the application is the only persistence of a sweep (upstream's on-disk cache
    keyed its files by a torch-importing driver probe and was dropped), so
    every tuner's selections are captured, not only the matmul class's."""
    import importlib
    import sys
    from triton.runtime.autotuner import Autotuner
    seen, named = set(), {}
    for mod_name, attr in _KERNEL_SITES:
        try:
            obj = getattr(importlib.import_module(mod_name), attr, None)
        except Exception:
            continue
        if isinstance(obj, Autotuner):
            seen.add(id(obj))
            yield _one_tuner_per_name(named, obj), obj
    for mod_name, mod in list(sys.modules.items()):
        # the kernel files: the library's own (`nbxtensor._impl.ops.`) and the prefixes the application registered
        if not mod_name.startswith(_KERNEL_MODULE_PREFIXES) or mod is None:
            continue
        for attr, obj in list(vars(mod).items()):
            if isinstance(obj, Autotuner) and id(obj) not in seen:
                seen.add(id(obj))
                yield _one_tuner_per_name(named, obj), obj


def config_to_dict(cfg) -> Dict:
    """A Triton config as the sweep store and a certified directory record it."""
    return {"kwargs": dict(cfg.kwargs), "num_warps": cfg.num_warps,
            "num_stages": cfg.num_stages, "num_ctas": cfg.num_ctas,
            "maxnreg": cfg.maxnreg}


def config_from_dict(d):
    """A recorded configuration (`config_to_dict`) back as a Triton config."""
    import triton
    return triton.Config(dict(d["kwargs"]), num_warps=d["num_warps"],
                         num_stages=d["num_stages"], num_ctas=d["num_ctas"],
                         maxnreg=d.get("maxnreg"))


def _exclusions_path() -> Optional[str]:
    """Where the correctness screen's exclusions are kept, beside the sweep."""
    path = _artifact_path()
    if path is None:
        return None
    return path.replace("autotune_configs_", "autotune_exclusions_")


#: the kind of an exclusion whose candidate's compile did not end within the profile's bound (C18)
COMPILE_DID_NOT_END = "compile did not end"


def _compile_timeout_ident(kernel: str, key, config: str, stamp: str) -> str:
    """The exclusions file's identity of a compile timeout: kernel, key, candidate and the stamp it was met under."""
    return f"{kernel}::{key!r}::{config}::{COMPILE_DID_NOT_END}::{stamp}"


def record_compile_timeout(kernel: str, key, config: str, stamp: str) -> int:
    """Keep a candidate whose compile did not end within the bound, under the proofs' stamp (device class, compiler
    identity, assembler build: a new compiler tries it again), beside the screen's other exclusions; a later sweep in
    this home skips it by name instead of paying the bound again (coordinator 18:30 23/11)."""
    return record_screen_exclusions([{"kernel": kernel, "key": key, "config": config, "kind": COMPILE_DID_NOT_END,
                                      "stamp": stamp, "ident": _compile_timeout_ident(kernel, key, config, stamp)}])


def compile_timed_out(kernel: str, key, config: str, stamp: str) -> bool:
    """Whether this candidate's compile was recorded as not ending within the bound, under this stamp."""
    path = _exclusions_path()
    if path is None:
        return False
    try:
        with open(path) as f:
            stored = json.load(f)
    except (OSError, ValueError):
        return False
    return _compile_timeout_ident(kernel, key, config, stamp) in stored


def record_screen_exclusions(entries) -> int:
    """Persist configs the correctness screen refused, so a later sweep and its readers see them.

    A config excluded for being WRONG and a config that merely lost on speed
    are indistinguishable in a sweep that records only the winner - and they
    are not the same fact at all. One is a tuning outcome; the other is a
    backend defect with a shape attached.

    Keyed by kernel, key and config so repeated runs merge instead of
    accumulating duplicates. Best-effort: a sweep that cannot be written must
    never fail a launch, and the exclusions are also printed as they happen.
    """
    path = _exclusions_path()
    if path is None or not entries:
        return 0
    try:
        os.makedirs(_dir(), exist_ok=True)
        stored: Dict[str, Dict] = {}
        try:
            with open(path) as f:
                stored = json.load(f)
        except (OSError, ValueError):
            stored = {}
        added = 0
        for entry in entries:
            entry = dict(entry)
            ident = entry.pop("ident", None) or f"{entry.get('kernel')}::{entry.get('key')!r}::{entry.get('config')}"
            if ident not in stored:
                stored[ident] = entry
                added += 1
        if added:
            with open(path, "w") as f:
                json.dump(stored, f, indent=1, default=str)
        return added
    except OSError:
        return 0


def screen_exclusions() -> Dict[str, Dict]:
    """Everything the screen has refused on this machine."""
    path = _exclusions_path()
    if path is None:
        return {}
    try:
        with open(path) as f:
            return json.load(f)
    except (OSError, ValueError):
        return {}


#: Keys whose config was chosen WITHOUT measurement -- e.g. the bench was
#: skipped because its arguments alone exceed the machine's available memory,
#: so timing candidates would have measured the swap and not the kernels. A
#: choice made without measurement must never be recorded as if measured:
#: persisted, it would outlive the pressure that forced it and keep deciding
#: on machines and days it knows nothing about.
#: Kept on the tuner itself (`_nbx_unmeasured`), like everything this module remembers of ONE tuner: a table keyed by
#: `id(tuner)` outlives it, and the next tuner built at the freed address inherits what was said of the dead one.
def mark_unmeasured(at, key) -> None:
    """Mark a key of this autotuner as served without a measurement."""
    _kept_on(at, "_nbx_unmeasured", set).add(tuple(key) if isinstance(key, (list, tuple)) else key)


def _kept_on(at, name: str, make):
    """The record `name` the tuner `at` carries, made by `make()` the first time: it dies with the tuner."""
    held = getattr(at, name, None)
    if held is None:
        held = make()
        setattr(at, name, held)
    return held


def is_unmeasured(at, key) -> bool:
    """Whether a key of this autotuner was served without a measurement."""
    return (tuple(key) if isinstance(key, (list, tuple)) else key) in getattr(at, "_nbx_unmeasured", ())


def capture() -> int:
    """Merge every selected config into the artifact. Returns the
    number of NEW entries written (0 = artifact already covers this
    process's selections)."""
    path = _artifact_path()
    if path is None:
        return 0
    # THE RECORD CARRIES WHAT IT IS. A configuration the screen seated without
    # an oracle is the fastest among candidates nothing verified, and until the
    # owner's ruling of 2026-09-12 it was written here exactly like one an fp64
    # oracle had adjudicated. The engine still runs and the screen still ranks
    # by speed; what it may no longer do is produce a record that reads as a
    # validation. The certified directory is a different path entirely
    # (`config/autotune/`, filled only by `neurobrix autotune certify`), so
    # nothing here can reach it - this is the mention where it IS recorded.
    try:
        from nbxtensor.backend.launcher import adjudicated as _adjudicated, unscreened as _unscreened
        unverified = {(u.kernel, repr(u.key)): u.reason for u in _unscreened()}
        verified = _adjudicated()
    except Exception:                       # never turn a record into a failure
        unverified, verified = {}, {}

    entries: Dict[str, Dict] = {}
    skipped_unmeasured = 0
    for qual, at in _autotuners():
        for key, cfg in getattr(at, "cache", {}).items():
            if is_unmeasured(at, key):
                skipped_unmeasured += 1
                continue
            rec = config_to_dict(cfg)
            timing = getattr(at, "_nbx_bench_margins", {}).get(key)
            if timing is not None:
                rec["timing"] = timing
            adjudicator = verified.get((qual, repr(key)))
            if adjudicator is not None:
                rec["screened"] = True
                rec["screened_by"] = adjudicator
            reason = unverified.get((qual, repr(key)))
            if reason is not None:
                rec["screened"] = False
                rec["unscreened_reason"] = reason
                rec["provenance"] = ("fastest among candidates nothing "
                                     "verified - NOT a validated setting")
            # A shape over the screening budget is screened on ROW WINDOWS, and the proof
            # names them: what was verified and what was not must always be readable
            # (owner, 2026-09-23). Recorded for the key whether the windows were adjudicated
            # by the fp64 oracle or, where no windowed oracle covers the kernel, by consensus.
            try:
                from nbxtensor.backend.launcher import screen_windows_of
                win = screen_windows_of(key)
            except Exception:                            # noqa: BLE001
                win = None
            if win is not None:
                rec["screened"] = True
                rec["screened_on_windows"] = win["windows"]
                rec["screened_by"] = win["adjudicated_by"]
                rec["screen_kept"] = f"{win['kept']} of {win['candidates']}"
                rec["provenance"] = (
                    f"verified on {win['windows']} by {win['adjudicated_by']}; the rest of "
                    f"the output and the input buffers were NOT compared")
            entries[f"{qual}::{key!r}"] = rec
    if skipped_unmeasured:
        _log.debug(f"[AUTOTUNE_CACHE] {skipped_unmeasured} choice(s) made without "
                   f"measurement were NOT persisted")
    if not entries:
        return 0
    try:
        os.makedirs(_dir(), exist_ok=True)
        stored: Dict[str, Dict] = {}
        try:
            with open(path) as f:
                stored = json.load(f)
        except (OSError, ValueError):
            stored = {}
        new = {k: v for k, v in entries.items() if k not in stored}
        if new:
            stored.update(new)
            with open(path, "w") as f:
                json.dump(stored, f)
            if _STORED[0] is not None and _STORED_PATH[0] == path:
                _STORED[0] = stored
                _STORED_BY_QUAL[0] = None
        return len(new)
    except OSError:
        return 0


def forget(qual: str, key: tuple) -> bool:
    """Drop one key's setting from the artifact: `capture` never replaces an entry it finds, so a setting the launch
    refuses would be read back by every later process. True when the artifact held it."""
    path, name = _artifact_path(), f"{qual}::{key!r}"
    if _STORED[0] is not None and _STORED_PATH[0] == path and _STORED[0].pop(name, None) is not None:
        _STORED_BY_QUAL[0] = None                     # its index is built again from what is left
    if path is None:
        return False
    try:
        with open(path) as f:
            stored = json.load(f)
        if stored.pop(name, None) is None:
            return False
        with open(path, "w") as f:
            json.dump(stored, f)
    except (OSError, ValueError):
        return False
    return True


_STORED: List[Optional[Dict[str, Dict]]] = [None]     # the artifact, read once per path (`_stored`)
_STORED_PATH: List[Optional[str]] = [None]            # `_artifact_path()` that `_STORED[0]` was loaded from
_STORED_BY_QUAL: List[Optional[Dict[str, List[Tuple[str, Dict]]]]] = [None]
_STORED_BY_QUAL_SRC: List[Optional[Dict[str, Dict]]] = [None]


_RETIRED_NAMED: set = set()     # replay artifacts of another bits epoch already named in this process


def _name_retired(path: Optional[str]) -> None:
    """Name, once, every replay artifact of this arch and generator that the bits epoch retired: the old name of
    before the epoch (`autotune_configs_<arch>-<gen>.json`) and any other `-e<n>`. Never read: its keys sweep."""
    if path is None:
        return
    from nbxtensor.ops.autotune_certified import BITS_EPOCH
    base = path[: -len(f"-e{BITS_EPOCH}.json")]
    folder, stem = os.path.dirname(base), os.path.basename(base)
    try:
        names = os.listdir(folder)
    except OSError:
        return
    for name in sorted(names):
        m = re.fullmatch(re.escape(stem) + r"(?:-e(\d+))?\.json", name)
        full = os.path.join(folder, name)
        if m is None or full == path or full in _RETIRED_NAMED:
            continue
        _RETIRED_NAMED.add(full)
        _log.warning("%s", f"[autotune] replay artifact NOT READ {full}: written at bits epoch {m.group(1) or 'none'}, "
                           f"this library computes bits epoch {BITS_EPOCH} - its keys sweep at runtime")


def _stored() -> Dict[str, Dict]:
    """The artifact's entries, read once per artifact path ({} when there is none or it cannot be read). Reloads
    when `_artifact_path()` changes (`NEUROBRIX_REPLAY_CACHE` or `set_replay_cache_dir`). A replay artifact of another
    bits epoch is never read; it is named once (`_name_retired`)."""
    path = _artifact_path()
    if _STORED[0] is None or _STORED_PATH[0] != path:
        _STORED_PATH[0] = path
        _STORED_BY_QUAL[0] = None
        if path is None:
            _STORED[0] = {}
        else:
            _name_retired(path)
            try:
                with open(path) as f:
                    _STORED[0] = json.load(f)
            except (OSError, ValueError):
                _STORED[0] = {}
    return _STORED[0]


def _stored_by_qual() -> Dict[str, List[Tuple[str, Dict]]]:
    """Lazy index over `_stored()`, mapping `qual` -> list of `(k, v)` entries."""
    stored = _stored()
    if _STORED_BY_QUAL[0] is None or _STORED_BY_QUAL_SRC[0] is not stored:
        idx: Dict[str, List[Tuple[str, Dict]]] = {}
        for k, v in stored.items():
            q, sep, _ = k.partition("::")
            if sep:
                idx.setdefault(q, []).append((k, v))
        _STORED_BY_QUAL[0] = idx
        _STORED_BY_QUAL_SRC[0] = stored
    return _STORED_BY_QUAL[0]


def seed_late(at) -> int:
    """The stored entries of ONE tuner - offered once per replay cache directory, under `seed()`'s membership gate,
    using the O(1) `_stored_by_qual()` index. Without it every new process measured late-imported kernels again
    although the artifact held their settings (2026-11-12: 357 stored entries of ten kernels never seeded; every daemon
    said it was measuring). Returns the number seeded."""
    cur_dir = _dir()
    if getattr(at, "_nbx_seeded", False) and (
        "_nbx_seeded_dir" not in vars(at) or at._nbx_seeded_dir == cur_dir
    ):
        return 0
    at._nbx_seeded = True
    at._nbx_seeded_dir = cur_dir
    qual = qual_of(at)
    if qual is None:
        return 0
    entries = _stored_by_qual().get(qual, ())
    if not entries:
        return 0
    return _seed_tuner(qual, at, dict(entries))


def seed() -> int:
    """Insert stored configs into the Autotuner caches. Returns the
    number of entries seeded.

    MEMBERSHIP GATE (staleness safety): a stored config is seeded ONLY
    if it is a member of the Autotuner's CURRENT config space on the
    profile in force: its kwargs and num_warps are those of a tile of
    at.configs, and its num_stages is a depth the profile runs that tile
    at (`_member_of`) - the declared one, the one the target's cap makes
    of it, or one the profile certifies. This refuses resurrection of
    configs removed as buggy, refuses configs whose constexpr names
    drifted with a source edit, and honors NBX_DISABLE_AUTOTUNE's pinned
    single-config list (one member). Non-members and non-literal keys are
    skipped: that shape simply re-tunes, exactly the pre-E2 behavior."""
    if _artifact_path() is None:
        return 0
    _STORED[0] = None                                 # the process-wide seed reads the artifact as it is now
    return _seed_entries(_stored())


def _seed_entries(stored: Dict[str, Dict]) -> int:
    """Insert `stored` configs into the Autotuner caches under the
    membership gate documented on `seed()`. Returns the number seeded."""
    cur_dir = _dir()
    seeded = 0
    for qual, at in _autotuners():
        at._nbx_seeded = True
        at._nbx_seeded_dir = cur_dir
        seeded += _seed_tuner(qual, at, stored)
    return seeded


def _certified_depths() -> Tuple[int, ...]:
    """The pipelining depths the profile in force lets certification re-offer every tile at
    (`autotune.certify_num_stages`), each under the target's cap; empty when it names none."""
    from nbxtensor._impl.ops._configs import _safe_num_stages
    from nbxtensor._impl.ops.wrappers import _arch_param
    from nbxtensor.errors import BackendUnavailable, DeviceNotNamed, NoGpuRuntime
    try:
        depths = _arch_param("autotune", "certify_num_stages", None) or ()
    except (NoGpuRuntime, DeviceNotNamed, BackendUnavailable, KeyError):
        return ()
    return tuple(_safe_num_stages(int(d)) for d in depths)


def _member_of(configs) -> Callable[[Dict], Optional[Dict]]:
    """The membership gate of `seed()` over `configs`: a function of a stored config that returns it as it is launched,
    or None for one outside the space.

    The depth is compared in the space that WROTE it. A tile is declared at one `num_stages` (3, say) and kept at
    another: the target's cap (`_safe_num_stages`) lowers it, for a module imported once the device is known and not for
    one imported before; certification offers it at each depth the profile names, and `capture()` keeps what it chose.
    Compared with the declared depth alone, such a setting was thrown away in silence and its key swept again by every
    process. A depth reached through the cap is launched capped: one deeper than the target runs never is."""
    from nbxtensor._impl.ops._configs import _safe_num_stages
    declared: Dict[tuple, set] = {}
    for c in configs:
        declared.setdefault((tuple(sorted(c.kwargs.items())), c.num_warps), set()).add(c.num_stages)
    reoffered = _certified_depths() if len(configs) > 1 else ()          # a pinned tuner has its one member

    def member(d: Dict) -> Optional[Dict]:
        depths = declared.get((tuple(sorted(dict(d["kwargs"]).items())), d["num_warps"]))
        if depths is None:
            return None
        stored = d["num_stages"]
        capped = _safe_num_stages(stored)
        if capped in reoffered or capped in {_safe_num_stages(n) for n in depths}:
            return d if capped == stored else {**d, "num_stages": capped}
        return None

    return member


def _seed_tuner(qual: str, at, stored: Dict[str, Dict]) -> int:
    """`stored`'s entries for the tuner `qual` inserted into its cache under the membership gate; the count."""
    seeded = 0
    prefix = f"{qual}::"
    member = _member_of(getattr(at, "configs", []))
    for k, d in stored.items():
        if not k.startswith(prefix):
            continue
        d = member(d)
        if d is None:
            continue
        try:
            key = ast.literal_eval(k[len(prefix):])
        except (ValueError, SyntaxError):
            continue
        if key not in at.cache:
            try:
                at.cache[key] = config_from_dict(d)
                seeded += 1
            except Exception:
                continue
    return seeded


# ---------------------------------------------------------------------------
# The Autotuner's key, and the bench margin of a key this process measured
# ---------------------------------------------------------------------------
def key_of(at, args, kwargs) -> tuple:
    """The Autotuner's cache key for a call, as `Autotuner.run` forms it."""
    _args = {**dict(zip(at.arg_names, args)), **kwargs}
    key = [_args[k] for k in at.keys if k in _args]
    for _, arg in _args.items():
        if hasattr(arg, "dtype"):
            key.append(str(arg.dtype))
    return tuple(key)


def qual_of(at) -> str:
    """The stable name a tuner's kernel declares (`_impl.kernel_identity`): every record of the tuner is filed under
    it; a kernel declaring none is refused by name."""
    return _name_of(at)


def note_timings(at, key: tuple, timings) -> None:
    """Keep the bench of a key this process just measured: the best time, the
    second-best, and the MARGIN between them. A cache that records only the
    winner cannot say whether the winner was clear or a near-tie the timer
    could flip on the next run - a gate comparing two sweeps needs exactly
    that to tell a change of choice from noise. Kept on the tuner, written
    beside the config by `capture()`."""
    if not timings:
        return
    try:
        times = sorted(float(t) for t in timings.values() if t is not None and float(t) == float(t))
    except (TypeError, ValueError):
        return
    if not times:
        return
    best = times[0]
    second = times[1] if len(times) > 1 else None
    _kept_on(at, "_nbx_bench_margins", dict)[key] = {
        "best_ms": best, "second_ms": second, "candidates": len(times),
        "margin": (second / best - 1.0) if (second is not None and best > 0) else None}


