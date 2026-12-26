"""The certified autotune directory - an engine component.

The settings the autotuner would otherwise discover by sweeping at runtime
live WITH the engine, versioned with it, under
``src/neurobrix/config/autotune/<vendor>/<profile>/<kernel>.<dtype>.json``:
one file per kernel and per dtype of the buffer the kernel writes, indexed
inside by the shape key the launcher already computes (``autotune_cache.key_of``
: the Autotuner's own key). Each entry carries the setting retained and its
PROOF - the date, the engine and backend versions, the shape, the deviation
measured against the fp64 oracle, the profile's tolerance, the machine - and
the settings excluded with their deviation.

The directory is filled by ``neurobrix autotune certify --profile <profile>``
(``autotune_certify.py``), never by a request: at load the launcher looks the
certified setting up for the profile Prism detected, the kernel, the dtype and
the shape; if it exists it is applied without a sweep and without the screen;
if it is missing the runtime sweeps with the consensus screen as before, SAYS
SO, and keeps the result in the machine's local replay cache - never in this
directory. A file without a proof, or whose proof does not re-read, is refused
here with its reason and the runtime falls back to the sweep.

Nothing here names a backend or a model: the vendor and profile come from the
vendor profile in force, the kernels from the launcher, the tolerances from the
profile.
"""
from __future__ import annotations

import ast
import datetime as _dt
import json
import os
import re
from pathlib import Path
from typing import Any, Dict, Iterator, List, Mapping, Optional, Tuple
import logging
from nbxtensor.errors import UnreadableKey, KeyNotCertified

__all__ = ["proof_records_clock", "FORMAT", "BITS_EPOCH", "format_for", "document_text", "write_document", "restamp",
           "enabled", "active_profile", "directory", "file_for",
           "UnreadableKey", "key_dtypes", "output_dtype", "EXTENT_POSITIONS", "degenerate_extent", "key_repr",
           "parse_key", "describe_key", "tolerance_for", "proof_memory_gb", "refused_path", "read_refused",
           "size_refused", "proof_backend", "ALSO_PROVEN", "ALTERNATES", "certification_proofs", "class_certifications",
           "entry_certifications", "entry_proofs", "entry_epochs", "epoch_refusal", "certification_for_generator",
           "class_proven_since", "reproof_source", "proof_backends", "covered_memory_gbs", "generator_aliased",
           "running_generator", "say_once", "generator_identity", "entry_for_generator", "generator_refusals",
           "serving_heads", "entry_for_memory_gb", "served_for_memory_gb", "proof_records_regime", "entry_covers",
           "coverage_asked", "file_certification", "certifying", "unit_choice", "refused_unit_entries",
           "reset_refused_unit_entries", "ruled_unit_tile", "executing_memory_gb", "validate", "not_certificates",
           "files", "GENERATOR_ALIASES", "say_aliased", "generator_aliases", "aliased_identity",
           "through_generator_alias", "validate_generator_aliases", "lookup", "served_certification", "computed_key",
           "lookup_keys", "apply", "override_seeded", "served_evicted", "reseed_evicted", "certified_only",
           "KeyNotCertified", "refuse_missing", "announce_missing", "served", "note_local", "reset",
           "certified_config_for", "contradictions", "report_contradictions", "entries", "variant_slot"]
_log = logging.getLogger(__name__)

FORMAT = "nbx-autotune-certified/2"

#: The library's BITS EPOCH: one number, raised by every change that moves the bits a kernel computes. A certified
#: setting was proven against the bits of the library that wrote it; under another epoch the same setting may give
#: other bits, so a certificate of another epoch (or with none, written before the epoch existed) is refused by name
#: at load and its keys take the normal autotune path. 1: the matrix-family rule of 2026-11-22 (one unit tile per
#: block_k, float16 activations on the unit's mm tiles), which moved the bits of every certificate written before it.
BITS_EPOCH = 1

#: Formats this reader accepts. `/2` added the `built` field, which says the
#: kernel actually COMPILED on the device during its certifying run. A `/1`
#: file pre-dates that field and is READ, not refused: the 5628 shapes the
#: other machine certified before it existed are proven work, and discarding
#: them over a field that did not exist when they were written would be
#: destroying a measurement to tidy a schema. What `/1` cannot say is said
#: instead - `built_unknown_formats` names them to the caller.
_FORMATS = ("nbx-autotune-certified/1", "nbx-autotune-certified/2")

#: Which proof fields each format requires.
_REQUIRED = {
    "nbx-autotune-certified/1": ("date", "engine_version", "backend", "shape",
                                 "deviation", "tolerance", "machine", "oracle"),
    "nbx-autotune-certified/2": ("date", "engine_version", "backend", "shape",
                                 "deviation", "tolerance", "machine", "oracle",
                                 "built"),
}
#: Every dtype name the launcher can append to a key. The launcher writes
#: `str(arg.dtype)` of a Triton dtype, so these are TRITON spellings.
#:
#: `uint8` was missing, and the omission was silent in the worst way: `key_dtypes`
#: DROPPED the unknown name instead of refusing it, so a key ending
#: `('fp16','fp16','fp16','uint8')` returned three dtypes, the bias index fell off the
#: end, and `synthesize` built an fp16 bias for a uint8 key. The wrapper then computed
#: an fp16 key - correctly - and the certifier reported the census key UNREACHABLE.
#: A real miss on MiniCPM-o was read for a day as "the engine cannot produce this key".
#: Same shape as `autotune_harness.NP_DTYPES` (once `_NP` in the certifier), which did not know an integer dtype and
#: made it float32 in silence: the same bug written twice is a missing brick.
_DTYPES = ("fp16", "bf16", "fp32", "fp64",
           "int1", "int8", "int16", "int32", "int64",
           "uint8", "uint16", "uint32", "uint64", "bool")
#: `built` says the kernel actually COMPILED on the device during the
#: certifying run. It is required because the screen cannot answer it: a CPU
#: fallback computes correctly, so its deviation against the fp64 oracle is
#: excellent - an entry certified on one would record a configuration chosen
#: for a path that never runs, and nothing in the proof would say so.
_PROOF_FIELDS = ("date", "engine_version", "backend", "shape", "deviation",
                 "tolerance", "machine", "oracle", "built")



def format_for(entries: Dict[str, Dict]) -> str:
    """The format a file of these entries may claim: `/2` only when EVERY
    certification in it - primary and variants - carries `built`; `/1`
    otherwise. A writer that stamped `/2` over a `/1` file's entries made the
    gate refuse the whole file (three files, 6 344 entries, 2026-09-13 22:40):
    the stamp is a claim about every entry, and the claim was false."""
    for entry in (entries or {}).values():
        certs = entry_certifications(entry) if isinstance(entry, dict) else [entry]
        for c in certs:
            if not isinstance(c, dict) or "built" not in (c.get("proof") or {}):
                return "nbx-autotune-certified/1"
            if any("built" not in p for p in certification_proofs(c)):
                return "nbx-autotune-certified/1"
    return FORMAT


def document_text(doc: Dict[str, Any]) -> str:
    """The text of a certified table: one line for each key of its `entries`, one for each other member, so a change
    of a key is a change of one line."""
    def line(value: Any) -> str:
        return json.dumps(value, separators=(",", ":"), default=str)

    def member(name: str, value: Any) -> str:
        if name != "entries" or not value:
            return f" {json.dumps(name)}: {line(value)}"
        return ' "entries": {\n' + ",\n".join(f"  {json.dumps(key)}: {line(entry)}" for key, entry in value.items()) + "\n }"
    return "{\n" + ",\n".join(member(name, value) for name, value in doc.items()) + "\n}\n"


def write_document(path: Path, doc: Dict[str, Any]) -> None:
    """The one writer of a certified table: `document_text` written beside `path` and renamed over it, so a write cut
    short leaves the table as it was."""
    path = Path(path)
    beside = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    try:
        beside.write_text(document_text(doc), encoding="utf-8", newline="\n")
        os.replace(beside, path)
    finally:
        beside.unlink(missing_ok=True)


def restamp(path: Path) -> Optional[str]:
    """Repair a file's format claim to what its entries satisfy, entries
    untouched. Returns the new format when it changed, None otherwise."""
    doc = json.loads(path.read_text(encoding="utf-8"))
    want = format_for(doc.get("entries") or {})
    if doc.get("format") == want:
        return None
    doc["format"] = want
    write_document(path, doc)
    return want


_LOADED: Dict[Tuple[str, str, str, str], Optional[Dict[str, Dict]]] = {}   # (vendor, profile, kernel, dtype) -> entries
_UNIT_CHOICES: Dict[Tuple[str, tuple, Optional[int]], Any] = {}   # (kernel, key, memory class) -> `unit_choice`'s answer
_REFUSED: Dict[str, str] = {}                                                # file -> reason (said once)
_ANNOUNCED: set = set()                                                       # (kernel, key) already said missing
_SERVED: Dict[str, int] = {"certified": 0, "swept": 0, "local": 0}     # local = keys seeded from the machine's replay cache


# ---------------------------------------------------------------------------
# where
# ---------------------------------------------------------------------------
# The store and the miss explainer an application may set: `ops.autotune_settings` (standard library only, so an
# application sets them at start without importing the autotune); read here at call time.
from nbxtensor.ops.autotune_settings import directory, miss_explainer


def enabled() -> bool:
    """NBX_AUTOTUNE_CERTIFIED=off makes every key sweep at runtime (the proof's "runtime sweep" arm)."""
    return os.environ.get("NBX_AUTOTUNE_CERTIFIED", "on").strip().lower() != "off"


def active_profile() -> Optional[Tuple[str, str]]:
    """(vendor, profile) of the vendor profile in force, from the profile files themselves."""
    try:
        from nbxtensor._impl.ops._configs import active_vendor_profile
        cfg = active_vendor_profile()
    except Exception:
        return None
    vendor, profile = cfg.get("_vendor"), cfg.get("_profile")
    if not vendor or not profile:
        return None
    return str(vendor), str(profile)


def file_for(vendor: str, profile: str, kernel_qual: str, dtype: str, root: Optional[Path] = None) -> Path:
    """The certificate file of one kernel and dtype on one profile."""
    return (root or directory()) / vendor / profile / f"{kernel_qual}.{dtype}.json"


# ---------------------------------------------------------------------------
# the key and its dtype
# ---------------------------------------------------------------------------

def key_dtypes(key: tuple) -> List[str]:
    """The dtype names the launcher appended to the key, in argument order.

    ZERO FALLBACK on an unknown name. Every string the launcher puts in a key is a
    dtype (`key_of` appends `str(arg.dtype)` per tensor argument, after the `keys`
    values, which are the bucket integers). So a string this table does not know is
    not a thing to skip - skipping it SHIFTS every operand after it, and the caller
    then synthesises the wrong dtype for the wrong argument and blames the kernel.
    """
    out: List[str] = []
    for k in key:
        if not isinstance(k, str):
            continue
        if str(k).lower() not in _DTYPES:
            raise UnreadableKey(
                f"certify: key element {k!r} is a string this engine does not recognise as a "
                f"dtype, and every string a key carries is one.\n"
                f"  Known: {', '.join(_DTYPES)}.\n"
                f"  Dropping it would shift every operand after it and synthesise the wrong "
                f"dtype for the wrong argument - which reads as an UNREACHABLE key and hides "
                f"a real miss.")
        out.append(str(k))
    return out


def output_dtype(tuner, key: tuple) -> str:
    """The dtype of the buffer the kernel WRITES - the file's dtype and the
    tolerance's. `key_of` appends one dtype per tensor argument in the
    kernel's argument order, so the i-th dtype belongs to the i-th pointer
    argument; the output pointer is the one named for it (`o_ptr`, the gated delta rule's: read without it, the serial
    scan's state out, its last float32 pointer, set a bf16 output's file and tolerance)."""
    dts = key_dtypes(key)
    if not dts:
        return "any"
    names = [n for n in getattr(tuner, "arg_names", []) if n.endswith("_ptr") or n.endswith("_pointer")]
    if not names:
        # a kernel whose pointers carry no suffix (the m8n8k4 flash: Q, K, V, Bias, Out, Lse) leads with its tensors:
        # read without it, the log-sum-exp's fp32 was taken for the fp16 output and set the tolerance (2026-10-21)
        names = list(getattr(tuner, "arg_names", []))[:len(dts)]
    for i, name in enumerate(names):
        low = name.lower()
        if i < len(dts) and (low.startswith(("out", "c_", "output", "y_")) or low in ("c_ptr", "out_ptr", "output_pointer", "o_ptr")):
            return dts[i]
    return dts[-1]


#: Key positions that are TENSOR EXTENTS or divisors - every one of them must be at least 1
#: for the key to name a launch that can exist. A padding may be 0 and is not listed; a
#: negative value is impossible anywhere. The positions mirror what the certifier unpacks to
#: synthesise a shape (`autotune_harness.synthesize`), and a test pins the two together: a key
#: whose extent is 0 can be neither synthesised nor launched, and the served directory holds
#: one already (`conv2d_forward_kernel.fp32`, batch_dim 0) from a census that recorded a
#: shadow's degenerate arithmetic (2026-09-22).
EXTENT_POSITIONS: Dict[str, tuple] = {
    "matmul": (0, 1, 2),                       # M_BUCKET, N, K
    "matmul.addmm": (0, 1, 2),
    "baddbmm": (0, 1, 2),                      # M_BUCKET, N_BUCKET, K_BUCKET
    # batch, in_feat, in_h, in_w, out_feat, out_h, out_w, kh, kw, stride_h, stride_w,
    # (padding_h, padding_w may be 0), dilation_h, dilation_w, groups
    "conv2d.forward": (0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 13, 14, 15),
    # C, H_in, W_in, H_out, W_out, kh, kw, stride_h, stride_w, (pad_h, pad_w may be 0)
    "depthwise_conv2d": (0, 1, 2, 3, 4, 5, 6, 7, 8),
    "fused_moe": (0, 1, 2, 3),                 # N, K, NV_BUCKET, NUM_EXPERTS
}


def degenerate_extent(qual: str, key: tuple) -> Optional[str]:
    """The name and value of the first key position that cannot be a launch, or None.

    A key is refused ONLY on a position this table names: a kernel not listed is answered
    None rather than guessed at, because refusing a legitimate key would shrink a census in
    silence - the failure mode this whole register exists to stop."""
    positions = EXTENT_POSITIONS.get(qual)
    if not positions:
        return None
    for i in positions:
        if i < len(key):
            v = key[i]
            if isinstance(v, int) and not isinstance(v, bool) and v < 1:
                return f"position {i} = {v}"
    return None


def key_repr(key: tuple) -> str:
    """A key as a certificate file writes it."""
    return repr(tuple(key))


def parse_key(text: str) -> Optional[tuple]:
    """A key read back from a certificate file; None when the text is not a key."""
    try:
        value = ast.literal_eval(text)
    except (ValueError, SyntaxError):
        return None
    return tuple(value) if isinstance(value, (tuple, list)) else None


def describe_key(tuner, key: tuple) -> str:
    """`M=1500 N=1280 K=1280 IEEE_PRECISION=True … fp32,fp16,fp32` - readable in a log line."""
    names = list(getattr(tuner, "keys", []) or [])
    parts = [f"{n}={v}" for n, v in zip(names, key)]
    rest = [str(v) for v in key[len(names):]]
    return " ".join(parts) + (" " + ",".join(rest) if rest else "")


# ---------------------------------------------------------------------------
# the gate: a file is trusted only if its proof re-reads
# ---------------------------------------------------------------------------
def tolerance_for(vendor: str, profile: str, dtype: str) -> Optional[float]:
    """The profile's `autotune_screen_rtol[dtype]`, read from the profile file itself: the relative error a kernel's
    output of this dtype may show against its reference. A dtype's short name (`fp16`, `bf16`) reads as its long one;
    None for a profile no device file describes and for a dtype the profile states no tolerance for."""
    try:
        from nbxtensor.backend import device_files
        cfg = device_files.merged((vendor, profile))     # the device's description (library half + application's)
    except FileNotFoundError:
        return None
    table = cfg.get("autotune_screen_rtol") or {}
    canon = {"fp16": "float16", "bf16": "bfloat16", "fp32": "float32", "fp64": "float64"}.get(dtype, dtype)
    val = table.get(canon, table.get(dtype))
    return float(val) if val is not None else None


# ---------------------------------------------------------------------------
# the memory size a proof was made on, and the classes it serves
# ---------------------------------------------------------------------------
# One architecture can be carried by cards of different memory: this rack's V100s are two of 16 GB and two of 32 GB.
# A proof was made on ONE card and is FILED under that card's memory class (the primary slot or a variant). It SERVES
# every class of its profile: one file is one profile, one die at one clock, and the V100 16 GB and 32 GB proofs agree
# (owner 2026-12-05: of the keys proven on both, 8,208 hold the same configuration and 6,458 differ with a winners'
# best_ms ratio of median 1.015, near-ties within noise). This reverses register 56 (2026-09-13: "an entry serves only
# the class it was proven on"). The running class's own proof is served first, the other class's otherwise
# (`entry_for_memory_gb(..., other_class=True)`); the served proof must still name the running generator; a key the
# running class's size-refusal register names (`refused_path`, `read_refused`) is not served another class's proof.
# The size is the card's memory rounded to GB (`device_facts.memory_gb`), read from
# the proof's device record (every committed proof carries one: 76 133 of 76 133 on 2026-10-29) and, for the card
# running, from the device or what the application declared of it (`device_facts.device_memory_gb`).
from nbxtensor.backend.device_facts import memory_gb, device_memory_gb, declared_device_memory


def proof_memory_gb(proof: Optional[Dict[str, Any]]) -> Optional[int]:
    """The memory (GB) of the card a proof was made on, from its device record (`machine.device.memory_mb`); None when
    the proof has none (it then serves no card: a size is never reconstructed from a name)."""
    device = ((proof or {}).get("machine") or {}).get("device")
    return memory_gb(device.get("memory_mb")) if isinstance(device, dict) else None


def _variant_slot(cls: int) -> str:
    return f"{int(cls)}g"


def refused_path(vendor: str, profile: str, memory_class: int, root: Optional[Path] = None) -> Path:
    """The memory class's register of keys refused by size (`refused.<cls>g.jsonl`), in the certified directory beside
    the profile's proof files; one JSON line per (kernel, key)."""
    return file_for(vendor, profile, "x", "x", root=root).parent / f"refused.{int(memory_class)}g.jsonl"


def read_refused(path: Path) -> Dict[Tuple[str, str], Dict[str, Any]]:
    """THE one public reader of a size-refusal register (`refused_path`): {(kernel qual, key text): its refusal}. The
    key text is `key_repr` of the launcher key, the text entries are filed under. An absent register is an empty one;
    a line that does not parse is refused by name (`<path>:<line>`) - a register that silently dropped a line would
    serve, retry or skip the wrong key."""
    out: Dict[Tuple[str, str], Dict[str, Any]] = {}
    path = Path(path)
    if not path.exists():
        return out
    for n, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            r = json.loads(line)
            out[(r["kernel"], r["key"])] = r
        except (ValueError, KeyError, TypeError) as exc:
            raise ValueError(f"{path}:{n}: not a refusal line ({exc}): {line[:120]}") from exc
    return out


_SIZE_REFUSED: Dict[str, Tuple[tuple, Dict[Tuple[str, str], Dict[str, Any]]]] = {}   # path -> (stat, register)


def size_refused(vendor: str, profile: str, kernel_qual: str, ktext: str, memory_class: Optional[int]) -> bool:
    """True when the memory class's size-refusal register names this key: no card of that class can hold its operands,
    so it is not served another class's proof. Read once per register state (path, size, mtime)."""
    if memory_class is None:
        return False
    path = refused_path(vendor, profile, memory_class)
    try:
        st = path.stat()
        stamp = (st.st_size, st.st_mtime_ns)
    except FileNotFoundError:
        return False
    held = _SIZE_REFUSED.get(str(path))
    if held is None or held[0] != stamp:
        held = (stamp, read_refused(path))
        _SIZE_REFUSED[str(path)] = held
    return (kernel_qual, ktext) in held[1]


def proof_backend(proof: Optional[Dict[str, Any]]) -> Optional[str]:
    """The code generator a proof was made with, as one label: `triton <version>`
    plus the backend name when it is not cuda (e.g. `triton 3.7.0 metal`). A
    setting stays correct under any generator - the oracle proved the source,
    not the compiler; what a newer generator may age is its RANK, by a few
    percent - so the directory is re-proven under a new one as an optimisation
    pass and the document reads each rank with its generator's date (owner,
    2026-09-16).

    A certificate asserts CORRECT and PINNED, not fastest: measured 2026-09-23,
    88.1 % of Apple proofs and 33.2 % of CUDA ones were decided by a margin
    smaller than that host's own spread, so for most entries the rank is not
    established at all and the seated config is pinned for determinism. See
    `docs/reference/what-certified-means.md`."""
    if not proof:
        return None
    b = proof.get("backend") or {}
    ver = b.get("triton")
    if not ver:
        return None
    name = b.get("name")
    label = f"triton {ver}" + (f" {name}" if name and name != "cuda" else "")
    # The out-of-tree backend's source hash, when the identity carries one, is
    # part of the generator: two triton-ext builds share the distribution
    # version but differ here, and the gate must see them apart. In-tree
    # (cuda/amd) proofs carry no hash, so their labels are unchanged.
    bh = b.get("backend_hash")
    if bh:
        label += f" {str(bh)[:12]}"
    return label


# ---------------------------------------------------------------------------
# one certification, one or more proofs (one per code generator)
# ---------------------------------------------------------------------------
# A certification (an entry's primary, or a class variant) is a configuration and its PROOF. Two generators whose
# compiled kernels are byte-identical (the macOS 14 and 15 Metal wheels, 2026-11-08: .ttir/.ttgir/.msl/.metallib
# identical on 235-236 kernels x 4 builds) must BOTH be served, so a certification carries its first proof in `proof`
# and the proofs of the SAME configuration under other generators in `also_proven` - one per generator. A generator
# under which the stored configuration failed the oracle, and whose sweep chose another, files that other
# certification of the same memory class in the head's `alternates` (a list of certifications, each with its own
# `proof` and `also_proven`), so the generators still served by the head keep their configuration. Both fields are
# additive: a reader that knows only `proof` reads the file as before and serves the head proof's generator.
ALSO_PROVEN = "also_proven"
ALTERNATES = "alternates"


def certification_proofs(cert: Optional[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Every proof one certification carries: its `proof` first, then `also_proven`, in order."""
    if not isinstance(cert, dict):
        return []
    head = cert.get("proof")
    return ([head] if isinstance(head, dict) else []) + [p for p in (cert.get(ALSO_PROVEN) or []) if isinstance(p, dict)]


def class_certifications(cert: Optional[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Every certification of one memory class: the class's head (an entry's primary or a variant) and its
    `alternates`, the head first."""
    if not isinstance(cert, dict):
        return []
    return [cert] + [a for a in (cert.get(ALTERNATES) or []) if isinstance(a, dict)]


def entry_certifications(entry: Optional[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Every certification an entry carries: each memory class's head (the primary, then the variants) and its
    alternates. A count of entries counts entries; this is for the questions asked of every proof."""
    if not isinstance(entry, dict):
        return []
    heads = [entry] + [v for v in (entry.get("variants") or {}).values() if isinstance(v, dict)]
    return [c for h in heads for c in class_certifications(h)]


def entry_proofs(entry: Optional[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Every proof an entry carries, over every class and every certification (the rename and migration tools)."""
    return [p for c in entry_certifications(entry) for p in certification_proofs(c)]


def entry_epochs(entry: Optional[Dict[str, Any]]) -> set:
    """The bits epochs an entry's proofs were made under (`BITS_EPOCH`); None for a proof that carries none."""
    return {p.get("bits_epoch") for p in entry_proofs(entry)}


def epoch_refusal(entries: Any) -> Optional[str]:
    """Why a file of these entries is not of this library's bits epoch, or None when every proof in it is."""
    found = set().union(*(entry_epochs(e) for e in entries.values())) if isinstance(entries, dict) and entries else set()
    if found <= {BITS_EPOCH}:
        return None
    said = ", ".join(sorted("none" if e is None else str(e) for e in found if e != BITS_EPOCH))
    return (f"certified at bits epoch {said}, this library computes bits epoch {BITS_EPOCH}: its settings were proven "
            f"against bits this library no longer computes")


def certification_for_generator(cert: Optional[Dict[str, Any]], gen: Optional[str]) -> Optional[Dict[str, Any]]:
    """The certification of ONE memory class (`cert` is that class's head, as `entry_for_memory_gb` answers it) that a
    proof under `gen` names - the head or one of its alternates - or None. When the naming proof is not the
    certification's own `proof`, the answer is a view whose `proof` is that generator's (its date, timings and
    witness are the ones the running generator measured); the configuration is the certification's."""
    if cert is None or gen is None:
        return None
    for c in class_certifications(cert):
        for i, p in enumerate(certification_proofs(c)):
            if proof_backend(p) == gen:
                return c if i == 0 else {**c, "proof": p}
    return None


def class_proven_since(cert: Optional[Dict[str, Any]], since: str) -> bool:
    """True when any proof of this memory class (`cert` its head) is dated at or after `since` (ISO, UTC like the
    proofs): the certifier's resume of a stopped sweep (`--skip-proven-since`)."""
    return any(str(p.get("date", "")) >= since for c in class_certifications(cert) for p in certification_proofs(c))


def reproof_source(cert: Optional[Dict[str, Any]], gen: Optional[str]) -> Optional[str]:
    """What `--reprove-generator` re-proves this class's head FROM: the generators its proofs name, as one label, when
    the head has a configuration, at least one of its proofs names a generator, and none names `gen` (the running
    one); None otherwise (nothing to re-prove: absent, unnamed, or already proven under `gen`)."""
    labels = [lab for p in certification_proofs(cert) if (lab := proof_backend(p))]
    if not (cert and cert.get("config") and labels) or gen in labels:
        return None
    return ", ".join(labels)


def proof_backends(entry: Dict[str, Any]) -> set:
    """Every generator label this entry carries a proof from (primary, variants, their alternates and every proof of
    each)."""
    return {lab for p in entry_proofs(entry) if (lab := proof_backend(p))}


def covered_memory_gbs(entry: Dict[str, Any]) -> set:
    """Every memory class this entry carries a proof for: its primary proof's
    class and each variant's."""
    out = set()
    cls = proof_memory_gb(entry.get("proof"))
    if cls is not None:
        out.add(cls)
    for slot, var in (entry.get("variants") or {}).items():
        vcls = proof_memory_gb((var or {}).get("proof"))
        if vcls is not None:
            out.add(vcls)
    return out


_GEN_REFUSED: Dict[str, int] = {}
_GEN_ALIASED: Dict[str, int] = {}


def generator_aliased() -> Dict[str, int]:
    """How many keys each kernel was served through a generator alias. For a report."""
    return dict(_GEN_ALIASED)


def running_generator() -> Optional[str]:
    """The code generator about to run, as a proof's `backend` records it.

    None when Triton cannot be imported: an engine that cannot say which
    generator it is cannot refuse an entry for not matching it, and refusing
    everything because the question is unanswerable is worse than serving.
    """
    try:
        import triton  # noqa: F401  (the probe: no Triton, no generator to name)
        return proof_backend({"backend": generator_identity()})
    except Exception:
        # Triton missing, or the target/backend cannot be identified
        # (generator_identity raises rather than answer a wrong "cuda"): the
        # engine cannot say which generator it is, so it refuses NOTHING for
        # not matching - serving on an unanswerable question beats refusing all.
        return None


_OUT_OF_TREE_HASH: Dict[str, Optional[str]] = {}


_SAID: set = set()


def say_once(msg: str) -> None:
    """Log a message once per process."""
    if msg not in _SAID:
        _SAID.add(msg)
        _log.debug("%s", msg)


def _out_of_tree_backend_hash() -> Optional[str]:
    """The source hash of the Triton backend that will ACTUALLY generate code,
    but ONLY when that backend is out of tree - its version does not travel in
    the `triton` distribution metadata.

    `generator_identity`'s `triton` field is the DISTRIBUTION version, which
    tracks the IN-TREE compiler (nvidia/amd): move the Triton pin and it moves.
    An out-of-tree backend - the Metal backend under triton-ext, target `mps` -
    is a separately built shared library whose distribution metadata is a
    static `0.1.0` and does NOT move when triton-ext is rebuilt from a new head
    (5439436 -> b9d5c06d), so a stamp built from the distribution version alone
    would serve certified entries to a generator that had moved. That is the
    same vacuous-gate class as the bare `triton.__version__` the version half
    already fixed.

    triton's OWN backend `hash()` folds in the compiled `PLUGIN_LIBRARY`'s stat
    and the compiler source, and is exactly what triton puts in its kernel
    cache key - so reusing it means the identity moves precisely when triton
    would recompile. One canonical hash, not a second spelling. The active
    backend is resolved by triton's own `make_backend` (matches `supports_target`),
    so nothing here hardcodes the mps/apple mapping. Returns None for an
    in-tree backend (cuda/amd), whose generator the distribution version
    already tracks, leaving those labels unchanged."""
    from nbxtensor.backend.launcher import target as _target
    try:
        tgt = _target()
    except Exception as exc:  # noqa: BLE001 - no driver to ask: see below
        # There is no target to name because there is no device to ask (a CPU-only
        # machine, a census behind `CUDA_VISIBLE_DEVICES=`, a build host). The
        # question "which OUT-OF-TREE backend will generate the code" is then
        # unanswerable, and an unanswerable question refuses nothing - the rule the
        # generator gate is built on. It is said once rather than swallowed, because
        # an out-of-tree backend that silently lost its hash would serve entries to a
        # generator that had moved, which is the defect this hash exists to stop.
        say_once(f"[autotune] no device to name the code generator ({exc.__class__.__name__}): "
                  f"an out-of-tree backend hash cannot be read, so no entry is refused for one")
        return None
    if tgt is None:
        return None
    key = f"{getattr(tgt, 'backend', '?')}:{getattr(tgt, 'arch', '?')}"
    if key in _OUT_OF_TREE_HASH:
        return _OUT_OF_TREE_HASH[key]
    from triton.compiler.compiler import make_backend
    backend = make_backend(tgt)
    module = (type(backend).__module__ or "")
    result = None if module.startswith("triton.backends.") else _backend_content_hash(backend)
    _OUT_OF_TREE_HASH[key] = result
    return result


#: a CPython extension module TAGGED for one Python (`x.cpython-312-darwin.so`, `x.cp312-win_amd64.pyd`): the backend's
#: Python binding, built per Python, not its code generator. An untagged binary (`driver.pyd`, `x.abi3.so`, the plugin) is
#: the same file for every Python and stays in the identity. The macOS 14 Metal wheels (2026-11-08): four Pythons, one byte-identical plugin, four
#: identities through `metal_native.cpython-31x-darwin.so`; 235-236 kernels compiled under each gave byte-identical
#: .ttir/.ttgir/.msl/.metallib to the published build's (campagnes/2026_11_08_metal_wheels_macos14/proof).
_CPYTHON_BINDING = re.compile(r"\.cpython-\d+[^.]*\.so$|\.cp\d+-[^.]+\.pyd$")


def _backend_content_hash(backend) -> str:
    """The out-of-tree backend's identity from its CONTENT: the bytes of every source file and shared library in its
    package (and of its plugin library, wherever it lies) and the code-generation gates it declares (`CODEGEN_ENV`,
    set or unset). triton's own `backend.hash()` folds in FILE DATES (the plugin's mtime, every .py's mtime): it decides
    when triton recompiles, which a date may well do; a certificate proves a CODE, and a date is not code. the reference Apple Silicon host,
    2026-10-20: the served AppleGPU backend restored byte for byte with `cp -R` moved triton's hash 42ebffa ->
    62109df8 and no Apple certificate served; byte-identical files keep this identity."""
    import hashlib
    import sys as _sys
    mod = _sys.modules.get(type(backend).__module__)
    pkg = Path(getattr(mod, "__file__", "") or "").parent
    h = hashlib.sha256()
    for name in getattr(type(backend), "CODEGEN_ENV", ()) or ():
        h.update(f"{name}={name in os.environ}:{os.environ.get(name, '')}".encode())
    files = sorted(f for f in pkg.rglob("*") if f.is_file() and f.suffix in (".py", ".so", ".dylib", ".pyd", ".dll")
                   and "__pycache__" not in f.parts and not _CPYTHON_BINDING.search(f.name)) if pkg.is_dir() else []
    plugin = getattr(mod, "PLUGIN_LIBRARY", None)
    if plugin is not None and Path(plugin).is_file() and Path(plugin) not in files:
        files.append(Path(plugin))
    for f in files:
        h.update((f.relative_to(pkg).as_posix() if pkg in f.parents else f.name).encode())   # "/" on every OS
        h.update(hashlib.sha256(f.read_bytes()).digest())
    return f"content-{h.hexdigest()[:16]}"


def generator_identity() -> Dict[str, Any]:
    """The compiler's identity, as ONE DOOR for the stamp writer and the gate.

    Two halves, each chosen for a measured reason:

    * **The version comes from the DISTRIBUTION metadata, not `__version__`.**
      Moving the Triton pin 5a495ee2 -> 4a15f415 - 114 commits, 92 C++ files -
      left `triton.__version__` at a bare `3.8.0` on BOTH sides, so a label
      built from it served all 964 certified entries to a compiler that had
      moved, and the gate never knew (measured 2026-09-20; the re-sweep found 0
      oracle refusals and 562 rank changes, so the serving was correct and up
      to 58% stale in rank - but the gate's job is to KNOW, not to be lucky).
      `importlib.metadata.version("triton")` reads `3.8.0+git<pin>`, which
      moves when the compiler does. `__version__` remains the fallback for an
      install with no distribution metadata.

    * **The name is the TRITON TARGET's backend** (`mps` under triton-ext,
      `cuda` on the rack), not the engine's own name (`metal` here either way)
      and not `nbx_tensor.BACKEND_NAME`, a symbol that never existed - reading
      it defaulted every machine to "cuda" and refused all 945 Apple entries
      (fixed 2026-09-19). It no longer defaults to "cuda" at all: a target that
      cannot be read RAISES (ZERO FALLBACK). `autotune_certify._current_backend()`
      documents the metal/mps divergence at length.

    * **The OUT-OF-TREE backend carries its own source hash** (`backend_hash`,
      present only when the active backend is out of tree). The `triton` field
      above tracks the IN-TREE compiler; the Metal backend (target `mps`) is a
      separately built library whose distribution metadata is a static `0.1.0`,
      so without this a triton-ext move (5439436 -> b9d5c06d) would change the
      compiled kernels while the identity stayed put - the same vacuous-gate
      class as the bare `__version__`. The hash is triton's own backend
      `hash()`, the one it puts in its kernel cache key. See
      `_out_of_tree_backend_hash`.

    `autotune_certify._backend()` writes this identity into every proof and
    `running_generator()` reads it back: two hands, one spelling, because two
    spellings is how each of those defects happened.
    """
    try:
        import importlib.metadata as _md
        ver = _md.version("triton")
    except Exception:
        import triton
        ver = str(triton.__version__)
    from nbxtensor.backend.launcher import target as _target
    tgt = _target()
    name = getattr(tgt, "backend", None)
    if not name:
        # ZERO FALLBACK: a target that cannot be read is an ERROR, not "cuda".
        # A silent default to "cuda" once labelled every Apple run as the rack's
        # generator and refused all 945 Apple entries (2026-09-19). The caller
        # (running_generator) turns this into "cannot say" rather than a wrong
        # answer; the writer (_backend) fails the stamp rather than mis-certify.
        raise RuntimeError(
            "generator_identity: the Triton target names no backend "
            f"({tgt!r}); a certification generator that cannot be identified is "
            "an error, not 'cuda'.")
    ident = {"triton": ver, "name": name}
    bh = _out_of_tree_backend_hash()
    if bh:
        ident["backend_hash"] = bh
    return ident


def entry_for_generator(entry: Optional[Dict[str, Any]],
                        gen: Optional[str]) -> Optional[Dict[str, Any]]:
    """The certification proven under THIS generator - the entry when its own
    proof names it, a variant that does, or None.

    A setting is a property of the compiler that produced it (where the
    memory class of one profile is not: a proof serves every class of its
    profile, `entry_for_memory_gb`), and `entry_covers(..., need_generator=...)`
    already encodes it for the CERTIFIER (`--reprove-generator`). Nothing asked
    it at the serving side, which is the gap this closes: measured 2026-09-19,
    all 9,655 NVIDIA entries on `main` carry `triton 3.6.0`, the production
    stack runs 3.6.0 and the candidate stack runs 3.8.0, so a stack move would
    have served every one of them under a generator none names.
    """
    if entry is None or gen is None:
        return None
    for head in [entry] + [v for v in (entry.get("variants") or {}).values() if isinstance(v, dict)]:
        got = certification_for_generator(head, gen)
        if got is not None:
            return got
    return None


def generator_refusals() -> Dict[str, int]:
    """How many keys each kernel was refused for, by generator. For a report."""
    return dict(_GEN_REFUSED)


def serving_heads(entry: Optional[Dict[str, Any]], cls: Optional[int], other_class: bool = True,
                       refused: bool = False) -> List[Dict[str, Any]]:
    """The class heads (the primary, a variant) that serve a card of memory class `cls`, in SERVING ORDER: the head
    proven at `cls` first, then - with `other_class` and unless `refused` (the key is in `cls`'s size-refusal
    register) - the heads proven at the profile's other classes (one file = one profile = one die), primary first,
    variants by slot. A head whose proof names no class serves none. Empty for an unknown class: an engine that cannot
    say which card it is on cannot say it is covered."""
    if not isinstance(entry, dict) or cls is None:
        return []
    own: List[Dict[str, Any]] = []
    if proof_memory_gb(entry.get("proof")) == cls:
        own.append(entry)
    variants = entry.get("variants") or {}
    var = variants.get(_variant_slot(cls))
    if isinstance(var, dict) and proof_memory_gb(var.get("proof")) == cls:
        own.append(var)
    if not other_class or refused:
        return own[:1]
    others = [entry] + [variants[s] for s in sorted(variants) if isinstance(variants[s], dict)]
    others = [h for h in others if proof_memory_gb(h.get("proof")) not in (None, cls)]
    return own[:1] + others


def entry_for_memory_gb(entry: Optional[Dict[str, Any]], cls: Optional[int], other_class: bool = False,
                        refused: bool = False) -> Optional[Dict[str, Any]]:
    """The certification for a card of memory class `cls`, or None.

    Strict (the default, the certifier's question "what has THIS class proven"): the entry itself when its primary
    proof was made at that class, the variant filed under it otherwise. With `other_class` (the SERVING question): the
    running class's own proof first, else a proof of the same profile's other class - one profile is one die at one
    clock, and a proof made on one memory class serves the other (owner 2026-12-05, reversing register 56) - unless
    `refused`: the key is in the running class's size-refusal register (`size_refused`), and no other class's proof
    is served for it. Which generator the served proof must name is asked after (`served_for_memory_gb`).
    None for an unknown class."""
    heads = serving_heads(entry, cls, other_class=other_class, refused=refused)
    return heads[0] if heads else None


def served_for_memory_gb(entry: Optional[Dict[str, Any]], cls: Optional[int], gen: Optional[str],
                         refused: bool = False) -> Optional[Dict[str, Any]]:
    """The certification served on class `cls` under generator `gen`: the first head in serving order
    (`serving_heads`) that holds a certification naming `gen` (`certification_for_generator`), or None."""
    for head in serving_heads(entry, cls, other_class=True, refused=refused):
        got = certification_for_generator(head, gen)
        if got is not None:
            return got
    return None


def proof_records_regime(proof: Optional[Dict[str, Any]]) -> bool:
    """True when the proof records the stability regime its timings were measured
    under - EITHER the clock every card was held to (`machine.clocks_mhz`, an
    NVIDIA lock) OR the witness that proved the GPU held still across the sweep
    (`stability_witness`, Apple, where the clock cannot be locked).

    5 628 proofs of 2026-09-07 record neither: made before the door, at a regime
    nothing recorded - their timings read 1.176× those of a proof taken under a
    known one (2026-09-14, register 56). A witness and a lock are two proofs of
    the same fact - the sweep was comparable - so either satisfies this.
    """
    p = proof or {}
    return bool((p.get("machine") or {}).get("clocks_mhz") or p.get("stability_witness"))


# Back-compat alias: the check used to ask only about the clock, before the
# regime became clock-or-witness. Callers that named the clock keep working.
proof_records_clock = proof_records_regime


def entry_covers(entries: Dict[str, Dict[str, Any]], ktext: str, cls: Optional[int],
                 need_clock: bool = False, need_generator: Optional[str] = None) -> bool:
    """`--only-missing`'s question, asked per PROFILE: a proof of any memory class of the file covers the key on
    every class, as the runtime serves it (`serving_heads`; owner 2026-12-05), so no key is swept on one class
    while the other class holds a proof. With `need_clock` (`--reprove-unclocked`) a certification whose proof
    records no clock does not count as coverage - it is re-proven at the protocol clock; with `need_generator`
    (`--reprove-generator`, the running code generator's label, e.g. `triton 3.8.0`) a certification proven under
    another generator does not count either - a Triton upgrade changes the code it emits, so every setting is
    re-proven under the new one (owner, 2026-09-16). `cls` None (an unknown card) is never covered."""
    certs = serving_heads(entries.get(ktext), cls, other_class=True)
    if need_generator is not None:
        certs = [c for h in certs if (c := certification_for_generator(h, need_generator)) is not None]
    if need_clock:
        certs = [c for c in certs if proof_records_clock(c.get("proof"))]
    return bool(certs)


def coverage_asked(entries: Dict[str, Dict[str, Any]], ktext: str, cls: Optional[int], only_missing: bool,
                   reprove_unclocked: bool, reprove_generator: bool, running_generator: Optional[str]) -> bool:
    """The certifier's one question before a key: is it covered already, for what the flags ask? Asked per profile:
    a proof of either memory class covers the key on both (`entry_covers`). `--only-missing`
    asks for a certification THE RUNTIME SERVES - the running code generator's (`entry_for_generator`): an entry
    proven under a retired generator is not served, so it is missing, not present (the reference Apple Silicon host, 2026-10-25 02:43: 17
    addmm fp32 entries under a retired generator counted present and withheld HAT's cells). `--reprove-unclocked`
    adds the clock; `--reprove-generator` asks the same generator question and re-proves the stored configuration."""
    if not (only_missing or reprove_unclocked or reprove_generator):
        return False
    return entry_covers(entries, ktext, cls, need_clock=reprove_unclocked,
                        need_generator=running_generator if (only_missing or reprove_generator) else None)


def file_certification(entries: Dict[str, Dict[str, Any]], ktext: str, cert: Dict[str, Any]) -> None:
    """Place a fresh certification in a file's entries by the class its proof
    names: the primary slot when the key is new or the class is the primary's,
    a variant slot otherwise. A proof that cannot say its card is refused - an
    entry no card is ever served is not worth writing. A legacy primary whose
    class is unknown (a rig-wide proof) is REPLACED by the fresh one: it served
    no card, and its config, deviation and timings leave with it - said here
    because a discarded measurement should be discarded on purpose.

    Within a class already held, the fresh certification is placed per code
    generator (`_merge_into_class`): a proof of another generator is never
    replaced - the same configuration gains the fresh proof in `also_proven`,
    another configuration becomes an alternate of the class - and a proof of
    the same generator is replaced.

    Every proof placed carries the library's `BITS_EPOCH`, and an entry the
    file holds from another epoch (or from before the epoch) is dropped: the
    loader refuses such a file whole, so the tool that files through here
    writes the new epoch with no change of its own."""
    cls = proof_memory_gb(cert.get("proof"))
    if cls is None:
        raise ValueError("the certification's proof does not say which card's memory it was made on "
                         "(no machine.device.memory_mb): refused - an entry without a memory class is served to no card")
    stale = [k for k, e in entries.items() if entry_epochs(e) - {BITS_EPOCH}]
    for k in stale:
        del entries[k]      # proven under another bits epoch: refused at load whole, so dropped on purpose, not kept
    if stale:
        _log.warning("%s", f"[autotune] {len(stale)} entries of another bits epoch dropped from the file being "
                           f"certified at bits epoch {BITS_EPOCH}; their keys certify again")
    body = {"config": cert["config"], "proof": {**cert["proof"], "bits_epoch": BITS_EPOCH},
            "excluded": cert.get("excluded") or []}
    if cert.get("unit"):
        body["unit"] = cert["unit"]          # the matrix unit's tile, measured faster than `config` on this class
    cur = entries.get(ktext)
    if cur is None or proof_memory_gb(cur.get("proof")) is None:
        variants = (cur or {}).get("variants")
        entries[ktext] = body if not variants else {**body, "variants": variants}
        entries[ktext].get("variants", {}).pop(_variant_slot(cls), None)
        if "variants" in entries[ktext] and not entries[ktext]["variants"]:
            del entries[ktext]["variants"]
        return
    if proof_memory_gb(cur.get("proof")) == cls:
        variants = cur.get("variants")
        head = _merge_into_class({k: v for k, v in cur.items() if k != "variants"}, body)
        entries[ktext] = head if not variants else {**head, "variants": variants}
        entries[ktext].get("variants", {}).pop(_variant_slot(cls), None)
        if "variants" in entries[ktext] and not entries[ktext]["variants"]:
            del entries[ktext]["variants"]
        return
    slot = _variant_slot(cls)
    var = (cur.get("variants") or {}).get(slot)
    if isinstance(var, dict) and proof_memory_gb(var.get("proof")) == cls:
        cur["variants"][slot] = _merge_into_class(var, body)
        return
    cur.setdefault("variants", {})[slot] = body


def _unit_choice(cert: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """What a certification CHOOSES on the matrix unit: its tile, or None for the FMA kernel. The unit's measured
    figures (`deviation`, `best_ms`, `fma_best_ms`) are what one run saw, never part of the choice: a re-proof that
    measures them again is the same certification."""
    unit = cert.get("unit")
    return unit.get("tile") if isinstance(unit, dict) else None


def _with_proofs(cert: Dict[str, Any], proofs: List[Dict[str, Any]]) -> Dict[str, Any]:
    out = {k: v for k, v in cert.items() if k not in ("proof", ALSO_PROVEN, ALTERNATES)}
    out["proof"] = proofs[0]
    if len(proofs) > 1:
        out[ALSO_PROVEN] = list(proofs[1:])
    return out


def _merge_into_class(head: Dict[str, Any], body: Dict[str, Any]) -> Dict[str, Any]:
    """One memory class's certifications with a fresh one placed in it; the new head (alternates inside).

    The rule, per generator: the fresh proof names generator G. Every earlier proof of G in the class - and every
    proof naming no generator, which no gate can tell from G - leaves (a re-proof of G replaces G's proof); the proofs
    of every OTHER generator stay. The fresh proof then joins the certification of the same configuration and matrix
    unit choice when the class has one (a re-proof of the stored configuration under a new generator ADDS its proof
    beside the others); otherwise it is a certification of its own - in the place of the one that lost its last
    proof to it, else after the others (an alternate), so the head the published readers serve stays where it was
    for every generator that still holds it. A certification left without a proof leaves."""
    gen = proof_backend(body["proof"])
    certs: List[Optional[Dict[str, Any]]] = []
    where: List[Optional[int]] = []          # per certification: the place its first replaced proof held
    emptied: Optional[int] = None
    for c in class_certifications(head):
        proofs = certification_proofs(c)
        gone = [i for i, q in enumerate(proofs) if gen is None or proof_backend(q) in (gen, None)]
        kept = [q for i, q in enumerate(proofs) if i not in gone]
        where.append(gone[0] if gone else None)
        if kept:
            certs.append(_with_proofs(c, kept))
        else:
            if emptied is None:
                emptied = len(certs)
            certs.append(None)
    same = next((i for i, c in enumerate(certs) if c is not None and c.get("config") == body["config"]
                 and _unit_choice(c) == _unit_choice(body)), None)
    if same is not None:
        proofs = certification_proofs(certs[same])
        at = where[same] if where[same] is not None else len(proofs)     # a replaced proof keeps its place
        joined = _with_proofs(certs[same], proofs[:at] + [body["proof"]] + proofs[at:])
        if at == 0 and body.get("unit"):
            joined["unit"] = body["unit"]    # the head proof's run measured the unit: its figures go with it
        certs[same] = joined
    elif emptied is not None:
        certs[emptied] = dict(body)
    else:
        certs.append(dict(body))
    certs = [c for c in certs if c is not None]
    out = dict(certs[0])
    if len(certs) > 1:
        out[ALTERNATES] = certs[1:]
    return out


#: the fields of a matrix-unit tile (`matrix_unit.mm` rows of the vendor file) a certificate's choice carries
_UNIT_TILE_FIELDS = ("block_m", "block_n", "block_k", "warps_m", "warps_n", "group_m")

_CERTIFYING = [False]


def certifying(on: Optional[bool] = None) -> bool:
    """True while the certifier sweeps a key: a GEMM the matrix unit could take then runs its FMA kernel, whose
    configurations the sweep measures (the unit's tiles are measured beside them, `autotune_certify`). `on` sets it."""
    if on is not None:
        _CERTIFYING[0] = bool(on)
    return _CERTIFYING[0]


def unit_choice(tuner, args, kwargs) -> Optional[Tuple[str, Optional[Dict[str, int]]]]:
    """What the certificate of this FMA launch NAMES on the executing card's class: ("unit", tile) when it carries a
    matrix-unit tile, ("fma", None) when it carries none, None when no certificate serves the key - read at the key the
    door forms (`autotune_cache.key_of`), and at its computed twin as the door does. A reading, never a decision: which
    unit a launch runs is the RULE's (`ruled_unit_tile`), and a certificate that names the other one is refused there."""
    from nbxtensor.ops import autotune_cache as _atc
    qual = _atc.qual_of(tuner)
    if qual is None:
        return None
    key = _atc.key_of(tuner, args, kwargs)
    mcls = executing_memory_gb(args)
    memo = (qual, key, mcls)
    if memo in _UNIT_CHOICES:          # a GEMM asks at every launch: the directory's answer, read once per key and class
        return _UNIT_CHOICES[memo]
    cert = lookup(qual, tuner, key, memory_gb=mcls)
    if cert is None:
        twin = computed_key(tuner, key, kwargs)
        cert = lookup(qual, tuner, twin, memory_gb=mcls) if twin is not None else None
    if cert is None:
        choice = None
    else:
        unit = cert.get("unit")
        choice = ("unit", {f: int(unit["tile"][f]) for f in _UNIT_TILE_FIELDS}) if unit else ("fma", None)
    _UNIT_CHOICES[memo] = choice
    return choice


#: (kernel, key) -> why the certificate's entry was refused by `ruled_unit_tile`; each is said once, and kept here
_REFUSED_UNIT_ENTRIES: Dict[Tuple[str, tuple], str] = {}


def refused_unit_entries() -> Dict[Tuple[str, tuple], str]:
    """The certificate entries this process refused for naming the other unit than the rule's (a copy)."""
    return dict(_REFUSED_UNIT_ENTRIES)


def reset_refused_unit_entries() -> None:
    """Forget what was refused and said. For tests, which must not depend on order."""
    _REFUSED_UNIT_ENTRIES.clear()


def ruled_unit_tile(tuner, args, kwargs, rule_tile: Dict[str, int], rows: List[Dict[str, Any]]) -> Dict[str, int]:
    """The matrix-unit tile a launch the RULE gives to the unit runs at. Which unit runs is never a timing: the rule
    (the profile's unit, the operands' representation, the rows the unit fills) gave it to the unit, whatever the
    certificate says. The certificate decides only WHICH of the unit's own tiles (`rows`, the profile's declared
    tiles for this representation: every one computes the same bits), and `rule_tile` is the tile with none.
    A certificate entry that names the FMA kernel for this key (it carries no unit tile), or a tile the profile does not
    declare, is a stale reading of the other route: it is REFUSED BY NAME (said once, kept in `refused_unit_entries`;
    re-certify it) and the rule's tile runs."""
    chosen = unit_choice(tuner, args, kwargs)
    if chosen is None:
        return dict(rule_tile)
    kind, tile = chosen
    declared = [tuple(int(r[f]) for f in _UNIT_TILE_FIELDS) for r in rows]
    if kind == "unit" and tuple(tile[f] for f in _UNIT_TILE_FIELDS) in declared:
        return dict(tile)
    from nbxtensor.ops import autotune_cache as _atc
    qual, key = _atc.qual_of(tuner), _atc.key_of(tuner, args, kwargs)
    if (qual, key) not in _REFUSED_UNIT_ENTRIES:
        why = ("names the FMA kernel (no matrix-unit tile)" if kind == "fma"
               else f"names a matrix-unit tile the profile does not declare ({tile})")
        _REFUSED_UNIT_ENTRIES[(qual, key)] = why
        _log.warning("[autotune] certificate entry %s %s REFUSED: it %s, and the rule gives this launch to the matrix "
                     "unit; the entry is ignored for the unit (re-certify it)", qual, key, why)
    return dict(rule_tile)


def executing_memory_gb(args=None, device_idx: Optional[int] = None) -> Optional[int]:
    """The memory (GB) of the card a launch executes on: the device of its first device-resident tensor argument (or
    the index given), as the application declared it or the driver reports it (`device_facts.device_memory_gb`, read
    once per device - never a driver query in the hot path). Without an index: the size every declared device shares;
    on a rig of mixed sizes, or with nothing declared and no card, None."""
    if device_idx is None and args:
        for a in args:
            idx = getattr(a, "_device_idx", None)
            if idx is not None and getattr(a, "_device", None) != "cpu":
                device_idx = int(idx)
                break
    if device_idx is not None:
        return device_memory_gb(int(device_idx))
    declared = declared_device_memory()
    if declared:
        sizes = {memory_gb(b / (1 << 20)) for b in declared.values()}
        return sizes.pop() if len(sizes) == 1 else None
    return None


def _validate_proof(where: str, proof: Dict[str, Any], fmt: str, expected_tol, key, stem_dtype,
                    problems: List[str]) -> Optional[float]:
    """The checks of one proof (a certification's `proof` or one of its `also_proven`); its tolerance, or None when
    the proof is too incomplete to go on."""
    missing = [f for f in _REQUIRED[fmt] if f not in proof]
    if missing:
        problems.append(f"{where}: proof without {', '.join(missing)}")
        return None
    try:
        dev, tol = float(proof["deviation"]), float(proof["tolerance"])
    except (TypeError, ValueError):
        problems.append(f"{where}: deviation/tolerance are not numbers")
        return None
    if not (dev == dev) or dev < 0 or dev > tol:
        problems.append(f"{where}: the proof's deviation {dev:.3e} exceeds its tolerance {tol:.1e}")
    if expected_tol is not None and abs(tol - expected_tol) > 1e-15:
        problems.append(f"{where}: tolerance {tol:.1e} is not the profile's {expected_tol:.1e} for {stem_dtype}")
    if list(proof.get("shape") or []) != list(key):
        problems.append(f"{where}: the proof's shape is not the entry's key")
    try:
        _dt.datetime.fromisoformat(str(proof["date"]).replace("Z", "+00:00"))
    except ValueError:
        problems.append(f"{where}: the date does not parse")
    return tol


def _validate_class(where: str, head: Dict[str, Any], fmt: str, expected_tol, key, stem_dtype, spaces: set,
                    problems: List[str]) -> None:
    """A memory class's alternates (each a certification of the head's class, none nesting further), and that no two
    proofs of the class name one generator - the server would have two answers for it."""
    alts = head.get(ALTERNATES)
    if alts is not None:
        if not isinstance(alts, list) or not all(isinstance(a, dict) for a in alts):
            problems.append(f"{where}: {ALTERNATES} is not a list of certifications")
            return
        cls = proof_memory_gb(head.get("proof"))
        for i, a in enumerate(alts):
            awhere = f"{where} {ALTERNATES}[{i}]"
            _validate_certification(awhere, a, fmt, expected_tol, key, stem_dtype, problems)
            _validate_parameter_names(awhere, a, spaces, problems)
            if ALTERNATES in a or "variants" in a:
                problems.append(f"{awhere}: an alternate carries its own {ALTERNATES} or variants")
            if proof_memory_gb(a.get("proof")) != cls:
                problems.append(f"{awhere}: made on a {proof_memory_gb(a.get('proof'))} GB card, its class's head on {cls} GB")
            if proof_backend(a.get("proof")) is None:
                problems.append(f"{awhere}: names no code generator (an alternate exists only for one)")
    labels = [proof_backend(p) for c in class_certifications(head) for p in certification_proofs(c)]
    named = [lab for lab in labels if lab]
    for lab in sorted({lab for lab in named if named.count(lab) > 1}):
        problems.append(f"{where}: two proofs of one memory class name the generator {lab}")


def _validate_certification(where: str, entry: Any, fmt: str, expected_tol, key, stem_dtype, problems: List[str]) -> None:
    """The per-certification checks, shared by an entry's primary and its variants."""
    if not isinstance(entry, dict):
        problems.append(f"{where}: not an object")
        return
    cfg = entry.get("config")
    if not isinstance(cfg, dict) or not isinstance(cfg.get("kwargs"), dict) or "num_warps" not in cfg or "num_stages" not in cfg:
        problems.append(f"{where}: no config (kwargs, num_warps, num_stages)")
    proof = entry.get("proof")
    if not isinstance(proof, dict):
        problems.append(f"{where}: no proof")
        return
    tol = _validate_proof(where, proof, fmt, expected_tol, key, stem_dtype, problems)
    if tol is None:
        return
    also = entry.get(ALSO_PROVEN)
    if also is not None:
        if not isinstance(also, list) or not all(isinstance(q, dict) for q in also):
            problems.append(f"{where}: {ALSO_PROVEN} is not a list of proofs")
        else:
            cls = proof_memory_gb(proof)
            for i, q in enumerate(also):
                qwhere = f"{where} {ALSO_PROVEN}[{i}]"
                _validate_proof(qwhere, q, fmt, expected_tol, key, stem_dtype, problems)
                if proof_memory_gb(q) != cls:
                    problems.append(f"{qwhere}: made on a {proof_memory_gb(q)} GB card, the certification's on {cls} GB")
                if proof_backend(q) is None:
                    problems.append(f"{qwhere}: names no code generator (a further proof exists only for one)")
    unit = entry.get("unit")
    if unit is not None:
        tile = unit.get("tile") if isinstance(unit, dict) else None
        if not isinstance(tile, dict) or not all(isinstance(tile.get(f), int) for f in _UNIT_TILE_FIELDS):
            problems.append(f"{where}: a matrix-unit choice without its tile ({', '.join(_UNIT_TILE_FIELDS)})")
        else:
            try:
                udev, _ums = float(unit["deviation"]), float(unit["best_ms"])
            except (KeyError, TypeError, ValueError):
                problems.append(f"{where}: a matrix-unit choice without its deviation and its timing")
            else:
                # the unit is the rule's, not the faster one: its tile is no longer required to beat the FMA kernel
                if not (udev == udev) or udev < 0 or udev > tol:
                    problems.append(f"{where}: the matrix unit's deviation {udev:.3e} exceeds the tolerance {tol:.1e}")
    for ex in entry.get("excluded") or []:
        try:
            if float(ex.get("deviation")) <= tol:
                problems.append(f"{where}: an excluded setting carries a deviation within the tolerance")
        except (TypeError, ValueError, AttributeError):
            problems.append(f"{where}: an excluded setting without a deviation")


def validate(doc: Any, path: Path, tuner=None) -> List[str]:
    """Every reason this file cannot be trusted; empty when its proof re-reads.

    Checked: the format, that vendor/profile/kernel/dtype inside match the path,
    that each entry has a config and a complete proof, that the proof's
    deviation does not exceed its tolerance, that the tolerance is the
    profile's for that dtype, that every excluded setting carries a deviation
    ABOVE the tolerance, that the key parses and (with the tuner) has the
    kernel's arity and the file's dtype, that the date parses; and that every
    variant is filed under the memory class its own proof names."""
    problems: List[str] = []
    fmt = doc.get("format") if isinstance(doc, dict) else None
    if fmt not in _FORMATS:
        return [f"format is not one of {list(_FORMATS)!r}"]
    epoch = epoch_refusal(doc.get("entries"))
    if epoch:
        return [epoch]
    vendor, profile = path.parent.parent.name, path.parent.name
    stem_kernel, stem_dtype = path.stem.rsplit(".", 1) if "." in path.stem else (path.stem, "")
    if doc.get("vendor") != vendor or doc.get("profile") != profile:
        problems.append(f"vendor/profile inside ({doc.get('vendor')}/{doc.get('profile')}) differ from the path ({vendor}/{profile})")
    if str(doc.get("kernel", "")) != stem_kernel:
        problems.append(f"kernel inside ({doc.get('kernel')}) differs from the file name ({stem_kernel})")
    if str(doc.get("dtype")) != stem_dtype:
        problems.append(f"dtype inside ({doc.get('dtype')}) differs from the file name ({stem_dtype})")
    entries = doc.get("entries")
    if not isinstance(entries, dict) or not entries:
        problems.append("no entries")
        return problems
    expected_tol = tolerance_for(vendor, profile, stem_dtype)
    # the kernel's parameter spaces: an entry naming parameters no config of the kernel has is not servable (the Apple
    # depthwise entries of the old BLOCK_HW/BLOCK_C tile passed this gate against the BC/TH/TW kernel, 2026-11-03)
    spaces = {frozenset(c.kwargs) for c in getattr(tuner, "configs", None) or []}
    for ktext, entry in entries.items():
        where = f"entry {ktext[:80]}"
        key = parse_key(ktext)
        if key is None:
            problems.append(f"{where}: the key does not parse as a shape key")
            continue
        if tuner is not None:
            arity = len(getattr(tuner, "keys", []) or [])
            if len(key) < arity:
                problems.append(f"{where}: the key has {len(key)} fields, the kernel's key has {arity}")
            if output_dtype(tuner, key) != stem_dtype:
                problems.append(f"{where}: the key's output dtype is {output_dtype(tuner, key)}, the file's is {stem_dtype}")
        _validate_certification(where, entry, fmt, expected_tol, key, stem_dtype, problems)
        _validate_parameter_names(where, entry, spaces, problems)
        if not isinstance(entry, dict):
            continue
        _validate_class(where, entry, fmt, expected_tol, key, stem_dtype, spaces, problems)
        variants = entry.get("variants")
        if variants is None:
            continue
        if not isinstance(variants, dict):
            problems.append(f"{where}: variants is not an object")
            continue
        for slot, var in variants.items():
            vwhere = f"{where} variant {slot}"
            _validate_certification(vwhere, var, fmt, expected_tol, key, stem_dtype, problems)
            _validate_parameter_names(vwhere, var, spaces, problems)
            if isinstance(var, dict):
                _validate_class(vwhere, var, fmt, expected_tol, key, stem_dtype, spaces, problems)
            vcls = proof_memory_gb(var.get("proof")) if isinstance(var, dict) else None
            if vcls is None:
                problems.append(f"{vwhere}: its proof does not say which card's memory it was made on")
            elif _variant_slot(vcls) != str(slot):
                problems.append(f"{vwhere}: filed under {slot}, its proof was made on a {vcls} GB card")
    return problems


def _validate_parameter_names(where: str, cert: Any, spaces: set, problems: List[str]) -> None:
    names = frozenset(((cert.get("config") or {}).get("kwargs") or {})) if isinstance(cert, dict) else None
    if spaces and names is not None and names not in spaces:
        problems.append(f"{where}: its config parameters {sorted(names)} are not the kernel's "
                        f"{' or '.join(str(sorted(s)) for s in sorted(spaces, key=sorted))}")


def not_certificates() -> Tuple[str, ...]:
    """The files of a certified profile directory that are NOT certificates, each named by its owner: the generator
    alias file (this module) and the element-wise tile proof table (`ew_proof`). Every walk of certificates skips them;
    each has its own reader and gate."""
    from nbxtensor._impl.ops.ew_proof import TABLE as TILE_PROOF_TABLE
    return (GENERATOR_ALIASES, TILE_PROOF_TABLE)


def files(root: Optional[Path] = None) -> Iterator[Path]:
    """Every certificate file under the directory, in a stable order."""
    base = root or directory()
    if not base.exists():
        return iter(())
    return iter(sorted(p for p in base.glob("*/*/*.json") if p.name not in not_certificates()))


# ---------------------------------------------------------------------------
# generator aliases: a build proven to produce the SAME compiled code as another is served the other's certifications
# ---------------------------------------------------------------------------
#: In a profile's certified directory (its scope, never global): {"aliases": [{"from": <identity>, "to": <identity>,
#: "evidence": {...}, "date", "decided_by"}]}. The owner, 2026-11-08 21:07: the macOS 14 Metal wheels compiled 235-236
#: kernels byte-identical (.ttir/.ttgir/.msl/.metallib) to the published macOS 15 build's; they are aliased, not
#: re-proven key by key. A proof naming the running generator always wins; an alias is one hop, never a chain.
GENERATOR_ALIASES = "generator_aliases.json"
_ALIASES: Dict[str, Dict[str, Dict[str, Any]]] = {}


def _alias_label(ident: Any) -> Optional[str]:
    if not isinstance(ident, dict) or not ident.get("triton") or not ident.get("name") or not ident.get("backend_hash"):
        return None
    return proof_backend({"backend": ident})


def say_aliased(kernel_qual: str, frm: str, to: str) -> None:
    """A kernel served through a generator alias, said to the library's DEBUG log (the maintainer's clean terminal, 2026-11-08:
    a developer fact, not the user's; `generator_aliased()` counts them for a plan's explanation)."""
    _log.debug(f"[autotune] {kernel_qual}: served through the generator alias {frm} -> {to} "
               f"(the same compiled code, proven: {GENERATOR_ALIASES})")


def _alias_targets(profile_dir: Path) -> Dict[str, Dict[str, Any]]:
    """{from label: to identity} of this directory's alias file (empty when there is none), read once: the ONE reader
    of the alias table. A file the gate refuses serves nothing (`validate_generator_aliases`)."""
    key = str(profile_dir)
    if key not in _ALIASES:
        path = Path(profile_dir) / GENERATOR_ALIASES
        out: Dict[str, Dict[str, Any]] = {}
        if path.is_file():
            doc = json.loads(path.read_text(encoding="utf-8"))
            problems = validate_generator_aliases(doc, Path(profile_dir))
            if problems:
                say_once(f"[autotune] {path}: refused, nothing served through it ({'; '.join(problems[:3])})")
            else:
                out = {_alias_label(a["from"]): dict(a["to"]) for a in doc["aliases"]}
        _ALIASES[key] = out
    return _ALIASES[key]


def generator_aliases(profile_dir: Path) -> Dict[str, str]:
    """{from label: to label} of this directory's alias file (empty when there is none)."""
    return {frm: _alias_label(to) for frm, to in _alias_targets(profile_dir).items()}


def aliased_identity(ident: Dict[str, Any], profile_dir: Path) -> Dict[str, Any]:
    """The generator identity `ident` is proven byte-identical to through ONE alias hop of this directory, else
    `ident` itself: what a proof keyed by the compiled binaries (the element-wise tile proof's stamp) names."""
    to = _alias_targets(profile_dir).get(proof_backend({"backend": ident}))
    return dict(to) if to is not None else ident


def through_generator_alias(cert: Optional[Dict[str, Any]], gen: Optional[str],
                            profile_dir: Path) -> Optional[Tuple[Dict[str, Any], Tuple[str, str]]]:
    """(the certification, (from, to)) served to `gen` through ONE alias hop of this directory, or None. Asked only
    when no proof names `gen` itself; the target's own proofs decide, never a further alias."""
    to = generator_aliases(profile_dir).get(gen) if gen else None
    if to is None:
        return None
    got = certification_for_generator(cert, to)
    return (got, (gen, to)) if got is not None else None


def validate_generator_aliases(doc: Any, profile_dir: Path) -> List[str]:
    """The gate of an alias file: both identities well-formed, evidence and decision stated, no duplicate `from`, no
    chain (a `to` that is also a `from`), and every `to` named by at least one proof of this directory."""
    problems: List[str] = []
    aliases = (doc or {}).get("aliases") if isinstance(doc, dict) else None
    if not isinstance(aliases, list) or not aliases:
        return ["no 'aliases' list"]
    froms = [_alias_label(a.get("from")) if isinstance(a, dict) else None for a in aliases]
    tos = [_alias_label(a.get("to")) if isinstance(a, dict) else None for a in aliases]
    named = set()
    for f in sorted(Path(profile_dir).glob("*.json")):
        if f.name == GENERATOR_ALIASES:
            continue
        try:
            for entry in (json.loads(f.read_text(encoding="utf-8")).get("entries") or {}).values():
                named |= proof_backends(entry)
        except (OSError, ValueError):
            continue
    for i, a in enumerate(aliases):
        if froms[i] is None or tos[i] is None:
            problems.append(f"alias {i}: 'from' and 'to' must each be a generator identity (triton, name, backend_hash)")
            continue
        ev = a.get("evidence")
        if not isinstance(ev, dict) or not ev.get("sha256") or not (ev.get("path") or ev.get("files")):
            problems.append(f"alias {i}: evidence missing (its file path and sha256)")
        if not a.get("decided_by") or not a.get("date"):
            problems.append(f"alias {i}: decided_by and date are required")
        if froms.count(froms[i]) > 1:
            problems.append(f"alias {i}: duplicate 'from' {froms[i]}")
        if tos[i] in froms:
            problems.append(f"alias {i}: chain - its 'to' {tos[i]} is itself aliased (one hop only)")
        if tos[i] not in named:
            problems.append(f"alias {i}: no proof in {profile_dir} names its 'to' {tos[i]}")
    return problems


# ---------------------------------------------------------------------------
# lookup at load
# ---------------------------------------------------------------------------
def variant_slot(memory_class: int) -> str:
    """Return the certified entry slot name (e.g. `'16g'`) for `memory_class`."""
    return _variant_slot(memory_class)


def entries(vendor: str, profile: str, kernel_qual: str, dtype: str, tuner=None) -> Optional[Dict[str, Dict]]:
    """Return the certified entries dict for `(vendor, profile, kernel_qual, dtype)`, or `None` when absent."""
    return _load(vendor, profile, kernel_qual, dtype, tuner=tuner)


def _load(vendor: str, profile: str, kernel_qual: str, dtype: str, tuner=None) -> Optional[Dict[str, Dict]]:
    ident = (vendor, profile, kernel_qual, dtype)
    if ident in _LOADED:
        return _LOADED[ident]
    path = file_for(vendor, profile, kernel_qual, dtype)
    entries: Optional[Dict[str, Dict]] = None
    if path.exists():
        try:
            doc = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            doc = None
            problems = [f"unreadable: {exc}"]
        else:
            problems = validate(doc, path, tuner)
        if problems:
            if str(path) not in _REFUSED:
                _REFUSED[str(path)] = problems[0]
                _log.warning("%s", f"[autotune] certified file REFUSED {path}: {problems[0]}"
                                   + (f" (+{len(problems) - 1} more)" if len(problems) > 1 else "")
                                   + " - its keys sweep at runtime")
        elif isinstance(doc, dict):
            entries = dict(doc["entries"])
    _LOADED[ident] = entries
    return entries


_LOADED_CLASS: Dict[tuple, Optional[Mapping[str, Dict]]] = {}   # (vendor, profile, kernel, dtype, class) -> served


def _load_class(vendor: str, profile: str, kernel_qual: str, dtype: str, tuner, memory_gb: int):
    """{key text: the certification this memory class is served} of one certified file - its own class's proof, else
    the other class's unless the class's size-refusal register names the key (`entry_for_memory_gb(...,
    other_class=True)`) - read from its compiled index (`ops.certified_index`) when one matches the fingerprint of the
    file and of the class's register; else the file is parsed and validated once (`_load`) and the index written.
    None when the file is absent or refused."""
    from nbxtensor._impl.ops import certified_index as CI
    ident = (vendor, profile, kernel_qual, dtype, memory_gb)
    if ident in _LOADED_CLASS:
        return _LOADED_CLASS[ident]
    path = file_for(vendor, profile, kernel_qual, dtype)
    served = None
    if path.exists():
        source = path.read_bytes()
        register = refused_path(vendor, profile, memory_gb)
        if register.exists():                 # the register decides what is served: a changed one is a new index
            source += b"\0" + register.read_bytes()
        where = CI.path_for(path, memory_gb, CI.fingerprint(source, tolerance_for(vendor, profile, dtype), tuner))
        served = CI.read(where)
        if served is None and (entries := _load(vendor, profile, kernel_qual, dtype, tuner)) is not None:
            served = {k: c for k, e in entries.items()
                      if (c := entry_for_memory_gb(e, memory_gb, other_class=True,
                                                   refused=size_refused(vendor, profile, kernel_qual, k, memory_gb)))
                      is not None}
            CI.write(where, memory_gb, served)
    _LOADED_CLASS[ident] = served
    return served


def _served_under_generator(vendor: str, profile: str, kernel_qual: str, dtype: str, tuner, key_text: str,
                            memory_gb: int, cert: Dict[str, Any], gen: str) -> Optional[Dict[str, Any]]:
    """The certification served under `gen` on class `memory_gb`: the indexed head's own (`cert`, the first head in
    serving order), else the next head in serving order that names `gen` - read from the file's entry, asked only when
    the first does not name it (`served_for_memory_gb`, with the class's size-refusal register)."""
    matched = certification_for_generator(cert, gen)
    if matched is not None:
        return matched
    entries = _load(vendor, profile, kernel_qual, dtype, tuner)
    return served_for_memory_gb((entries or {}).get(key_text), memory_gb, gen,
                                refused=size_refused(vendor, profile, kernel_qual, key_text, memory_gb))


def lookup(kernel_qual: str, tuner, key: tuple, ignore_switch: bool = False,
           memory_gb: Optional[int] = None, any_class: bool = False) -> Optional[Dict[str, Any]]:
    """The certification for this profile, kernel, dtype, shape AND the memory
    class of the executing card, or None. The class's own proof is served
    first, the profile's other class's otherwise unless the class's
    size-refusal register names the key (`entry_for_memory_gb(...,
    other_class=True)`); `memory_gb` None means the card
    is unknown, and unknown is served nothing. `any_class`: the raw entry
    whatever its class - for a report that must name what exists, never to
    serve. `ignore_switch`: read the directory even when
    NBX_AUTOTUNE_CERTIFIED=off - the switch stops APPLYING a certification,
    never REPORTING against one."""
    if not enabled() and not ignore_switch:
        return None
    ident = active_profile()
    if ident is None:
        return None
    if any_class:                          # a report naming what exists: the source itself, every class
        entries = _load(ident[0], ident[1], kernel_qual, output_dtype(tuner, key), tuner)
        return entries.get(key_repr(key)) if entries else None
    if memory_gb is None:
        return None
    dtype = output_dtype(tuner, key)
    served = _load_class(ident[0], ident[1], kernel_qual, dtype, tuner, memory_gb)
    cert = served.get(key_repr(key)) if served else None
    if cert is None:
        return None
    # THE GENERATOR, asked here for the same reason the memory class is: a
    # setting is a property of the compiler that produced it as much as of the
    # shape. `NBX_AUTOTUNE_ANY_GENERATOR=1` is the one opening, named so it
    # reads as deliberate - it serves a setting proven under another compiler,
    # which the maintainer's 2026-09-16 note allows as still CORRECT while no longer
    # necessarily the FASTEST.
    import os as _os_gen
    if _os_gen.environ.get("NBX_AUTOTUNE_ANY_GENERATOR") == "1":
        return cert
    gen = running_generator()
    if gen is None:
        return cert                       # cannot ask: do not refuse
    # the served head's certifications, else the next class in serving order naming the running generator
    matched = _served_under_generator(ident[0], ident[1], kernel_qual, dtype, tuner, key_repr(key), memory_gb, cert, gen)
    if matched is not None:
        return matched
    aliased = through_generator_alias(cert, gen, file_for(ident[0], ident[1], kernel_qual, "x").parent)
    if aliased is not None:
        n = _GEN_ALIASED.get(kernel_qual, 0) + 1
        _GEN_ALIASED[kernel_qual] = n
        if n == 1:                        # once per kernel: the plan's explanation counts them all (generator_aliased)
            say_aliased(kernel_qual, *aliased[1])
        return aliased[0]
    named = sorted({lab for c in class_certifications(cert) for p in certification_proofs(c) if (lab := proof_backend(p))})
    if not named:
        return cert                       # no proof of this class says: not a mismatch
    was = ", ".join(named)
    n = _GEN_REFUSED.get(kernel_qual, 0) + 1
    _GEN_REFUSED[kernel_qual] = n
    if n == 1:                            # once per kernel, not once per shape
        _log.warning(f"[autotune] {kernel_qual}: the directory's settings were certified "
                   f"under {was} and this engine runs {gen}. They are not served: a "
                   f"configuration is a property of the compiler that produced it. "
                   f"These shapes sweep at runtime and land in the local replay cache. "
                   f"`neurobrix autotune certify --profile <p>` re-proves them; "
                   f"NBX_AUTOTUNE_ANY_GENERATOR=1 serves them anyway.")
    return None


_ASK = object()


def served_certification(vendor: str, profile: str, kernel_qual: str, dtype: str, key_text: str,
                         memory_gb: Optional[int], generator: Any = _ASK) -> Optional[Dict[str, Any]]:
    """The certification the directory serves one key on a memory class - what `lookup` serves a launch - read by a
    PLANNER that holds no kernel tuner (a prefill chunk priced from the certified times, before any kernel is
    loaded): the file `<kernel>.<dtype>.json` of `vendor/profile`, validated as the engine validates it, the class's
    certification, the generator's own entry. None when the key is not served there (an unknown class: none).
    `generator`: the running generator (`running_generator()`) when the caller prices many keys and has asked it
    once - on a process with no card visible every ask probes the driver again (cuInit), thousands of times a plan."""
    if memory_gb is None:
        return None
    served = _load_class(vendor, profile, kernel_qual, dtype, None, int(memory_gb))
    cert = served.get(key_text) if served else None
    if cert is None:
        return None
    gen = running_generator() if generator is _ASK else generator
    if gen is None or os.environ.get("NBX_AUTOTUNE_ANY_GENERATOR") == "1":
        return cert
    matched = _served_under_generator(vendor, profile, kernel_qual, dtype, None, key_text, int(memory_gb), cert, gen)
    if matched is not None:
        return matched
    # the same one alias hop a launch's lookup takes: a planner is served what the launch will be served
    aliased = through_generator_alias(cert, gen, file_for(vendor, profile, kernel_qual, dtype).parent)
    if aliased is not None:
        return aliased[0]
    return cert if proof_backend(cert.get("proof")) is None else None


# A promotion flag that widens a pointer's tile on load: the kernel computes
# that operand in fp32 whatever its memory dtype, so the key that names the
# COMPUTATION carries fp32 for it - the directory's entries were certified
# with the operand widened in memory (the copy the promotion replaced), and
# the same setting applies. PROMOTE_B is NOT here: it was keyed by the memory
# dtype from the first certification (`fp32,fp16,fp32`), and stays so.
_KEYED_AS_COMPUTED = {"PROMOTE_A": "a_ptr", "PROMOTE_BIAS": "bias_ptr"}


def _promotions_by_policy(tuner, tags: List[str]) -> Dict[str, bool]:
    """Which operands the wrappers widen on load for a key, read from the dtype
    tags under the hardware profile's rule - the same rule `mm`/`addmm` apply:
    on a card without native bf16 a narrow activation computes in fp32, and a
    narrow bias too whenever the activation computes in fp32. Used where no
    call is at hand (the local replay cache's keys at load)."""
    names = [n for n in getattr(tuner, "arg_names", []) if n.endswith("_ptr") or n.endswith("_pointer")]
    if "PROMOTE_A" not in getattr(tuner, "arg_names", []):
        return {}
    from nbxtensor.dtype.policy import compute
    native_bf16 = compute().native_bf16
    def tag(ptr):
        return str(tags[names.index(ptr)]).lower() if ptr in names and names.index(ptr) < len(tags) else ""
    a_narrow = tag("a_ptr") in ("fp16", "bf16")
    promote_a = bool(a_narrow and not native_bf16)
    a_fp32 = promote_a or tag("a_ptr") == "fp32"
    promote_bias = bool(a_fp32 and tag("bias_ptr") in ("fp16", "bf16"))
    return {"PROMOTE_A": promote_a, "PROMOTE_BIAS": promote_bias}


def computed_key(tuner, key: tuple, kwargs: Optional[Dict[str, Any]] = None) -> Optional[tuple]:
    """The key with every pointer a set promotion flag widens on load tagged
    fp32 - the dtype the kernel computes it in - or None when no tag changes.
    `kwargs` are the call's; None reads the flags from the profile's rule."""
    names = [n for n in getattr(tuner, "arg_names", []) if n.endswith("_ptr") or n.endswith("_pointer")]
    nkeys = len(list(getattr(tuner, "keys", []) or []))
    head, tags = list(key[:nkeys]), list(key[nkeys:])
    if kwargs is None:
        kwargs = _promotions_by_policy(tuner, tags)
    changed = False
    for flag, ptr in _KEYED_AS_COMPUTED.items():
        if kwargs.get(flag) and ptr in names:
            i = names.index(ptr)
            if i < len(tags) and str(tags[i]).lower() in ("fp16", "bf16"):
                tags[i] = "fp32"
                changed = True
    return tuple(head + tags) if changed else None


def lookup_keys(kernel_qual: str, tuner, key: tuple, kwargs: Optional[Dict[str, Any]] = None) -> List[tuple]:
    """The keys the directory is read at, in order, when it holds nothing for the launch's own: the operand widened on
    load (`computed_key`), then the kernel's certified default of each (`launch_keys.square_default_key`)."""
    from nbxtensor.ops.launch_keys import square_default_key
    twin = computed_key(tuner, key, kwargs)
    return [k for k in [twin] + [square_default_key(kernel_qual, k) for k in (key, twin) if k] if k]


def apply(kernel_qual: str, tuner, key: tuple, lookup_key: Optional[tuple] = None,
          memory_gb: Optional[int] = None) -> bool:
    """Put the certified config in the tuner's cache for `key` - no sweep, no
    screen. False when the directory has nothing for it ON THIS CARD's memory
    class. `lookup_key`: the key the directory is read at when it differs from
    the tuner's (a promoted operand keyed by its computed dtype,
    `computed_key`). `memory_gb`: the executing card's, from
    `executing_memory_gb(args)` at a launch site; None here means "the
    class every device of the profile in force shares", which is None - served
    nothing - on a heterogeneous rig where the launch site did not say."""
    if memory_gb is None:
        memory_gb = executing_memory_gb()
    entry = lookup(kernel_qual, tuner, lookup_key or key, memory_gb=memory_gb)
    if entry is None:
        return False
    import triton
    cfg = entry["config"]
    tuner.cache[key] = triton.Config(dict(cfg["kwargs"]), num_warps=int(cfg["num_warps"]),
                                     num_stages=int(cfg["num_stages"]), num_ctas=int(cfg.get("num_ctas") or 1),
                                     maxnreg=cfg.get("maxnreg"))
    _SERVED["certified"] += 1
    return True


def _seeded_entry(qual: str, tuner, key: tuple) -> Tuple[Optional[Dict[str, Any]], Optional[tuple]]:
    """The directory's entry for a seeded key, any class, and the key it was read at (None: the key's own): its own
    key, then a widened operand's or the kernel's certified default (`lookup_keys`). (None, None) when none serves,
    and - said once per key - when the directory cannot be read at the key (`UnreadableKey`: a replay cache written
    with a dtype name this library does not know): its local setting stays. Any other error is raised."""
    try:
        for twin in [None] + lookup_keys(qual, tuner, key):
            entry = lookup(qual, tuner, twin or key, any_class=True)
            if entry is not None:
                return entry, twin
    except UnreadableKey as exc:
        if (qual, key) not in _UNREADABLE_SEEDS:
            _UNREADABLE_SEEDS.add((qual, key))
            _log.warning("%s", f"[autotune] the certified directory is not read for the seeded key {key} of "
                               f"{qual}: its local setting stays ({str(exc).splitlines()[0]})")
    return None, None


_UNREADABLE_SEEDS: set = set()   # (kernel, key) the seed said it could not read the directory at


def override_seeded(tuners=None) -> int:
    """The directory first, even on a warm machine: every key the local replay
    cache seeded into a tuner that the directory certifies takes the certified
    config instead (no sweep, no screen). Returns how many were overridden -
    counted as certified, no longer as local. Without this the seed ran before
    the lookup and a warm machine never applied a certified setting (Flex.1 on
    2026-09-07: 2,717 entries in the directory, 0 served, 5,547 from the cache)."""
    if not enabled():
        return 0
    if tuners is None:
        from nbxtensor.ops.autotune_cache import _autotuners
        tuners = list(_autotuners())
    # The card is not known at seed time. When every device of the profile in
    # force shares one memory class (a pinned card, a homogeneous rig) the
    # class is that one and the directory is applied here. On a heterogeneous
    # rig it is None: a seeded key the directory certifies for SOME class is
    # then EVICTED, its local config remembered, so the launch site - which
    # knows the tensor's card - decides: the certified setting for that
    # card's class, or the local config put back (`reseed_evicted`).
    mcls = executing_memory_gb()
    n = 0
    for qual, tuner in tuners:
        cache = getattr(tuner, "cache", None)
        if not cache:
            continue
        for key in list(cache.keys()):
            if not isinstance(key, tuple):
                continue
            entry, twin = _seeded_entry(qual, tuner, key)
            if entry is None:
                continue
            local = cache.pop(key, None)
            if mcls is not None:
                if apply(qual, tuner, key, lookup_key=twin, memory_gb=mcls):
                    n += 1
                elif local is not None:
                    cache[key] = local                       # certified elsewhere, not for this card: the local config stays
            elif local is not None:
                _EVICTED[(qual, key)] = (local, twin)
    _SERVED["local"] = max(0, _SERVED["local"] - n)
    return n


#: (kernel, key) -> (local triton.Config, twin key): seeds evicted by
#: `override_seeded` on a rig whose card was unknown at seed time.
_EVICTED: Dict[Tuple[str, tuple], Tuple[Any, Optional[tuple]]] = {}


def served_evicted(kernel_qual: str, key: tuple) -> None:
    """A key evicted at seed time that the launch site served CERTIFIED: it
    is no longer a local key (the seed count was taken at seed time)."""
    if _EVICTED.pop((kernel_qual, key), None) is not None:
        _SERVED["local"] = max(0, _SERVED["local"] - 1)


def reseed_evicted(kernel_qual: str, tuner, key: tuple) -> bool:
    """Put back the local replay config `override_seeded` evicted for this
    key when the directory does not cover the executing card's class - the
    machine's own earlier sweep, not a sweep again. True when one was put back."""
    rec = _EVICTED.pop((kernel_qual, key), None)
    if rec is None:
        return False
    cache = getattr(tuner, "cache", None)
    if cache is None:
        return False
    cache[key] = rec[0]
    return True


def certified_only() -> bool:
    """A CONFIRMATION run (`neurobrix run --certified-only`, or NBX_AUTOTUNE_CERTIFIED_ONLY=1): every key
    is served from the certified directory or the run fails - never a runtime sweep, never the local
    replay cache (which holds earlier sweeps, not certifications). the maintainer's method, 2026-09-28:
    the census and the certifier do the autotune without running models; a confirmation run that
    swept would hide the census defect that let the key be missed."""
    return os.environ.get("NBX_AUTOTUNE_CERTIFIED_ONLY", "").strip().lower() in ("1", "true", "yes", "on")



def _explain_miss(kernel_qual: str, key: tuple, memory_gb: Optional[int]) -> str:
    explain = miss_explainer()
    if explain is None:
        return ""
    try:
        return f" {explain(kernel_qual, key, memory_gb)}."
    except Exception as exc:  # noqa: BLE001 - said: the refusal stands, its explanation failed
        return f" (the application's explanation of the miss failed: {type(exc).__name__}: {exc})."


def _not_served_because(raw: Dict[str, Any], here: Optional[int], refused: bool = False) -> str:
    """Why an entry the directory holds for this key is not served here: proven under another code generator than the
    running one, or proven only on another memory class while this card's class refuses the key by size (`refused`,
    its size-refusal register), or this card's class is unknown. A proof of one class otherwise serves every class of
    its profile (owner 2026-12-05). The reference Apple Silicon host's new-user run on the published Metal wheels
    (2026-11-07): every Apple entry carried the dev environment's generator and the line said "certified for 18 GB,
    this card is 18 GB, not served" - a memory class that matched, the cause unnamed."""
    covered = sorted(covered_memory_gbs(raw))
    gens, gen = sorted(proof_backends(raw)), running_generator()
    said = ", ".join(f"{c} GB" for c in covered) or "no known memory class"
    if here is not None and here in covered and gen is not None and gen not in gens:
        return (f"certified for this card's {here} GB under {', '.join(gens) or 'no named generator'}, and this machine "
                f"runs {gen}: not served - re-proven under it by `neurobrix autotune certify --reprove-generator`")
    if here is None:
        return f"certified for {said}, this card is of unknown memory, not served"
    if here not in covered and refused:
        return (f"certified for {said}, this card is {here} GB and its class's size-refusal register names the key: "
                f"another class's proof is not served")
    if gen is not None and gen not in gens:
        return (f"certified for {said} under {', '.join(gens) or 'no named generator'}, and this machine runs {gen}: "
                f"not served - re-proven under it by `neurobrix autotune certify --reprove-generator`")
    return f"certified for {said}, this card is {here} GB, not served"


def _key_size_refused(prof: Optional[tuple], kernel_qual: str, key: tuple, here: Optional[int]) -> bool:
    """`size_refused` for a miss's explanation, the profile in force (`active_profile()`) given."""
    return bool(prof) and size_refused(prof[0], prof[1], kernel_qual, key_repr(key), here)


def refuse_missing(kernel_qual: str, tuner, key: tuple) -> None:
    """The certified-only answer to a miss: raised before any bench, naming the key, the profile,
    why a directory entry (if any) is not served, and what the census says."""
    prof = active_profile()
    where = f"{prof[0]}/{prof[1]}" if prof else "the profile in force"
    why = ""
    here = None
    try:
        here = executing_memory_gb(list((getattr(tuner, "nargs", None) or {}).values()) or None)
    except Exception:  # noqa: BLE001 - an unknown size is said by the explanation
        here = None
    try:
        raw = lookup(kernel_qual, tuner, key, ignore_switch=True, any_class=True)
        if raw is not None:
            why = (f"; the directory holds it: "
                   f"{_not_served_because(raw, here, _key_size_refused(prof, kernel_qual, key, here))}")
    except Exception as exc:  # noqa: BLE001 - the reason failed to compute: said, the refusal stands
        why = f"; (could not read what the directory holds for it: {exc})"
    raise KeyNotCertified(
        f"CERTIFIED-ONLY: no certified setting for {kernel_qual} {output_dtype(tuner, key)} "
        f"({describe_key(tuner, key)}) on {where}{why}.{_explain_miss(kernel_qual, key, here)} A confirmation run "
        f"never sweeps.")


def announce_missing(kernel_qual: str, tuner, key: tuple) -> None:
    """Said once per key, in clear: the runtime is about to sweep."""
    ident = (kernel_qual, key)
    if ident in _ANNOUNCED:
        return
    _ANNOUNCED.add(ident)
    _SERVED["swept"] += 1
    prof = active_profile()
    where = f"{prof[0]}/{prof[1]}" if prof else "the profile in force"
    try:
        from nbxtensor.ops.autotune_cache import _DIR as _local
    except Exception:
        _local = "the local replay cache"
    # Say WHY when an entry exists and is not served: proven on another card's
    # memory. A silence here would read as "the directory never had it".
    why = ""
    try:
        raw = lookup(kernel_qual, tuner, key, ignore_switch=True, any_class=True)
        if raw is not None:
            here = executing_memory_gb(list((getattr(tuner, "nargs", None) or {}).values()) or None)
            why = f" - {_not_served_because(raw, here, _key_size_refused(prof, kernel_qual, key, here))}"
    except Exception as exc:                # the reason failed to compute: say that, never an empty reason
        why = f" - (could not read what the directory holds for it: {exc})"
    _log.debug(f"[autotune] no certified setting for {kernel_qual} {output_dtype(tuner, key)} "
               f"({describe_key(tuner, key)}) on {where}{why}: sweeping at runtime with the consensus screen; the result is "
               f"kept in {_local}, never in the engine's directory - `neurobrix autotune certify --profile "
               f"{prof[1] if prof else '<profile>'}` certifies it")


def served() -> Dict[str, int]:
    """How many keys this process took from the directory, how many it swept, how many came from the local replay cache."""
    return dict(_SERVED)


def note_local(n: int) -> None:
    """Keys the local replay cache seeded into the autotuners (a previous runtime sweep on this machine)."""
    _SERVED["local"] += int(n or 0)


def reset() -> None:
    """Forget every certificate this process loaded, refused or served."""
    _LOADED.clear(); _LOADED_CLASS.clear(); _REFUSED.clear(); _ANNOUNCED.clear(); _EVICTED.clear(); _UNIT_CHOICES.clear()
    _ALIASES.clear(); _GEN_ALIASED.clear()
    _SERVED.update({"certified": 0, "swept": 0, "local": 0})


def certified_config_for(kernel_name: str, key_fields: tuple) -> Optional[Dict[str, Any]]:
    """For the screen: the certified entry of a kernel (short name) whose key
    starts with these fields on the profile in force, or None. Used to report
    a runtime exclusion that contradicts a certification."""
    ident = active_profile()
    if ident is None:
        return None
    root = directory() / ident[0] / ident[1]
    if not root.exists():
        return None
    for path in sorted(root.glob(f"{kernel_name}.*.json")):
        try:
            doc = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if validate(doc, path):
            continue
        for ktext, entry in (doc.get("entries") or {}).items():
            key = parse_key(ktext)
            if key is not None and tuple(key[:len(key_fields)]) == tuple(key_fields):
                return {"path": str(path), "key": key, **entry}
    return None


# ---------------------------------------------------------------------------
# contradictions: the runtime screen against a certification
# ---------------------------------------------------------------------------
_CONTRADICTIONS: List[Dict[str, Any]] = []


def contradictions() -> List[Dict[str, Any]]:
    """Every runtime exclusion this process saw that contradicts a certified setting."""
    return list(_CONTRADICTIONS)


def _config_matches(cfg: Dict[str, Any], config_text: str) -> bool:
    """`str(triton.Config)` against a stored config dict: every kwarg and num_warps/num_stages present."""
    text = str(config_text)
    for k, v in (cfg.get("kwargs") or {}).items():
        if f"{k}: {v}" not in text:
            return False
    return (f"num_warps: {cfg.get('num_warps')}" in text) and (f"num_stages: {cfg.get('num_stages')}" in text)


def report_contradictions(tuner, dropped) -> List[Dict[str, Any]]:
    """Called by the screen with the configs it just excluded: any of them that
    the directory certifies for this profile, kernel, dtype and shape is
    printed as a CONTRADICTION and recorded beside the screen's exclusions.
    The certified setting stays in force for this run; the finding is the
    directory's to resolve (a re-certification, or a defect in one of the two
    measurements) - silently trusting either would be the actual failure."""
    if not dropped:
        return []
    from nbxtensor.ops.autotune_cache import key_of, qual_of
    qual = qual_of(tuner)
    if qual is None:
        return []
    try:
        key = key_of(tuner, [], dict(getattr(tuner, "nargs", None) or {}))
    except Exception:
        return []
    # the proof's sweep arm is where the two can disagree - against the certification
    # made for THIS card's memory class (a contradiction with another class's proof is not one)
    mcls = executing_memory_gb(list((getattr(tuner, "nargs", None) or {}).values()) or None)
    entry = lookup(qual, tuner, key, ignore_switch=True, memory_gb=mcls)
    if entry is None:
        raw = lookup(qual, tuner, key, ignore_switch=True, any_class=True)
        if raw is not None and mcls is None:
            # a certification exists and this card's class is unknown: neither a
            # contradiction nor a clean pass - said, never dropped
            _log.debug(f"[AUTOTUNE_SCREEN] UNADJUDICATED - {qual} {output_dtype(tuner, key)} "
                       f"({describe_key(tuner, key)}): the directory certifies this shape for "
                       f"{', '.join(f'{c} GB' for c in sorted(covered_memory_gbs(raw))) or 'no known memory class'} and the "
                       f"executing card's memory class is unknown, so the runtime exclusion cannot be read against it.")
        return []
    found = []
    for ex in dropped:
        if not _config_matches(entry["config"], getattr(ex, "config", ex)):
            continue
        proof = entry.get("proof") or {}
        rec = {"kernel": qual, "key": key_repr(key), "dtype": output_dtype(tuner, key), "config": entry["config"],
               "certified": {"date": proof.get("date"), "deviation": proof.get("deviation"),
                             "tolerance": proof.get("tolerance"), "machine": proof.get("machine")},
               "runtime": {"deviation": getattr(ex, "deviation", None), "tolerance": getattr(ex, "tolerance", None)},
               "contradiction": True}
        found.append(rec)
        _CONTRADICTIONS.append(rec)
        _log.warning(f"[AUTOTUNE_SCREEN] CONTRADICTION - {qual} {rec['dtype']} ({describe_key(tuner, key)}): the "
                   f"setting certified on {proof.get('date')} (deviation {proof.get('deviation')} vs the fp64 oracle, tolerance "
                   f"{proof.get('tolerance')}) is excluded by the runtime consensus (deviation {rec['runtime']['deviation']}). "
                   f"A finding to report: the certification and this run disagree.")
    if found:
        try:
            from nbxtensor.ops.autotune_cache import record_screen_exclusions
            record_screen_exclusions([{**r, "config": str(r["config"])} for r in found])
        except Exception:
            pass
    return found
