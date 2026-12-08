"""The library's device files: the kernel-relevant description of each device, one file per device
(`devices/<vendor>/<name>.yml`, beside this module) — API.md section 11.

What a kernel reads of a device lives here: its identification (`compute_capability`, `compute_capability_matches`,
`architecture`), the tiles, the shared memory and registers, the warp size, the matrix unit, the dispatch limits, the
autotune's screen tolerances and buckets. The list is the device-key census (`nbxtensor/docs/device_keys.txt`).

An application may keep its own facts about the same devices in its own files (NeuroBrix: Prism's budgets and measured
rates, in `config/vendors/<vendor>/<name>.yml`) and give the library their directory (`nbxtensor.host`,
`vendors_dir`, optional). The two halves of one device are MERGED, and a key in both is refused by name: a fact is
written once. With no application, the library's half is the whole description.

A key of a description RESOLVES in one order (`merged`): stated in the device file > read from the card's driver
(`backend.device_facts.read`) > measured once by the application > how the library launches on the backend > a
documented backend value > a policy (the application's, else the library's: `backend_constants.POLICIES`); a key
nothing answers stays absent, or is refused by name where the caller requires it. This serves the library and the
Triton branch of an application only: a PyTorch branch keeps its own twin of the rule, fed by its framework's reads
(NeuroBrix red line R34).
"""
from __future__ import annotations

import copy
import functools
import logging
from pathlib import Path
from typing import Any, Dict, Iterator, Optional, Tuple

DEVICES = Path(__file__).resolve().parent / "devices"
# the one generic entry read when no device file is in force: outside the <vendor>/<name>.yml tree, never a device
UNBOUND = DEVICES / "unbound.yml"

__all__ = ["DEVICES", "UNBOUND", "names", "read", "merge", "merged", "describe", "param", "in_force", "for_arch",
           "for_pci_id", "unbound", "forget", "DeviceKeyUnresolved"]

_log = logging.getLogger(__name__)
_SAID: set = set()


@functools.lru_cache(maxsize=None)
def _parsed(path: str) -> Dict[str, Any]:
    import yaml
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def read(vendor: str, name: str) -> Dict[str, Any]:
    """The library's half of device `vendor/name` (a copy), `{}` when the library describes none."""
    path = DEVICES / vendor / f"{name}.yml"
    return copy.deepcopy(_parsed(str(path))) if path.is_file() else {}


def unbound() -> Dict[str, Any]:
    """The library's generic entry (a copy): the sourced, uncertified values a launch reads when no device file is in
    force. Refused by name when the file is absent (a broken install), never replaced by a value in code."""
    if not UNBOUND.is_file():
        raise LookupError(f"ZERO FALLBACK: the library's generic device entry {UNBOUND} is missing (a broken install)")
    return copy.deepcopy(_parsed(str(UNBOUND)))


def merge(library: Dict[str, Any], application: Dict[str, Any], where: str = "") -> Dict[str, Any]:
    """The two halves of one device as one description; a key written in both is refused by name."""
    out = copy.deepcopy(library)
    for key, value in application.items():
        if key not in out:
            out[key] = copy.deepcopy(value)
        elif isinstance(out[key], dict) and isinstance(value, dict):
            out[key] = merge(out[key], value, f"{where}{key}.")
        else:
            raise ValueError(f"device file {where}{key}: written in both the library's device file and the "
                             f"application's — a fact is written once (nbxtensor/backend/devices)")
    return out


def _application_dir() -> Optional[Path]:
    from nbxtensor import host
    if "vendors_dir" not in host.provided():
        return None
    return Path(host.need("vendors_dir")())


def names() -> Iterator[Tuple[str, str, Path]]:
    """(vendor, name, path) of every device described by the library or by the application, once each."""
    seen = {}
    roots = [DEVICES] + ([d] if (d := _application_dir()) is not None else [])
    for root in roots:
        for path in sorted(root.glob("*/*.yml")):
            seen.setdefault((path.parent.name, path.stem), path)
    for (vendor, name), path in sorted(seen.items()):
        yield vendor, name, path


def _halves(vendor: str, name: str) -> Dict[str, Any]:
    """Device `vendor/name` as its files state it: the library's half merged with the application's, when it gave its
    directory (`{}` when neither describes it)."""
    app = _application_dir()
    app_half = {}
    if app is not None and (app / vendor / f"{name}.yml").is_file():
        app_half = copy.deepcopy(_parsed(str(app / vendor / f"{name}.yml")))
    return merge(read(vendor, name), app_half, f"{vendor}/{name}: ")


class DeviceKeyUnresolved(LookupError):
    """A key a caller requires that no level answers (`merged`): `key`, `where`, and `why` (what each level said)."""

    def __init__(self, key: str, where: str, why: str) -> None:
        super().__init__(f"ZERO FALLBACK: {where}: {key} is stated in no device file, read from no driver, measured "
                         f"by no application, launched by no rule, documented by no vendor page and set by no policy "
                         f"({why})")
        self.key, self.where, self.why = key, where, why


def _at(desc: Dict[str, Any], dotted: str) -> Tuple[bool, Any]:
    node: Any = desc
    for part in dotted.split("."):
        if not isinstance(node, dict) or part not in node:
            return False, None
        node = node[part]
    return True, node


def _put(desc: Dict[str, Any], dotted: str, value: Any) -> None:
    *parents, leaf = dotted.split(".")
    node = desc
    for part in parents:
        node = node.setdefault(part, {})
    node[leaf] = copy.deepcopy(value)


def _measured_keys(measured: Any) -> Iterator[Tuple[str, Any]]:
    """(`section.key`, value) of each measured-once fact, `measured` in a description's shape (`{"memory": {...}}`): a
    fact's value is ONE value, a table included and an empty one included, never walked leaf by leaf (a measured
    `{}` is a measured answer, and a stated table is kept whole, not completed key by key)."""
    for section, entries in (measured or {}).items():
        for key, value in (entries or {}).items():
            yield f"{section}.{key}", value


def _policy_value(key: str, policy: Dict[str, Any], backend: Optional[str], budget: Optional[int]) -> Tuple[bool, Any]:
    """One policy of the application, as it applies here: `{"value": v}`, `{"fraction_of_device_memory": f}` (of the
    memory budget read from the card; not applied when none was read) or `{"per_backend": {backend: v}}` (not applied
    on a backend it does not name). Each states its `source`; a policy of no known form is refused by name."""
    if not isinstance(policy, dict) or not policy.get("source"):
        raise ValueError(f"policy {key}: {policy!r} states no source (each policy says where it comes from)")
    if "value" in policy:
        return True, policy["value"]
    if "fraction_of_device_memory" in policy:
        return (False, None) if not budget else (True, int(float(policy["fraction_of_device_memory"]) * int(budget)))
    if "per_backend" in policy:
        table = policy["per_backend"] or {}
        return (backend in table, table.get(backend))
    raise ValueError(f"policy {key}: {policy!r} is none of value, fraction_of_device_memory, per_backend")


def _say_once(message: str) -> None:
    if message not in _SAID:
        _SAID.add(message)
        _log.warning(message)


def merged(file, facts: Optional[Dict[str, Any]] = None, measured: Optional[Dict[str, Any]] = None,
           policies: Optional[Dict[str, Any]] = None, *, backend: Optional[str] = None,
           required=(), where: Optional[str] = None) -> Dict[str, Any]:
    """A device's description with every key it can resolve, in ONE order (a copy; nothing is edited):

        stated in its file  >  read from its driver  >  measured once  >  how the library launches  >  documented
        >  policy  >  absent (refused by name, `DeviceKeyUnresolved`, for a key in `required`).

    `file`: the device file, as a `(vendor, name)` pair (both halves, the library's and the application's) or as a
    description already merged (`{}` for a card no device file covers: what its driver answers is then its whole
    description). `facts`: the card's `backend.device_facts.read` answer (`facts`, `documented`, `refused`): a read
    fact fills the description key it answers (`backend_constants.DESCRIPTION_KEYS`); a stated value that differs
    from the read is KEPT and the difference said once as a WARNING naming both (a value stated in a device file is
    one measured on a real card of that family); a documented value ranks below the measured and launch facts.
    `measured`: the application's measured-once facts, in the description's shape (`{"memory": {...}}`): each
    `section.key` is ONE value (a table, even an empty one, is taken whole; a stated key is kept whole). `where`: the
    file a description handed as a mapping comes from, named in what is said of it (each file warns once). `backend`:
    the library backend the card runs on (`cuda`, `hip`, `xpu`, `metal`), for how the library launches there
    (`backend_constants.LAUNCH` through `LAUNCH_KEYS`) and for `per_backend` policies; None: neither applies.
    `policies`: {dotted key: policy} the application states (`_policy_value`), its own data; they are applied over the
    library's own (`backend_constants.POLICIES`), an application's policy replacing the library's for the same key.

    A pure function: no driver call, no framework, no cache — everything it decides from is passed in (or is the
    library's backend table), so an application's other branch can mirror it line for line from its own reads. It
    serves the library and the Triton branch of an application only (a PyTorch branch never calls nbxtensor: NeuroBrix
    red line R34)."""
    from nbxtensor.backend import backend_constants as table
    if isinstance(file, tuple):
        where, out = f"{file[0]}/{file[1]}", _halves(*file)
    else:
        where, out = where or "the device's description", copy.deepcopy(dict(file or {}))
    answer = facts or {}
    read_facts, documented, refused = (answer.get(k) or {} for k in ("facts", "documented", "refused"))
    stated = {key for key in table.DESCRIPTION_KEYS.values() if _at(out, key)[0]}
    for fact, key in table.DESCRIPTION_KEYS.items():                # read
        entry = read_facts.get(fact)
        if entry is None:
            continue
        if key in stated:
            value = _at(out, key)[1]
            if value != entry["value"]:
                _say_once(f"[device facts] {where}: {key} stated {value!r} (kept), read {entry['value']!r} from "
                          f"{entry['source']}")
            continue
        _put(out, key, entry["value"])
    for key, value in _measured_keys(measured):                     # measured once, each fact whole
        if not _at(out, key)[0]:
            _put(out, key, value)
    for fact, key in table.LAUNCH_KEYS.items():                     # how the library launches
        entry = (table.LAUNCH.get(backend) or {}).get(fact)
        if entry is not None and not _at(out, key)[0]:
            _put(out, key, entry["value"])
    for fact, key in table.DESCRIPTION_KEYS.items():                # documented
        entry = documented.get(fact)
        if entry is not None and not _at(out, key)[0]:
            _put(out, key, entry["value"])
    budget = (read_facts.get("device_memory_budget_bytes") or {}).get("value")
    for key, policy in {**table.POLICIES, **(policies or {})}.items():    # policy
        if _at(out, key)[0]:
            continue
        applies, value = _policy_value(key, policy, backend, budget)
        if applies:
            _put(out, key, value)
    for key in required:
        if not _at(out, key)[0]:
            fact = next((f for f, k in table.DESCRIPTION_KEYS.items() if k == key), None)
            said = refused.get(fact) or refused.get("*")
            why = (f"the driver refused it: {said['why']}" if said else
                   "no fact read answers it" if fact else "no level answers this key")
            raise DeviceKeyUnresolved(key, where, why)
    return out


@functools.lru_cache(maxsize=256)
def _described(vendor: str, name: str, app: Optional[str]) -> Dict[str, Any]:
    app_half = {}
    if app is not None and (Path(app) / vendor / f"{name}.yml").is_file():
        app_half = _parsed(str(Path(app) / vendor / f"{name}.yml"))
    lib_path = DEVICES / vendor / f"{name}.yml"
    if not app_half and not lib_path.is_file():
        known = ", ".join(f"{v}/{n}" for v, n, _ in names()) or "none"
        raise LookupError(f"ZERO FALLBACK: no device file describes {vendor}/{name} (the library's "
                          f"backend/devices/{vendor}/{name}.yml, nor the application's). Known: {known}")
    return merge(_parsed(str(lib_path)) if lib_path.is_file() else {}, app_half, f"{vendor}/{name}: ")


def describe(vendor: str, name: str) -> Dict[str, Any]:
    """Device `vendor/name` whole (both halves), refused by name when neither describes it — the reader a kernel
    asks for its device's facts. Merged once per process; a copy is handed out."""
    app = _application_dir()
    return copy.deepcopy(_described(vendor, name, None if app is None else str(app)))


def param(vendor: str, name: str, section: str, key: str, default):
    """One `<section>.<key>` of device `vendor/name`, `default` when the device states no such key (the device
    itself is refused by name when nothing describes it) — the per-op reader: no copy of the whole description."""
    app = _application_dir()
    value = (_described(vendor, name, None if app is None else str(app)).get(section) or {}).get(key, _ABSENT)
    if value is _ABSENT:
        return default
    return copy.deepcopy(value) if isinstance(value, (dict, list)) else value


_ABSENT = object()


def in_force() -> Dict[str, Any]:
    """The description of the device the launch target names (both halves merged), `{}` when no device file matches
    it — what every kernel setting reads, resolved once per process."""
    from nbxtensor._impl.ops import _configs
    return _configs.active_vendor_profile()


def for_arch(arch: str) -> Dict[str, Any]:
    """The description an arch string resolves to, read WITHOUT a launch target (a caller the target depends on, or
    a derivation that binds no device), and recorded as the one in force."""
    from nbxtensor._impl.ops import _configs
    return _configs.vendor_profile_for_arch(arch)


def for_pci_id(vendor: str, device_id: int) -> Optional[Tuple[str, Dict[str, Any]]]:
    """(name, description) of the device file of `vendor` whose `pci_device_ids` hold `device_id` (the PCI device id
    the operating system or the device's runtime reports), None when no file lists it."""
    for v, name, _path in names():
        if v == vendor:
            desc = describe(v, name)
            if int(device_id) in [int(str(i), 0) for i in desc.get("pci_device_ids") or []]:
                return name, desc
    return None


def forget() -> None:
    """Forget the description in force and the card's facts the picker read: the next reader resolves them again
    (after the launch target is bound)."""
    from nbxtensor._impl.ops import _configs
    _configs._ACTIVE_PROFILE.clear()
    _configs._DEVICE_FACTS.clear()
