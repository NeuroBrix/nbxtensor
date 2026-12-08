"""Kernel names: the stable name each kernel of the library declares, and the one rewrite moving recorded data to it.

Every key, record and file the library writes about a kernel is filed under the stable name the kernel declares
(`@kernel_identity("family.variant")`): its certified settings, its refusals, its census, its replay cache. Data
written before kernels declared names is filed under the name of the kernel's function (`addmm_kernel`), of the
module attribute that holds its tuner, or under its module path (`nbxtensor.ops.linalg_wrappers.addmm_kernel`).
`traits(name)` gives what a kernel's declaration says about its launch key (`KernelTraits`). `renames()` reads every
declaration and gives, for each of those recorded names, the stable name now in force;
`rename_records(directory)` applies it to a directory of records, once:

    from nbxtensor import kernel_names
    plan = kernel_names.rename_records("config/autotune")               # what would change, nothing written
    kernel_names.rename_records("config/autotune", apply=True)          # the files renamed, their keys rewritten

Only the positions a record format declares as a kernel name move: a certificate's file name and `kernel` field, a
refusal or census row's `kernel` field, a census chunk launch's kernel, the kernel before `::` in a replay cache's
keys, the kernel a proof variant's key names first and its record's `kernel` field (`rename_records` lists them).
Any other string is never touched, even one equal to a recorded name, and every other byte is kept. A rename onto a
file that already exists is refused by name before anything is written; a certificate named after no kernel of the
library (one whose kernel is gone) is listed, never renamed nor deleted.
"""
from __future__ import annotations

import importlib
import json
import os
import pkgutil
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple, Union

__all__ = ["declared", "traits", "KernelTraits", "renames", "rename_records", "RenameRefused"]


@dataclass(frozen=True)
class KernelTraits:
    """What a kernel's declaration says about its launch key, for whoever certifies its settings. Each is False unless
    the kernel's `@kernel_identity(...)` sets it.

    padded_row: the key carries a padded row length (a row reduction's feature width, bucketed): a certifier draws
        the row at the top of the key's class where the card holds it.
    element_count_key: the key's first field is an element count on the element-class ladder: a certifier draws the
        count at the top of its class where that fits.
    matrix_unit_candidate: the kernel has a matrix-unit candidate beside its FMA configurations: a certificate made
        before the unit existed owes the unit's tiles.
    """
    padded_row: bool = False
    element_count_key: bool = False
    matrix_unit_candidate: bool = False


def traits(name: str) -> KernelTraits:
    """The traits the kernel declared under `name` declares (`KernelTraits`); a name no kernel declares is refused
    (`KernelNameMissing`)."""
    from nbxtensor._impl.kernel_identity import TRAITS, kernel
    _load_every_kernel()
    kernel(name)                            # refuses an undeclared name by name
    return KernelTraits(**{t: True for t in TRAITS.get(name, ())})


class RenameRefused(RuntimeError):
    """A rename the rewrite cannot make: two recorded names onto one stable name, or onto a file that exists."""


def _load_every_kernel() -> None:
    """Import every module of the library, so every kernel's declaration is read. Every module imports on any host
    (a backend's own packages are imported inside the functions that need them), so a module that fails to import
    is an error, raised as it is: nothing is skipped."""
    import nbxtensor
    for info in pkgutil.walk_packages(nbxtensor.__path__, "nbxtensor."):
        importlib.import_module(info.name)


def declared() -> Dict[str, str]:
    """{stable name: the module path of the function that declares it}, for every kernel of the library."""
    from nbxtensor._impl.kernel_identity import REGISTRY
    _load_every_kernel()
    out = {}
    for name, fn in REGISTRY.items():
        inner = getattr(fn, "fn", fn)
        out[name] = f"{inner.__module__}.{inner.__name__}"
    return dict(sorted(out.items()))


def _recorded(path: str) -> str:
    """The module path data recorded a kernel under: the private kernels' modules (`nbxtensor._impl.ops`) were
    `nbxtensor.ops` when that data was written."""
    return "nbxtensor.ops." + path[len("nbxtensor._impl.ops."):] if path.startswith("nbxtensor._impl.ops.") else path


def renames() -> Dict[str, str]:
    """{a name data recorded a kernel under: its stable name}: for every declared kernel, its function's name and
    module path, and the attribute and path of every tuner that holds it. The rewrite reads this table only at the
    positions a record format declares as a kernel name (`rename_records`). A recorded name two kernels would claim
    is refused by name."""
    from nbxtensor._impl.kernel_identity import KernelNameMissing, REGISTRY, name_of
    _load_every_kernel()
    out: Dict[str, str] = {}

    def add(recorded: str, name: str) -> None:
        held = out.setdefault(recorded, name)
        if held != name:
            raise RenameRefused(f"the recorded name {recorded!r} belongs to {held!r} and to {name!r}")

    for name, fn in REGISTRY.items():
        inner = fn
        while hasattr(inner, "fn"):             # to the python function the jit holds
            inner = inner.fn
        add(inner.__name__, name)
        add(_recorded(f"{inner.__module__}.{inner.__name__}"), name)
    for module_name, module in list(sys.modules.items()):
        if module is None or not module_name.startswith("nbxtensor."):
            continue
        for attr, obj in list(vars(module).items()):
            if attr.startswith("__") or not hasattr(obj, "fn"):
                continue
            try:
                name = name_of(obj)
            except KernelNameMissing:
                continue
            add(attr, name)
            add(_recorded(f"{module_name}.{attr}"), name)
    return {k: v for k, v in sorted(out.items()) if k != v}


def _swap(text: str, old: str, new: str, count: int, where: Path) -> str:
    """`text` with the token `old` replaced by `new` exactly `count` times; any other count is refused (the position
    must be the only place that token sits)."""
    if text.count(old) != count:
        raise RenameRefused(f"{where}: the kernel position {old!r} is found {text.count(old)} times, {count} expected: "
                            "the record holds it elsewhere too, left as it is")
    return text.replace(old, new)


def _kernel_field(text: str, doc, table: Dict[str, str], where: Path) -> Tuple[str, int]:
    """A record's own `kernel` field (a certificate, a refusal line), moved when it holds a recorded name."""
    if not isinstance(doc, dict) or doc.get("kernel") not in table:
        return text, 0
    old = doc["kernel"]
    for sep in (": ", ":"):
        token = f'"kernel"{sep}{json.dumps(old)}'
        if token in text:
            return _swap(text, token, f'"kernel"{sep}{json.dumps(table[old])}', 1, where), 1
    raise RenameRefused(f"{where}: its kernel field {old!r} is not written as the format writes it")


def _certificate(path: Path, table: Dict[str, str]) -> Tuple[str, int]:
    text = path.read_text()
    return _kernel_field(text, json.loads(text), table, path)


def _kernel_lines(path: Path, table: Dict[str, str]) -> Tuple[str, int]:
    """One record per line whose own `kernel` field is the position: a refusal register, a census's rows."""
    lines, count = [], 0
    for line in path.read_text().split("\n"):
        if line.strip():
            line, n = _kernel_field(line, json.loads(line), table, path)
            count += n
        lines.append(line)
    return "\n".join(lines), count


_KEY = re.compile(r'"((?:[^"\\]|\\.)*)"(\s*):')     # a JSON object key: a string, then its colon


def _move_keys(text: str, move) -> Tuple[str, int]:
    """`text` (JSON) with each object KEY `k` replaced by `move(k)` where that is not None; values never read."""
    count = 0

    def one(m):
        nonlocal count
        new = move(json.loads(f'"{m.group(1)}"'))
        if new is None:
            return m.group(0)
        count += 1
        return json.dumps(new) + m.group(2) + ":"
    return _KEY.sub(one, text), count


def _replay(path: Path, table: Dict[str, str]) -> Tuple[str, int]:
    """A replay cache: its keys are `<kernel>::<launch key>`, the kernel before the first `::`."""
    def move(key):
        kernel, sep, rest = key.partition("::")
        return f"{table[kernel]}::{rest}" if sep and kernel in table else None
    return _move_keys(path.read_text(), move)


def _proofs(path: Path, table: Dict[str, str]) -> Tuple[str, int]:
    """The element-wise proof table: each variant's key is a JSON list whose first element is the kernel, and each
    variant's record holds the kernel in its own `kernel` field."""
    def move(key):
        if not key.startswith("["):
            return None
        try:
            vid = json.loads(key)
        except ValueError:
            return None
        if not (isinstance(vid, list) and vid and vid[0] in table):
            return None
        return json.dumps([table[vid[0]]] + vid[1:])
    text, count = _move_keys(path.read_text(), move)
    fields: Dict[str, int] = {}
    for block in json.loads(text).get("stamps", {}).values():
        for rec in block.get("variants", {}).values():
            if isinstance(rec, dict) and rec.get("kernel") in table:
                fields[rec["kernel"]] = fields.get(rec["kernel"], 0) + 1
    for kernel, n in fields.items():
        for sep in (": ", ":"):
            old = f'"kernel"{sep}{json.dumps(kernel)}'
            if old in text:
                text = _swap(text, old, f'"kernel"{sep}{json.dumps(table[kernel])}', n, path)
                break
        else:
            raise RenameRefused(f"{path}: a variant's kernel field {kernel!r} is not written as the format writes it")
        count += n
    return text, count


def _row_kernels(path: Path, handler) -> Dict[str, int]:
    """The kernels a census or a refusal register names at its positions, with how many times: a row's `kernel`
    field, a chunk candidate's graph and attention launches."""
    seen: Dict[str, int] = {}

    def one(name):
        if isinstance(name, str):
            seen[name] = seen.get(name, 0) + 1
    for line in path.read_text().split("\n"):
        if not line.strip():
            continue
        doc = json.loads(line)
        if handler is _kernel_lines:
            one(doc.get("kernel") if isinstance(doc, dict) else None)
        else:
            for cand in doc.get("candidates", []):
                for launch in cand.get("graph", []):
                    one(launch[0] if launch else None)
                for launch in cand.get("attention", []):
                    one(launch[1] if len(launch) > 1 else None)
    return seen


def _chunks(path: Path, table: Dict[str, str]) -> Tuple[str, int]:
    """A census's prefill-chunk candidates, one model per line: each candidate's `graph` launches are tuples
    (kernel, key, dtype, count) and its `attention` launches (chunk, kernel, key, dtype, count). In a line, every
    occurrence of a kernel's token must be one of those positions; a token found elsewhere refuses the line."""
    lines, count = [], 0
    for line in path.read_text().split("\n"):
        if line.strip():
            at: Dict[str, int] = {}
            for cand in json.loads(line).get("candidates", []):
                for launch in cand.get("graph", []):
                    if launch and launch[0] in table:
                        at[launch[0]] = at.get(launch[0], 0) + 1
                for launch in cand.get("attention", []):
                    if len(launch) > 1 and launch[1] in table:
                        at[launch[1]] = at.get(launch[1], 0) + 1
            for kernel, n in at.items():
                line = _swap(line, json.dumps(kernel), json.dumps(table[kernel]), n, path)
                count += n
        lines.append(line)
    return "\n".join(lines), count


def _no_kernels(path: Path, table: Dict[str, str]) -> Tuple[str, int]:
    """A record format of the library that holds no kernel name (a census's inputs)."""
    return path.read_text(), 0


def _one_key_each(text: str, path: Path) -> None:
    """Refuse a rewritten record in which a rename made two keys of one object equal (a record kept under its old
    name and again under its new one): a reader would keep one and drop the other in silence."""
    def pairs(items):
        seen = set()
        for key, _ in items:
            if key in seen:
                raise RenameRefused(f"{path}: the rename gives two entries of one object the key {key!r}; both are "
                                    "kept under their names, the file left as it is")
            seen.add(key)
        return dict(items)
    for part in (text.split("\n") if path.suffix == ".jsonl" else [text]):
        if part.strip():
            json.loads(part, object_pairs_hook=pairs)


def _format_of(path: Path):
    """The record format a file is, by its name, and the handler that moves its kernel positions; None for a file
    that is no record format of this library (left untouched, listed)."""
    name = path.name
    if re.fullmatch(r"(refused\.)?\d+g\.jsonl", name):
        return _kernel_lines
    if re.fullmatch(r"\d+g\.chunks\.jsonl", name):
        return _chunks
    if re.fullmatch(r"\d+g\.inputs\.jsonl", name):
        return _no_kernels
    if re.fullmatch(r"autotune_configs_.*\.json", name):
        return _replay
    if name == "ew_tile_proof.json":
        return _proofs
    if name.endswith(".json") and name.count(".") >= 2:
        return _certificate
    return None


def _renamed(path: Path, table: Dict[str, str]) -> Path:
    """The path a certificate takes: `<recorded>.<dtype>.json` -> `<stable>.<dtype>.json`; else itself."""
    if _format_of(path) is not _certificate:
        return path
    stem, dtype = path.name[:-len(".json")].rsplit(".", 1)
    return path.with_name(f"{table[stem]}.{dtype}.json") if stem in table else path


def rename_records(directory: Union[str, os.PathLike], apply: bool = False) -> Dict[str, List]:
    """Plan, and with `apply` make, the move of every record under `directory` to the stable names (`renames`), at
    the positions each record format declares as a kernel name and nowhere else:

      * a certificate `<kernel>.<dtype>.json`: its file name and its `kernel` field;
      * a refusal register `refused.<class>g.jsonl` and a census's rows `<class>g.jsonl`: each line's `kernel` field;
      * a census's chunk candidates `<class>g.chunks.jsonl`: the kernel of each graph and attention launch;
      * a replay cache `autotune_configs_*.json`: the kernel before `::` in each key;
      * the element-wise proof table `ew_tile_proof.json`: the kernel each variant's key names first, and each
        variant record's `kernel` field.

    Any other string, even one equal to a recorded name, is never touched; a file of no record format is listed,
    never read for names. Returns {"files": [(old, new)], "rewritten": [(file, positions moved)], "unmatched":
    [certificates named after no kernel of the library, and `<file>: <n> rows of <kernel>` for the rows and chunk
    launches of a census or register that name no kernel of the library — left under their old names, listed so the
    data that retires them has the list], "other": [files of no record format]}. Every target and
    every position is checked before a single byte is written: a rename onto an existing file, two files onto one, a
    kernel token found outside its position, or two keys of one object made equal is refused by name."""
    table = renames()
    stable = set(table.values()) | set(declared())
    root = Path(directory)
    files, rewritten, unmatched, other, targets = [], [], [], [], {}
    plan: List[Tuple[Path, str]] = []
    for path in sorted(p for p in root.rglob("*") if p.is_file() and p.suffix in (".json", ".jsonl")):
        handler = _format_of(path)
        if handler is None:
            other.append(str(path))
            continue
        new = _renamed(path, table)
        if new != path:
            if new.exists() or new in targets:
                raise RenameRefused(f"{path} would be renamed onto {new}, which "
                                    f"{'exists' if new.exists() else 'another file takes'}")
            targets[new] = path
            files.append((str(path), str(new)))
        elif handler is _certificate and path.name[:-len(".json")].rsplit(".", 1)[0] not in stable:
            unmatched.append(str(path))
        if handler in (_kernel_lines, _chunks):
            unmatched += [f"{path}: {n} rows of {kernel}" for kernel, n in sorted(_row_kernels(path, handler).items())
                          if kernel not in table and kernel not in stable]
        new_text, count = handler(path, table)
        if count:
            _one_key_each(new_text, path)
            rewritten.append((str(path), count))
            plan.append((path, new_text))
    if apply:
        for path, new_text in plan:
            path.write_text(new_text)
        for old, new in files:
            os.replace(old, new)
    return {"files": files, "rewritten": rewritten, "unmatched": unmatched, "other": other}
