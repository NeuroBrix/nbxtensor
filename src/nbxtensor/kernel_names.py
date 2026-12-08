"""Kernel names: the stable name each kernel of the library declares, and the one rewrite that moves recorded data to it.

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

A file named `<recorded name>.<dtype>.json` is renamed `<stable name>.<dtype>.json`; inside every `.json` and
`.jsonl` file, a string equal to a recorded name becomes the stable name, every other byte kept. Nothing else is
touched. A rename onto a file that already exists is refused by name, before anything is written; a record file
named after no kernel of the library (one whose kernel is gone) is listed, never renamed nor deleted.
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
    """Import every module of the library, so every kernel's declaration is read."""
    import nbxtensor
    for info in pkgutil.walk_packages(nbxtensor.__path__, "nbxtensor."):
        try:
            importlib.import_module(info.name)
        except ImportError as exc:
            if (exc.name or "").startswith("nbxtensor"):
                raise                       # a module of the library itself that does not import: an error, said
            continue                        # another backend's optional dependency: that module declares nothing here


def declared() -> Dict[str, str]:
    """{stable name: the module path of the function that declares it}, for every kernel of the library."""
    from nbxtensor._impl.kernel_identity import REGISTRY
    _load_every_kernel()
    out = {}
    for name, fn in REGISTRY.items():
        inner = getattr(fn, "fn", fn)
        out[name] = f"{inner.__module__}.{inner.__name__}"
    return dict(sorted(out.items()))


def renames() -> Dict[str, str]:
    """{a name data recorded a kernel under: its stable name}. Only TUNED kernels have records (a tuner keys the
    certificates, the refusals, the census and the replay cache): for each tuner of the library, the name of the
    function it tunes and that function's module path, and the attribute that holds the tuner and its path. A helper
    jit function no tuner holds keys no record and is not in the table, so a record's other strings that happen to
    equal a helper's name are never touched. A recorded name two kernels would claim is refused by name."""
    from triton.runtime.autotuner import Autotuner
    from nbxtensor._impl.kernel_identity import KernelNameMissing, name_of
    _load_every_kernel()
    out: Dict[str, str] = {}

    def add(recorded: str, name: str) -> None:
        held = out.setdefault(recorded, name)
        if held != name:
            raise RenameRefused(f"the recorded name {recorded!r} belongs to {held!r} and to {name!r}")

    for module_name, module in list(sys.modules.items()):
        if module is None or not module_name.startswith("nbxtensor."):
            continue
        for attr, obj in list(vars(module).items()):
            if not isinstance(obj, Autotuner):
                continue
            try:
                name = name_of(obj)
            except KernelNameMissing:
                continue
            fn = obj
            while hasattr(fn, "fn"):            # through heuristics wrappers to the python function the jit holds
                fn = fn.fn
            add(attr, name)
            add(f"{module_name}.{attr}", name)
            add(fn.__name__, name)
            add(f"{fn.__module__}.{fn.__name__}", name)
    return {k: v for k, v in sorted(out.items()) if k != v}


def _rewrite(text: str, table: Dict[str, str]) -> Tuple[str, int]:
    """`text` (JSON) with every string token equal to a recorded name replaced by its stable name, byte for byte
    elsewhere (a record's proof keeps its bytes); and how many were."""
    count = 0

    def one(match):
        nonlocal count
        name = table.get(json.loads(match.group(0)))
        if name is None:
            return match.group(0)
        count += 1
        return json.dumps(name)
    return _STRING.sub(one, text), count


_STRING = re.compile(r'"(?:[^"\\]|\\.)*"')


def _renamed(path: Path, table: Dict[str, str]) -> Path:
    """The path a record file takes: `<recorded>.<dtype>.json` -> `<stable>.<dtype>.json`; else itself."""
    stem, _, rest = path.name.partition(".")
    if path.suffix == ".json" and stem in table and rest.count(".") == 1:
        return path.with_name(f"{table[stem]}.{rest}")
    return path


def rename_records(directory: Union[str, os.PathLike], apply: bool = False) -> Dict[str, List]:
    """Plan, and with `apply` make, the move of every record under `directory` to the stable names (`renames`):
    {"files": [(old, new)], "rewritten": [(file, names replaced)], "unmatched": [record files named after no kernel
    of the library]}. Every target is checked before a single byte is written: a rename onto an existing file, or two
    files onto one, is refused by name."""
    table = renames()
    stable = set(table.values()) | set(declared())
    root = Path(directory)
    files, rewritten, unmatched, targets = [], [], [], {}
    for path in sorted(p for p in root.rglob("*") if p.is_file() and p.suffix in (".json", ".jsonl")):
        new = _renamed(path, table)
        if new != path:
            if new.exists() or new in targets:
                raise RenameRefused(f"{path} would be renamed onto {new}, which "
                                    f"{'exists' if new.exists() else 'another file takes'}")
            targets[new] = path
            files.append((str(path), str(new)))
        elif path.suffix == ".json" and path.name.count(".") >= 2:
            if path.name.rsplit(".", 2)[0] not in stable:
                unmatched.append(str(path))
    plan: List[Tuple[Path, str]] = []
    for path in sorted(p for p in root.rglob("*") if p.is_file() and p.suffix in (".json", ".jsonl")):
        new_text, count = _rewrite(path.read_text(), table)
        if count:
            rewritten.append((str(path), count))
            plan.append((path, new_text))
    if apply:
        for path, new_text in plan:
            path.write_text(new_text)
        for old, new in files:
            os.replace(old, new)
    return {"files": files, "rewritten": rewritten, "unmatched": unmatched}
