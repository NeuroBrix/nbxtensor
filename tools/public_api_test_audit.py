#!/usr/bin/env python3
"""Every public door of the library against the tests that execute it: which door has no record, which regime no proof.

    public_api_test_audit.py                                      the records are valid, call public names alone
                                                                  and name no other tensor library
    public_api_test_audit.py --report-gaps [--json]               the same, and the exact count of what is left
    public_api_test_audit.py --junit-cuda a.xml --junit-metal b.xml
                                                                  the same, and every registered door passed on both
    public_api_test_audit.py --require-complete --junit-cuda a.xml --junit-metal b.xml
                                                                  the same, and no public door is missing

Exit 0 when what was asked holds, 1 with one line per gap, 2 on a wrong command.

A door is a public path: every name of the `__all__` of the public namespaces (`SPACES`) and of
`tests/_public_face.json`, and every public method, property and field of `Tensor` and of `Device`. Several paths of one
object are one door and its aliases. The records are the tables of `tests/_doors_*.py` (`tests/_door_core.py` says how
one is written), executed by `tests/test_public_doors.py`, whose JUnit reports are read here:
`NBX_CARD_TEST=1 pytest --junitxml=metal.xml tests/test_public_doors.py`.
"""
from __future__ import annotations

import argparse
import ast
import importlib
import importlib.util
import inspect
import json
import re
import shutil
import sys
import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

ROOT = Path(__file__).resolve().parents[1]
RUNNER = "test_public_doors"
FOREIGN = "tor" + "ch"              # the library no file of the tables names; in two pieces, this file does not either
MIN_REASON = 15                     # a regime is left out for a reason, not for a word

SPACES = ("nbxtensor", "nbxtensor.functional", "nbxtensor.nn.functional", "nbxtensor.linalg", "nbxtensor.memory",
          "nbxtensor.dtype", "nbxtensor.random", "nbxtensor.io", "nbxtensor.quant", "nbxtensor.interop",
          "nbxtensor.tuning", "nbxtensor.audio", "nbxtensor.vision", "nbxtensor.host_ops", "nbxtensor.device",
          "nbxtensor.inspect", "nbxtensor.errors", "nbxtensor.shape", "nbxtensor.profile")
CLASSES = ("nbxtensor.Tensor", "nbxtensor.Device")
CONTAINERS = frozenset(SPACES) | {"nbxtensor.nn"}       # a namespace listed in another is not a door

# The module that defines a door -> its family; a door of any other module is of `namespaces_and_tensor`.
FAMILY_OF_MODULE = {"nbxtensor.functional.pointwise": "pointwise",
                    "nbxtensor.functional.creation": "reductions_shapes_indexing",
                    "nbxtensor.functional.reduction": "reductions_shapes_indexing",
                    "nbxtensor.functional.shape": "reductions_shapes_indexing",
                    "nbxtensor.functional.sampling": "reductions_shapes_indexing",
                    "nbxtensor.functional.linear": "linalg_conv_signal",
                    "nbxtensor.functional.spectral": "linalg_conv_signal",
                    "nbxtensor.linalg": "linalg_conv_signal",
                    "nbxtensor.nn.functional": "nn_functional"}
# Modules of the last family whose functions compute on tensors.
OP_MODULES = frozenset(FAMILY_OF_MODULE) | {"nbxtensor.audio", "nbxtensor.vision", "nbxtensor.weight_quant",
                                            "nbxtensor.fused_ops"}

# The calls that take an attribute's name as text.
_NAMES_AN_ATTRIBUTE = frozenset({"getattr", "setattr", "delattr", "hasattr", "getattr_static", "attrgetter",
                                 "methodcaller", "object", "__getattribute__", "__getattr__", "__setattr__"})

Door = Tuple[str, str]


def _core(root: Path):
    """`_door_core`, and the library it describes, of this tree."""
    for folder in (root / "tests", root / "src"):
        if str(folder) not in sys.path:
            sys.path.insert(0, str(folder))
    return importlib.import_module("_door_core")


# ---- the doors -----------------------------------------------------------------------------------------------------

def _members(cls: type) -> List[str]:
    """The public methods, properties and fields of a class."""
    names = set(dir(cls)) | {n for c in cls.__mro__ for n in getattr(c, "__annotations__", {})}
    return sorted(n for n in names if not n.startswith("_"))


def discover_all_public_doors(root: Path = ROOT) -> Dict[Door, Any]:
    """Every public door as `(namespace, name)`, with the object it is (None for a field only an instance holds)."""
    core = _core(Path(root))
    face = json.loads((Path(root) / "tests" / "_public_face.json").read_text(encoding="utf-8"))
    doors: Dict[Door, Any] = {}
    for space in dict.fromkeys((*SPACES, *face)):
        live = importlib.import_module(space)
        for name in dict.fromkeys((*live.__all__, *face.get(space, ()))):
            found = core.resolve(f"{space}.{name}")
            if not (inspect.ismodule(found) and not callable(found)
                    and (found.__name__ in CONTAINERS or f"{space}.{name}" in CONTAINERS)):
                doors[space, name] = found
    for path in CLASSES:
        cls = core.resolve(path)
        for name in _members(cls):
            doors[path, name] = inspect.getattr_static(cls, name, None)
    return doors


def _module_of(found: Any) -> str:
    return getattr(found, "__module__", None) or ""


def family_of(door: Door, found: Any) -> str:
    """The table a door belongs to, by the module that defines it. A convolution is one wherever it is defined."""
    if door[0] in CLASSES:
        return "namespaces_and_tensor"
    family = FAMILY_OF_MODULE.get(_module_of(found), "namespaces_and_tensor")
    return "linalg_conv_signal" if family != "namespaces_and_tensor" and door[1].startswith("conv") else family


def computes_tensors(door: Door, found: Any) -> bool:
    """Whether a door nobody has recorded yet is counted as an operation (four regimes) or a contract (one check): a
    function of a module of operations whose docstring does not say "no op", or a `Tensor` method that returns one."""
    if door[0] in CLASSES:
        function = found.__func__ if isinstance(found, staticmethod) else found
        return inspect.isfunction(function) and "Tensor" in str(inspect.signature(function).return_annotation)
    first = (inspect.getdoc(found) or "").split("\n\n")[0]
    return inspect.isfunction(found) and _module_of(found) in OP_MODULES and "(no op:" not in first


def grouped(doors: Mapping[Door, Any]) -> List[List[Door]]:
    """The paths of one object together, in the order of `SPACES`. Two equal numbers, texts or tuples are two doors."""
    groups: Dict[Any, List[Door]] = {}
    for door, found in doors.items():
        own = door[0] in CLASSES or found is None or isinstance(found, (int, float, complex, str, bytes, tuple))
        groups.setdefault(door if own else id(found), []).append(door)
    return list(groups.values())


# ---- the records ---------------------------------------------------------------------------------------------------

def door_files(root: Path = ROOT) -> List[Path]:
    """The files the guards are run on: the core, the tables and the runner."""
    tests = Path(root) / "tests"
    return [tests / "_door_core.py", *sorted(tests.glob("_doors_*.py")), tests / f"{RUNNER}.py"]


def import_problems(files: Iterable[Path], root: Path = ROOT) -> List[str]:
    """What `scripts/check_engine_imports.py` refuses in `files`: an internal name, or one outside an `__all__`."""
    _core(Path(root))
    script = Path(root) / "scripts" / "check_engine_imports.py"
    spec = importlib.util.spec_from_file_location("check_engine_imports", script)
    checker = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = checker
    spec.loader.exec_module(checker)
    with tempfile.TemporaryDirectory() as folder:           # the checker reads a folder: these files and no other
        for file in files:
            shutil.copy(file, folder)
        report = checker.check_engine_imports(folder)
    return [f"{kind}: {json.dumps(use, ensure_ascii=False)}" for kind in
            ("private", "missing_all", "missing_attr", "missing_doc", "unresolved") for use in report[kind]]


def _private(name: str) -> bool:
    return name.startswith("_") and not (name.startswith("__") and name.endswith("__"))


def access_problems(files: Iterable[Path], root: Path = ROOT) -> List[str]:
    """What `import_problems` cannot tell, because it follows modules and not objects: a private attribute read on
    anything (`t._data`, `X(a)._ptr()`, `getattr(x, "_data")`), and a module of the library that is neither a
    namespace of `SPACES` nor a name one of them publishes, however it is reached (an import, an attribute, a path in a
    string)."""
    core = _core(Path(root))
    spaces = {s: importlib.import_module(s) for s in sorted(CONTAINERS)}
    public = CONTAINERS | {f"{s}.{name}" for s, live in spaces.items() for name in getattr(live, "__all__", ())}

    def inner_module(path: str) -> str:
        """The first part of `path` that is a module of the library and no public path; "" when there is none."""
        parts = path.split(".")
        for end in range(2, len(parts) + 1):
            part = ".".join(parts[:end])
            if part in public:
                continue
            try:
                found = core.resolve(part)
            except AttributeError:
                try:
                    found = importlib.import_module(part)
                except ImportError:
                    return ""
            return part if inspect.ismodule(found) else ""
        return ""

    problems = []
    for file in files:
        tree = ast.parse(file.read_text(encoding="utf-8"), str(file))
        nodes = list(ast.walk(tree))
        bound: Dict[str, str] = {}                      # a name of the file -> the library path an import gives it
        reached: List[Tuple[int, str]] = []             # every library path the file writes
        for node in nodes:
            if isinstance(node, ast.Import):
                for alias in node.names:
                    bound[alias.asname or alias.name.split(".")[0]] = alias.name if alias.asname else \
                        alias.name.split(".")[0]
                    reached.append((node.lineno, alias.name))
            elif isinstance(node, ast.ImportFrom) and node.module and not node.level:
                for alias in node.names:
                    path = node.module if alias.name == "*" else f"{node.module}.{alias.name}"
                    bound[alias.asname or alias.name] = path
                    reached.append((node.lineno, path))
        for node in nodes:
            if isinstance(node, ast.Attribute):
                if _private(node.attr):
                    problems.append(f"private attribute: {file.name}:{node.lineno}: .{node.attr}")
                links, at = [node.attr], node.value
                while isinstance(at, ast.Attribute):
                    links.append(at.attr)
                    at = at.value
                if isinstance(at, ast.Name) and at.id in bound:
                    reached.append((node.lineno, ".".join([bound[at.id], *reversed(links)])))
            elif isinstance(node, ast.Call):
                called = getattr(node.func, "attr", getattr(node.func, "id", ""))
                if called in _NAMES_AN_ATTRIBUTE:
                    given = [*node.args, *(k.value for k in node.keywords)]
                    owner = node.args[0] if node.args else None
                    if isinstance(owner, ast.Name) and owner.id in bound:
                        reached += [(node.lineno, f"{bound[owner.id]}.{a.value}") for a in node.args[1:2]
                                    if isinstance(a, ast.Constant)]
                    problems += [f"private attribute: {file.name}:{node.lineno}: {called}(..., {a.value!r})"
                                 for a in given if isinstance(a, ast.Constant) and isinstance(a.value, str)
                                 and any(map(_private, a.value.split(".")))]
            elif isinstance(node, ast.Constant) and isinstance(node.value, str) \
                    and re.fullmatch(r"nbxtensor(\.\w+)+", node.value):
                reached.append((node.lineno, node.value))
        found = {(line, inner_module(path)) for line, path in reached if path.split(".")[0] == "nbxtensor"}
        problems += [f"internal module: {file.name}:{line}: {path}" for line, path in sorted(found) if path]
    return problems


def foreign_problems(files: Iterable[Path]) -> List[str]:
    """Every line of `files` that holds `FOREIGN`, in any case: code, text, comment, or the file's own name."""
    problems = [f"foreign library: {file.name} is named after it" for file in files if FOREIGN in file.name.lower()]
    return problems + [f"foreign library: {file.name}:{number}: {line.strip()}" for file in files
                       for number, line in enumerate(file.read_text(encoding="utf-8").splitlines(), 1)
                       if FOREIGN in line.lower()]


def record_problems(infos: Sequence[Any], doors: Mapping[Door, Any], root: Path = ROOT) -> List[str]:
    """What is wrong with the records themselves, one line each, naming the door and the regime."""
    core = _core(Path(root))
    known = {f"{space}.{name}" for space, name in doors}
    problems = []
    for info in infos:
        path = core.door_path(info.namespace, info.name)
        problems += [f"{core.door_path(*d)} is no public door (declared by {path})"
                     for d in ((info.namespace, info.name), *info.aliases) if core.door_path(*d) not in known]
        if info.kind == "contract":
            continue
        if not info.dtypes:
            problems.append(f"{path} declares no dtype")
        for regime, reason in info.na_reasons.items():
            if regime not in core.REGIMES:
                problems.append(f"{path}: {regime!r} is no regime {core.REGIMES}")
            elif len(reason.strip()) < MIN_REASON:
                problems.append(f"{path}: regime {regime} is left out without a reason ({reason!r})")
        computed = 0
        for regime in core.regimes_of(info):
            for dtype in info.dtypes:
                try:
                    samples = list(info.sample_builder(regime, dtype))
                except Exception as exc:                        # noqa: BLE001 - a builder's failure is the finding
                    problems.append(f"{path}: regime {regime} ({dtype}) builds no sample: {type(exc).__name__}: {exc}")
                    continue
                if not samples:
                    problems.append(f"{path}: regime {regime} ({dtype}) has no sample and no `na_reasons`")
                for i, sample in enumerate(samples):
                    computed += isinstance(sample, core.DoorSample) and sample.expected_error is None
                    problems += [f"{path}: regime {regime} ({dtype}), sample {i}: {what}"
                                 for what in _sample_problems(core, regime, sample)]
        if not computed:
            problems.append(f"{path}: no sample computes anything")
    return problems


def _sample_problems(core, regime: str, sample: Any) -> List[str]:
    if not isinstance(sample, core.DoorSample):
        return [f"{type(sample).__name__} is no DoorSample"]
    problems = []
    if (sample.reference_fn_or_value is None) == (sample.expected_error is None):
        problems.append("either a reference or an expected error is due")
    low, high = core.REGIME_ELEMENTS[regime]
    sizes = core.elements_of(sample)
    if not sizes:
        problems.append("it passes no array: state its `elements`")
    elif not low <= (min(sizes) if regime == "vide" else max(sizes)) <= high:
        problems.append(f"{max(sizes)} elements, the regime is {low} to {high}")
    return problems


# ---- what is left --------------------------------------------------------------------------------------------------

def coverage(infos: Sequence[Any], doors: Mapping[Door, Any], root: Path = ROOT) -> Dict[str, Any]:
    """The exact counts: paths, doors, aliases, and by family what no record covers yet. An operation is four regimes, a
    contract one check; a record says which of the two its door is, `computes_tensors` says it of the others."""
    core = _core(Path(root))
    primary = {core.door_path(i.namespace, i.name): i for i in infos}
    covered = set(primary) | {core.door_path(*a) for i in infos for a in i.aliases}
    families = {name: {"entries": 0, "doors": 0, "operations": 0, "contracts": 0, "doors_registered": 0,
                       "doors_remaining": 0, "regimes_remaining": 0, "contracts_remaining": 0,
                       "aliases_remaining": 0, "remaining": []} for name in core.FAMILY_TABLES}
    for group in grouped(doors):
        paths = [core.door_path(*d) for d in group]
        recorded = next((p for p in paths if p in primary), None)
        main = recorded or paths[0]
        door = group[paths.index(main)]
        operation = (primary[recorded].kind == "tensor" if recorded else computes_tensors(door, doors[door]))
        row = families[family_of(door, doors[door])]
        row["entries"] += len(group)
        row["doors"] += 1
        row["operations" if operation else "contracts"] += 1
        missing = [p for p in paths if p not in covered and p != main]
        row["aliases_remaining"] += len(missing)
        if recorded:
            row["doors_registered"] += 1
        else:
            row["doors_remaining"] += 1
            row["regimes_remaining"] += len(core.REGIMES) if operation else 0
            row["contracts_remaining"] += 0 if operation else 1
        if missing or not recorded:
            row["remaining"].append({"namespace": door[0], "name": door[1], "registered": bool(recorded),
                                     "kind": "operation" if operation else "contract",
                                     "aliases": [list(group[paths.index(p)]) for p in missing]})
    counts = [k for k in next(iter(families.values())) if k != "remaining"]
    spaces: Dict[str, int] = {}
    for space, _ in doors:
        spaces[space] = spaces.get(space, 0) + 1
    return {"total": {k: sum(f[k] for f in families.values()) for k in counts},
            "tensor_methods": spaces["nbxtensor.Tensor"], "device_methods": spaces["nbxtensor.Device"],
            "namespaces": spaces, "families": families}


def missing_doors(report: Mapping[str, Any]) -> List[str]:
    lines = []
    for family, row in report["families"].items():
        for left in row["remaining"]:
            door = f"({left['namespace']!r}, {left['name']!r})"
            if not left["registered"]:
                lines.append(f"{door} has no record: the {family} table")
            lines += [f"({a!r}, {b!r}) is {door} and no record declares it an alias" for a, b in left["aliases"]]
    return lines


# ---- the JUnit reports ---------------------------------------------------------------------------------------------

def read_junit(files: Iterable[Path], backend: str) -> Dict[str, str]:
    """Each cell of the runner in `files` and how it ended: `passed`, or why it is no proof for `backend`. A cell found
    twice is passed when every one is."""
    cells: Dict[str, str] = {}
    for file in files:
        for case in ET.parse(file).getroot().iter("testcase"):
            name = case.get("name", "")
            if not case.get("classname", "").endswith(RUNNER) or "[" not in name:
                continue
            cell = name[name.index("[") + 1:name.rindex("]")]
            bad = next((t for t in ("failure", "error", "skipped") if case.find(t) is not None), None)
            ran = next((p.get("value") for p in case.iter("property") if p.get("name") == "backend"), None)
            outcome = bad or ("passed" if ran == backend else f"run on {ran}")
            if cells.get(cell, "passed") == "passed":
                cells[cell] = outcome
    return cells


def junit_gaps(infos: Sequence[Any], results: Mapping[str, Mapping[str, str]], root: Path = ROOT) -> List[str]:
    """For each backend of `results`, every regime, contract and alias of a record without a passed cell."""
    core = _core(Path(root))
    gaps = []
    for info in infos:
        path = core.door_path(info.namespace, info.name)
        for part, ids in core.expected_ids(info).items():
            for backend, cells in results.items():
                for cell in ids:
                    outcome = cells.get(cell, "absent")
                    if outcome != "passed":
                        gaps.append(f"{path}: {part} has no proof on {backend}: {cell} is {outcome}")
    return gaps


# ---- the command ---------------------------------------------------------------------------------------------------

def audit(root: Path = ROOT, infos: Optional[Sequence[Any]] = None, files: Optional[Sequence[Path]] = None,
          junit: Optional[Mapping[str, Sequence[Path]]] = None,
          require_complete: bool = False) -> Tuple[List[str], Dict[str, Any]]:
    """The gaps, one line each, and the counts. `infos` and `files`: the records and sources of the tree when None.
    `junit`: the reports of each backend, `{"cuda": [...], "metal": [...]}`."""
    root = Path(root)
    core = _core(root)
    junit = {k: v for k, v in (junit or {}).items() if v}
    doors = discover_all_public_doors(root)
    files = door_files(root) if files is None else list(files)
    gaps = foreign_problems(files) + import_problems(files, root) + access_problems(files, root)
    if infos is None:
        if gaps:                    # a table that fails a guard is not executed
            return gaps, {}
        infos = core.all_registered_doors()
    gaps += record_problems(infos, doors, root)
    report = coverage(infos, doors, root)
    if require_complete:
        gaps += missing_doors(report)
        gaps += [f"no JUnit report of a {b} run" for b in ("cuda", "metal") if b not in junit]
    if junit and not gaps or junit and require_complete:
        try:
            gaps += junit_gaps(infos, {b: read_junit(f, b) for b, f in junit.items()}, root)
        except Exception as exc:    # noqa: BLE001 - a record already refused above, or an unreadable report
            gaps.append(f"the JUnit reports were not compared: {type(exc).__name__}: {exc}")
    return gaps, report


def _text(report: Mapping[str, Any]) -> str:
    total = report["total"]
    lines = [f"{total['entries']} public paths, {total['doors']} doors ({total['operations']} operations, "
             f"{total['contracts']} contracts); Tensor {report['tensor_methods']}, Device {report['device_methods']}"]
    for family, row in (*report["families"].items(), ("total", total)):
        lines.append(f"{family}: {row['doors_registered']} of {row['doors']} doors recorded; left: "
                     f"{row['doors_remaining']} doors, {row['regimes_remaining']} operation regimes, "
                     f"{row['contracts_remaining']} contracts, {row['aliases_remaining']} aliases")
    return "\n".join(lines)


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--report-gaps", action="store_true", help="print the exact counts of what has no record yet")
    ap.add_argument("--json", action="store_true", help="the counts as JSON, with every door left")
    ap.add_argument("--require-complete", action="store_true", help="a door without a record is a gap")
    ap.add_argument("--junit-cuda", nargs="+", type=Path, default=[], metavar="XML")
    ap.add_argument("--junit-metal", nargs="+", type=Path, default=[], metavar="XML")
    args = ap.parse_args(argv)
    gaps, report = audit(ROOT, junit={"cuda": args.junit_cuda, "metal": args.junit_metal},
                         require_complete=args.require_complete)
    if report and (args.report_gaps or args.json):
        print(json.dumps(report, indent=1) if args.json else _text(report))
    for gap in gaps:
        print(gap, file=sys.stderr)
    print(f"public_api_test_audit: {len(gaps)} gap(s)", file=sys.stderr)
    return 1 if gaps else 0


if __name__ == "__main__":
    raise SystemExit(main())
