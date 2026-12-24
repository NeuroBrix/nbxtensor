"""The audit of nbxtensor's public face: every public function and class the library defines, and where a user meets it.

A name is public when neither it nor any part of its module path starts with an underscore (DESIGN rule 10); a Triton
kernel (`@triton.jit`) is the library's machinery, counted apart, never a public name. For each public name the audit
says:

  face      `top` (`nbxtensor.<name>`), `ns:<package>` (in the `__all__` of a public package such as
            `nbxtensor.memory`, as `torch.cuda`), or `module` (reachable only through its defining module's path)
  __all__   the defining module states the name in its `__all__` (`-` when the module has no `__all__`)
  API.md    the name is written in docs/API.md under its own module (`documented`); `example` when a code block calls it
  tested    a file under tests/ names it

Run:  PYTHONPATH=src python tools/api_audit.py [--markdown OUT] [--summary]
It imports the package and its public packages (no device is opened by an import) and reads every module's source.
"""
from __future__ import annotations

import argparse
import ast
import importlib
import inspect
import pathlib
import re
import sys
import types
from dataclasses import dataclass
from typing import Dict, Iterator, List, Optional, Set, Tuple

ROOT = pathlib.Path(__file__).resolve().parent.parent
SRC = ROOT / "src" / "nbxtensor"


@dataclass(frozen=True)
class Row:
    module: str
    name: str
    kind: str
    face: str
    in_all: str
    api: str
    tested: str


def _public_modules() -> List[Tuple[str, pathlib.Path]]:
    """(dotted name, path) of every module whose path has no private part."""
    out = []
    for p in sorted(SRC.rglob("*.py")):
        parts = p.relative_to(SRC.parent).with_suffix("").parts
        if any(x.startswith("_") and x != "__init__" for x in parts):
            continue
        dotted = ".".join(parts[:-1] if parts[-1] == "__init__" else parts)
        out.append((dotted, p))
    return out


def _is_kernel(node) -> bool:
    return any("jit" in ast.unparse(d) for d in getattr(node, "decorator_list", ()))


def _defined(tree) -> List[Tuple[str, str]]:
    """(name, kind) of the public functions and classes a module defines at its top level, kernels left out."""
    out = []
    for n in tree.body:
        if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) and not n.name.startswith("_") \
                and not _is_kernel(n):
            out.append((n.name, "class" if isinstance(n, ast.ClassDef) else "function"))
    return out


def _static_all(tree) -> Optional[List[str]]:
    """The module's literal `__all__`, None when it states none (a computed one is read at import, `_faces`)."""
    for n in tree.body:
        if isinstance(n, (ast.Assign, ast.AnnAssign)):
            targets = n.targets if isinstance(n, ast.Assign) else [n.target]
            if n.value is not None and any(getattr(t, "id", "") == "__all__" for t in targets):
                try:
                    return [x for x in ast.literal_eval(n.value) if isinstance(x, str)]
                except ValueError:
                    return None
    return None


def _faces(packages: List[str]) -> Dict[Tuple[str, str], str]:
    """(defining module, name) -> the face a user meets it by: `top`, else the first public package exporting it."""
    faces: Dict[Tuple[str, str], str] = {}
    for pkg in ["nbxtensor", *packages]:
        try:
            mod = importlib.import_module(pkg)
        except Exception as e:                              # an import that needs a device is a finding, said
            print(f"api_audit: {pkg} does not import here ({type(e).__name__}: {e})", file=sys.stderr)
            continue
        for name in getattr(mod, "__all__", ()) or ():
            try:
                obj = getattr(mod, name)
            except Exception:
                continue
            home = getattr(obj, "__module__", None)
            if home is None:
                continue
            key = (home, getattr(obj, "__name__", name))
            faces.setdefault(key, "top" if pkg == "nbxtensor" else f"ns:{pkg[len('nbxtensor.'):]}")
    return faces


def _modules_named(line: str, modules: Set[str]) -> Set[str]:
    """The library modules a line of API.md names, by dotted path (`nbxtensor.memory.pool`) or by file path; a path
    whose last parts are no module (`nbxtensor.memory.stats`) names the module that holds them."""
    out = set()
    for path in re.findall(r"nbxtensor(?:[./]\w+)*", line):
        path = path.replace("/", ".").removesuffix(".py").removesuffix(".__init__")
        while path and path not in modules:
            path = path.rpartition(".")[0]
        if path:
            out.add(path)
    return out


def _code(line: str) -> str:
    """A line of a code block without its comment, its strings emptied."""
    return re.sub(r"\"[^\"]*\"|'[^']*'", '""', line).partition("#")[0].rstrip()


def _declared(code: str, modules: Set[str]) -> Set[str]:
    """The names one line of code, outside any bracket, is an entry of: the one a `def` or a `class` declares, the ones
    it calls, assigns, annotates or lists at its left margin, and the ones it reaches through one of `modules` (by its
    path, its last part, `nt` or `F`). A parameter, a default, an annotation, a value and a method are no entry."""
    header = re.match(r"(async def|def|class)\s+(\w+)", code)
    if header:
        return {header[2]}
    if re.match(r"\s+(def|class|async def|@)|(from|import)\s", code):
        return set()
    aliases = {"nt", "F", *modules, *(m.rpartition(".")[2] for m in modules)}
    out = {name for owner, name in re.findall(r"(?<![\w.])([A-Za-z_][\w.]*)\.(\w+)", code) if owner in aliases}
    if code[:1].isspace():
        return out
    outside, depth = "", 0
    for c in code:
        depth -= c in ")]}"
        outside += c if depth <= 0 and c not in ")]}" else ""
        depth += c in "([{"
    left = re.split(r"->|:(?!:)|(?<![=!<>])=(?!=)", outside)[0]
    return out | set(re.findall(r"(?<![\w.])([A-Za-z_]\w*)(?![\w.])", left))


def _api_lines(text: Optional[str]) -> Iterator[Tuple[int, Set[str], Optional[str], int]]:
    """docs/API.md (or `text`) line by line: `(line number, the modules whose part it stands in, its code, the brackets
    open before it)`; the code is None on the line that opens a part. A part opens at a heading, at a line starting with
    a module's path between backquotes, or at a `# nbxtensor.<module>` comment inside a block; the prose is skipped."""
    text = (ROOT / "docs" / "API.md").read_text(encoding="utf-8") if text is None else text
    modules = {dotted for dotted, _ in _public_modules()}
    current: Set[str] = set()
    fenced, depth = False, 0
    for number, line in enumerate(text.splitlines(), 1):
        if line.startswith("```"):
            fenced, depth = not fenced, 0
        elif not fenced:
            if re.match(r"#+ |`nbxtensor[\w.]*`", line):
                current = _modules_named(line, modules)
                yield number, current, None, 0
        else:
            if line.startswith("# nbxtensor"):
                current = _modules_named(line, modules)
                yield number, current, None, 0
            code = _code(line)
            yield number, current, code, depth
            depth = max(0, depth + sum(c in "([{" for c in code) - sum(c in ")]}" for c in code))


def documented(text: Optional[str] = None) -> Dict[str, Set[str]]:
    """module -> the names docs/API.md documents for it: the entries (`_declared`) of the code blocks of its part, and a
    name written with its whole path in a block's code. A word of a comment, of a string or of a signature's parameters
    is no entry."""
    names: Dict[str, Set[str]] = {}
    for _, current, code, depth in _api_lines(text):
        for module in current:
            names.setdefault(module, set()).update(_declared(code, current) if code and depth == 0 else ())
        for path in re.findall(r"nbxtensor(?:\.\w+)+", code or ""):
            module, _, name = path.rpartition(".")
            names.setdefault(module, set()).add(name)
    return names


def _parameters(entry: str) -> Optional[List[str]]:
    """The parameters of a `def` entry, stars kept, the private ones (`_name`) left out: those only the tests pass. None
    when the entry writes `...` for a part of them; an entry Python cannot read raises SyntaxError."""
    if re.search(r"[(,]\s*\.\.\.\s*\)", entry):
        return None
    a = ast.parse(re.sub(r"->.*", "", entry).rstrip(": ") + ": pass").body[0].args
    names = ([("", x.arg) for x in a.posonlyargs + a.args] + ([("*", a.vararg.arg)] if a.vararg else [])
             + [("", x.arg) for x in a.kwonlyargs] + ([("**", a.kwarg.arg)] if a.kwarg else []))
    return [stars + name for stars, name in names if not name.startswith("_")]


def differing_signatures(text: Optional[str] = None) -> List[str]:
    """The functions whose entry in docs/API.md does not list the parameters the code takes, in the code's order
    (`<line>: <module>.<name>: documented (...), the code takes (...)`). A function that only forwards what it is given
    is documented by the parameters of the one it calls."""
    out: List[str] = []
    entry, start = "", 0
    for number, current, code, depth in _api_lines(text):
        if code is None:
            continue
        if depth:
            entry += f" {code.strip()}" if entry else ""
        else:
            entry, start = (code, number) if code.startswith("def ") else ("", number)
        name = re.match(r"def (\w+)\(", entry)
        if not name or sum(c in "([{" for c in entry) > sum(c in ")]}" for c in entry):
            continue
        differs = None
        for module in sorted(current):
            function = getattr(importlib.import_module(module), name[1], None)
            if not callable(function):
                continue
            try:
                said = _parameters(entry)
            except SyntaxError:
                differs = f"{start}: {module}.{name[1]}: its entry is not a signature Python reads"
                break
            stars = {inspect.Parameter.VAR_POSITIONAL: "*", inspect.Parameter.VAR_KEYWORD: "**"}
            takes = [stars.get(p.kind, "") + p.name for p in inspect.signature(function).parameters.values()
                     if not p.name.startswith("_")]
            if said is None or said == takes or takes == ["*args", "**kwargs"]:
                differs = None
                break
            differs = (f"{start}: {module}.{name[1]}: documented ({', '.join(said)}), the code takes "
                       f"({', '.join(takes)})")
        out += [differs] if differs else []
        entry = ""
    return out


def exported() -> Dict[str, List[str]]:
    """Every public module -> the names its `__all__` exports, computed ones included; the modules are imported."""
    return {dotted: list(getattr(importlib.import_module(dotted), "__all__", ())) for dotted, _ in _public_modules()}


def undocumented(text: Optional[str] = None) -> List[str]:
    """The exported names (`<module>.<name>`) docs/API.md does not document: neither under the module that exports it,
    nor under another one exporting the same object, nor under the one defining it. A module exported by a package is
    documented by a part of its own."""
    api = documented(text)
    exports = exported()
    exporters: Dict[str, List[str]] = {}
    for module, names in exports.items():
        for name in names:
            exporters.setdefault(name, []).append(module)
    out = []
    for module, names in exports.items():
        for name in names:
            obj = getattr(importlib.import_module(module), name)
            if isinstance(obj, types.ModuleType):
                if obj.__name__ not in api and name not in api.get(module, ()):
                    out.append(f"{module}.{name}")
                continue
            homes = [m for m in exporters[name] if getattr(importlib.import_module(m), name) is obj]
            homes.append(getattr(obj, "__module__", None))
            if not any(name in api.get(home, ()) for home in homes if isinstance(home, str)):
                out.append(f"{module}.{name}")
    return out


def _constants(body) -> List[str]:
    """The public names a module's own statements assign, those under an `if`, a `try` or a `with` included."""
    out: List[str] = []
    for node in body:
        targets = list(getattr(node, "targets", ())) if isinstance(node, ast.Assign) else []
        targets += [node.target] if isinstance(node, ast.AnnAssign) else []
        while targets:
            target, *targets = targets
            if isinstance(target, (ast.Tuple, ast.List)):
                targets = [*target.elts, *targets]
            elif isinstance(target, ast.Name) and not target.id.startswith("_"):
                out.append(target.id)
        if isinstance(node, (ast.If, ast.Try, ast.With)):
            for part in ("body", "orelse", "finalbody"):
                out += _constants(getattr(node, part, ()))
            for handler in getattr(node, "handlers", ()):
                out += _constants(handler.body)
    return out


def not_exported() -> List[str]:
    """The public functions, classes and constants (`<module>.<name>`) their module defines and leaves out of its
    `__all__`: such a name is exported and documented, or written with an underscore."""
    exports = exported()
    out = []
    for dotted, path in _public_modules():
        tree = ast.parse(path.read_text(encoding="utf-8"))
        imported = {alias.asname or alias.name
                    for node in ast.walk(tree) if isinstance(node, (ast.Import, ast.ImportFrom))
                    for alias in node.names}
        names = dict.fromkeys([name for name, _ in _defined(tree)]
                              + [name for name in _constants(tree.body) if name not in imported])
        out += [f"{dotted}.{name}" for name in names if name not in exports[dotted]]
    return out


def _api_called() -> Set[str]:
    """The names called inside the fenced code blocks of API.md."""
    text = (ROOT / "docs" / "API.md").read_text(encoding="utf-8")
    called = set()
    for block in re.findall(r"```[a-z]*\n(.*?)```", text, flags=re.S):
        called |= set(re.findall(r"([A-Za-z_][A-Za-z0-9_]*)\s*\(", block))
    return called


def _test_words() -> set:
    words = set()
    for p in (ROOT / "tests").rglob("*.py"):
        words |= set(re.findall(r"[A-Za-z_][A-Za-z0-9_]*", p.read_text(errors="replace")))
    return words


def audit() -> Tuple[List[Row], int]:
    mods = _public_modules()
    packages = sorted({d for d, p in mods if p.name == "__init__.py" and d != "nbxtensor"})
    faces = _faces(packages)
    api, api_called = documented(), _api_called()
    absent = set(undocumented())
    tests = _test_words()
    rows, kernels = [], 0
    for dotted, path in mods:
        tree = ast.parse(path.read_text())
        kernels += sum(1 for n in tree.body if isinstance(n, ast.FunctionDef) and _is_kernel(n))
        declared = _static_all(tree)
        for name, kind in _defined(tree):
            face = faces.get((dotted, name), "module")
            in_all = "-" if declared is None else ("yes" if name in declared else "no")
            written = name in api.get(dotted, ()) or (in_all == "yes" and f"{dotted}.{name}" not in absent)
            api_md = ("example" if name in api_called else "yes") if written else "no"
            rows.append(Row(dotted, name, kind, face, in_all, api_md, "yes" if name in tests else "no"))
    return rows, kernels


def summary(rows: List[Row], kernels: int) -> str:
    from collections import Counter
    n = len(rows)
    face = Counter(r.face.split(":")[0] for r in rows)
    lines = [f"public names: {n} ({sum(r.kind == 'class' for r in rows)} classes), Triton kernels apart: {kernels}",
             "face: " + ", ".join(f"{k} {v}" for k, v in sorted(face.items())),
             f"in their module's __all__: {sum(r.in_all == 'yes' for r in rows)}; module states no __all__: "
             f"{sum(r.in_all == '-' for r in rows)}; left out of a stated __all__: {sum(r.in_all == 'no' for r in rows)}",
             f"API.md: with an example {sum(r.api == 'example' for r in rows)}, named only "
             f"{sum(r.api == 'yes' for r in rows)}, absent {sum(r.api == 'no' for r in rows)}",
             f"named by a test: {sum(r.tested == 'yes' for r in rows)}, by none: {sum(r.tested == 'no' for r in rows)}"]
    return "\n".join(lines)


def markdown(rows: List[Row], kernels: int) -> str:
    out = ["# nbxtensor public face audit (tools/api_audit.py)", "", "```", summary(rows, kernels), "```", "",
           "| module | name | kind | face | in __all__ | API.md | tested |", "|---|---|---|---|---|---|---|"]
    out += [f"| `{r.module}` | `{r.name}` | {r.kind} | {r.face} | {r.in_all} | {r.api} | {r.tested} |" for r in rows]
    return "\n".join(out) + "\n"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=(__doc__ or "").split("\n")[0])
    ap.add_argument("--markdown", help="write the full table here")
    ap.add_argument("--summary", action="store_true", help="print the counts")
    a = ap.parse_args(argv)
    rows, kernels = audit()
    if a.markdown:
        pathlib.Path(a.markdown).write_text(markdown(rows, kernels))
    if a.summary or not a.markdown:
        print(summary(rows, kernels))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
