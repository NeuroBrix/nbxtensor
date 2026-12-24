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
import builtins
import functools
import importlib
import inspect
import keyword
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


@functools.lru_cache(maxsize=None)
def _at(path: str):
    """What the dotted `path` leads to exactly as written: the longest part of it that imports, then its attributes.
    None when nothing is there."""
    parts = path.split(".")
    for cut in range(len(parts), 0, -1):
        try:
            found = importlib.import_module(".".join(parts[:cut]))
        except ModuleNotFoundError:
            continue
        for name in parts[cut:]:
            found = getattr(found, name, None)
        return found
    return None


def _holders_named(line: str) -> Set[str]:
    """The modules and classes of the library a line of API.md names, by dotted path (`nbxtensor.memory.pool`,
    `nbxtensor.Tensor`) or by file path; the path of anything else (`nbxtensor.memory.stats`) names what holds it. A
    path that leads nowhere names nothing: `wrong_addresses` reports it."""
    out = set()
    for path in re.findall(r"nbxtensor(?:[./]\w+)*", line):
        path = path.replace("/", ".").removesuffix(".py").removesuffix(".__init__")
        found = _at(path)
        if found is not None:
            out.add(path if isinstance(found, (types.ModuleType, type)) else path.rpartition(".")[0])
    return out


def _code(line: str, strings: bool = False) -> str:
    """A line of a code block without its comment, its strings emptied unless `strings`."""
    code = re.match(r"""(?:"[^"]*"|'[^']*'|[^#])*""", line)[0].rstrip()
    return code if strings else re.sub(r""""[^"]*"|'[^']*'""", '""', code)


def _reached(code: str, modules: Set[str]) -> Set[Tuple[str, str]]:
    """The `(module, name)` a line of code reaches through `nt`, `F` or one of `modules`, by its path or last part."""
    owners = {"nt": "nbxtensor", "F": "nbxtensor.nn.functional"}
    owners.update({short: m for m in modules for short in (m, m.rpartition(".")[2])})
    return {(owners[owner], name) for owner, name in re.findall(r"(?<![\w.])([A-Za-z_][\w.]*)\.(\w+)", code)
            if owner in owners}


def _declared(code: str, modules: Set[str]) -> Set[str]:
    """The names one line of code, outside any bracket, is an entry of: the one a `def` or a `class` declares, the ones
    it calls, assigns, annotates or lists at its left margin, and the ones it reaches through one of `modules` (by its
    path, its last part, `nt` or `F`). A parameter, a default, an annotation, a value and a method are no entry."""
    header = re.match(r"(async def|def|class)\s+(\w+)", code)
    if header:
        return {header[2]}
    if re.match(r"\s+(def|class|async def)\b|\s*@|(from|import)\s", code):
        return set()
    out = {name for _, name in _reached(code, modules)}
    if code[:1].isspace():
        return out
    outside, depth = "", 0
    for c in code:
        depth -= c in ")]}"
        outside += c if depth <= 0 and c not in ")]}" else ""
        depth += c in "([{"
    left = re.split(r"->|:(?!:)|(?<![=!<>])=(?!=)", outside)[0]
    return out | set(re.findall(r"(?<![\w.])([A-Za-z_]\w*)(?![\w.])", left))


def _text(text: Optional[str]) -> str:
    """`text`, or docs/API.md when it is None."""
    return (ROOT / "docs" / "API.md").read_text(encoding="utf-8") if text is None else text


def _open_after(code: str, depth: int) -> int:
    """The brackets open after a line of `code` that starts with `depth` of them open."""
    return max(0, depth + sum(c in "([{" for c in code) - sum(c in ")]}" for c in code))


def _starts_entry(code: str) -> bool:
    """The line declares a function or a class at its left margin."""
    return re.match(r"(async def|def|class)\s", code) is not None


def open_brackets(text: Optional[str] = None) -> List[str]:
    """The lines of docs/API.md an open bracket hides (`<line>: ...`): the end of a code block, and a `def` or a
    `class` at the left margin, met before the bracket of a line above is closed. A string cut over two lines leaves
    one open: every entry below it would be read as a parameter, and never verified."""
    out: List[str] = []
    fenced, depth, opened = False, 0, 0
    for number, line in enumerate(_text(text).splitlines(), 1):
        code = "" if line.startswith("```") else _code(line)
        if depth and (line.startswith("```") or _starts_entry(code)):
            out.append(f"{number}: the bracket line {opened} opens is not closed")
            depth = 0
        if line.startswith("```"):
            fenced = not fenced
        elif fenced:
            before, depth = depth, _open_after(code, depth)
            opened = number if depth and not before else opened
    return out + ([f"{number}: the bracket line {opened} opens is not closed"] if depth else [])


def _api_lines(text: Optional[str], strings: bool = False) -> Iterator[Tuple[int, Set[str], Optional[str], int]]:
    """docs/API.md (or `text`) line by line: `(line number, the modules whose part it stands in, its code, the brackets
    open before it)`; the code is None on the line that opens a part. A part opens at a heading, at a line starting with
    a module's path between backquotes, or at a `# nbxtensor.<module>` comment inside a block; the prose is skipped.
    The strings of the code are emptied unless `strings`. A `def` or a `class` at the left margin is an entry whatever
    is open above it (`open_brackets` reports the bracket)."""
    current: Set[str] = set()
    fenced, depth = False, 0
    for number, line in enumerate(_text(text).splitlines(), 1):
        if line.startswith("```"):
            fenced, depth = not fenced, 0
        elif not fenced:
            if re.match(r"#+ |`nbxtensor[\w.]*`", line):
                current = _holders_named(line)
                yield number, current, None, 0
        else:
            if line.startswith("# nbxtensor"):
                current = _holders_named(line)
                yield number, current, None, 0
            code = _code(line)
            depth = 0 if _starts_entry(code) else depth
            yield number, current, _code(line, True) if strings else code, depth
            depth = _open_after(code, depth)


def _examples(text: Optional[str]) -> Set[int]:
    """The lines of the blocks that import the library: an example, whose names and values are its own."""
    out: Set[int] = set()
    block: List[int] = []
    fenced = example = False
    for number, line in enumerate(_text(text).splitlines(), 1):
        if line.startswith("```"):
            out.update(block if example else ())
            fenced, example, block = not fenced, False, []
        block.append(number)
        example = example or fenced and re.match(r"\s*(from|import) nbxtensor\b", line) is not None
    return out


def written_twice(text: Optional[str] = None) -> List[str]:
    """The `def` and `class` entries docs/API.md writes again under a module that has one already
    (`<line>: <module>.<name>: ...`): two texts for one name end up saying two things."""
    first: Dict[Tuple[str, str], int] = {}
    out: List[str] = []
    for number, current, code, _ in _api_lines(text):
        if not code or not _starts_entry(code):
            continue
        for name in sorted(_declared(code, current)):
            again = [(module, first[module, name]) for module in sorted(current) if (module, name) in first]
            out += [f"{number}: {module}.{name}: written line {line} already" for module, line in again[:1]]
            for module in current:
                first.setdefault((module, name), number)
    return out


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


def _has(holder: str, name: str) -> bool:
    """`name` is reached through the module or class at `holder`; a field a class only annotates counts."""
    found = _at(holder)
    return hasattr(found, name) or isinstance(found, type) and any(
        name in getattr(c, "__annotations__", ()) for c in found.__mro__)


def wrong_addresses(text: Optional[str] = None) -> List[str]:
    """The addresses docs/API.md writes that lead nowhere (`<line>: <address>`): a dotted path, in the prose as in the
    code, that does not import as written; an entry none of the modules its part names holds; a name an example
    imports or reaches through a module that has not got it. A block that imports the library is an example: the names
    it assigns are its own, its `def` and `class` lines are entries still. A method indented under its `class` entry is
    an address too. What stands between double quotes is a value."""
    out: List[str] = []
    examples = _examples(text)
    for number, line in enumerate(_text(text).splitlines(), 1):
        written = re.sub(r'"[^"]*"', '""', line)
        paths = re.findall(r"(?<![\w/.-])nbxtensor(?:\.\w+)+", written)
        for module, names in re.findall(r"from (nbxtensor[\w.]*) import ([\w, ]+)", written):
            paths += [f"{module}.{name.split()[0]}" for name in names.split(",") if name.strip()]
        out += [f"{number}: {path}" for path in dict.fromkeys(paths) if not _resolves(path)]
    holder = ""
    for number, current, code, depth in _api_lines(text):
        if not code or not current:
            continue
        if not depth and code[:1].strip():
            holder = (re.match(r"class (\w+)", code) or ["", ""])[1]
        method = re.match(r"\s+(?:async )?def (\w+)", code)
        classes = [f"{module}.{holder}" for module in sorted(current) if holder and _has(module, holder)]
        if method and classes and not any(_has(path, method[1]) for path in classes):
            out.append(f"{number}: {classes[0]}.{method[1]}")
        reached = _reached(code, current)
        out += [f"{number}: {holder}.{name}" for holder, name in sorted(reached) if not _has(holder, name)]
        if depth or number in examples and not _starts_entry(code):
            continue
        for name in sorted(_declared(code, current) - {name for _, name in reached}):
            if not (hasattr(builtins, name) or keyword.iskeyword(name) or any(_has(h, name) for h in current)):
                out.append(f"{number}: {' or '.join(sorted(current))}.{name}")
    return out


def _resolves(path: str) -> bool:
    """The dotted `path` leads to something as written, an attribute whose value is None included."""
    holder, _, name = path.rpartition(".")
    return _at(path) is not None or _at(holder) is not None and _has(holder, name)


#: A parameter as `differing_signatures` compares it: its name, stars kept, and its default as Python writes it.
Parameter = Tuple[str, Optional[str]]


def _taken(function) -> List[Parameter]:
    """The public parameters `function` takes, `self` and `cls` left out; a bare `*` stands before the first
    keyword-only one, and `Ellipsis` for a default nothing can write (an `object()`, a dataclass field's factory)."""
    out: List[Parameter] = []
    starred = False
    try:
        signature = inspect.signature(function)
    except ValueError:                                      # a built-in exception's own parameters
        return [("*args", None), ("**kwargs", None)]
    for p in signature.parameters.values():
        if p.name.startswith("_"):
            continue
        if p.kind is p.KEYWORD_ONLY and not starred:
            out.append(("*", None))
        starred = starred or p.kind in (p.KEYWORD_ONLY, p.VAR_POSITIONAL)
        stars = {p.VAR_POSITIONAL: "*", p.VAR_KEYWORD: "**"}.get(p.kind, "")
        marker = type(p.default) is object or repr(p.default) == "<factory>"
        out.append((stars + p.name, None if p.default is p.empty else "Ellipsis" if marker else repr(p.default)))
    return out[1:] if out[:1] in ([("self", None)], [("cls", None)]) else out


def _parameters(entry: str, function) -> Optional[List[Parameter]]:
    """The parameters of a `def` entry as `_taken` gives them, a default read in the namespace of `function`'s module.
    None when the entry writes `...` for a part of them; an entry Python cannot read raises SyntaxError."""
    if re.search(r"[(,]\s*\.\.\.\s*\)", entry):
        return None
    a = ast.parse(re.sub(r"->.*", "", entry).rstrip(": ") + ": pass").body[0].args

    code = inspect.unwrap(function)
    space = getattr(code, "__globals__", None) or vars(sys.modules[code.__module__])

    def default(node) -> Optional[str]:
        if node is None:
            return None
        written = ast.unparse(node)
        try:
            return repr(eval(written, dict(space)))
        except Exception:                                   # a word that is no value of the code differs from every one
            return written

    plain = a.posonlyargs + a.args
    said = [(x.arg, default(d)) for x, d in zip(plain, [None] * (len(plain) - len(a.defaults)) + a.defaults)]
    keywords = [(x.arg, default(d)) for x, d in zip(a.kwonlyargs, a.kw_defaults)
                if not x.arg.startswith("_")]
    said += [("*" + a.vararg.arg, None)] if a.vararg else [("*", None)] if keywords else []
    said += keywords + ([("**" + a.kwarg.arg, None)] if a.kwarg else [])
    said = said[1:] if said[:1] in ([("self", None)], [("cls", None)]) else said
    return [(name, value) for name, value in said if not name.lstrip("*").startswith("_")]


def _shown(parameters: List[Parameter]) -> str:
    """Parameters as a signature writes them."""
    return ", ".join(name if value is None else f"{name}={value}" for name, value in parameters)


def _signature(entry: str) -> Optional[Tuple[str, str]]:
    """`(name, signature)` of an entry: a `def`, a `class` with parentheses, or a function written without `def`,
    `head_values(t, nbytes=64) -> ...`, the name as the entry writes it. None for a call: one through `nt` or `F`, or
    one that is given a value."""
    header = re.match(r"\s*(?:async def|def|class) (\w+)(\(.*)", entry)
    if header:
        return header[1], f"def {header[1]}{header[2]}"
    called = re.fullmatch(r"(?!nt\.|F\.)([A-Za-z_][\w.]*)(\(.*?\))\s*(?:->.*)?", entry)
    if called:
        try:
            ast.parse(f"def _{called[2]}: pass")
        except SyntaxError:
            return None
        return called[1], f"def _{called[2]}"
    return None


def _bases(said: List[Parameter], found) -> bool:
    """What stands between the parentheses of a `class` entry is the classes it derives from, not its parameters."""
    derived = {c.__name__ for c in found.__mro__[1:]} if isinstance(found, type) else set()
    derived |= {"NamedTuple"} if hasattr(found, "_fields") else set()
    return bool(said) and all(value is None and name in derived for name, value in said)


def differing_signatures(text: Optional[str] = None) -> List[str]:
    """The functions and classes whose entry in docs/API.md does not list the parameters the code takes, in the code's
    order, with their defaults and what is taken by keyword only (`<line>: <module>.<name>: documented (...), the code
    takes (...)`). An entry written without `def` is one too, outside the examples; a method indented under its `class`
    entry is compared with that class's; a `class` entry may give the classes it derives from instead. An entry of an
    instance (`t.relu_()`), whose name no module holds, is not compared."""
    out: List[str] = []
    examples = _examples(text)
    entry, start, holder = "", 0, ""
    for number, current, code, depth in _api_lines(text, strings=True):
        if code is None:
            continue
        if depth:
            entry += f" {code.strip()}" if entry else ""
        else:
            entry, start = ("" if number in examples and not _starts_entry(code) else code, number)
            if code[:1].strip():
                header = re.match(r"class (\w+)", code)
                holder = f"{header[1]}." if header else ""
        if _open_after(entry, 0):
            continue
        written, method, entry = _signature(entry), entry[:1].isspace(), ""
        if written is None or method and not holder:
            continue
        name, signature = (holder if method else "") + written[0], written[1]
        differs = None
        for module in sorted(current):
            found = _at(name if name.startswith("nbxtensor.") else f"{module}.{name}")
            if not callable(found):
                continue
            try:
                said = _parameters(signature, found)
            except SyntaxError:
                differs = f"{start}: {module}.{name}: its entry is not a signature Python reads"
                break
            if said is None or _bases(said, found):
                differs = None
                break
            takes = _taken(found)
            if said == takes:
                differs = None
                break
            differs = f"{start}: {module}.{name}: documented ({_shown(said)}), the code takes ({_shown(takes)})"
        out += [differs] if differs else []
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
