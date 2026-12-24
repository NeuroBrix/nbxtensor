"""Contract helper: every use an application's source makes of `nbxtensor` goes through a public door.

A use is a name imported (`from nbxtensor.a import x`), a name read, written or patched on an imported module
(`nbxtensor.a.x`, `nt.x`, `setattr(nt, "x", ...)`, and the same through a name assigned from a module: `m = nt.a`,
`m = nt.a if c else nt.b`, `for m in (nt.a, nt.b)`, `self.m = nt.a`), every name of `from nbxtensor.a import *`, or a
path in a string, whole or in pieces (`"nbxtensor.a.x"`, `"nbxtensor.a" + ".x"`, `p += ".x"` after `p = "nbxtensor.a"`,
`import_module(".x", "nbxtensor.a")`), which must lead to something.
Its door is the module's `__all__`, or a public submodule's own name. A part that starts with one underscore
(`nbxtensor._impl`, `launcher._x`) is the library's inside, refused wherever it is written. That every name of an
`__all__` is documented is the library's own test (`tests/test_every_exported_name_is_documented.py`).

A name or a path only a run can tell (`getattr(nt, name)`, `f"nbxtensor.{name}"`, `"nbxtensor.{0!s}".format(name)`,
`"nbxtensor.a%d" % n`) is refused as `unresolved`. A string that ends as a file name does
(`f"nbxtensor.{name}.log"`) and names nothing private is a file's, unless `import_module` or `resolve_name` takes it.

Not followed, so not refused either:
- a module handed to a function or returned by one, `__import__` included, or put in a container and read back later;
- a module read from another object than `self` or `cls`, another file's name included; `self.m` when only a class of
  another file, or a class that inherits from this one, sets it;
- a module imported by a path a variable holds: the path is still checked where its strings are written;
- a relative path whose package is not written as a string (`import_module("._impl", nt.__name__)`);
- `p += ".x"` when the string `p` holds is not told by the statements before it: `p` comes from another scope, or was
  last set inside a branch, a loop, a `with` or a `try` that has ended;
- a path whose first piece is not `nbxtensor` itself (`"{}._impl".format("nbxtensor")`), or that another sign than a dot
  cuts (`"nbxtensor.a:x"`)."""
from __future__ import annotations

import ast
import importlib
import importlib.util
import inspect
import json
import re
import sys
import types
from pathlib import Path
from typing import Dict, Iterator, List, NamedTuple, Optional, Tuple

_NAMEDTUPLE = {"_asdict", "_field_defaults", "_fields", "_make", "_replace"}    # a named tuple's documented names
_BY_STRING = {"getattr", "setattr", "delattr", "hasattr", "object"}             # f(module, "name", ...)
_FUNCTIONS = (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)
_COMPREHENSIONS = (ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)
_LITERALS = (ast.Tuple, ast.List, ast.Set)
_SELF = ("self", "cls")
_BY_PATH = {"import_module", "resolve_name"}                                    # f("nbxtensor.a"), f(".a", "nbxtensor")
_FILES = {"bin", "csv", "gz", "html", "json", "jsonl", "lock", "log", "md", "npy", "npz", "out", "pid", "png", "py",
          "so", "tar", "tmp", "toml", "tsv", "txt", "whl", "yaml", "yml", "zip", "zst"}         # how a file name ends
# In a template, a piece `%` or `format` fills: `%s`, `%(name)03d`, `{}`, `{0!s}`, `{name:>{width}}`.
_FILLED = re.compile(r"%(?:\(\w*\))?[-#0 +]*[\d*]*(?:\.[\d*]+)?[a-zA-Z]|\{(?:[^{}]|\{[^{}]*\})*\}")
_HOLE = "\0"                                                       # in a string, a piece the source does not give


class _Module(NamedTuple):
    """A library module a name of the application is bound to: the path it was written by, and the module."""
    path: str
    module: types.ModuleType


# By name (`m`, `self.m`), the library modules it may be: none for another object.
Names = Dict[str, Tuple[_Module, ...]]


def _private(name: str) -> bool:
    """Whether a name is written with one underscore: neither `__version__` nor a named tuple's `_replace`."""
    return name.startswith("_") and not (name.startswith("__") and name.endswith("__")) and name not in _NAMEDTUPLE


def _import(path: str) -> Optional[types.ModuleType]:
    """The library module at `path`, None when there is none."""
    try:
        return importlib.import_module(path)
    except ImportError:
        return None


class _File:
    """The uses of the library one source file makes, each checked once and filed under what is wrong with it."""

    def __init__(self, rel: str, found: Dict[str, list]):
        self.rel, self.found, self.checked = rel, found, 0
        self.attributes: Names = {}                                             # `self.x = <module>`, as met
        self.classes: Dict[str, Names] = {}                                     # by class, the `self.x` it hands down

    def _wrong(self, kind: str, line: int, *what: str) -> None:
        self.found[kind].append((self.rel, line, *what))

    def member(self, line: int, owner: _Module, name: str, probe: bool = False) -> Optional[_Module]:
        """Check `name` as a use of `owner`; the module it names when it names a library module. A `probe` (`hasattr`)
        may ask for a name the library does not have."""
        self.checked += 1
        if _private(name):
            return self._wrong("private", line, owner.path, name)
        if name.startswith("__"):
            return None
        path = f"{owner.path}.{name}"
        try:
            value = getattr(owner.module, name)
        except Exception as exc:
            value = _import(f"{owner.module.__name__}.{name}")
            if value is None:
                return None if probe else self._wrong("missing_attr", line, owner.path, name, repr(exc))
        submodule = isinstance(value, types.ModuleType) and value.__name__ == f"{owner.module.__name__}.{name}"
        if name not in getattr(owner.module, "__all__", ()) and not submodule:
            return self._wrong("missing_all", line, owner.path, name)
        if isinstance(value, types.ModuleType):
            return _Module(path, value)
        if not inspect.getdoc(value):
            self._wrong("missing_doc", line, owner.path, name)
        return None

    def path(self, line: int, path: str) -> Optional[_Module]:
        """Check a module written by its whole path, and return it."""
        inside = next((part for part in path.split(".") if _private(part)), None)
        if inside is not None:
            self.checked += 1
            return self._wrong("private", line, path, inside)
        module = _import(path)
        if module is None:
            self.checked += 1
            return self._wrong("missing_attr", line, path, "", "no such module")
        return _Module(path, module)

    def text(self, line: int, path: str) -> None:
        """Check a path written in a string: a module, or a name of one and what that name holds."""
        parts = path.split(".")
        held = next(n for n in range(len(parts), 0, -1) if n == 1 or _import(".".join(parts[:n])))
        owner = None if held < len(parts) and any(map(_private, parts)) else self.path(line, ".".join(parts[:held]))
        if owner is None:
            self.path(line, path)
        elif held < len(parts):
            self.member(line, owner, parts[held])

    def scope(self, node: ast.AST, outer: Names) -> None:
        """Check the uses of one scope (a file, a class, a function, a comprehension), then of the scopes inside it."""
        body = list(_own_nodes(node))
        bound: Names = {}
        if isinstance(node, _FUNCTIONS):
            a = node.args
            bound.update((x.arg, ()) for x in (*a.posonlyargs, *a.args, *a.kwonlyargs, a.vararg, a.kwarg) if x)
        for n in body:
            if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store):
                bound.setdefault(n.id, ())
            elif isinstance(n, ast.Import):
                self._bind_import(n, bound)
            elif isinstance(n, ast.ImportFrom) and not n.level and _in_library(n.module or ""):
                self._bind_from(n, bound)
        self._bind_assigned(body, outer, bound)
        self.attributes.update({name: held for name, held in bound.items() if "." in name and held})
        seen = {**outer, **bound}
        read = set()                                     # inner links of a chain, pieces of a string: already followed
        for n in body:
            if isinstance(n, ast.Attribute) and id(n) not in read:
                self._chain(n, seen, read)
            elif isinstance(n, ast.Call):
                self._named_by_string(n, seen)
                self._imported_by_path(n, read)
            if id(n) not in read:
                self._string(n, read)
        if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            self._added_to(node.body, {})
        inside = [n for n in body if isinstance(n, (*_FUNCTIONS, *_COMPREHENSIONS, ast.ClassDef))]
        if isinstance(node, ast.ClassDef):
            handed: Names = {}
            for base in node.bases:
                for name, modules in self.classes.get(_name(base), {}).items():
                    handed[name] = _union(handed.get(name, ()), modules)
            handed.update(self._held_by_self(inside, {**outer, **handed}, bound))
            self.classes[node.name] = handed
            seen = {**outer, **handed}
        for n in inside:
            self.scope(n, seen)

    def _held_by_self(self, methods: List[ast.AST], outer: Names, bound: Names) -> Names:
        """`self.x` and `cls.x` of a class, by what its body and any of its methods assign to them."""
        held = {f"{me}.{name}": modules for me in _SELF for name, modules in bound.items()}
        while True:                                                             # a method may read what another assigns
            trial = _File(self.rel, {kind: [] for kind in self.found})
            for n in methods:
                trial.scope(n, {**outer, **held})
            more = {name: _union(held.get(name, ()), modules) for name, modules in trial.attributes.items()
                    if name.partition(".")[0] in _SELF}
            if all(held.get(name) == modules for name, modules in more.items()):
                return held
            held.update(more)

    def _bind_import(self, node: ast.Import, bound: Names) -> None:
        """`import nbxtensor.a.b [as x]`: `x` is the module, or `nbxtensor` the package without it."""
        for alias in node.names:
            if _in_library(alias.name):
                module = self.path(node.lineno, alias.name)
                module = module if alias.asname else self.path(node.lineno, "nbxtensor")
                bound[alias.asname or "nbxtensor"] = (module,) if module else ()
            else:
                bound.setdefault(alias.asname or alias.name.partition(".")[0], ())

    def _bind_from(self, node: ast.ImportFrom, bound: Names) -> None:
        """`from nbxtensor.a import x [as y]`: `y` is a use of the module, and may be a module itself; `*` is a use of
        every name of its `__all__`."""
        owner = self.path(node.lineno, node.module)
        for alias in node.names if owner else ():
            star = alias.name == "*"
            if star and not hasattr(owner.module, "__all__"):
                self.checked += 1
                self._wrong("missing_all", node.lineno, owner.path, "*")
            for name in getattr(owner.module, "__all__", ()) if star else (alias.name,):
                module = self.member(node.lineno, owner, name)
                bound[alias.asname or name] = (module,) if module else ()

    def _bind_assigned(self, body: List[ast.AST], outer: Names, bound: Names) -> None:
        """`m = nt.a`, `m: T = nt.a`, `(m := nt.a)`, `m, n = nt.a, nt.b`, `self.m = nt.a`, `for m in (nt.a, nt.b)`:
        `m` is the module, or one of them, and an alias of it too."""
        pairs = []
        for n in body:
            if isinstance(n, ast.Assign):
                pairs += [pair for target in n.targets for pair in _paired(target, n.value)]
            elif isinstance(n, (ast.AnnAssign, ast.NamedExpr)):
                pairs += _paired(n.target, n.value)
            elif isinstance(n, (ast.For, ast.AsyncFor, ast.comprehension)) and isinstance(n.iter, _LITERALS):
                pairs += [pair for value in n.iter.elts for pair in _paired(n.target, value)]
        pairs = [(_name(target), value) for target, value in pairs if _name(target)]
        for _ in pairs:                                                         # an alias of an alias, in any order
            seen, held = {**outer, **bound}, {}
            for name, value in pairs:
                held[name] = _union(held.get(name, ()), self._modules(value, seen))
            held = {name: modules for name, modules in held.items() if modules}
            if all(bound.get(name) == modules for name, modules in held.items()):
                break
            bound.update(held)

    def _modules(self, node: Optional[ast.AST], seen: Names) -> Tuple[_Module, ...]:
        """The library modules an expression `x.a.b` may be, none when it is none; its uses are filed by `_chain`."""
        held, names = self._links(node, seen)
        for link in names:
            values = [(f"{at.path}.{link}", getattr(at.module, link, None)) for at in held]
            held = tuple(_Module(path, value) for path, value in values if isinstance(value, types.ModuleType))
        return held

    def _links(self, node: ast.AST, seen: Names, read=None) -> Tuple[Tuple[_Module, ...], List[str]]:
        """The library modules a chain `x.a.b` may start from (none when `x` is none), and its attributes in order."""
        names: List[str] = []
        while isinstance(node, ast.Attribute) and _name(node) not in seen:
            names.insert(0, node.attr)
            node = node.value
            if read is not None and isinstance(node, ast.Attribute):
                read.add(id(node))
        if isinstance(node, ast.IfExp):
            return _union(self._modules(node.body, seen), self._modules(node.orelse, seen)), names
        if isinstance(node, ast.BoolOp):
            return _union(*(self._modules(value, seen) for value in node.values)), names
        if isinstance(node, ast.NamedExpr):
            return self._modules(node.value, seen), names
        if isinstance(node, ast.Call):
            path = _taken_path(node)                                        # filed by `_imported_by_path`
            module = _import(path) if _in_library(path) and _HOLE not in path else None
            return ((_Module(path, module),) if module else ()), names
        return seen.get(_name(node), ()), names

    def _chain(self, node: ast.Attribute, seen: Names, read) -> None:
        """Check `x.a.b.c`: each link while the object is a library module, then no private name on what it holds."""
        held, names = self._links(node, seen, read)
        for at in held:
            rest = list(names)
            owner = at
            while rest and at is not None:
                owner, name = at, rest.pop(0)
                at = self.member(node.lineno, owner, name)
                if _private(name):
                    rest = []
            for name in filter(_private, rest):
                self._wrong("private", node.lineno, owner.path, name)

    def _string(self, node: ast.AST, read) -> None:
        """Check a string that is a path of the library: written whole, or in pieces that make one. A path with a piece
        only a run can tell is refused as `unresolved`."""
        text = _written(node)
        if text is None:
            return
        path = _FILLED.sub(_HOLE, text)
        ours = _may_be_ours(path)
        for piece in _pieces(node):
            if ours or isinstance(node, ast.JoinedStr) or not isinstance(piece, ast.Constant):
                read.add(id(piece))
        if ours and not _file_name(path):
            self._written_path(node.lineno, path)

    def _written_path(self, line: int, path: str) -> None:
        """Check a path of the library a string gives, `_HOLE` for what only a run can tell."""
        if _HOLE in path:
            self.checked += 1
            self._wrong("unresolved", line, path.replace(_HOLE, "{}"), "")
        elif _library_path(path):
            self.text(line, path)

    def _imported_by_path(self, node: ast.Call, read) -> None:
        """Check the path `import_module` and `resolve_name` take, a relative one from its package."""
        path = _taken_path(node)
        if _may_be_ours(path):
            read.update(id(n) for n in ast.walk(_argument(node, 0, "name")))
            self._written_path(node.lineno, path)

    def _added_to(self, statements: List[ast.stmt], strings: Dict[str, str]) -> None:
        """Check the paths `p += ".x"` makes of the string `p` holds there (`strings`, by name), statement by statement:
        a block inside starts from what is held before it, and what it sets is not told after it."""
        for n in statements:
            if isinstance(n, (*_FUNCTIONS, ast.ClassDef)):
                strings.pop(n.name, None)
                continue
            added = isinstance(n, ast.AugAssign) and isinstance(n.op, ast.Add) and strings.get(_name(n.target))
            for block in [getattr(n, name, []) for name in ("body", "orelse", "finalbody")] + [
                    part.body for part in (*getattr(n, "handlers", ()), *getattr(n, "cases", ()))]:
                self._added_to(block, dict(strings))
            for stored in ast.walk(n):
                if isinstance(getattr(stored, "ctx", None), (ast.Store, ast.Del)):
                    strings.pop(_name(stored), None)
            if isinstance(n, (ast.Assign, ast.AnnAssign)):
                targets = n.targets if isinstance(n, ast.Assign) else [n.target]
                text = _written(n.value) if n.value else None
                strings.update({_name(target): text for target in targets if text is not None and _name(target)})
            elif added:
                text = added + (_written(n.value) or _HOLE)
                strings[_name(n.target)] = text
                path = _FILLED.sub(_HOLE, text)
                if _may_be_ours(path) and not _file_name(path):
                    self._written_path(n.lineno, path)

    def _named_by_string(self, node: ast.Call, seen) -> None:
        """Check `setattr(module, "name", ...)` and its like, `monkeypatch.setattr` and `patch.object` included."""
        called = _called(node)
        if called not in _BY_STRING or len(node.args) < 2:
            return
        name = _written(node.args[1])
        if name is None or _HOLE in name:
            for at in self._modules(node.args[0], seen):
                self.checked += 1
                self._wrong("unresolved", node.lineno, at.path, ast.unparse(node.args[1]))
            return
        probe = called == "hasattr" or (called == "getattr" and len(node.args) > 2)
        for at in self._modules(node.args[0], seen):
            self.member(node.lineno, at, name, probe=probe)


def _called(node: ast.Call) -> str:
    """The last name of what a call calls: `import_module` of `importlib.import_module(...)`."""
    return getattr(node.func, "attr", getattr(node.func, "id", ""))


def _argument(node: ast.Call, at: int, name: str) -> Optional[ast.AST]:
    """The argument of a call given `at` a position or by `name`."""
    named = {k.arg: k.value for k in node.keywords}
    return node.args[at] if len(node.args) > at else named.get(name)


def _taken_path(node: ast.Call) -> str:
    """The module path `import_module` or `resolve_name` takes, a relative one joined to its package, `_HOLE` for what
    only a run can tell; empty for another call and for a path nothing written says to be the library's."""
    if _called(node) not in _BY_PATH:
        return ""
    name, package = (_written(_argument(node, at, by)) for at, by in enumerate(("name", "package")))
    if name is not None and not name.startswith("."):
        return _FILLED.sub(_HOLE, name)
    if package is None or _argument(node, 0, "name") is None:
        return ""
    path = f"{package}{name or _HOLE}"
    if name is not None:
        try:
            path = importlib.util.resolve_name(name, package)
        except ImportError:                                                 # above the package: no such module
            pass
    return _FILLED.sub(_HOLE, path)


def _union(*held: Tuple[_Module, ...]) -> Tuple[_Module, ...]:
    """The modules of several expressions, each once."""
    return tuple(dict.fromkeys(module for modules in held for module in modules))


def _name(node: Optional[ast.AST]) -> str:
    """What `m` or `self.m` is bound under, empty for any other expression."""
    if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name) and node.value.id in _SELF:
        return f"{node.value.id}.{node.attr}"
    return node.id if isinstance(node, ast.Name) else ""


def _paired(target: ast.AST, value: Optional[ast.AST]) -> List[Tuple[ast.AST, Optional[ast.AST]]]:
    """Each target of an assignment with its own value: `m, n = a, b` is two of them."""
    if isinstance(target, (ast.Tuple, ast.List)) and isinstance(value, (ast.Tuple, ast.List)):
        return [pair for one, its in zip(target.elts, value.elts) for pair in _paired(one, its)]
    return [(target, value)]


def _pieces(node: ast.AST) -> List[ast.AST]:
    """What a string is put together from: an f-string, `a + b`, `".".join((a, b))`; nothing for any other node."""
    if isinstance(node, ast.JoinedStr):
        return node.values
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
        return [node.left, node.right]
    if isinstance(node, ast.Call) and _called(node) == "join" and len(node.args) == 1:
        return node.args[0].elts if isinstance(node.args[0], (ast.Tuple, ast.List)) else []
    return []


def _written(node: ast.AST) -> Optional[str]:
    """The string an expression writes, `_HOLE` for each piece the source does not give; None when it writes none."""
    if isinstance(node, ast.Constant):
        return node.value if isinstance(node.value, str) else None
    if isinstance(node, ast.FormattedValue):
        return _written(node.value)
    pieces = [_written(piece) for piece in _pieces(node)]
    if all(piece is None for piece in pieces):
        return None
    between = _written(node.func.value) if isinstance(node, ast.Call) else ""
    return (_HOLE if between is None else between).join(_HOLE if piece is None else piece for piece in pieces)


def _in_library(path: str) -> bool:
    """Whether a module path is the library's."""
    return path == "nbxtensor" or path.startswith("nbxtensor.")


def _may_be_ours(path: str) -> bool:
    """Whether a string, `_HOLE` for each piece only a run can tell, may be a path of the library."""
    return re.fullmatch(rf"nbxtensor(?:[.{_HOLE}][.\w{_HOLE}]*)?", path) is not None


def _file_name(path: str) -> bool:
    """Whether a string names a file rather than a use of the library: a file's ending, nothing private."""
    parts = path.split(".")
    return parts[-1] in _FILES and not any(map(_private, parts)) and (_HOLE in path or not _leads(path))


def _leads(path: str) -> bool:
    """Whether a dotted path leads to a module or to a name of one."""
    holder, _, name = path.rpartition(".")
    return _import(path) is not None or hasattr(_import(holder), name)


def _library_path(text: str) -> bool:
    """Whether a whole string is a dotted path of the library."""
    return re.fullmatch(r"nbxtensor(\.\w+)+", text) is not None


def _own_nodes(scope: ast.AST) -> Iterator[ast.AST]:
    """The nodes a scope evaluates itself: a scope inside it is given, not entered, but for what is evaluated outside
    it (decorators, defaults, annotations, bases)."""
    inner = (*_FUNCTIONS, *_COMPREHENSIONS, ast.ClassDef)
    if isinstance(scope, ast.Lambda):
        todo = [scope.body]
    elif isinstance(scope, _COMPREHENSIONS):
        todo = list(ast.iter_child_nodes(scope))
    else:
        todo = list(scope.body)
    while todo:
        node = todo.pop(0)
        yield node
        if isinstance(node, inner):
            if isinstance(node, _FUNCTIONS):
                a = node.args
                taken = (*a.posonlyargs, *a.args, *a.kwonlyargs, a.vararg, a.kwarg)
                todo += [d for d in (*a.defaults, *a.kw_defaults, getattr(node, "returns", None)) if d]
                todo += [x.annotation for x in taken if x and x.annotation]
            if isinstance(node, ast.ClassDef):
                todo += [*node.bases, *(k.value for k in node.keywords)]
            todo += getattr(node, "decorator_list", ())
        else:
            todo += ast.iter_child_nodes(node)


def check_engine_imports(engine_src_root: str | Path) -> Dict[str, object]:
    """Check every use of `nbxtensor` in the Python files under `engine_src_root`. The report: `checked` uses, and by
    file and line the ones outside an `__all__` (`missing_all`), of no such name (`missing_attr`), without a docstring
    (`missing_doc`), inside the library (`private`) or that only a run can tell (`unresolved`); `ok` when there is none
    of them."""
    root = Path(engine_src_root)
    found: Dict[str, list] = {"missing_all": [], "missing_attr": [], "missing_doc": [], "private": [],
                              "unresolved": []}
    checked = 0
    for path in sorted(root.rglob("*.py")):
        source = path.read_text(encoding="utf-8", errors="replace")
        if "nbxtensor" not in source:
            continue
        file = _File(path.relative_to(root).as_posix(), found)
        file.scope(ast.parse(source), {})
        checked += file.checked
    return {"checked": checked, **found, "ok": not any(found.values())}


def main(argv: List[str] | None = None) -> int:
    """CLI entrypoint for engine CI: pass the engine `src/neurobrix` directory path."""
    args = sys.argv[1:] if argv is None else argv
    if len(args) != 1:
        print("usage: check_engine_imports.py <path-to-src/neurobrix>", file=sys.stderr)
        return 2
    res = check_engine_imports(args[0])
    print(json.dumps(res, indent=2))
    return 0 if res["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
