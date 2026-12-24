"""Contract helper: every use an application's source makes of `nbxtensor` goes through a public door.

A use is a name imported (`from nbxtensor.a import x`), a name read, written or patched on an imported module
(`nbxtensor.a.x`, `nt.x`, `setattr(nt, "x", ...)`, and the same through a name assigned from a module, `m = nt.a`), or
a path in a string (`import_module("nbxtensor.a")`, `"nbxtensor.a.x"`), which must lead to something.
Its door is the module's `__all__`, or a public submodule's own name. A part that starts with one underscore
(`nbxtensor._impl`, `launcher._x`) is the library's inside, refused wherever it is written. That every name of an
`__all__` is documented is the library's own test (`tests/test_every_exported_name_is_documented.py`)."""
from __future__ import annotations

import ast
import importlib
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


class _Module(NamedTuple):
    """A library module a name of the application is bound to: the path it was written by, and the module."""
    path: str
    module: types.ModuleType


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

    def scope(self, node: ast.AST, outer: Dict[str, Optional[_Module]]) -> None:
        """Check the uses of one scope (a file, a class, a function, a comprehension), then of the scopes inside it."""
        body = list(_own_nodes(node))
        bound: Dict[str, Optional[_Module]] = {}
        if isinstance(node, _FUNCTIONS):
            a = node.args
            bound.update((x.arg, None) for x in (*a.posonlyargs, *a.args, *a.kwonlyargs, a.vararg, a.kwarg) if x)
        for n in body:
            if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store):
                bound.setdefault(n.id, None)
            elif isinstance(n, ast.Import):
                self._bind_import(n, bound)
            elif isinstance(n, ast.ImportFrom) and not n.level and _in_library(n.module or ""):
                self._bind_from(n, bound)
        self._bind_assigned(body, outer, bound)
        seen = {**outer, **bound}
        read = set()                                                          # inner links of a chain already followed
        for n in body:
            if isinstance(n, ast.Attribute) and id(n) not in read:
                self._chain(n, seen, read)
            elif isinstance(n, ast.Call):
                self._named_by_string(n, seen)
            elif isinstance(n, ast.Constant) and isinstance(n.value, str) and _library_path(n.value):
                self.text(n.lineno, n.value)
        for n in body:
            if isinstance(n, (*_FUNCTIONS, *_COMPREHENSIONS, ast.ClassDef)):
                self.scope(n, outer if isinstance(node, ast.ClassDef) else seen)

    def _bind_import(self, node: ast.Import, bound: Dict[str, Optional[_Module]]) -> None:
        """`import nbxtensor.a.b [as x]`: `x` is the module, or `nbxtensor` the package without it."""
        for alias in node.names:
            if _in_library(alias.name):
                module = self.path(node.lineno, alias.name)
                bound[alias.asname or "nbxtensor"] = module if alias.asname else self.path(node.lineno, "nbxtensor")
            else:
                bound.setdefault(alias.asname or alias.name.partition(".")[0], None)

    def _bind_from(self, node: ast.ImportFrom, bound: Dict[str, Optional[_Module]]) -> None:
        """`from nbxtensor.a import x [as y]`: `y` is a use of the module, and may be a module itself."""
        owner = self.path(node.lineno, node.module)
        for alias in node.names if owner else ():
            if alias.name != "*":
                bound[alias.asname or alias.name] = self.member(node.lineno, owner, alias.name)

    def _bind_assigned(self, body: List[ast.AST], outer, bound: Dict[str, Optional[_Module]]) -> None:
        """`m = nt.a`, `m: T = nt.a`, `(m := nt.a)`, `m, n = nt.a, nt.b`: `m` is the module, and an alias of it too."""
        pairs = []
        for n in body:
            targets = n.targets if isinstance(n, ast.Assign) else [getattr(n, "target", None)]
            for target in targets if isinstance(n, (ast.Assign, ast.AnnAssign, ast.NamedExpr)) else ():
                if isinstance(target, ast.Tuple) and isinstance(n.value, ast.Tuple):
                    pairs += zip(target.elts, n.value.elts)
                else:
                    pairs.append((target, n.value))
        pairs = [(target.id, value) for target, value in pairs if isinstance(target, ast.Name)]
        for _ in pairs:                                                         # an alias of an alias, in any order
            held = {name: module for name, value in pairs if (module := self._module(value, {**outer, **bound}))}
            if all(bound.get(name) == module for name, module in held.items()):
                break
            bound.update(held)

    def _module(self, node: Optional[ast.AST], seen) -> Optional[_Module]:
        """The library module an expression `x.a.b` is, None when it is none; its uses are filed by `_chain`."""
        at, names = self._links(node, seen)
        for link in names:
            value = getattr(at.module, link, None) if at else None
            at = _Module(f"{at.path}.{link}", value) if isinstance(value, types.ModuleType) else None
        return at

    def _links(self, node: ast.AST, seen, read=None) -> Tuple[Optional[_Module], List[str]]:
        """The library module a chain `x.a.b` starts from (None when `x` is none), and its attributes in order."""
        names: List[str] = []
        while isinstance(node, ast.Attribute):
            names.insert(0, node.attr)
            node = node.value
            if read is not None:
                read.add(id(node))
        if isinstance(node, ast.Call) and _called(node) == "import_module" and node.args:
            path = getattr(node.args[0], "value", None)                         # the string itself is filed by `text`
            module = _import(path) if isinstance(path, str) and _in_library(path) else None
            return (_Module(path, module) if module else None), names
        return (seen.get(node.id) if isinstance(node, ast.Name) else None), names

    def _chain(self, node: ast.Attribute, seen, read) -> None:
        """Check `x.a.b.c`: each link while the object is a library module, then no private name on what it holds."""
        at, names = self._links(node, seen, read)
        if at is None:
            return
        while names and at is not None:
            owner, name = at, names.pop(0)
            at = self.member(node.lineno, owner, name)
            if _private(name):
                return
        for name in filter(_private, names):
            self._wrong("private", node.lineno, owner.path, name)

    def _named_by_string(self, node: ast.Call, seen) -> None:
        """Check `setattr(module, "name", ...)` and its like, `monkeypatch.setattr` and `patch.object` included."""
        called = _called(node)
        if called not in _BY_STRING or len(node.args) < 2:
            return
        name = node.args[1]
        if not (isinstance(name, ast.Constant) and isinstance(name.value, str)):
            return
        at = self._module(node.args[0], seen)
        if at is not None:
            probe = called == "hasattr" or (called == "getattr" and len(node.args) > 2)
            self.member(node.lineno, at, name.value, probe=probe)


def _called(node: ast.Call) -> str:
    """The last name of what a call calls: `import_module` of `importlib.import_module(...)`."""
    return getattr(node.func, "attr", getattr(node.func, "id", ""))


def _in_library(path: str) -> bool:
    """Whether a module path is the library's."""
    return path == "nbxtensor" or path.startswith("nbxtensor.")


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
    (`missing_doc`) or inside the library (`private`); `ok` when there is none of them."""
    root = Path(engine_src_root)
    found: Dict[str, list] = {"missing_all": [], "missing_attr": [], "missing_doc": [], "private": []}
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
