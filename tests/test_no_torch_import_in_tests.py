"""Static AST guard: no test of this library imports torch, nor skips when torch is absent.

nbxtensor runs without torch, and so does its suite: an oracle is a formula in NumPy fp64, so a test gives the same
verdict on a machine that has never installed torch. A test that needs torch does not fail there, it skips, and what it
covers is no longer run.

Six forms are refused in every `tests/**/*.py` (this file, which quotes them, aside), of `torch` and of its submodules:
  - `import torch` and `from torch import ...`
  - `pytest.importorskip("torch")`
  - `importlib.util.find_spec("torch")`
  - `__import__("torch")`
  - `importlib.import_module("torch")`
An importer is followed through its aliases (`import importlib as il`, `from pytest import importorskip as need`,
`load = importlib.import_module`), and a module name through the variable that holds it. Comments, docstrings and dtype
names such as `"torch.float32"` are not imports.
"""
from __future__ import annotations

import ast
from pathlib import Path

import pytest

TESTS_DIR = Path(__file__).resolve().parent
REPO_ROOT = TESTS_DIR.parent
SELF_REL = Path(__file__).resolve().relative_to(REPO_ROOT).as_posix()

#: importer -> the keyword its module name may be passed by
IMPORTERS = {
    "pytest.importorskip": "modname",
    "importlib.util.find_spec": "name",
    "importlib.import_module": "name",
    "importlib.__import__": "name",
    "builtins.__import__": "name",
    "__import__": "name",
}


def _is_torch(module: str) -> bool:
    return module.split(".")[0] == "torch"


class _Names:
    """What each name of a file may stand for: dotted paths of modules and functions, and strings."""

    def __init__(self, tree: ast.AST):
        self.paths: dict[str, set[str]] = {}
        self.strings: dict[str, set[str]] = {}
        assigned: list[tuple[str, ast.expr]] = []
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for a in node.names:
                    bound = a.asname or a.name.split(".")[0]
                    self.paths.setdefault(bound, set()).add(a.name if a.asname else bound)
            elif isinstance(node, ast.ImportFrom) and node.module and not node.level:
                for a in node.names:
                    self.paths.setdefault(a.asname or a.name, set()).add(f"{node.module}.{a.name}")
            elif isinstance(node, ast.Assign):
                assigned += [(t.id, node.value) for t in node.targets if isinstance(t, ast.Name)]
            elif isinstance(node, (ast.AnnAssign, ast.NamedExpr)) and node.value and isinstance(node.target, ast.Name):
                assigned.append((node.target.id, node.value))
        grown = True
        while grown:  # an alias of an alias is known one pass after the name it copies
            grown = False
            for name, value in assigned:
                for table, found in ((self.paths, self.dotted(value)), (self.strings, self.text(value))):
                    if not found <= table.get(name, set()):
                        table.setdefault(name, set()).update(found)
                        grown = True

    def dotted(self, node: ast.expr) -> set[str]:
        if isinstance(node, ast.Name):
            return self.paths.get(node.id, {node.id} if node.id == "__import__" else set())
        if isinstance(node, ast.Attribute):
            # only as deep as an importer's own path: `x = x.next` would otherwise grow a path for ever
            return {p for p in (f"{base}.{node.attr}" for base in self.dotted(node.value)) if p.count(".") <= 2}
        return set()

    def text(self, node: ast.expr) -> set[str]:
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            return {node.value}
        return self.strings.get(node.id, set()) if isinstance(node, ast.Name) else set()


def scan_torch_imports(source: str, filename: str = "<memory>") -> list[tuple[int, str]]:
    """The (line, form) of every import of torch, or search for it, in `source`."""
    tree = ast.parse(source, filename=filename)
    names = _Names(tree)
    hits: list[tuple[int, str]] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            hits += [(node.lineno, f"import {a.name}") for a in node.names if _is_torch(a.name)]
        elif isinstance(node, ast.ImportFrom) and node.module and not node.level and _is_torch(node.module):
            hits.append((node.lineno, f"from {node.module} import"))
        elif isinstance(node, ast.Call):
            for importer in sorted(names.dotted(node.func) & IMPORTERS.keys()):
                asked = [*node.args[:1], *(k.value for k in node.keywords if k.arg == IMPORTERS[importer])]
                hits += [(node.lineno, f'{importer}("{m}")') for a in asked for m in sorted(names.text(a)) if _is_torch(m)]
    return sorted(hits)


def test_no_test_imports_torch() -> None:
    offenders: list[str] = []
    for path in sorted(TESTS_DIR.rglob("*.py")):
        rel = path.relative_to(REPO_ROOT).as_posix()
        if rel != SELF_REL:
            hits = scan_torch_imports(path.read_text(encoding="utf-8"), filename=rel)
            offenders += [f"{rel}:{line}: {form}" for line, form in hits]
    assert not offenders, (
        "a test takes its reference from a NumPy fp64 formula, never from torch:\n  " + "\n  ".join(offenders)
    )


@pytest.mark.parametrize(("source", "expected"), [
    # the six forms
    ("import torch", [(1, "import torch")]),
    ("from torch import nn", [(1, "from torch import")]),
    ('import pytest\npytest.importorskip("torch")', [(2, 'pytest.importorskip("torch")')]),
    ('import importlib.util\nimportlib.util.find_spec("torch")', [(2, 'importlib.util.find_spec("torch")')]),
    ('__import__("torch")', [(1, '__import__("torch")')]),
    ('import importlib\nimportlib.import_module("torch")', [(2, 'importlib.import_module("torch")')]),
    # a submodule, another name, a list of modules
    ("import torch.nn.functional as F", [(1, "import torch.nn.functional")]),
    ("import math, torch as t", [(1, "import torch")]),
    ("from torch.nn import functional", [(1, "from torch.nn import")]),
    ('import importlib\nimportlib.import_module("torch.nn")', [(2, 'importlib.import_module("torch.nn")')]),
    # inside a function or a try
    ("def test_x():\n    import torch", [(2, "import torch")]),
    ("try:\n    import torch\nexcept ImportError:\n    torch = None", [(2, "import torch")]),
    # the importer under an alias
    ('import pytest as pt\npt.importorskip("torch")', [(2, 'pytest.importorskip("torch")')]),
    ('from pytest import importorskip as need\nneed("torch")', [(2, 'pytest.importorskip("torch")')]),
    ('import importlib.util as iu\niu.find_spec("torch")', [(2, 'importlib.util.find_spec("torch")')]),
    ('from importlib import util\nutil.find_spec("torch")', [(2, 'importlib.util.find_spec("torch")')]),
    ('from importlib.util import find_spec\nfind_spec("torch")', [(2, 'importlib.util.find_spec("torch")')]),
    ('from importlib import import_module as load\nload("torch")', [(2, 'importlib.import_module("torch")')]),
    ('import importlib as il\nload = il.import_module\nagain = load\nagain("torch")',
     [(4, 'importlib.import_module("torch")')]),
    ('import builtins\nbuiltins.__import__("torch")', [(2, 'builtins.__import__("torch")')]),
    ('load = __import__\nload("torch")', [(2, '__import__("torch")')]),
    # the module named by a keyword or a variable
    ('import pytest\npytest.importorskip(modname="torch", reason="x")', [(2, 'pytest.importorskip("torch")')]),
    ('import importlib\nM = "torch"\nimportlib.import_module(name=M)', [(3, 'importlib.import_module("torch")')]),
])
def test_the_scanner_names_each_form(source, expected) -> None:
    assert scan_torch_imports(source) == expected


@pytest.mark.parametrize("source", [
    '"""import torch; pytest.importorskip("torch")"""\n# import torch\n',
    'import sys\nassert "torch" not in sys.modules',
    'DTYPES = {"fp16": "torch.float16"}\nkind = "torch"',
    "import torchless\nfrom torchless.nn import x",
    "from .torch import reference\nfrom . import torch",
    'import pytest\npytest.importorskip("triton")\npytest.skip("torch")',
    'import re\nre.compile("torch")\nfind_spec = print\nfind_spec("torch")',
    "node = head\nwhile node:\n    node = node.next",
    "import pytest\nwhile True:\n    pytest = pytest.next",
])
def test_the_scanner_ignores_what_imports_nothing(source) -> None:
    assert scan_torch_imports(source) == []
