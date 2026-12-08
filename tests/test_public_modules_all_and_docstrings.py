"""Ratcheted CI gate: public modules declare __all__, and public symbols carry docstrings (#1959)."""
from __future__ import annotations

import ast
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / "src" / "nbxtensor"

# Explicit exclusions (Mac-owned packages/files, legacy/pending packages, and memory/ which uses the ratchet below).
_EXCLUDED_PREFIXES = ("memory/", "ops/", "dtype/", "backend/", "functional/", "nn/", "quant/")
_EXCLUDED_FILES = {"tensor.py"}

# Ratchet: remaining memory/ modules that do not yet declare __all__ (goes down to 0).
_MEMORY_MISSING_ALL_CAP = 31


def _has_all(tree: ast.Module) -> bool:
    return any(
        (isinstance(n, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "__all__" for t in n.targets))
        or (isinstance(n, ast.AnnAssign) and isinstance(n.target, ast.Name) and n.target.id == "__all__")
        for n in tree.body
    )


def _public_modules_by_glob() -> list[tuple[str, Path]]:
    out = []
    for path in sorted(ROOT.rglob("*.py")):
        rel = path.relative_to(ROOT).as_posix()
        if any(part.startswith("_") and part != "__init__.py" for part in Path(rel).parts):
            continue
        if rel in _EXCLUDED_FILES or rel.startswith(_EXCLUDED_PREFIXES):
            continue
        out.append((rel, path))
    return out


def test_public_modules_declare_all_and_docstrings():
    modules = _public_modules_by_glob()
    assert len(modules) >= 19
    for rel, path in modules:
        tree = ast.parse(path.read_text(encoding="utf-8"))
        assert _has_all(tree), f"{rel} must declare __all__"
        for node in tree.body:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) and not node.name.startswith("_"):
                assert ast.get_docstring(node), f"{rel}:{node.name} is missing a docstring"


def test_memory_modules_have_docstrings_and_all_ratchet():
    missing_all = []
    missing_doc = []
    for path in sorted((ROOT / "memory").rglob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        if not _has_all(tree):
            missing_all.append(str(path.relative_to(ROOT)))
        for node in tree.body:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) and not node.name.startswith("_"):
                if not ast.get_docstring(node):
                    missing_doc.append(f"{path.relative_to(ROOT)}:{node.name}")
    assert not missing_doc, f"memory/ public symbols missing docstrings: {missing_doc}"
    assert len(missing_all) <= _MEMORY_MISSING_ALL_CAP, (
        f"memory/ modules missing __all__ grew above ratchet ({len(missing_all)} > {_MEMORY_MISSING_ALL_CAP}): {missing_all}"
    )
