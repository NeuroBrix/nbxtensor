"""Every public module declares `__all__`, and every public function and class it defines carries a docstring. No
package is left out: a module whose path has a part starting with an underscore is the library's inside, the rest is
public."""
from __future__ import annotations

import ast
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / "src" / "nbxtensor"


def _has_all(tree: ast.Module) -> bool:
    return any(
        (isinstance(n, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "__all__" for t in n.targets))
        or (isinstance(n, ast.AnnAssign) and isinstance(n.target, ast.Name) and n.target.id == "__all__")
        for n in tree.body
    )


def _public_modules() -> list[tuple[str, Path]]:
    found = ((path.relative_to(ROOT), path) for path in sorted(ROOT.rglob("*.py")))
    return [(rel.as_posix(), path) for rel, path in found
            if not any(part.startswith("_") and part != "__init__.py" for part in rel.parts)]


def test_public_modules_declare_all_and_docstrings():
    modules = _public_modules()
    assert {"tensor.py", "memory/__init__.py", "ops/tiling_sizes.py", "backend/launcher.py"} <= {m for m, _ in modules}
    without_all, without_doc = [], []
    for rel, path in modules:
        tree = ast.parse(path.read_text(encoding="utf-8"))
        if not _has_all(tree):
            without_all.append(rel)
        without_doc += [f"{rel}:{n.name}" for n in tree.body
                        if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
                        and not n.name.startswith("_") and not ast.get_docstring(n)]
    assert not without_all, f"public modules without `__all__`: {without_all}"
    assert not without_doc, f"public names without a docstring: {without_doc}"
