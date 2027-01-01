"""Guard that child-process tests never shadow an installed `nbxtensor` wheel with the unbuilt `src/` tree.

1. Behavioral checks on `_library_path.child_env`:
   - When `nbxtensor.__file__` lives under the repository `src/`, `child_env` puts `src/` in `PYTHONPATH`.
   - When `nbxtensor.__file__` lives outside `src/` (an installed wheel in site-packages or a custom root),
     `child_env` strips `src/` even if `os.environ["PYTHONPATH"]` contained it, preserves requested `extra_paths`,
     and keeps a non-site-packages wheel root reachable.
   - Passing `SRC` (or any path inside `SRC`) in `extra_paths` raises `ValueError`.
2. Static AST guard over all `tests/**/*.py` (excluding `_library_path.py` and this guard file):
   - No test may construct or assign `PYTHONPATH` with `SRC` or `... / "src"` outside `child_env`."""
from __future__ import annotations

import ast
import os
import site
from pathlib import Path

import pytest

import nbxtensor
from _library_path import SRC, child_env

TESTS_DIR = Path(__file__).resolve().parent
ALLOWED_FILES = {
    TESTS_DIR / "_library_path.py",
    Path(__file__).resolve(),
}


def _expr_references_src(node: ast.AST, env_defs: dict[str, list[ast.AST]], visited: set[str]) -> bool:
    """Return True if AST expression `node` references the repository `src` directory."""
    for sub in ast.walk(node):
        if isinstance(sub, ast.Name):
            if sub.id == "SRC":
                return True
            if sub.id in env_defs and sub.id not in visited:
                visited.add(sub.id)
                for rhs in env_defs[sub.id]:
                    if _expr_references_src(rhs, env_defs, visited):
                        return True
        elif isinstance(sub, ast.BinOp) and isinstance(sub.op, ast.Div):
            if isinstance(sub.right, ast.Constant) and sub.right.value == "src":
                return True
        elif isinstance(sub, ast.Constant) and isinstance(sub.value, str):
            val = sub.value.replace("\\", "/")
            if val == "src" or val.endswith("/src"):
                return True
    return False


def _find_hardcoded_src_pythonpath(source: str, filename: str = "<memory>") -> list[tuple[int, str]]:
    """Scan Python source for `PYTHONPATH` assignments or keywords injecting `src/`."""
    tree = ast.parse(source, filename=filename)
    hits: list[tuple[int, str]] = []

    def _scan_scope(stmts: list[ast.stmt], outer_defs: dict[str, list[ast.AST]]) -> None:
        local_defs: dict[str, list[ast.AST]] = {k: list(v) for k, v in outer_defs.items()}
        for stmt in stmts:
            if isinstance(stmt, ast.Assign):
                for target in stmt.targets:
                    if isinstance(target, ast.Name):
                        local_defs.setdefault(target.id, []).append(stmt.value)
                    elif (
                        isinstance(target, ast.Subscript)
                        and isinstance(target.slice, ast.Constant)
                        and target.slice.value == "PYTHONPATH"
                    ):
                        if _expr_references_src(stmt.value, local_defs, set()):
                            hits.append((stmt.lineno, "subscript assignment to PYTHONPATH references src"))
            elif isinstance(stmt, ast.AugAssign):
                if (
                    isinstance(stmt.target, ast.Subscript)
                    and isinstance(stmt.target.slice, ast.Constant)
                    and stmt.target.slice.value == "PYTHONPATH"
                ):
                    if _expr_references_src(stmt.value, local_defs, set()):
                        hits.append((stmt.lineno, "augmented assignment to PYTHONPATH references src"))
            elif isinstance(stmt, ast.AnnAssign) and stmt.value is not None:
                if isinstance(stmt.target, ast.Name):
                    local_defs.setdefault(stmt.target.id, []).append(stmt.value)

            # Inspect calls within this statement (without descending into nested defs yet)
            for node in ast.walk(stmt):
                if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) and node is not stmt:
                    continue
                if isinstance(node, ast.Call):
                    for kw in node.keywords:
                        if kw.arg == "PYTHONPATH" and _expr_references_src(kw.value, local_defs, set()):
                            hits.append((node.lineno, "PYTHONPATH keyword argument references src"))
                    # monkeypatch.setenv("PYTHONPATH", ...) / os.environ.setdefault("PYTHONPATH", ...)
                    if (
                        len(node.args) >= 2
                        and isinstance(node.args[0], ast.Constant)
                        and node.args[0].value == "PYTHONPATH"
                        and _expr_references_src(node.args[1], local_defs, set())
                    ):
                        hits.append((node.lineno, "PYTHONPATH call argument references src"))
                elif isinstance(node, ast.Dict):
                    for k, v in zip(node.keys, node.values):
                        if (
                            isinstance(k, ast.Constant)
                            and k.value == "PYTHONPATH"
                            and _expr_references_src(v, local_defs, set())
                        ):
                            hits.append((node.lineno, "PYTHONPATH dict literal references src"))

            if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                _scan_scope(stmt.body, local_defs)
            elif isinstance(stmt, (ast.If, ast.For, ast.AsyncFor, ast.While, ast.With, ast.AsyncWith)):
                _scan_scope(stmt.body, local_defs)
                if hasattr(stmt, "orelse") and stmt.orelse:
                    _scan_scope(stmt.orelse, local_defs)
            elif isinstance(stmt, ast.Try):
                _scan_scope(stmt.body, local_defs)
                for h in stmt.handlers:
                    _scan_scope(h.body, local_defs)
                _scan_scope(stmt.orelse, local_defs)
                _scan_scope(stmt.finalbody, local_defs)

    _scan_scope(tree.body, {})
    # Deduplicate while preserving order
    return list(dict.fromkeys(hits))


def test_child_env_includes_src_when_importing_from_source_tree(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(nbxtensor, "__file__", str(SRC / "nbxtensor" / "__init__.py"))
    monkeypatch.delenv("PYTHONPATH", raising=False)

    env = child_env(TESTS_DIR, TRITON_INTERPRET="1", PYTHONDONTWRITEBYTECODE="1")
    entries = [Path(p).resolve() for p in env["PYTHONPATH"].split(os.pathsep)]
    assert entries == [TESTS_DIR.resolve(), SRC.resolve()]
    assert env["TRITON_INTERPRET"] == "1"
    assert env["PYTHONDONTWRITEBYTECODE"] == "1"

    env_no_extra = child_env()
    assert [Path(p).resolve() for p in env_no_extra["PYTHONPATH"].split(os.pathsep)] == [SRC.resolve()]


def test_child_env_strips_src_when_importing_installed_wheel(monkeypatch: pytest.MonkeyPatch) -> None:
    site_dir = Path(site.getsitepackages()[0]).resolve()
    monkeypatch.setattr(nbxtensor, "__file__", str(site_dir / "nbxtensor" / "__init__.py"))
    monkeypatch.setenv("PYTHONPATH", os.pathsep.join([str(SRC), ""]))

    env_plain = child_env()
    assert "PYTHONPATH" not in env_plain

    env_with_here = child_env(TESTS_DIR, TRITON_INTERPRET="1")
    entries = [Path(p).resolve() for p in env_with_here["PYTHONPATH"].split(os.pathsep)]
    assert entries == [TESTS_DIR.resolve()]
    assert SRC.resolve() not in entries
    assert env_with_here["TRITON_INTERPRET"] == "1"


def test_child_env_keeps_custom_wheel_root_and_strips_src(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    wheel_root = tmp_path / "custom_wheel_root"
    monkeypatch.setattr(nbxtensor, "__file__", str(wheel_root / "nbxtensor" / "__init__.py"))
    monkeypatch.setenv("PYTHONPATH", os.pathsep.join([str(SRC), str(tmp_path / "other")]))

    env = child_env(TESTS_DIR, TESTS_DIR)
    entries = [Path(p).resolve() for p in env["PYTHONPATH"].split(os.pathsep)]
    assert entries == [TESTS_DIR.resolve(), wheel_root.resolve(), (tmp_path / "other").resolve()]
    assert SRC.resolve() not in entries


@pytest.mark.parametrize("bad_path", [SRC, str(SRC), SRC / "nbxtensor"])
def test_child_env_refuses_src_in_extra_paths(bad_path: Path | str) -> None:
    with pytest.raises(ValueError, match="src"):
        child_env(bad_path)


def test_static_guard_catches_hardcoded_src_pythonpath() -> None:
    samples = [
        """
import os
SRC = HERE.parent / "src"
env = dict(os.environ, TRITON_INTERPRET="1", PYTHONPATH=os.pathsep.join([str(SRC), str(HERE)]))
""",
        """
import os
def f():
    path = os.pathsep.join([str(HERE.parent / "src"), str(HERE), os.environ.get("PYTHONPATH", "")])
    return dict(os.environ, TRITON_INTERPRET="1", PYTHONPATH=path)
""",
        """
import os
from pathlib import Path
def f():
    env = dict(os.environ)
    env["PYTHONPATH"] = str(Path(__file__).resolve().parents[1] / "src")
""",
    ]
    for idx, snippet in enumerate(samples):
        hits = _find_hardcoded_src_pythonpath(snippet, filename=f"sample_{idx}.py")
        assert hits, f"static guard missed sample {idx}"


def test_no_test_file_injects_src_into_child_pythonpath() -> None:
    violations: list[str] = []
    for path in sorted(TESTS_DIR.rglob("*.py")):
        if path.resolve() in ALLOWED_FILES:
            continue
        source = path.read_text(encoding="utf-8")
        for lineno, reason in _find_hardcoded_src_pythonpath(source, filename=str(path)):
            rel = path.relative_to(TESTS_DIR.parent)
            violations.append(f"{rel}:{lineno}: {reason}")
    assert not violations, (
        "Found test(s) injecting repository src/ into PYTHONPATH instead of using _library_path.child_env:\n"
        + "\n".join(violations)
    )
