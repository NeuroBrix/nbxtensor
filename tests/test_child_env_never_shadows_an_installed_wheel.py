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


def _str_references_src(raw: str) -> bool:
    """Return True if string literal or f-string fragment `raw` names a `src` path entry."""
    norm = raw.replace("\\", "/")
    for piece in norm.replace(";", ":").split(":"):
        if piece == "src" or piece.endswith("/src"):
            return True
    return False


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
        elif isinstance(sub, ast.JoinedStr):
            for part in sub.values:
                if isinstance(part, ast.Constant) and isinstance(part.value, str) and _str_references_src(part.value):
                    return True
        elif isinstance(sub, ast.Constant) and isinstance(sub.value, str):
            if _str_references_src(sub.value):
                return True
    return False


def _collect_scope_defs(stmts: list[ast.stmt], defs: dict[str, list[ast.AST]]) -> None:
    """Collect variable bindings in `stmts` including `if`/`with`/`for`/`while`/`try` blocks,
    without descending into nested function or class scopes."""
    for stmt in stmts:
        if isinstance(stmt, ast.Assign):
            for target in stmt.targets:
                if isinstance(target, ast.Name):
                    defs.setdefault(target.id, []).append(stmt.value)
        elif isinstance(stmt, ast.AnnAssign) and stmt.value is not None:
            if isinstance(stmt.target, ast.Name):
                defs.setdefault(stmt.target.id, []).append(stmt.value)
        elif isinstance(stmt, (ast.If, ast.For, ast.AsyncFor, ast.While, ast.With, ast.AsyncWith)):
            _collect_scope_defs(stmt.body, defs)
            if getattr(stmt, "orelse", None):
                _collect_scope_defs(stmt.orelse, defs)
        elif isinstance(stmt, ast.Try):
            _collect_scope_defs(stmt.body, defs)
            for h in stmt.handlers:
                _collect_scope_defs(h.body, defs)
            _collect_scope_defs(stmt.orelse, defs)
            _collect_scope_defs(stmt.finalbody, defs)


def _param_default_defs(func: ast.FunctionDef | ast.AsyncFunctionDef) -> dict[str, list[ast.AST]]:
    """Map parameter names of `func` to their default value AST expressions."""
    defs: dict[str, list[ast.AST]] = {}
    pos_args = list(func.args.posonlyargs) + list(func.args.args)
    if func.args.defaults:
        for arg, default in zip(pos_args[-len(func.args.defaults):], func.args.defaults):
            defs.setdefault(arg.arg, []).append(default)
    for arg, default in zip(func.args.kwonlyargs, func.args.kw_defaults):
        if default is not None:
            defs.setdefault(arg.arg, []).append(default)
    return defs


def _iter_shallow_nodes(stmt: ast.stmt, nested_defs: list[ast.stmt]):
    """Yield AST nodes in `stmt` without descending into nested function/class bodies,
    recording any nested function/class definitions encountered so the caller can scan them."""
    stack: list[ast.AST] = [stmt]
    while stack:
        node = stack.pop()
        yield node
        for child in ast.iter_child_nodes(node):
            if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                nested_defs.append(child)
                continue
            stack.append(child)


def _find_hardcoded_src_pythonpath(source: str, filename: str = "<memory>") -> list[tuple[int, str]]:
    """Scan Python source for `PYTHONPATH` assignments or keywords injecting `src/`."""
    tree = ast.parse(source, filename=filename)
    hits: list[tuple[int, str]] = []

    def _scan_scope(stmts: list[ast.stmt], outer_defs: dict[str, list[ast.AST]]) -> None:
        local_defs: dict[str, list[ast.AST]] = {k: list(v) for k, v in outer_defs.items()}
        # Pre-collect all bindings in this scope (including later constants and if/with blocks)
        _collect_scope_defs(stmts, local_defs)

        for stmt in stmts:
            if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
                # Scan body with parameter defaults bound
                fn_defs = {k: list(v) for k, v in local_defs.items()}
                for k, v in _param_default_defs(stmt).items():
                    fn_defs.setdefault(k, []).extend(v)
                _scan_scope(stmt.body, fn_defs)
                continue
            if isinstance(stmt, ast.ClassDef):
                _scan_scope(stmt.body, local_defs)
                continue

            # Inspect statements and expressions in this statement (including nested if/for/while/with/try blocks,
            # without descending into nested function/class bodies)
            nested_defs: list[ast.stmt] = []
            for node in _iter_shallow_nodes(stmt, nested_defs):
                if isinstance(node, ast.Assign):
                    for target in node.targets:
                        if (
                            isinstance(target, ast.Subscript)
                            and isinstance(target.slice, ast.Constant)
                            and target.slice.value == "PYTHONPATH"
                        ):
                            if _expr_references_src(node.value, local_defs, set()):
                                hits.append((node.lineno, "subscript assignment to PYTHONPATH references src"))
                elif isinstance(node, ast.AugAssign):
                    if (
                        isinstance(node.target, ast.Subscript)
                        and isinstance(node.target.slice, ast.Constant)
                        and node.target.slice.value == "PYTHONPATH"
                    ):
                        if _expr_references_src(node.value, local_defs, set()):
                            hits.append((node.lineno, "augmented assignment to PYTHONPATH references src"))
                elif isinstance(node, ast.Call):
                    for kw in node.keywords:
                        if kw.arg == "PYTHONPATH" and _expr_references_src(kw.value, local_defs, set()):
                            hits.append((node.lineno, "PYTHONPATH keyword argument references src"))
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
            if nested_defs:
                _scan_scope(nested_defs, local_defs)

    _scan_scope(tree.body, {})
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


def test_static_guard_catches_fstring_block_default_and_late_constant() -> None:
    # 1. f-string building src path (standalone and PATH-joined)
    fstring_samples = [
        """
import os
def f(ROOT):
    env = dict(os.environ, PYTHONPATH=f"{ROOT}/src")
    return env
""",
        """
import os
def f(ROOT, HERE):
    env = dict(os.environ, PYTHONPATH=f"{ROOT}/src:{HERE}")
    return env
""",
    ]
    for i, s in enumerate(fstring_samples):
        assert _find_hardcoded_src_pythonpath(s, filename=f"fstr_{i}.py"), f"missed f-string sample {i}"

    # 2. Variable assigned inside a with/if block and read afterward
    block_sample = """
import os
from contextlib import nullcontext
def f(cond, ROOT):
    with nullcontext():
        if cond:
            extra = str(ROOT / "src")
    env = dict(os.environ)
    env["PYTHONPATH"] = extra
    return env
"""
    assert _find_hardcoded_src_pythonpath(block_sample, filename="block.py")

    # 3. Parameter default value referencing src
    default_sample = """
import os
from pathlib import Path
def f(root_src=Path(__file__).resolve().parents[1] / "src"):
    return dict(os.environ, PYTHONPATH=str(root_src))
"""
    assert _find_hardcoded_src_pythonpath(default_sample, filename="default.py")

    # 4. Constant defined later in the module
    late_const_sample = """
import os
def f():
    return dict(os.environ, PYTHONPATH=str(LATE_LIB_DIR))

LATE_LIB_DIR = HERE.parent / "src"
"""
    assert _find_hardcoded_src_pythonpath(late_const_sample, filename="late_const.py")

    # 5. Clean code using child_env must not trigger false positives
    clean_sample = """
from _library_path import child_env
def f(HERE):
    return child_env(HERE, TRITON_INTERPRET="1")
"""
    assert _find_hardcoded_src_pythonpath(clean_sample, filename="clean.py") == []


@pytest.mark.parametrize(
    "snippet",
    [
        """
def f(c, env, ROOT):
    if c:
        env["PYTHONPATH"] = str(ROOT / "src")
""",
        """
def f(cm, env, ROOT):
    with cm:
        env["PYTHONPATH"] = str(ROOT / "src")
""",
        """
import os
def f(ROOT):
    try:
        os.environ["PYTHONPATH"] += os.pathsep + str(ROOT / "src")
    except KeyError:
        pass
""",
        """
def f(envs, ROOT):
    for env in envs:
        env["PYTHONPATH"] = f"{ROOT}/src"
""",
        """
import os
if True:
    os.environ["PYTHONPATH"] = "/x/src"
""",
    ],
)
def test_static_guard_catches_subscript_pythonpath_in_nested_blocks(snippet: str) -> None:
    hits = _find_hardcoded_src_pythonpath(snippet, filename="nested_block.py")
    assert hits, f"static guard missed nested-block PYTHONPATH assignment:\n{snippet}"
