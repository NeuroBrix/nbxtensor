"""Every third-party package named in `pytest.importorskip(...)` under `tests/` is declared in `pyproject.toml`.

A test that skips on a missing third-party package passes silently in CI unless `[project].dependencies` or
`[project.optional-dependencies].test` installs it. This cardless AST guard scans `tests/*.py` and `tests/unit/*.py`
(excluding the quoted samples inside `test_no_torch_import_in_tests.py`) and fails if any `importorskip(...)` target
root is absent from `[project].name`, `[project].dependencies`, `[project.optional-dependencies].test`, or
`sys.stdlib_module_names`.
"""
from __future__ import annotations

import ast
import re
import sys
from pathlib import Path

import pytest

TESTS_DIR = Path(__file__).resolve().parent
REPO_ROOT = TESTS_DIR.parent
SKIP_FILES = frozenset({"tests/test_no_torch_import_in_tests.py"})

_REQ_NAME_RE = re.compile(r"^\s*([A-Za-z0-9_.-]+)")


def _normalize_pkg(req: str) -> str:
    m = _REQ_NAME_RE.match(req)
    assert m, f"cannot parse requirement {req!r}"
    return m.group(1).lower().replace("-", "_")


def _declared_roots(pyproject_path: Path) -> set[str]:
    text = pyproject_path.read_text(encoding="utf-8")
    try:
        import tomllib
        data = tomllib.loads(text)
    except ModuleNotFoundError:
        # Python 3.10 fallback: minimal parser for [project] name/dependencies and [project.optional-dependencies] test
        data = _parse_pyproject_minimal(text)
    project = data["project"]
    roots = {_normalize_pkg(project["name"])}
    for req in project.get("dependencies", ()):
        roots.add(_normalize_pkg(req))
    for req in project.get("optional-dependencies", {}).get("test", ()):
        roots.add(_normalize_pkg(req))
    return roots


def _parse_pyproject_minimal(text: str) -> dict:
    section = None
    buf: dict[str, dict] = {"project": {"dependencies": [], "optional-dependencies": {}}}
    lines = text.splitlines()
    i = 0
    while i < len(lines):
        raw = lines[i].split("#", 1)[0].strip()
        i += 1
        if not raw:
            continue
        if raw.startswith("[") and raw.endswith("]"):
            section = raw[1:-1].strip()
            continue
        if "=" not in raw or section not in ("project", "project.optional-dependencies"):
            continue
        key, val = (part.strip() for part in raw.split("=", 1))
        if not ((section == "project" and key in ("name", "dependencies")) or (section == "project.optional-dependencies" and key == "test")):
            continue
        while val.count("[") > val.count("]") and i < len(lines):
            val += " " + lines[i].split("#", 1)[0].strip()
            i += 1
        parsed = ast.literal_eval(val)
        if section == "project":
            buf["project"][key] = parsed
        else:
            buf["project"]["optional-dependencies"][key] = parsed
    return buf


def _importorskip_targets(source: str, filename: str = "<memory>") -> list[tuple[int, str]]:
    tree = ast.parse(source, filename=filename)
    hits: list[tuple[int, str]] = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        func = node.func
        is_ios = (isinstance(func, ast.Attribute) and func.attr == "importorskip") or (
            isinstance(func, ast.Name) and func.id == "importorskip"
        )
        if not is_ios:
            continue
        arg = node.args[0] if node.args else next((k.value for k in node.keywords if k.arg == "modname"), None)
        if isinstance(arg, ast.Constant) and isinstance(arg.value, str):
            hits.append((node.lineno, arg.value))
    return sorted(hits)


def _test_files() -> list[Path]:
    files = list(TESTS_DIR.glob("*.py"))
    unit_dir = TESTS_DIR / "unit"
    if unit_dir.is_dir():
        files += list(unit_dir.glob("*.py"))
    return sorted(files)


def test_optional_test_dependencies_cover_every_importorskip() -> None:
    declared = _declared_roots(REPO_ROOT / "pyproject.toml")
    stdlib = set(sys.stdlib_module_names)
    missing: list[str] = []
    for path in _test_files():
        rel = path.relative_to(REPO_ROOT).as_posix()
        if rel in SKIP_FILES:
            continue
        for lineno, mod in _importorskip_targets(path.read_text(encoding="utf-8"), filename=rel):
            root = mod.split(".", 1)[0].lower().replace("-", "_")
            if root not in declared and root not in stdlib:
                missing.append(f"{rel}:{lineno}: importorskip({mod!r}) root {root!r} not in pyproject.toml")
    assert not missing, "undeclared pytest.importorskip targets:\n  " + "\n  ".join(missing)


def test_scanner_catches_undeclared_and_allows_declared() -> None:
    declared = _declared_roots(REPO_ROOT / "pyproject.toml")
    for req in ("pytest", "safetensors", "mpmath", "packaging", "numpy", "triton", "nbxtensor"):
        assert req in declared
    hits = _importorskip_targets('import pytest\npytest.importorskip("some_undeclared_pkg.sub")\npytest.importorskip(modname="mpmath")')
    assert hits == [(2, "some_undeclared_pkg.sub"), (3, "mpmath")]
    assert hits[0][1].split(".")[0] not in declared
