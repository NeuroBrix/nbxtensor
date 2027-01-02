"""Static AST and native-source guard: nbxtensor src/ and native/ never import or call PyTorch.

Mentions of PyTorch in comments, docstrings, or dtype/operator interface strings such as
`"torch.float32"` or `"aten::add"` are allowed; importing `torch` (directly, dynamically,
via aliases, string concatenation/formatting, exec/eval, sys.modules, or subprocess) or
linking/calling `torch`/`libtorch`/`tch`/`c10` in `native/` is strictly forbidden.
"""
from __future__ import annotations

import ast
import itertools
import re
import shlex
from pathlib import Path

import pytest

TESTS_DIR = Path(__file__).resolve().parent
REPO_ROOT = TESTS_DIR.parent
SRC_DIR = REPO_ROOT / "src" / "nbxtensor"
NATIVE_DIR = REPO_ROOT / "native"

#: importer dotted path -> keyword argument that may carry the module name
IMPORTERS: dict[str, str] = {
    "pytest.importorskip": "modname",
    "importlib.util.find_spec": "name",
    "importlib.import_module": "name",
    "importlib.__import__": "name",
    "builtins.__import__": "name",
    "__import__": "name",
    "pkgutil.find_loader": "fullname",
    "pkgutil.get_loader": "module_or_name",
    "pkgutil.resolve_name": "name",
}

EXEC_EVAL_CALLS: set[str] = {
    "exec",
    "builtins.exec",
    "eval",
    "builtins.eval",
}

SYS_MODULES_LOOKUPS: set[str] = {
    "sys.modules.get",
    "sys.modules.setdefault",
    "sys.modules.pop",
}

SUBPROCESS_CALLS: set[str] = {
    "subprocess.run",
    "subprocess.Popen",
    "subprocess.call",
    "subprocess.check_call",
    "subprocess.check_output",
    "os.system",
    "os.popen",
}

_MAX_STR_LEN = 256
_MAX_VALUES_PER_NAME = 16


def _is_torch(module: str) -> bool:
    head = module.strip().split(":", 1)[0].split(".", 1)[0]
    return head == "torch"


def _target_key(node: ast.expr) -> str | None:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name):
        return f"{node.value.id}.{node.attr}"
    return None


class _Names:
    """Resolved dotted paths, string values, and command-list values per name/attribute."""

    def __init__(self, tree: ast.AST):
        self.paths: dict[str, set[str]] = {}
        self.strings: dict[str, set[str]] = {}
        self.lists: dict[str, list[ast.expr]] = {}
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
                for t in node.targets:
                    key = _target_key(t)
                    if key is not None:
                        assigned.append((key, node.value))
            elif isinstance(node, (ast.AnnAssign, ast.NamedExpr)) and node.value:
                key = _target_key(node.target)
                if key is not None:
                    assigned.append((key, node.value))

        for key, value in assigned:
            if isinstance(value, (ast.List, ast.Tuple)):
                self.lists[key] = list(value.elts)

        grown = True
        while grown:
            grown = False
            for key, value in assigned:
                for table, found in ((self.paths, self.dotted(value)), (self.strings, self.text(value))):
                    cur = table.setdefault(key, set())
                    if len(cur) >= _MAX_VALUES_PER_NAME:
                        continue
                    new = {v for v in found if len(v) <= _MAX_STR_LEN} - cur
                    if new:
                        for v in sorted(new)[: _MAX_VALUES_PER_NAME - len(cur)]:
                            cur.add(v)
                        grown = True

    def dotted(self, node: ast.expr) -> set[str]:
        if isinstance(node, ast.Name):
            if node.id in self.paths:
                return set(self.paths[node.id])
            return {node.id} if node.id in ("__import__", "getattr", "exec", "eval") else set()
        if isinstance(node, ast.Attribute):
            key = _target_key(node)
            out: set[str] = set(self.paths.get(key, set())) if key is not None else set()
            for base in self.dotted(node.value):
                cand = f"{base}.{node.attr}"
                if cand.count(".") <= 2:
                    out.add(cand)
            return out
        if isinstance(node, ast.Call) and len(node.args) >= 2:
            if "getattr" in self.dotted(node.func) or "builtins.getattr" in self.dotted(node.func):
                bases = self.dotted(node.args[0])
                attrs = self.text(node.args[1])
                return {f"{b}.{a}" for b in bases for a in attrs if f"{b}.{a}".count(".") <= 2}
        return set()

    def _format_arg_values(self, node: ast.expr) -> list[object]:
        texts = sorted(self.text(node))
        if texts:
            return list(texts)
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float, bool)):
            return [node.value]
        return []

    def text(self, node: ast.expr) -> set[str]:
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            return {node.value} if len(node.value) <= _MAX_STR_LEN else set()
        if isinstance(node, ast.Name):
            return set(self.strings.get(node.id, set()))
        if isinstance(node, ast.Attribute):
            key = _target_key(node)
            return set(self.strings.get(key, set())) if key is not None else set()
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
            lefts = self.text(node.left)
            rights = self.text(node.right)
            out: set[str] = set()
            for a in lefts:
                for b in rights:
                    if len(a) + len(b) <= _MAX_STR_LEN:
                        out.add(a + b)
                        if len(out) >= _MAX_VALUES_PER_NAME:
                            return out
            return out
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Mod):
            templates = sorted(self.text(node.left))
            if not templates:
                return set()
            out = set()
            if isinstance(node.right, ast.Tuple):
                arg_lists = [self._format_arg_values(el) for el in node.right.elts]
                if not arg_lists or any(not al for al in arg_lists):
                    return set()
                for tmpl in templates:
                    for combo in itertools.islice(itertools.product(*arg_lists), _MAX_VALUES_PER_NAME):
                        try:
                            res = tmpl % combo
                        except (TypeError, ValueError, KeyError):
                            continue
                        if isinstance(res, str) and len(res) <= _MAX_STR_LEN:
                            out.add(res)
                            if len(out) >= _MAX_VALUES_PER_NAME:
                                return out
                return out
            if isinstance(node.right, ast.Dict):
                if any(k is None for k in node.right.keys):
                    return set()
                keys: list[str] = []
                val_lists: list[list[object]] = []
                for k_node, v_node in zip(node.right.keys, node.right.values):
                    k_vals = sorted(self.text(k_node))
                    v_vals = self._format_arg_values(v_node)
                    if len(k_vals) != 1 or not v_vals:
                        return set()
                    keys.append(k_vals[0])
                    val_lists.append(v_vals)
                for tmpl in templates:
                    for combo in itertools.islice(itertools.product(*val_lists), _MAX_VALUES_PER_NAME):
                        try:
                            res = tmpl % dict(zip(keys, combo))
                        except (TypeError, ValueError, KeyError):
                            continue
                        if isinstance(res, str) and len(res) <= _MAX_STR_LEN:
                            out.add(res)
                            if len(out) >= _MAX_VALUES_PER_NAME:
                                return out
                return out
            rhs_vals = self._format_arg_values(node.right)
            for tmpl in templates:
                for val in rhs_vals:
                    try:
                        res = tmpl % val
                    except (TypeError, ValueError, KeyError):
                        continue
                    if isinstance(res, str) and len(res) <= _MAX_STR_LEN:
                        out.add(res)
                        if len(out) >= _MAX_VALUES_PER_NAME:
                            return out
            return out
        if isinstance(node, ast.JoinedStr):
            acc = {""}
            for part in node.values:
                if isinstance(part, ast.Constant) and isinstance(part.value, str):
                    pieces = {part.value}
                elif isinstance(part, ast.FormattedValue):
                    pieces = self.text(part.value)
                else:
                    return set()
                if not pieces:
                    return set()
                acc = {a + b for a in acc for b in pieces if len(a) + len(b) <= _MAX_STR_LEN}
                if not acc or len(acc) > _MAX_VALUES_PER_NAME:
                    return set(sorted(acc)[:_MAX_VALUES_PER_NAME])
            return acc
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == "join"
            and len(node.args) == 1
            and isinstance(node.args[0], (ast.List, ast.Tuple))
        ):
            seps = self.text(node.func.value)
            if not seps:
                return set()
            parts_sets = [self.text(el) for el in node.args[0].elts]
            if not parts_sets or any(not ps for ps in parts_sets):
                return set()
            out = set()
            for sep in seps:
                acc = {""}
                for i, ps in enumerate(parts_sets):
                    prefix = sep if i > 0 else ""
                    acc = {a + prefix + b for a in acc for b in ps if len(a) + len(prefix) + len(b) <= _MAX_STR_LEN}
                    if len(acc) > _MAX_VALUES_PER_NAME:
                        acc = set(sorted(acc)[:_MAX_VALUES_PER_NAME])
                out.update(acc)
            return out
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == "format"
        ):
            templates = sorted(self.text(node.func.value))
            if not templates:
                return set()
            if any(k.arg is None for k in node.keywords):
                return set()
            pos_lists = [self._format_arg_values(a) for a in node.args]
            kw_names = [k.arg for k in node.keywords if k.arg is not None]
            kw_lists = [self._format_arg_values(k.value) for k in node.keywords]
            if any(not pl for pl in pos_lists) or any(not kl for kl in kw_lists):
                return set()
            out = set()
            all_lists = pos_lists + kw_lists
            n_pos = len(pos_lists)
            for tmpl in templates:
                combos = [()] if not all_lists else list(
                    itertools.islice(itertools.product(*all_lists), _MAX_VALUES_PER_NAME)
                )
                for combo in combos:
                    pos = combo[:n_pos]
                    kw = dict(zip(kw_names, combo[n_pos:]))
                    try:
                        res = tmpl.format(*pos, **kw)
                    except (IndexError, KeyError, ValueError, TypeError):
                        continue
                    if isinstance(res, str) and len(res) <= _MAX_STR_LEN:
                        out.add(res)
                        if len(out) >= _MAX_VALUES_PER_NAME:
                            return out
            return out
        return set()


def _scan_inline_python(snippet: str) -> list[str]:
    """Return forms of torch imports found inside a Python -c / exec / eval snippet."""
    try:
        sub_hits = scan_torch_imports(snippet, filename="<inline>")
        return [form for _, form in sub_hits]
    except SyntaxError:
        if re.search(r"\b(?:import\s+torch\b|from\s+torch(?:\.[\w.]+)?\s+import\b)", snippet):
            return ["import torch"]
        return []


def _scan_command_string(cmd: str) -> list[str]:
    """Scan a shell command string for python -c / -m invocations importing torch."""
    hits: list[str] = []
    try:
        tokens = shlex.split(cmd)
    except ValueError:
        tokens = cmd.split()
    for i, tok in enumerate(tokens):
        if tok == "-c" and i + 1 < len(tokens):
            for form in _scan_inline_python(tokens[i + 1]):
                hits.append(f"subprocess -c ({form})")
        elif tok == "-m" and i + 1 < len(tokens) and _is_torch(tokens[i + 1]):
            hits.append(f'subprocess -m "{tokens[i + 1]}"')
    return hits


def scan_torch_imports(source: str, filename: str = "<memory>") -> list[tuple[int, str]]:
    """Return (line, form) for every import, lookup, exec/eval, or subprocess import of torch in `source`."""
    tree = ast.parse(source, filename=filename)
    names = _Names(tree)
    hits: list[tuple[int, str]] = []

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            hits += [(node.lineno, f"import {a.name}") for a in node.names if _is_torch(a.name)]
        elif isinstance(node, ast.ImportFrom) and node.module and not node.level and _is_torch(node.module):
            hits.append((node.lineno, f"from {node.module} import"))
        elif isinstance(node, ast.Subscript):
            if "sys.modules" in names.dotted(node.value):
                for m in sorted(names.text(node.slice)):
                    if _is_torch(m):
                        hits.append((node.lineno, f'sys.modules["{m}"]'))
        elif isinstance(node, ast.Call):
            callees = names.dotted(node.func)
            for importer in sorted(callees & IMPORTERS.keys()):
                kw_name = IMPORTERS[importer]
                asked = [*node.args[:1], *(k.value for k in node.keywords if k.arg == kw_name)]
                hits += [
                    (node.lineno, f'{importer}("{m}")')
                    for a in asked
                    for m in sorted(names.text(a))
                    if _is_torch(m)
                ]
            for dyn_call in sorted(callees & EXEC_EVAL_CALLS):
                asked = [*node.args[:1], *(k.value for k in node.keywords if k.arg == "source")]
                for a in asked:
                    for snippet in sorted(names.text(a)):
                        for form in _scan_inline_python(snippet):
                            hits.append((node.lineno, f"{dyn_call} ({form})"))
            for mod_lookup in sorted(callees & SYS_MODULES_LOOKUPS):
                asked = [*node.args[:1], *(k.value for k in node.keywords if k.arg == "key")]
                hits += [
                    (node.lineno, f'{mod_lookup}("{m}")')
                    for a in asked
                    for m in sorted(names.text(a))
                    if _is_torch(m)
                ]
            for sp_call in sorted(callees & SUBPROCESS_CALLS):
                cmd_nodes = [*node.args[:1], *(k.value for k in node.keywords if k.arg == "args")]
                for cmd_node in cmd_nodes:
                    elts: list[ast.expr] | None = None
                    if isinstance(cmd_node, (ast.List, ast.Tuple)):
                        elts = list(cmd_node.elts)
                    elif isinstance(cmd_node, ast.Name) and cmd_node.id in names.lists:
                        elts = names.lists[cmd_node.id]
                    if elts is not None:
                        for i, el in enumerate(elts):
                            flags = names.text(el)
                            if "-c" in flags and i + 1 < len(elts):
                                for snippet in sorted(names.text(elts[i + 1])):
                                    for form in _scan_inline_python(snippet):
                                        hits.append((node.lineno, f"{sp_call} -c ({form})"))
                            if "-m" in flags and i + 1 < len(elts):
                                for mod in sorted(names.text(elts[i + 1])):
                                    if _is_torch(mod):
                                        hits.append((node.lineno, f'{sp_call} -m "{mod}"'))
                    else:
                        for cmd_str in sorted(names.text(cmd_node)):
                            for form in _scan_command_string(cmd_str):
                                hits.append((node.lineno, f"{sp_call}: {form}"))

    return sorted(set(hits))


_TORCH_CRATE_RE = r"(?:torch|libtorch|tch|tch-sys|torch-sys|libtorch-sys)"
_CARGO_TORCH_DEP_RE = re.compile(
    rf"^\s*{_TORCH_CRATE_RE}\s*="
    rf'|^\s*\[\s*(?:(?:workspace|target\.[^\]]+)\.)?(?:dev-|build-)?dependencies\.(?:["\x27]?){_TORCH_CRATE_RE}(?:["\x27]?)\s*\]'
    rf'|package\s*=\s*["\x27]{_TORCH_CRATE_RE}["\x27]'
    r'|links\s*=\s*["\x27](?:torch|libtorch|tch)["\x27]',
    re.I,
)
_RUST_TORCH_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("extern crate", re.compile(r"\bextern\s+crate\s+(?:tch|torch|libtorch)\b")),
    ("use crate", re.compile(r"\buse\s+(?:::)?(?:tch|torch|libtorch)(?:::|;|\s+as\b)")),
    ("crate path", re.compile(r"\b(?:tch|torch|libtorch)::")),
    ("link libtorch", re.compile(r"cargo:rustc-link-lib=[^\n\"]*(?:\b|=)(?:libtorch|torch|c10|tch)(?:_[a-z0-9_]+)?\b", re.I)),
    ("link attribute", re.compile(r'#\[link\([^)]*name\s*=\s*"[^"]*(?:libtorch|torch|\bc10(?:_[a-z0-9_]+)?\b)[^"]*"', re.I)),
    ("dynamic libtorch", re.compile(r'"[^"]*libtorch[^"]*"', re.I)),
    ("pyo3 import torch", re.compile(r'\bimport(?:_bound)?\s*\([^)]*"torch(?:\.[^"]*)?"')),
)


def _strip_rust_comments(source: str) -> str:
    """Replace Rust comments with spaces/newlines while preserving line numbers and string literals."""
    out: list[str] = []
    n = len(source)
    i = 0
    while i < n:
        ch = source[i]
        # Line comment // ...
        if ch == "/" and i + 1 < n and source[i + 1] == "/":
            while i < n and source[i] != "\n":
                out.append(" ")
                i += 1
            continue
        # Block comment /* ... */ (supports Rust nesting)
        if ch == "/" and i + 1 < n and source[i + 1] == "*":
            depth = 1
            out.append("  ")
            i += 2
            while i < n and depth > 0:
                if source[i] == "/" and i + 1 < n and source[i + 1] == "*":
                    depth += 1
                    out.append("  ")
                    i += 2
                elif source[i] == "*" and i + 1 < n and source[i + 1] == "/":
                    depth -= 1
                    out.append("  ")
                    i += 2
                elif source[i] == "\n":
                    out.append("\n")
                    i += 1
                else:
                    out.append(" ")
                    i += 1
            continue
        # Raw string literal: r"...", r#"..."#, br#"..."#, cr#"..."#
        raw_prefix = 0
        if ch == "r":
            raw_prefix = 1
        elif ch in ("b", "c") and i + 1 < n and source[i + 1] == "r":
            raw_prefix = 2
        if raw_prefix:
            j = i + raw_prefix
            hashes = 0
            while j < n and source[j] == "#":
                hashes += 1
                j += 1
            if j < n and source[j] == '"':
                end_marker = '"' + ("#" * hashes)
                end_pos = source.find(end_marker, j + 1)
                if end_pos == -1:
                    out.append(source[i:])
                    break
                end_idx = end_pos + len(end_marker)
                out.append(source[i:end_idx])
                i = end_idx
                continue
        # Normal / byte / c string literal: "..."
        if ch == '"':
            j = i + 1
            while j < n:
                if source[j] == "\\" and j + 1 < n:
                    j += 2
                elif source[j] == '"':
                    j += 1
                    break
                else:
                    j += 1
            out.append(source[i:j])
            i = j
            continue
        # Char literal ('x' or '\x') so '"' or '/' inside a char literal does not start a string/comment
        if ch == "'":
            if i + 2 < n and source[i + 1] == "\\":
                end_q = source.find("'", i + 3)
                if end_q != -1 and "\n" not in source[i:end_q] and end_q - i <= 10:
                    out.append(source[i : end_q + 1])
                    i = end_q + 1
                    continue
            elif i + 2 < n and source[i + 1] != "'" and source[i + 1] != "\n" and source[i + 2] == "'":
                out.append(source[i : i + 3])
                i += 3
                continue
        out.append(ch)
        i += 1
    return "".join(out)


def scan_cargo_toml(source: str) -> list[tuple[int, str]]:
    """Return (line, detail) if a Cargo.toml declares a torch/libtorch/tch crate or link."""
    hits: list[tuple[int, str]] = []
    for lineno, raw in enumerate(source.splitlines(), start=1):
        line = raw.split("#", 1)[0]
        if _CARGO_TORCH_DEP_RE.search(line):
            hits.append((lineno, line.strip()))
    return hits


def scan_rust_source(source: str) -> list[tuple[int, str]]:
    """Return (line, kind) if Rust source links, imports, or calls torch/libtorch/tch/c10."""
    cleaned = _strip_rust_comments(source)
    hits: list[tuple[int, str]] = []
    for label, pattern in _RUST_TORCH_PATTERNS:
        for match in pattern.finditer(cleaned):
            lineno = cleaned.count("\n", 0, match.start()) + 1
            hits.append((lineno, label))
    return sorted(set(hits))


def test_no_src_file_imports_torch() -> None:
    py_files = sorted(SRC_DIR.rglob("*.py"))
    assert py_files, f"no Python files found under {SRC_DIR}"
    offenders: list[str] = []
    for path in py_files:
        rel = path.relative_to(REPO_ROOT).as_posix()
        hits = scan_torch_imports(path.read_text(encoding="utf-8"), filename=rel)
        offenders += [f"{rel}:{line}: {form}" for line, form in hits]
    assert not offenders, (
        "nbxtensor src/ must never import or call PyTorch:\n  " + "\n  ".join(offenders)
    )


def test_no_native_file_uses_torch() -> None:
    cargo_toml = NATIVE_DIR / "Cargo.toml"
    assert cargo_toml.is_file(), f"missing {cargo_toml}"
    rs_files = sorted(NATIVE_DIR.rglob("*.rs"))
    assert rs_files, f"no Rust files found under {NATIVE_DIR}"

    offenders: list[str] = []
    cargo_rel = cargo_toml.relative_to(REPO_ROOT).as_posix()
    for line, detail in scan_cargo_toml(cargo_toml.read_text(encoding="utf-8")):
        offenders.append(f"{cargo_rel}:{line}: {detail}")
    for path in rs_files:
        rel = path.relative_to(REPO_ROOT).as_posix()
        for line, label in scan_rust_source(path.read_text(encoding="utf-8")):
            offenders.append(f"{rel}:{line}: {label}")
    assert not offenders, (
        "nbxtensor native/ must never depend on or call torch/libtorch/tch:\n  " + "\n  ".join(offenders)
    )


@pytest.mark.parametrize(("source", "expected"), [
    # direct and submodule imports
    ("import torch", [(1, "import torch")]),
    ("from torch import nn", [(1, "from torch import")]),
    ("import torch.nn.functional as F", [(1, "import torch.nn.functional")]),
    ("import math, torch as t", [(1, "import torch")]),
    ("from torch.nn import functional", [(1, "from torch.nn import")]),
    ("def f():\n    import torch", [(2, "import torch")]),
    ("try:\n    import torch\nexcept ImportError:\n    torch = None", [(2, "import torch")]),
    # dynamic importers and aliases
    ('import importlib\nimportlib.import_module("torch")', [(2, 'importlib.import_module("torch")')]),
    ('import importlib.util\nimportlib.util.find_spec("torch")', [(2, 'importlib.util.find_spec("torch")')]),
    ('__import__("torch")', [(1, '__import__("torch")')]),
    ('import builtins\nbuiltins.__import__("torch")', [(2, 'builtins.__import__("torch")')]),
    ('import pytest\npytest.importorskip("torch")', [(2, 'pytest.importorskip("torch")')]),
    ('import importlib as il\nload = il.import_module\nagain = load\nagain("torch.nn")',
     [(4, 'importlib.import_module("torch.nn")')]),
    ('import importlib\ngetattr(importlib, "import_module")("torch")',
     [(2, 'importlib.import_module("torch")')]),
    ('import pkgutil\npkgutil.find_loader("torch")', [(2, 'pkgutil.find_loader("torch")')]),
    ('import pkgutil as pu\npu.resolve_name("torch.nn:Linear")',
     [(2, 'pkgutil.resolve_name("torch.nn:Linear")')]),
    # variables, attributes, string concatenations, and formatting
    ('import importlib\nM = "tor" + "ch"\nimportlib.import_module(name=M)',
     [(3, 'importlib.import_module("torch")')]),
    ('import importlib\nclass X:\n    def f(self):\n        self.mod = "tor" + "ch"\n        self.imp = importlib.import_module\n        self.imp(self.mod)',
     [(6, 'importlib.import_module("torch")')]),
    ('import importlib\na = "tor"\nb = "ch"\nimportlib.import_module(f"{a}{b}")',
     [(4, 'importlib.import_module("torch")')]),
    ('import importlib\nimportlib.import_module("".join(["tor", "ch"]))',
     [(2, 'importlib.import_module("torch")')]),
    ('import importlib\nimportlib.import_module("%s%s" % ("tor", "ch"))',
     [(2, 'importlib.import_module("torch")')]),
    ('import importlib\nimportlib.import_module("%(a)s.%(b)s" % {"a": "torch", "b": "nn"})',
     [(2, 'importlib.import_module("torch.nn")')]),
    ('import importlib\nimportlib.import_module("{}{}".format("tor", "ch"))',
     [(2, 'importlib.import_module("torch")')]),
    ('import importlib\nimportlib.import_module("{pkg}.{sub}".format(pkg="torch", sub="cuda"))',
     [(2, 'importlib.import_module("torch.cuda")')]),
    # dynamic exec / eval and sys.modules lookups
    ('exec("import torch")', [(1, "exec (import torch)")]),
    ('eval("__import__(\'torch\')")', [(1, 'eval (__import__("torch"))')]),
    ('import builtins\nbuiltins.exec("from %s import nn" % "torch")',
     [(2, "builtins.exec (from torch import)")]),
    ('import sys\nsys.modules["torch"]', [(2, 'sys.modules["torch"]')]),
    ('import sys\nsys.modules.get("torch.nn")', [(2, 'sys.modules.get("torch.nn")')]),
    ('from sys import modules as mods\nmods["{}".format("torch")]',
     [(2, 'sys.modules["torch"]')]),
    # subprocess invocations
    ('import subprocess, sys\nsubprocess.run([sys.executable, "-c", "import torch"])',
     [(2, "subprocess.run -c (import torch)")]),
    ('import subprocess as sp, sys\ncmd = [sys.executable, "-c", "from torch import nn"]\nsp.check_output(cmd)',
     [(3, "subprocess.check_output -c (from torch import)")]),
    ('import subprocess, sys\nsubprocess.Popen([sys.executable, "-m", "tor" + "ch"])',
     [(2, 'subprocess.Popen -m "torch"')]),
    ('import os\nos.system("python3 -c \'import torch\'")',
     [(2, "os.system: subprocess -c (import torch)")]),
])
def test_src_scanner_rejects_torch_imports(source: str, expected: list[tuple[int, str]]) -> None:
    assert scan_torch_imports(source) == expected


@pytest.mark.parametrize("source", [
    '"""PyTorch equivalent: import torch; torch.float32"""\n# import torch\n',
    'import sys\nassert "torch" not in sys.modules',
    'import sys\nsys.modules["nbxtensor"]\nsys.modules.get("nbxtensor.backend.launcher")',
    'exec("x = 1 + 2")\neval("1 + 2")',
    'import importlib\nimportlib.import_module("%s.%s" % ("nbxtensor", "ops"))',
    'import importlib\nimportlib.import_module("{}.{}".format("nbxtensor", "functional"))',
    'DTYPES = {"fp16": "torch.float16", "fp32": "torch.float32"}\nOP = "aten::add.Tensor"',
    "import torchless\nfrom torchless.nn import x",
    "from .torch import reference\nfrom . import torch",
    'import importlib\nimportlib.import_module("nbxtensor.nn.functional")',
    'import subprocess\nsubprocess.run(["sysctl", "-n", "hw.ncpu"])',
    'import subprocess, sys\nsubprocess.Popen([sys.executable, "-m", "nbxtensor._impl.ops.ew_proof_child"])',
    's = "a"\nwhile True:\n    s = s + "b"',
])
def test_src_scanner_allows_docs_and_interface_strings(source: str) -> None:
    assert scan_torch_imports(source) == []


@pytest.mark.parametrize("cargo_src", [
    '[dependencies]\ntch = "0.14"\n',
    '[dependencies]\nmy_torch = { package = "libtorch-sys", version = "0.1" }\n',
    '[package]\nlinks = "libtorch"\n',
    '[dependencies.tch]\nversion = "0.14"\n',
    '[dev-dependencies.torch-sys]\nversion = "0.1"\n',
    '[build-dependencies.libtorch]\nversion = "0.2"\n',
    '[target.\'cfg(unix)\'.dependencies.tch]\nversion = "0.14"\n',
    '[target.x86_64-unknown-linux-gnu.dependencies.torch]\nversion = "0.1"\n',
])
def test_cargo_scanner_rejects_torch_crates(cargo_src: str) -> None:
    assert scan_cargo_toml(cargo_src)


@pytest.mark.parametrize("cargo_src", [
    '# No PyTorch or tch dependency\n[dependencies]\npyo3 = "0.23"\nlibloading = "0.8"\n',
    '[dependencies.pyo3]\nversion = "0.23"\n[target.\'cfg(target_os = "macos")\'.dependencies.objc2]\nversion = "0.5"\n',
    '# [dependencies.tch]\n# version = "0.14"\n',
])
def test_cargo_scanner_allows_clean_manifest(cargo_src: str) -> None:
    assert scan_cargo_toml(cargo_src) == []


@pytest.mark.parametrize("rust_src", [
    "extern crate tch;\n",
    "use tch::Tensor;\n",
    "fn f() { let _ = libtorch::init(); }\n",
    'fn f(py: Python) { let _ = py.import("torch"); }\n',
    'fn f(py: Python) { let _ = PyModule::import_bound(py, "torch.nn"); }\n',
    'fn f(py: Python) {\n    let _ = py.import(\n        "torch"\n    );\n}\n',
    'fn f(py: Python) {\n    let _ = PyModule::import_bound(\n        py,\n        "torch.nn"\n    );\n}\n',
    'fn f(py: Python) { let _url = "http://example.com"; let _ = py.import("torch"); }\n',
    'fn f(py: Python) { let _url = r#"https://example.com"#; let _ = py.import("torch"); }\n',
    'fn f() { let _ = unsafe { Library::new("libtorch_cpu.so") }; }\n',
    'fn main() { println!("cargo:rustc-link-lib=torch"); }\n',
    'fn main() { println!("cargo:rustc-link-lib=dylib=torch_cpu"); }\n',
    'fn main() { println!("cargo:rustc-link-lib=static=torch_cuda"); }\n',
    'fn main() { println!("cargo:rustc-link-lib=dylib=c10"); }\n',
    'fn main() { println!("cargo:rustc-link-lib=static=libtorch"); }\n',
])
def test_rust_scanner_rejects_torch_usage(rust_src: str) -> None:
    assert scan_rust_source(rust_src)


@pytest.mark.parametrize("rust_src", [
    """
    // Inspired by PyTorch; never calls tch::Tensor or py.import("torch").
    /* Multi-line comment mentioning libtorch and extern crate tch */
    fn dispatch_scratch(x: usize) -> usize {
        match x {
            0 => 1,
            other => other,
        }
    }
    """,
    'fn main() { println!("cargo:rustc-link-lib=framework=Metal"); }\n',
    'fn main() { println!("cargo:rustc-link-lib=dylib=cublas"); }\n',
    'fn f() { let _url = "http://example.com"; // py.import("torch")\n}\n',
    'fn f(py: Python) {\n    let _ = py.import(\n        "nbxtensor"\n    );\n}\n',
])
def test_rust_scanner_allows_comments_and_normal_identifiers(rust_src: str) -> None:
    assert scan_rust_source(rust_src) == []
