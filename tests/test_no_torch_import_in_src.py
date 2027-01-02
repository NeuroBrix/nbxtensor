"""Static AST and native-source guard: nbxtensor src/ and native/ never import or call PyTorch.

Mentions of PyTorch in comments, docstrings, or dtype/operator interface strings such as
`"torch.float32"` or `"aten::add"` are allowed; importing `torch` (directly, dynamically,
via aliases, string concatenation, or subprocess) or linking/calling `torch`/`libtorch`/`tch`
in `native/` is strictly forbidden.
"""
from __future__ import annotations

import ast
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
            return {node.id} if node.id in ("__import__", "getattr") else set()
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
        return set()


def _scan_inline_python(snippet: str) -> list[str]:
    """Return forms of torch imports found inside a Python -c snippet."""
    try:
        sub_hits = scan_torch_imports(snippet, filename="<subprocess>")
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
    """Return (line, form) for every import, lookup, or subprocess import of torch in `source`."""
    tree = ast.parse(source, filename=filename)
    names = _Names(tree)
    hits: list[tuple[int, str]] = []

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            hits += [(node.lineno, f"import {a.name}") for a in node.names if _is_torch(a.name)]
        elif isinstance(node, ast.ImportFrom) and node.module and not node.level and _is_torch(node.module):
            hits.append((node.lineno, f"from {node.module} import"))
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


_RUST_BLOCK_COMMENT_RE = re.compile(r"/\*.*?\*/", re.S)
_RUST_LINE_COMMENT_RE = re.compile(r"//[^\n]*")
_CARGO_TORCH_DEP_RE = re.compile(
    r'^\s*(?:torch|libtorch|tch|tch-sys|torch-sys|libtorch-sys)\s*='
    r'|package\s*=\s*"(?:torch|libtorch|tch|tch-sys|torch-sys|libtorch-sys)"'
    r'|links\s*=\s*"(?:torch|libtorch|tch)"',
    re.I,
)
_RUST_TORCH_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("extern crate", re.compile(r"\bextern\s+crate\s+(?:tch|torch|libtorch)\b")),
    ("use crate", re.compile(r"\buse\s+(?:::)?(?:tch|torch|libtorch)(?:::|;|\s+as\b)")),
    ("crate path", re.compile(r"\b(?:tch|torch|libtorch)::")),
    ("link libtorch", re.compile(r"cargo:rustc-link-lib=[^\n]*(?:torch|libtorch|tch)\b", re.I)),
    ("link attribute", re.compile(r'#\[link\([^)]*name\s*=\s*"[^"]*(?:torch|libtorch)[^"]*"', re.I)),
    ("dynamic libtorch", re.compile(r'"[^"]*libtorch[^"]*"', re.I)),
    ("pyo3 import torch", re.compile(r'\bimport(?:_bound)?\s*\([^)]*"torch(?:\.[^"]*)?"')),
)


def _strip_rust_comments(source: str) -> str:
    """Replace Rust comments with spaces/newlines while preserving line numbers."""
    def _blank(match: re.Match[str]) -> str:
        return "".join("\n" if ch == "\n" else " " for ch in match.group(0))

    no_block = _RUST_BLOCK_COMMENT_RE.sub(_blank, source)
    return _RUST_LINE_COMMENT_RE.sub(_blank, no_block)


def scan_cargo_toml(source: str) -> list[tuple[int, str]]:
    """Return (line, detail) if a Cargo.toml declares a torch/libtorch/tch crate or link."""
    hits: list[tuple[int, str]] = []
    for lineno, raw in enumerate(source.splitlines(), start=1):
        line = raw.split("#", 1)[0]
        if _CARGO_TORCH_DEP_RE.search(line):
            hits.append((lineno, line.strip()))
    return hits


def scan_rust_source(source: str) -> list[tuple[int, str]]:
    """Return (line, kind) if Rust source links, imports, or calls torch/libtorch/tch."""
    cleaned = _strip_rust_comments(source)
    hits: list[tuple[int, str]] = []
    for lineno, line in enumerate(cleaned.splitlines(), start=1):
        for label, pattern in _RUST_TORCH_PATTERNS:
            if pattern.search(line):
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
    # variables, attributes, and string concatenations
    ('import importlib\nM = "tor" + "ch"\nimportlib.import_module(name=M)',
     [(3, 'importlib.import_module("torch")')]),
    ('import importlib\nclass X:\n    def f(self):\n        self.mod = "tor" + "ch"\n        self.imp = importlib.import_module\n        self.imp(self.mod)',
     [(6, 'importlib.import_module("torch")')]),
    ('import importlib\na = "tor"\nb = "ch"\nimportlib.import_module(f"{a}{b}")',
     [(4, 'importlib.import_module("torch")')]),
    ('import importlib\nimportlib.import_module("".join(["tor", "ch"]))',
     [(2, 'importlib.import_module("torch")')]),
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
])
def test_cargo_scanner_rejects_torch_crates(cargo_src: str) -> None:
    assert scan_cargo_toml(cargo_src)


def test_cargo_scanner_allows_clean_manifest() -> None:
    manifest = '# No PyTorch or tch dependency\n[dependencies]\npyo3 = "0.23"\nlibloading = "0.8"\n'
    assert scan_cargo_toml(manifest) == []


@pytest.mark.parametrize("rust_src", [
    "extern crate tch;\n",
    "use tch::Tensor;\n",
    "fn f() { let _ = libtorch::init(); }\n",
    'fn f(py: Python) { let _ = py.import("torch"); }\n',
    'fn f(py: Python) { let _ = PyModule::import_bound(py, "torch.nn"); }\n',
    'fn f() { let _ = unsafe { Library::new("libtorch_cpu.so") }; }\n',
    'fn main() { println!("cargo:rustc-link-lib=torch"); }\n',
])
def test_rust_scanner_rejects_torch_usage(rust_src: str) -> None:
    assert scan_rust_source(rust_src)


def test_rust_scanner_allows_comments_and_normal_identifiers() -> None:
    rust_src = """
    // Inspired by PyTorch; never calls tch::Tensor or py.import("torch").
    /* Multi-line comment mentioning libtorch and extern crate tch */
    fn dispatch_scratch(x: usize) -> usize {
        match x {
            0 => 1,
            other => other,
        }
    }
    """
    assert scan_rust_source(rust_src) == []
