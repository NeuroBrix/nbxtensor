"""CI gate: every Triton kernel declares a unique, backend-neutral stable name (#1959).

Enforces Mac + Antigravity's 4-part contract (fails red until nbxtensor._impl.kernel_identity lands):
1. Every JIT kernel under ops and memory (unwrapping Autotuner / Heuristics via .fn) declares @kernel_identity.
2. Declared names are globally unique.
3. Every name matches ^[a-z][a-z0-9_]*(\\.[a-z][a-z0-9_]*)*$ with no forbidden vendor/module words.
4. kernel_identity.names() matches the walked kernel set and kernel(name) resolves back to it.
"""

from __future__ import annotations

import importlib
import pkgutil
import re
from pathlib import Path

_NAME_RE = re.compile(r"^[a-z][a-z0-9_]*(\.[a-z][a-z0-9_]*)*$")
_FORBIDDEN_WORDS = ("cuda", "triton", "hip", "rocm", "metal", "apple", "nbx", "ops", "kernel")


def _unwrap_jit(obj):
    """Through autotune / heuristics wrappers down to the jit function, which also holds a `fn` (its Python body):
    the walk stops AT the jit function."""
    seen = set()
    cur = obj
    while id(cur) not in seen and hasattr(cur, "fn") and not _is_jit_kernel(cur):
        seen.add(id(cur))
        cur = cur.fn
    return cur


def _is_jit_kernel(obj) -> bool:
    """A jit function of any kind: Triton's and Gluon's (`GluonJITFunction` subclasses `JITFunction`)."""
    return any(c.__name__ == "JITFunction" and c.__module__.startswith("triton") for c in type(obj).__mro__)


def _walk_kernels() -> dict[str, object]:
    src_root = Path(__file__).resolve().parents[1] / "src" / "nbxtensor"
    ops_pkg = "nbxtensor._impl.ops" if (src_root / "_impl" / "ops").is_dir() else "nbxtensor.ops"
    kernels: dict[str, object] = {}
    for root_name in (ops_pkg, "nbxtensor.memory"):
        pkg = importlib.import_module(root_name)
        for mod_info in pkgutil.walk_packages(pkg.__path__, prefix=f"{root_name}."):
            mod = importlib.import_module(mod_info.name)
            for attr_name, val in vars(mod).items():
                inner = _unwrap_jit(val)
                # ours only: a jit function Triton itself defines (`triton.language.standard.zeros_like`, imported
                # into a kernel file) is not a library kernel
                if _is_jit_kernel(inner) and getattr(inner.fn, "__module__", "").startswith("nbxtensor."):
                    kernels[f"{mod_info.name}.{attr_name}"] = inner
    return kernels


def test_every_kernel_declares_unique_stable_backend_neutral_name() -> None:
    """Every kernel under ops and memory must declare a unique, valid, backend-neutral stable name."""
    from nbxtensor._impl import kernel_identity as ki

    walked = _walk_kernels()
    assert walked, "No JIT kernels found under ops or memory packages"

    missing: list[str] = []
    invalid: list[str] = []
    seen_names: dict[str, str] = {}
    duplicates: list[str] = []

    for qual, fn in sorted(walked.items()):
        name = getattr(fn, "__kernel_name__", None)
        if not name:
            missing.append(qual)
            continue
        assert ki.name_of(fn) == name, f"name_of({qual}) != __kernel_name__ ({name!r})"
        if not _NAME_RE.fullmatch(name):
            invalid.append(f"{qual}: {name!r} fails regex")
        words = set(re.split(r"[._]", name))           # whole words: `loops` is no `ops`
        bad_words = [w for w in _FORBIDDEN_WORDS if w in words]
        if bad_words:
            invalid.append(f"{qual}: {name!r} contains forbidden words {bad_words}")
        # one kernel bound under several module paths (re-imported) is one kernel; two kernels under one name are not
        if name in seen_names and walked[seen_names[name]] is not fn:
            duplicates.append(f"{name!r}: {seen_names[name]} vs {qual}")
        seen_names.setdefault(name, qual)
        assert _unwrap_jit(ki.kernel(name)) is fn, f"kernel({name!r}) did not resolve back to {qual}"

    assert not missing, f"Kernels missing @kernel_identity: {missing}"
    assert not invalid, f"Invalid kernel names: {invalid}"
    assert not duplicates, f"Duplicate kernel names: {duplicates}"
    assert set(ki.names()) == set(seen_names.keys()), "Registry names() differs from walked kernel set"
