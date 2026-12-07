"""The audit of nbxtensor's public face: every public function and class the library defines, and where a user meets it.

A name is public when neither it nor any part of its module path starts with an underscore (DESIGN rule 10); a Triton
kernel (`@triton.jit`) is the library's machinery, counted apart, never a public name. For each public name the audit
says:

  face      `top` (`nbxtensor.<name>`), `ns:<package>` (in the `__all__` of a public package such as
            `nbxtensor.memory`, as `torch.cuda`), or `module` (reachable only through its defining module's path)
  __all__   the defining module states the name in its `__all__` (`-` when the module has no `__all__`)
  API.md    the name is written in docs/API.md; `example` when a fenced code block of API.md calls it
  tested    a file under tests/ names it

Run:  PYTHONPATH=src python tools/api_audit.py [--markdown OUT] [--summary]
It imports the package and its public packages (no device is opened by an import) and reads every module's source.
"""
from __future__ import annotations

import argparse
import ast
import importlib
import pathlib
import re
import sys
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

ROOT = pathlib.Path(__file__).resolve().parent.parent
SRC = ROOT / "src" / "nbxtensor"


@dataclass(frozen=True)
class Row:
    module: str
    name: str
    kind: str
    face: str
    in_all: str
    api: str
    tested: str


def _public_modules() -> List[Tuple[str, pathlib.Path]]:
    """(dotted name, path) of every module whose path has no private part."""
    out = []
    for p in sorted(SRC.rglob("*.py")):
        parts = p.relative_to(SRC.parent).with_suffix("").parts
        if any(x.startswith("_") and x != "__init__" for x in parts):
            continue
        dotted = ".".join(parts[:-1] if parts[-1] == "__init__" else parts)
        out.append((dotted, p))
    return out


def _is_kernel(node) -> bool:
    return any("jit" in ast.unparse(d) for d in getattr(node, "decorator_list", ()))


def _defined(tree) -> List[Tuple[str, str]]:
    """(name, kind) of the public functions and classes a module defines at its top level, kernels left out."""
    out = []
    for n in tree.body:
        if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) and not n.name.startswith("_") \
                and not _is_kernel(n):
            out.append((n.name, "class" if isinstance(n, ast.ClassDef) else "function"))
    return out


def _static_all(tree) -> Optional[List[str]]:
    """The module's literal `__all__`, None when it states none (a computed one is read at import, `_faces`)."""
    for n in tree.body:
        if isinstance(n, (ast.Assign, ast.AnnAssign)):
            targets = n.targets if isinstance(n, ast.Assign) else [n.target]
            if n.value is not None and any(getattr(t, "id", "") == "__all__" for t in targets):
                try:
                    return [x for x in ast.literal_eval(n.value) if isinstance(x, str)]
                except ValueError:
                    return None
    return None


def _faces(packages: List[str]) -> Dict[Tuple[str, str], str]:
    """(defining module, name) -> the face a user meets it by: `top`, else the first public package exporting it."""
    faces: Dict[Tuple[str, str], str] = {}
    for pkg in ["nbxtensor", *packages]:
        try:
            mod = importlib.import_module(pkg)
        except Exception as e:                              # an import that needs a device is a finding, said
            print(f"api_audit: {pkg} does not import here ({type(e).__name__}: {e})", file=sys.stderr)
            continue
        for name in getattr(mod, "__all__", ()) or ():
            try:
                obj = getattr(mod, name)
            except Exception:
                continue
            home = getattr(obj, "__module__", None)
            if home is None:
                continue
            key = (home, getattr(obj, "__name__", name))
            faces.setdefault(key, "top" if pkg == "nbxtensor" else f"ns:{pkg[len('nbxtensor.'):]}")
    return faces


def _api_words() -> Tuple[set, set]:
    """The words of API.md, and the names called inside its fenced code blocks."""
    text = (ROOT / "docs" / "API.md").read_text()
    words = set(re.findall(r"[A-Za-z_][A-Za-z0-9_]*", text))
    called = set()
    for block in re.findall(r"```[a-z]*\n(.*?)```", text, flags=re.S):
        called |= set(re.findall(r"([A-Za-z_][A-Za-z0-9_]*)\s*\(", block))
    return words, called


def _test_words() -> set:
    words = set()
    for p in (ROOT / "tests").rglob("*.py"):
        words |= set(re.findall(r"[A-Za-z_][A-Za-z0-9_]*", p.read_text(errors="replace")))
    return words


def audit() -> Tuple[List[Row], int]:
    mods = _public_modules()
    packages = sorted({d for d, p in mods if p.name == "__init__.py" and d != "nbxtensor"})
    faces = _faces(packages)
    api_words, api_called = _api_words()
    tests = _test_words()
    rows, kernels = [], 0
    for dotted, path in mods:
        tree = ast.parse(path.read_text())
        kernels += sum(1 for n in tree.body if isinstance(n, ast.FunctionDef) and _is_kernel(n))
        declared = _static_all(tree)
        for name, kind in _defined(tree):
            face = faces.get((dotted, name), "module")
            in_all = "-" if declared is None else ("yes" if name in declared else "no")
            api = "example" if name in api_called else ("yes" if name in api_words else "no")
            rows.append(Row(dotted, name, kind, face, in_all, api, "yes" if name in tests else "no"))
    return rows, kernels


def summary(rows: List[Row], kernels: int) -> str:
    from collections import Counter
    n = len(rows)
    face = Counter(r.face.split(":")[0] for r in rows)
    lines = [f"public names: {n} ({sum(r.kind == 'class' for r in rows)} classes), Triton kernels apart: {kernels}",
             "face: " + ", ".join(f"{k} {v}" for k, v in sorted(face.items())),
             f"in their module's __all__: {sum(r.in_all == 'yes' for r in rows)}; module states no __all__: "
             f"{sum(r.in_all == '-' for r in rows)}; left out of a stated __all__: {sum(r.in_all == 'no' for r in rows)}",
             f"API.md: with an example {sum(r.api == 'example' for r in rows)}, named only "
             f"{sum(r.api == 'yes' for r in rows)}, absent {sum(r.api == 'no' for r in rows)}",
             f"named by a test: {sum(r.tested == 'yes' for r in rows)}, by none: {sum(r.tested == 'no' for r in rows)}"]
    return "\n".join(lines)


def markdown(rows: List[Row], kernels: int) -> str:
    out = ["# nbxtensor public face audit (tools/api_audit.py)", "", "```", summary(rows, kernels), "```", "",
           "| module | name | kind | face | in __all__ | API.md | tested |", "|---|---|---|---|---|---|---|"]
    out += [f"| `{r.module}` | `{r.name}` | {r.kind} | {r.face} | {r.in_all} | {r.api} | {r.tested} |" for r in rows]
    return "\n".join(out) + "\n"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=(__doc__ or "").split("\n")[0])
    ap.add_argument("--markdown", help="write the full table here")
    ap.add_argument("--summary", action="store_true", help="print the counts")
    a = ap.parse_args(argv)
    rows, kernels = audit()
    if a.markdown:
        pathlib.Path(a.markdown).write_text(markdown(rows, kernels))
    if a.summary or not a.markdown:
        print(summary(rows, kernels))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
