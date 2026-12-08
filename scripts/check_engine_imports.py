"""Contract helper: verify every `nbxtensor` import in an engine source tree is public and documented."""
from __future__ import annotations

import ast
import importlib
import inspect
import json
import sys
from pathlib import Path
from typing import Dict, List, Tuple


def check_engine_imports(engine_src_root: str | Path) -> Dict[str, object]:
    """Scan `engine_src_root` (excluding `pytorch/`) and verify every `nbxtensor` import is in `__all__` and documented."""
    root = Path(engine_src_root)
    missing_all: List[Tuple[str, int, str, str]] = []
    missing_attr: List[Tuple[str, int, str, str, str]] = []
    missing_doc: List[Tuple[str, int, str, str]] = []
    checked = 0

    for path in sorted(root.rglob("*.py")):
        rel = path.relative_to(root).as_posix()
        if rel.startswith("pytorch/") or "/pytorch/" in rel:
            continue
        tree = ast.parse(path.read_text(encoding="utf-8", errors="replace"))
        for node in ast.walk(tree):
            if not isinstance(node, ast.ImportFrom) or not node.module:
                continue
            if node.module != "nbxtensor" and not node.module.startswith("nbxtensor."):
                continue
            mod = importlib.import_module(node.module)
            mod_all = set(getattr(mod, "__all__", ()))
            for alias in node.names:
                if alias.name == "*":
                    continue
                checked += 1
                if alias.name not in mod_all:
                    missing_all.append((rel, node.lineno, node.module, alias.name))
                try:
                    obj = getattr(mod, alias.name)
                except Exception as exc:
                    missing_attr.append((rel, node.lineno, node.module, alias.name, repr(exc)))
                    continue
                if not inspect.getdoc(obj):
                    missing_doc.append((rel, node.lineno, node.module, alias.name))

    return {
        "checked": checked,
        "missing_all": missing_all,
        "missing_attr": missing_attr,
        "missing_doc": missing_doc,
        "ok": not (missing_all or missing_attr or missing_doc),
    }


def main(argv: List[str] | None = None) -> int:
    """CLI entrypoint for engine CI: pass the engine `src/neurobrix` directory path."""
    args = sys.argv[1:] if argv is None else argv
    if len(args) != 1:
        print("usage: check_engine_imports.py <path-to-src/neurobrix>", file=sys.stderr)
        return 2
    res = check_engine_imports(args[0])
    print(json.dumps(res, indent=2))
    return 0 if res["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
