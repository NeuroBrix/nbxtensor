"""The environment of a child process that must import the very library this process imports: the source tree's `src`
when the library under test is the source tree, and never the source tree when it is an installed wheel."""
from __future__ import annotations

import os
from pathlib import Path

import nbxtensor

SRC = Path(__file__).resolve().parents[1] / "src"


def child_env(**more: str) -> dict:
    """`os.environ` and `more`, `PYTHONPATH` naming `src` when this process imports the library from there; otherwise
    `src` is taken out of it, and the child finds the installed wheel."""
    kept = [p for p in os.environ.get("PYTHONPATH", "").split(os.pathsep) if p and Path(p).resolve() != SRC.resolve()]
    if Path(nbxtensor.__file__).resolve().is_relative_to(SRC.resolve()):
        kept.insert(0, str(SRC))
    env = {**os.environ, **more, "PYTHONPATH": os.pathsep.join(kept)}
    if not kept:
        del env["PYTHONPATH"]
    return env
