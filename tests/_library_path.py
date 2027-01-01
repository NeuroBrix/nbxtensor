"""The environment of a child process that must import the very library this process imports: the source tree's `src`
when the library under test is the source tree, and never the source tree when it is an installed wheel."""
from __future__ import annotations

import os
import site
import sysconfig
from pathlib import Path

import nbxtensor

SRC = Path(__file__).resolve().parents[1] / "src"


def _standard_site_dirs() -> set[Path]:
    """Return resolved standard site-packages directories of the active interpreter."""
    dirs: set[Path] = set()
    try:
        for p in site.getsitepackages():
            dirs.add(Path(p).resolve())
    except (OSError, AttributeError):
        pass
    try:
        user_site = site.getusersitepackages()
        if user_site:
            dirs.add(Path(user_site).resolve())
    except (OSError, AttributeError):
        pass
    for key in ("purelib", "platlib"):
        val = sysconfig.get_paths().get(key)
        if val:
            dirs.add(Path(val).resolve())
    return dirs


def child_env(*extra_paths: str | os.PathLike, **more: str) -> dict:
    """`os.environ` and `more`, `PYTHONPATH` naming `src` when this process imports the library from there; otherwise
    `src` is taken out of it, and the child finds the installed wheel.

    Optional positional `extra_paths` (e.g. `HERE` for test helper modules) are prefixed without duplicates. Passing
    the repository `src` directory (or any path inside it) in `extra_paths` raises `ValueError` so a test can never
    shadow an installed wheel with the unbuilt source tree."""
    src_resolved = SRC.resolve()

    ordered: list[str] = []
    seen: set[Path] = set()
    for raw in extra_paths:
        if not raw:
            continue
        p_path = Path(raw)
        p_res = p_path.resolve()
        if p_res == src_resolved or p_res.is_relative_to(src_resolved):
            raise ValueError(
                f"child_env refuses extra_path inside repository src ({raw!r}): "
                "do not shadow an installed wheel with the source tree"
            )
        if p_res not in seen:
            seen.add(p_res)
            ordered.append(str(p_path))

    lib_file = Path(nbxtensor.__file__).resolve()
    if lib_file.is_relative_to(src_resolved):
        if src_resolved not in seen:
            seen.add(src_resolved)
            ordered.append(str(SRC))
    else:
        lib_root = lib_file.parents[1]
        if lib_root not in _standard_site_dirs() and lib_root not in seen:
            seen.add(lib_root)
            ordered.append(str(lib_root))

    for entry in os.environ.get("PYTHONPATH", "").split(os.pathsep):
        if not entry:
            continue
        e_res = Path(entry).resolve()
        if e_res == src_resolved:
            continue
        if e_res not in seen:
            seen.add(e_res)
            ordered.append(entry)

    env = {**os.environ, **more}
    if ordered:
        env["PYTHONPATH"] = os.pathsep.join(ordered)
    else:
        env.pop("PYTHONPATH", None)
    return env
