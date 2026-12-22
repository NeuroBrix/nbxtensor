# Copyright (c) 2026 Hocine Benkelaya - NeuroBrix / nbxtensor (Apache-2.0)
"""Single loader for the compiled `_nbxtensor_native` Rust extension.

ZERO FALLBACK: raises ``RuntimeError`` by name whenever ``_nbxtensor_native`` is absent, fails to load (corrupted
binary, wrong ABI, missing symbol), or was compiled from another native source than the one it serves.

The module carries the fingerprint of the source it is compiled from (`native/build.rs`). In a source tree (a checkout,
an editable install) the same fingerprint is computed over `native/` and the two must be equal. An installed wheel
holds no native source: its module and its Python files were built together and pip records the hash of each, so there
the module must carry a fingerprint, and the package's own version.
"""
from __future__ import annotations

import hashlib
import importlib
from pathlib import Path
from typing import Optional

#: the module already compared with its source: once per process
_verified = None


def native_source_fingerprint(native: Path) -> str:
    """The sha256 of the native crate's source (`Cargo.toml`, `build.rs`, `src/*.rs`), line ends as LF. The same walk
    as `native/build.rs`."""
    digest = hashlib.sha256()
    names = ["Cargo.toml", "build.rs", *(f"src/{p.name}" for p in (native / "src").glob("*.rs"))]
    for name in sorted(names):
        for part in (name.encode(), (native / name).read_bytes().replace(b"\r\n", b"\n")):
            digest.update(len(part).to_bytes(8, "little"))
            digest.update(part)
    return digest.hexdigest()


def native_source_tree(package: Path) -> Optional[Path]:
    """The `native/` directory of the source tree `package` (`<tree>/src/nbxtensor`) belongs to, None for an installed
    wheel."""
    native = package.parent.parent / "native"
    return native if package.parent.name == "src" and (native / "Cargo.toml").is_file() else None


def refuse_a_stale_module(module, package: Path, version: str) -> None:
    """Raise when `module` was not compiled from the source it serves."""
    carried = getattr(module, "SOURCE_FINGERPRINT", None)
    native = native_source_tree(package)
    where = getattr(module, "__file__", "nbxtensor._nbxtensor_native")
    if native is None:
        built = getattr(module, "CRATE_VERSION", None)
        if carried is None or built != version:
            raise RuntimeError(
                f"ZERO FALLBACK: stale native module: {where} was built for nbxtensor {built or 'of an earlier version'}"
                f", and this package is {version}. Reinstall the wheel: python -m pip install --force-reinstall "
                f"--no-deps nbxtensor=={version}")
        return
    expected = native_source_fingerprint(native)
    if carried != expected:
        raise RuntimeError(
            f"ZERO FALLBACK: stale native module: {where} was compiled from native source "
            f"{carried[:12] if carried else 'older than its fingerprint'}, and {native} is {expected[:12]}. "
            f"Recompile it: python -m pip install --no-deps -e {native.parent}")


def load_native():
    """Import and return ``nbxtensor._nbxtensor_native``, or raise loudly if unavailable or stale."""
    global _verified
    try:
        module = importlib.import_module("nbxtensor._nbxtensor_native")
    except (ImportError, OSError) as exc:
        raise RuntimeError(
            "ZERO FALLBACK: compiled extension 'nbxtensor._nbxtensor_native' is not built "
            f"or failed to load ({exc}). Install a prebuilt nbxtensor wheel or build from "
            "source with maturin (pip install -e .)."
        ) from exc
    if module is not _verified:
        from nbxtensor import __version__
        refuse_a_stale_module(module, Path(__file__).resolve().parent, __version__)
        _verified = module
    return module
