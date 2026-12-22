"""A native module compiled from another source than the one it serves is refused at load, by name, with the command
that recompiles it. On 2026-12-22 a module three days older than its source ran a Mac's replays without a word: the
native guard those replays were for was not in it.

What this test would do if the code were wrong: a loader that compares nothing, or that lets a module without a
fingerprint through, fails the refusals; a walk that differs between `native/build.rs` and the loader fails the first
cell, on the module this very suite runs. No card: the refused modules are stand-ins, the trees are in a temp folder."""
from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest

import nbxtensor
from nbxtensor import _native_loader as L

PACKAGE = Path(L.__file__).resolve().parent


@pytest.fixture
def tree(tmp_path):
    """A source tree: `src/nbxtensor` and `native/`."""
    (tmp_path / "src" / "nbxtensor").mkdir(parents=True)
    (tmp_path / "native" / "src").mkdir(parents=True)
    for name in ("Cargo.toml", "build.rs", "src/lib.rs", "src/pool.rs"):
        (tmp_path / "native" / name).write_bytes(f"// {name}\n".encode())
    return tmp_path


def _module(fingerprint=None, version=None):
    names = {"__file__": "/x/_nbxtensor_native.so", "SOURCE_FINGERPRINT": fingerprint, "CRATE_VERSION": version}
    return SimpleNamespace(**{k: v for k, v in names.items() if v is not None})


def test_the_running_module_carries_the_fingerprint_the_loader_computes():
    native = L.native_source_tree(PACKAGE)
    if native is None:
        pytest.skip("an installed wheel holds no native source")
    assert L.load_native().SOURCE_FINGERPRINT == L.native_source_fingerprint(native)


@pytest.mark.parametrize("name", ["Cargo.toml", "build.rs", "src/lib.rs", "src/pool.rs"])
def test_a_change_of_any_source_file_makes_the_module_stale(tree, name):
    package = tree / "src" / "nbxtensor"
    module = _module(L.native_source_fingerprint(tree / "native"))
    L.refuse_a_stale_module(module, package, "0.2.0")
    (tree / "native" / name).write_bytes(b"// changed\n")
    with pytest.raises(RuntimeError, match="stale native module") as refusal:
        L.refuse_a_stale_module(module, package, "0.2.0")
    assert f"pip install --no-deps -e {tree}" in str(refusal.value)


def test_a_file_added_or_renamed_makes_it_stale(tree):
    before = L.native_source_fingerprint(tree / "native")
    pool = tree / "native" / "src" / "pool.rs"
    pool.rename(pool.with_name("slab.rs"))
    renamed = L.native_source_fingerprint(tree / "native")
    (tree / "native" / "src" / "new.rs").write_bytes(b"")
    assert len({before, renamed, L.native_source_fingerprint(tree / "native")}) == 3


def test_line_ends_are_not_a_change(tree):
    before = L.native_source_fingerprint(tree / "native")
    (tree / "native" / "src" / "lib.rs").write_bytes(b"// src/lib.rs\r\n")
    assert L.native_source_fingerprint(tree / "native") == before


def test_a_module_older_than_the_fingerprint_is_refused_in_a_tree_and_in_a_wheel(tree):
    with pytest.raises(RuntimeError, match="stale native module"):
        L.refuse_a_stale_module(_module(), tree / "src" / "nbxtensor", "0.2.0")
    with pytest.raises(RuntimeError, match="stale native module"):
        L.refuse_a_stale_module(_module(version="0.2.0"), tree / "site-packages" / "nbxtensor", "0.2.0")


def test_an_installed_wheel_holds_its_module_to_the_package_version(tree):
    installed = tree / "site-packages" / "nbxtensor"
    L.refuse_a_stale_module(_module("f" * 64, "0.2.0"), installed, "0.2.0")
    with pytest.raises(RuntimeError, match="stale native module.*0.1.9.*0.2.0"):
        L.refuse_a_stale_module(_module("f" * 64, "0.1.9"), installed, "0.2.0")


def test_load_native_asks_before_it_returns_the_module(monkeypatch):
    monkeypatch.setattr(L, "_verified", None)
    monkeypatch.setattr(L.importlib, "import_module", lambda name: _module())
    with pytest.raises(RuntimeError, match="stale native module"):
        L.load_native()
    assert L._verified is None                       # a refused module is asked again, never kept


def test_every_reader_of_the_native_module_goes_through_the_loader():
    root = Path(nbxtensor.__file__).resolve().parent
    direct = [str(p.relative_to(root)) for p in root.rglob("*.py")
              if p.name != "_native_loader.py" and "_nbxtensor_native" in p.read_text(encoding="utf-8")]
    assert direct == []
