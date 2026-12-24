"""Every use the engine makes of `nbxtensor` goes through a public, documented door (`scripts/check_engine_imports.py`),
and the check itself refuses, on a made-up engine, each way of reaching past one."""
from __future__ import annotations

import os
from pathlib import Path

import pytest

from scripts.check_engine_imports import check_engine_imports, main


def test_engine_imports_are_public_and_documented():
    engine_src = os.environ.get("NBX_ENGINE_SRC")
    if not engine_src:
        sibling = Path(__file__).resolve().parents[2] / "neurobrix" / "src" / "neurobrix"
        if not sibling.is_dir():
            pytest.skip("NBX_ENGINE_SRC not set and sibling neurobrix repo not present")
        engine_src = str(sibling)

    res = check_engine_imports(engine_src)
    assert res["checked"] > 0
    assert not res["missing_all"], f"Imports missing from __all__: {res['missing_all']}"
    assert not res["missing_attr"], f"Broken imports: {res['missing_attr']}"
    assert not res["missing_doc"], f"Undocumented imports: {res['missing_doc']}"
    assert not res["private"], f"Uses of the library's inside: {res['private']}"


def _report(tmp_path, source):
    (tmp_path / "engine.py").write_text(source, encoding="utf-8")
    return check_engine_imports(tmp_path)


def _wrong(report):
    return {(kind, *entry[2:4]) for kind in ("missing_all", "missing_attr", "missing_doc", "private")
            for entry in report[kind]}


GOOD = """
import nbxtensor
import nbxtensor as nt
import nbxtensor.memory.paged_kv as kv
from nbxtensor import memory, nn
from nbxtensor.host_ops import evaluate

nbxtensor.memory.stats()
nt.pad
kv.PagedKVCache
memory.VALID_KV_QUANT_MODES
nn.functional.tile_starts(8, 4, 2)
nbxtensor.io.direct, memory.paged_kv.PagedKVCache
nt.__version__
hasattr(nt, "a_name_of_a_later_version")
getattr(nt, "a_name_of_a_later_version", None)

inside = nbxtensor.memory
again: object = inside
again.stats()
WHERE = "nbxtensor.memory.stats", "nbxtensor.memory", "nbxtensor.memory.paged_kv.PagedKVCache.append"

def typed(cache: kv.PagedKVCache, *rest: nt.Tensor) -> nt.Tensor:
    return cache

def shadowed(nt):
    return nt._anything, [nt.nothing for nt in ()]

class Holder:
    def __init__(self):
        self.nt = 1
"""


def test_uses_of_public_doors_pass(tmp_path):
    report = _report(tmp_path, GOOD)
    assert report["ok"], report
    assert report["checked"] >= 14


@pytest.mark.parametrize("source,wrong", [
    ("import nbxtensor\nnbxtensor.host_ops.Callable", ("missing_all", "nbxtensor.host_ops", "Callable")),
    ("import nbxtensor as nt\ndef f():\n    return nt.host_ops.Callable",
     ("missing_all", "nbxtensor.host_ops", "Callable")),
    ("from nbxtensor import host_ops as h\nx = [h.Callable for _ in ()]",
     ("missing_all", "nbxtensor.host_ops", "Callable")),
    ("from nbxtensor.host_ops import Callable", ("missing_all", "nbxtensor.host_ops", "Callable")),
    ("import nbxtensor as nt\nnt.no_such_name", ("missing_attr", "nbxtensor", "no_such_name")),
    ("import nbxtensor as nt\ngetattr(nt, 'no_such_name')", ("missing_attr", "nbxtensor", "no_such_name")),
    ("import nbxtensor.no_such_module", ("missing_attr", "nbxtensor.no_such_module", "")),
    ("from nbxtensor._impl.ops import tiles", ("private", "nbxtensor._impl.ops", "_impl")),
    ("from nbxtensor import _impl", ("private", "nbxtensor", "_impl")),
    ("import nbxtensor\nnbxtensor._impl.ops", ("private", "nbxtensor", "_impl")),
    ("from nbxtensor.host_ops import _view", ("private", "nbxtensor.host_ops", "_view")),
    ("import nbxtensor as nt\nnt.Tensor._data", ("private", "nbxtensor", "_data")),
    ("import nbxtensor.host_ops as h\nmonkeypatch.setattr(h, '_view', None)",
     ("private", "nbxtensor.host_ops", "_view")),
    ("import nbxtensor as nt\ndef f(x: nt.host_ops.Callable): pass", ("missing_all", "nbxtensor.host_ops", "Callable")),
    ("import nbxtensor as nt\ndef f(*, x: nt.Tensor._data = None): pass", ("private", "nbxtensor", "_data")),
    ("import nbxtensor as nt\ndef f() -> nt.no_such_name: pass", ("missing_attr", "nbxtensor", "no_such_name")),
    ("import nbxtensor as nt\nm = nt.host_ops\nm._view", ("private", "nbxtensor.host_ops", "_view")),
    ("import nbxtensor as nt\nm: object = nt.host_ops\ndef f():\n    k = m\n    return k._view",
     ("private", "nbxtensor.host_ops", "_view")),
    ("import nbxtensor as nt\na, m = 1, nt.host_ops\nsetattr(m, '_view', a)",
     ("private", "nbxtensor.host_ops", "_view")),
    ("m = importlib.import_module('nbxtensor.host_ops')\nm._view", ("private", "nbxtensor.host_ops", "_view")),
    ("importlib.import_module('nbxtensor.host_ops')._view", ("private", "nbxtensor.host_ops", "_view")),
    ("importlib.import_module('nbxtensor.no_such_module')", ("missing_attr", "nbxtensor", "no_such_module")),
    ("WHERE = 'nbxtensor.host_ops.no_such_name'", ("missing_attr", "nbxtensor.host_ops", "no_such_name")),
    ("importlib.import_module('nbxtensor._impl.ops.tiles')", ("private", "nbxtensor._impl.ops.tiles", "_impl")),
])
def test_a_use_past_a_public_door_is_refused(tmp_path, source, wrong):
    report = _report(tmp_path, source)
    assert _wrong(report) == {wrong} and not report["ok"]


def test_an_exported_name_without_a_docstring_is_reported(tmp_path, monkeypatch):
    import nbxtensor.host_ops as host_ops
    monkeypatch.setattr(host_ops.supports, "__doc__", None)
    assert _wrong(_report(tmp_path, "from nbxtensor.host_ops import supports")) == {
        ("missing_doc", "nbxtensor.host_ops", "supports")}


def test_the_command_answers_by_its_exit_code(tmp_path, capsys):
    (tmp_path / "engine.py").write_text("from nbxtensor.host_ops import evaluate\n")
    assert main([str(tmp_path)]) == 0
    (tmp_path / "engine.py").write_text("from nbxtensor.host_ops import _view\n")
    assert main([str(tmp_path)]) == 1
    assert "_view" in capsys.readouterr().out
    assert main([]) == 2
