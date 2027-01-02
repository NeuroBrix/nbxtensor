"""The records of the public doors are valid, and the audit names what a door is missing.

`tools/public_api_test_audit.py` is the check; here it reads this tree, then trees and reports with one fault each: a
door without a record, a regime left out without a reason, a table that calls inside the library, a table that names
another tensor library, a sample that proves nothing, a door declared twice, a cell skipped on one backend, a cell absent from the other. No card is used.
"""
from __future__ import annotations

import copy
import dataclasses
import importlib.util
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import pytest

import nbxtensor as nt

import _door_core as core
import test_public_doors as runner

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("public_api_test_audit", ROOT / "tools" / "public_api_test_audit.py")
audit = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = audit
_spec.loader.exec_module(audit)

PILOT = "nbxtensor.nn.functional.selu"


def _pilot():
    return next(i for i in core.all_registered_doors() if core.door_path(i.namespace, i.name) == PILOT)


def _junit(folder: Path, backend: str, infos, drop: str = "", skip: str = "", ran_on: str = "") -> Path:
    """The report a run of `infos` on `backend` writes, without the cells holding `drop`, those with `skip` skipped."""
    suite = ET.Element("testsuite")
    for cell in dict.fromkeys(c for i in infos for ids in core.expected_ids(i).values() for c in ids):
        if drop and drop in cell:
            continue
        case = ET.SubElement(suite, "testcase", classname=f"tests.{audit.RUNNER}", name=f"test_a_door[{cell}]")
        ET.SubElement(ET.SubElement(case, "properties"), "property", name="backend", value=ran_on or backend)
        if skip and skip in cell:
            ET.SubElement(case, "skipped", message="no card")
    path = folder / f"{backend}.xml"
    ET.ElementTree(suite).write(path)
    return path


def _reports(folder: Path, infos, **fault):
    """Both reports, `fault` being the options of `_junit` for each backend."""
    return {b: [_junit(folder, b, infos, **fault.get(b, {}))] for b in ("cuda", "metal")}


def test_the_records_of_this_tree_are_valid_and_call_public_names_alone():
    gaps, report = audit.audit(ROOT)
    assert not gaps, "\n".join(gaps)
    assert report["total"]["entries"] == len(audit.discover_all_public_doors(ROOT))
    assert report["total"]["doors_registered"] == len(core.all_registered_doors())


def test_every_space_and_both_classes_are_read():
    doors = audit.discover_all_public_doors(ROOT)
    assert {space for space, _ in doors} == {*audit.SPACES, *audit.CLASSES}
    for door in (("nbxtensor.Tensor", "reshape"), ("nbxtensor.Tensor", "shape"), ("nbxtensor.Device", "index"),
                 ("nbxtensor", "bitwise_not"), ("nbxtensor.nn.functional", "selu")):
        assert door in doors
    assert ("nbxtensor", "functional") not in doors, "a namespace is no door"


def test_a_door_without_a_record_is_refused_by_its_name():
    infos = [i for i in core.all_registered_doors() if core.door_path(i.namespace, i.name) != PILOT]
    gaps, _ = audit.audit(ROOT, infos=infos, require_complete=True)
    assert any("('nbxtensor.nn.functional', 'selu') has no record" in g for g in gaps)
    with_it, _ = audit.audit(ROOT, require_complete=True)
    assert not any("'selu'" in g for g in with_it)


@pytest.mark.parametrize("regime", ["vide", "grand"])
def test_a_regime_left_out_without_a_reason_is_refused(regime):
    whole = _pilot()

    def without(r, dtype):
        return [] if r == regime else whole.sample_builder(r, dtype)

    gaps, _ = audit.audit(ROOT, infos=[dataclasses.replace(whole, sample_builder=without)])
    assert gaps and all(PILOT in g and f"regime {regime}" in g for g in gaps)
    short, _ = audit.audit(ROOT, infos=[dataclasses.replace(whole, sample_builder=without, na_reasons={regime: "no"})])
    assert any(PILOT in g and f"regime {regime}" in g for g in short)
    told = {regime: "the operation is not defined for this size"}
    assert not audit.audit(ROOT, infos=[dataclasses.replace(whole, sample_builder=without, na_reasons=told)])[0]


@pytest.mark.parametrize("source, named", [
    ("from nbxtensor._impl.ops import matmul\n", "_impl"),
    ("import nbxtensor as nt\nDATA = nt.Tensor._data\n", "_data")])
def test_a_table_that_calls_inside_the_library_is_refused(tmp_path, source, named):
    table = tmp_path / "_doors_pointwise.py"
    table.write_text(source, encoding="utf-8")
    gaps, _ = audit.audit(ROOT, files=[table])
    assert any(named in g and table.name in g for g in gaps), gaps


@pytest.mark.parametrize("line", ["import {0}\n", "from {0}.nn import functional\n", "# as Py{1} does\n",
                                  'NOTE = "the {2} result"\n', "def against_{0}(x):\n    return x\n"])
def test_a_table_that_names_another_tensor_library_is_refused(tmp_path, line):
    word, table = audit.FOREIGN, tmp_path / "_doors_pointwise.py"
    table.write_text("VALUE = 1\n" + line.format(word, word.capitalize(), word.upper()), encoding="utf-8")
    gaps, _ = audit.audit(ROOT, files=[table])
    assert any(g.startswith(f"foreign library: {table.name}:2:") for g in gaps), gaps


@pytest.mark.parametrize("source, line, named", [
    ("def f(t):\n    return t._data\n", 2, "._data"),
    ("def f(t):\n    return t.sum()._ptr()\n", 2, "._ptr"),
    ("def f(X, a):\n    return X(a)._ptr()\n", 2, "._ptr"),
    ("def f(t):\n    t[0]._x = 1\n", 2, "._x"),
    ("def f(t):\n    del t._x\n", 2, "._x"),
    ("if 1:\n    try:\n        T._x\n    finally:\n        pass\n", 3, "._x"),
    ("def f():\n    with open(0) as h:\n        for g in h._x:\n            pass\n", 3, "._x"),
    ("F = lambda t: [u._x for u in t]\n", 1, "._x"),
    ('def f(x):\n    return getattr(x, "_data", None)\n', 2, "'_data'"),
    ('def f(x, patch):\n    patch.setattr(x, "_data", 1)\n', 2, "'_data'"),
    ('from operator import attrgetter\nF = attrgetter("shape._data")\n', 2, "'shape._data'")])
def test_a_private_attribute_of_any_object_is_refused(tmp_path, source, line, named):
    table = tmp_path / "_doors_pointwise.py"
    table.write_text(source, encoding="utf-8")
    gaps, _ = audit.audit(ROOT, files=[table])
    assert any(g.startswith(f"private attribute: {table.name}:{line}:") and named in g for g in gaps), gaps


@pytest.mark.parametrize("source, line, named", [
    ("from nbxtensor.memory import allocator\n", 1, "nbxtensor.memory.allocator"),
    ("from nbxtensor.backend.launcher import launch\n", 1, "nbxtensor.backend"),
    ("import nbxtensor.backend.launcher\n", 1, "nbxtensor.backend"),
    ("import nbxtensor.memory.allocator as a\n", 1, "nbxtensor.memory.allocator"),
    ("def f():\n    from nbxtensor.ops import launch_keys\n", 2, "nbxtensor.ops"),
    ("from nbxtensor import memory\nF = memory.allocator.stats\n", 2, "nbxtensor.memory.allocator"),
    ("import nbxtensor as nt\nF = nt.memory.pool\n", 2, "nbxtensor.memory.pool"),
    ('from nbxtensor import memory\nF = getattr(memory, "pool")\n', 2, "nbxtensor.memory.pool"),
    ('import importlib\nM = importlib.import_module("nbxtensor.memory.allocator")\n', 2, "nbxtensor.memory.allocator"),
    ('import sys\nM = sys.modules["nbxtensor.backend.launcher"]\n', 2, "nbxtensor.backend")])
def test_a_module_that_is_no_public_namespace_is_refused(tmp_path, source, line, named):
    table = tmp_path / "_doors_pointwise.py"
    table.write_text(source, encoding="utf-8")
    gaps, _ = audit.audit(ROOT, files=[table])
    assert f"internal module: {table.name}:{line}: {named}" in gaps, gaps


def test_what_a_table_may_write_passes_both_guards(tmp_path):
    table = tmp_path / "_doors_pointwise.py"
    table.write_text("import nbxtensor as nt\nfrom nbxtensor import memory\nfrom nbxtensor.io import safetensors\n"
                     "from nbxtensor.nn import functional as F\nfrom nbxtensor.tuning import axis_slices\n"
                     'NAME, PATHS = F.selu.__name__, ("nbxtensor.nn.functional", "nbxtensor.Tensor.sum")\n'
                     "_KEPT = (memory.paged_kv, nt.shape, nt.dtype.policy)\n\n\ndef _own():\n    return _KEPT\n",
                     encoding="utf-8")
    assert not audit.audit(ROOT, files=[table])[0]


def test_a_file_named_after_another_tensor_library_is_refused(tmp_path):
    table = tmp_path / f"_doors_{audit.FOREIGN.capitalize()}.py"
    table.write_text("VALUE = 1\n", encoding="utf-8")
    gaps, _ = audit.audit(ROOT, files=[table])
    assert gaps == [f"foreign library: {table.name} is named after it"]


def _one_sample(sample):
    """The gaps of the pilot when its regime `moyen` holds `sample` alone."""
    whole = _pilot()
    info = dataclasses.replace(whole, dtypes=whole.dtypes[:1], sample_builder=lambda r, d: (
        [sample] if r == "moyen" else whole.sample_builder(r, d)))
    return audit.audit(ROOT, infos=[info])[0]


@pytest.mark.parametrize("size", [0, 64, 1_023, 65_537, 1_048_576])
def test_a_size_outside_its_regime_is_refused(size):
    sample = core.DoorSample((np.zeros(size, np.float32),), reference_fn_or_value=np.zeros(size))
    gaps = _one_sample(sample)
    assert len(gaps) == 1 and PILOT in gaps[0] and "regime moyen" in gaps[0]
    assert f"{size} elements, the regime is 1024 to 65536" in gaps[0]
    inside = np.zeros(1_024, np.float32)
    assert not _one_sample(core.DoorSample((inside,), reference_fn_or_value=inside))


def test_a_sample_with_neither_a_reference_nor_an_error_is_refused():
    given = (np.zeros(1_024, np.float32),)
    for both in (core.DoorSample(given), core.DoorSample(given, {}, given[0], ValueError)):
        gaps = _one_sample(both)
        assert len(gaps) == 1 and PILOT in gaps[0] and "either a reference or an expected error is due" in gaps[0]


def test_what_is_no_sample_is_named_and_does_not_stop_the_audit():
    gaps = _one_sample((np.zeros(1_024, np.float32),))
    assert len(gaps) == 1 and PILOT in gaps[0] and "tuple is no DoorSample" in gaps[0]
    whole = _pilot()
    gaps, _ = audit.audit(ROOT, infos=[dataclasses.replace(whole, sample_builder=lambda r, d: ["x"])])
    assert f"{PILOT}: no sample computes anything" in gaps


def test_a_door_that_only_refuses_is_refused():
    whole = _pilot()

    def refusals(regime, dtype):
        return [dataclasses.replace(s, reference_fn_or_value=None, expected_error=ValueError)
                for s in whole.sample_builder(regime, dtype)]

    gaps, _ = audit.audit(ROOT, infos=[dataclasses.replace(whole, sample_builder=refusals)])
    assert gaps == [f"{PILOT}: no sample computes anything"]


def test_a_door_declared_twice_is_refused():
    whole = _pilot()
    with pytest.raises(ValueError, match=f"{PILOT} is declared twice"):
        core.register([whole, dataclasses.replace(whole)])
    taken = core.DoorInfo.contract("nbxtensor", "manual_seed", print, aliases=[("nbxtensor.nn.functional", "selu")])
    with pytest.raises(ValueError, match=f"{PILOT} is declared twice: by {PILOT} and by nbxtensor.manual_seed"):
        core.register([whole, taken])


@pytest.mark.parametrize("nested", [lambda a: {"k": {"v": a}}, lambda a: [{"v": (a,)}], lambda a: ({"k": [a]},)])
def test_an_array_inside_a_mapping_reaches_the_door_as_a_tensor(nested):
    def leaves(value):
        value = list(value.values()) if isinstance(value, dict) else value
        return [x for v in value for x in leaves(v)] if isinstance(value, (list, tuple)) else [value]

    given = nested(np.arange(3, dtype=np.float32))
    assert [a.size for a in core.arrays_in(given)] == [3]
    (got,) = leaves(runner._given(given, None))
    assert isinstance(got, nt.Tensor) and got.numpy().tolist() == [0.0, 1.0, 2.0]


def test_the_word_is_the_one_and_every_file_of_the_tables_is_read():
    assert [ord(c) for c in audit.FOREIGN] == [116, 111, 114, 99, 104]
    names = {f.name for f in audit.door_files(ROOT)}
    tables = (*core.FAMILY_TABLES.values(), *core.EXTRA_TABLES)
    assert names == {"_door_core.py", "test_public_doors.py", *(f"{m}.py" for m in tables)}


@pytest.mark.parametrize("fields", [{"kind": "tensor"}, {"kind": "contract"}, {"kind": "other", "check_fn": print},
                                    {"kind": "contract", "check_fn": print, "sample_builder": print}])
def test_a_record_of_no_kind_or_of_two_is_refused(fields):
    with pytest.raises(ValueError, match="nbxtensor.selu"):
        core.DoorInfo("nbxtensor", "selu", **fields)


def test_a_regime_skipped_on_metal_is_refused(tmp_path):
    infos = [_pilot()]
    assert not audit.audit(ROOT, infos=infos, junit=_reports(tmp_path, infos))[0]
    gaps, _ = audit.audit(ROOT, infos=infos, junit=_reports(tmp_path, infos, metal={"skip": "::grand::"}))
    assert gaps and all(PILOT in g and "grand" in g and "metal" in g and "skipped" in g for g in gaps)


def test_a_door_absent_from_the_cuda_report_is_refused(tmp_path):
    infos = list(core.all_registered_doors())
    gaps, _ = audit.audit(ROOT, infos=infos, junit=_reports(tmp_path, infos, cuda={"drop": PILOT}))
    assert gaps and all(PILOT in g and "cuda" in g and "absent" in g for g in gaps)


def test_a_report_of_the_other_backend_is_no_proof(tmp_path):
    infos = [_pilot()]
    gaps, _ = audit.audit(ROOT, infos=infos, junit=_reports(tmp_path, infos, cuda={"ran_on": "metal"}))
    assert gaps and all("no proof on cuda" in g and "run on metal" in g for g in gaps)


@pytest.mark.parametrize("fault", ["failure", "error", "skipped"])
@pytest.mark.parametrize("faulty", [0, 1, 2])
def test_a_cell_found_twice_does_not_hide_its_failure(tmp_path, fault, faulty):
    infos = [_pilot()]
    reports = _reports(tmp_path, infos)
    cell = core.sample_id(infos[0], "petit", infos[0].dtypes[0], 0)
    tree = ET.parse(reports["cuda"][0])
    suite = tree.getroot()
    at, case = next((i, c) for i, c in enumerate(suite) if f"[{cell}]" in c.get("name"))
    suite[at:at + 1] = copies = [copy.deepcopy(case) for _ in range(3)]
    tree.write(reports["cuda"][0])
    assert not audit.audit(ROOT, infos=infos, junit=reports)[0]
    ET.SubElement(copies[faulty], fault)
    tree.write(reports["cuda"][0])
    gaps, _ = audit.audit(ROOT, infos=infos, junit=reports)
    assert gaps == [f"{PILOT}: petit has no proof on cuda: {cell} is {fault}"]
