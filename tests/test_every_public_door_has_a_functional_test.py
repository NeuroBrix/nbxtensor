"""The records of the public doors are valid, and the audit names what a door is missing.

`tools/public_api_test_audit.py` is the check; here it reads this tree, then trees and reports with one fault each: a
door without a record, a regime left out without a reason, a table that calls inside the library, a table that names
another tensor library, a cell skipped on one backend, a cell absent from the other. No card is used.
"""
from __future__ import annotations

import dataclasses
import importlib.util
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import pytest

import _door_core as core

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
