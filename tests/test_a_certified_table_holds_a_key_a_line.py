"""A certified table is written with one line for each of its keys (`ops.autotune_certified.document_text`,
`write_document`): what is read back is what was given, digit for digit and in its order, and a write cut short leaves
the table as it was. No card."""
import json
import os

import pytest

from nbxtensor.ops import autotune_certified as C

DOC = {"format": "nbx-autotune-certified/2", "vendor": "v", "profile": "p", "kernel": "k", "dtype": "fp32", "entries": {
    "(64, 'x\u00e9\"\\n')": {"config": {"BM": 32, "ratio": 0.1}, "proof": {"built": True, "deviation": 1e-07, "shape": [[2, 3], []]}},
    "(2,)": {"config": {}, "variants": {"16g": {"times": [1.0, 2.5e-300, 12345678901234567890, None]}}},
    "(1,)": {"config": {"BM": 1}}}, "note": ["after"]}


def _exact(text):
    return json.loads(text, parse_float=lambda t: ("float", t), parse_int=lambda t: ("int", t), object_pairs_hook=tuple)


def test_each_key_takes_one_line_and_nothing_of_it_changes():
    text = C.document_text(DOC)
    assert _exact(text) == _exact(json.dumps(DOC, indent=1))
    lines = text.splitlines()
    first = lines.index(' "entries": {') + 1
    assert [json.loads("{" + line.rstrip(",") + "}") for line in lines[first:first + 3]] == [{k: v} for k, v in DOC["entries"].items()]
    assert len(lines) == len(DOC) + 1 + len(DOC["entries"]) + 2 and text.endswith("\n}\n")


def test_a_change_of_one_key_is_a_change_of_one_line():
    changed = {**DOC, "entries": {**DOC["entries"], "(2,)": {"config": {"BM": 2}}}}
    before, after = C.document_text(DOC).splitlines(), C.document_text(changed).splitlines()
    assert len(before) == len(after) and sum(a != b for a, b in zip(before, after)) == 1


@pytest.mark.parametrize("entries", [{}, None])
def test_a_table_without_a_key_is_read_back(entries):
    assert json.loads(C.document_text({"format": "f", "entries": entries})) == {"format": "f", "entries": entries}


def test_the_table_is_written_whole_or_left_as_it_was(tmp_path, monkeypatch):
    path = tmp_path / "k.fp32.json"
    C.write_document(path, DOC)
    assert path.read_text(encoding="utf-8") == C.document_text(DOC) and os.listdir(tmp_path) == [path.name]

    def cut(*_):
        raise OSError("the disk is full")
    monkeypatch.setattr(C.os, "replace", cut)
    with pytest.raises(OSError, match="the disk is full"):
        C.write_document(path, {**DOC, "entries": {}})
    assert path.read_text(encoding="utf-8") == C.document_text(DOC) and os.listdir(tmp_path) == [path.name]


def test_a_repaired_claim_keeps_the_form(tmp_path):
    """`/2` claimed over a certification that does not say it was built: the stamp goes down to `/1`, one key a line."""
    path = tmp_path / "k.fp32.json"
    entries = {"(1,)": {"config": {"BM": 1}, "proof": {"date": "d"}}}
    path.write_text(json.dumps({"format": C.FORMAT, "entries": entries}, indent=1), encoding="utf-8")
    assert C.restamp(path) == "nbx-autotune-certified/1"
    assert path.read_text(encoding="utf-8") == C.document_text({"format": "nbx-autotune-certified/1", "entries": entries})
    assert C.restamp(path) is None
