"""`device_files.merged` takes a measured-once fact as ONE value under its `section.key` (a table included, an empty
one included), never leaf by leaf; and a description handed as a mapping names its file (`where=`), so the stated-vs-
read warning of two families with the same mismatch is said once for EACH, naming each.

Seen 2026-12-06 (the Dell, on the engine's Triton twin): a measured `memory.compiled_op_workspace` of `{}` gave no
key at all (an empty mapping has no leaf) and the op-workspace reader refused it; a measured table was merged leaf by
leaf into a stated one instead of the stated one being kept whole. The PyTorch twin's mirror already takes a measured
key whole: the two must resolve one table identically."""
from __future__ import annotations

import logging

from nbxtensor.backend import device_files
from nbxtensor.backend.device_files import merged


def _answer(**facts):
    return {"facts": {k: {"value": v, "source": "test"} for k, v in facts.items()}, "documented": {}, "refused": {}}


def test_an_empty_measured_table_is_a_value():
    out = merged({}, None, {"memory": {"compiled_op_workspace": {}}})
    assert out["memory"]["compiled_op_workspace"] == {}


def test_a_measured_table_is_taken_whole_and_a_stated_one_is_kept_whole():
    measured = {"memory": {"compiled_op_workspace": {"conv3d": 7, "mm": 3}}}
    assert merged({}, None, measured)["memory"]["compiled_op_workspace"] == {"conv3d": 7, "mm": 3}
    stated = {"memory": {"compiled_op_workspace": {"conv3d": 1}}}
    assert merged(stated, None, measured)["memory"]["compiled_op_workspace"] == {"conv3d": 1}


def test_a_measured_scalar_still_fills_an_unstated_key():
    assert merged({"memory": {"a": 1}}, None, {"memory": {"b": 2}})["memory"] == {"a": 1, "b": 2}


def test_two_families_with_the_same_mismatch_each_warn_naming_their_file(caplog, monkeypatch):
    monkeypatch.setattr(device_files, "_SAID", set())
    desc = {"memory": {"max_shared_memory_per_block": 49152}}
    with caplog.at_level(logging.WARNING, logger=device_files._log.name):
        merged(desc, _answer(shared_memory_per_block_bytes=65536), where="nvidia/ada")
        merged(desc, _answer(shared_memory_per_block_bytes=65536), where="nvidia/blackwell")
        merged(desc, _answer(shared_memory_per_block_bytes=65536), where="nvidia/ada")      # said once already
    said = [r.getMessage() for r in caplog.records if "[device facts]" in r.getMessage()]
    assert len(said) == 2 and "nvidia/ada" in said[0] and "nvidia/blackwell" in said[1]
