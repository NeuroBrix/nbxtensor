"""Every name a public module exports has its whole door: a place in the module's `__all__` and an entry in
docs/API.md. An addition without one is refused here; `tools/api_audit.py` says what counts as an entry."""
import re

import pytest

from tools import api_audit

API = (api_audit.ROOT / "docs" / "API.md").read_text(encoding="utf-8")


def test_every_exported_name_is_documented():
    missing = api_audit.undocumented()
    assert not missing, f"exported, and not in a code block of its module's part of docs/API.md: {missing}"


def test_every_public_definition_is_exported():
    left_out = api_audit.not_exported()
    assert not left_out, f"public names absent from their `__all__` (export or underscore them): {left_out}"


@pytest.mark.parametrize("module,name", [("nbxtensor.host_ops", "supports"), ("nbxtensor.memory", "kv_stage_bytes"),
                                         ("nbxtensor.nn.functional", "tile_starts")])
def test_a_name_taken_out_of_the_document_is_reported(module, name):
    found = api_audit.undocumented(re.sub(rf"\b{name}\b", "gone", API))
    assert f"{module}.{name}" in found


def test_a_name_written_under_another_module_is_not_documented():
    text = "### `nbxtensor.host_ops`: a table\n\n```python\nevaluate(op)\n```\n\nIn prose, `supports` is no entry.\n"
    names = api_audit.documented(text)
    assert names["nbxtensor.host_ops"] >= {"evaluate"} and "supports" not in names["nbxtensor.host_ops"]
    found = api_audit.undocumented(text)
    assert "nbxtensor.host_ops.supports" in found and "nbxtensor.host_ops.evaluate" not in found
    assert "nbxtensor.memory.stats" in found


def test_a_public_definition_left_out_of_all_is_reported(monkeypatch):
    real = api_audit.exported()
    real["nbxtensor.host_ops"].remove("supports")
    monkeypatch.setattr(api_audit, "exported", lambda: real)
    assert api_audit.not_exported() == ["nbxtensor.host_ops.supports"]
