"""Cardless contract test ensuring engine `nbxtensor` imports are public and documented."""
from __future__ import annotations

import os
from pathlib import Path

import pytest

from scripts.check_engine_imports import check_engine_imports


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
