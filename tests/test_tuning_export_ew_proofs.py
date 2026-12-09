"""Tests for the public `nbxtensor.tuning.export_ew_proofs` API and CLI."""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from nbxtensor import tuning
from nbxtensor.errors import TileUnproven


def _sample_proof(passed: list[int]) -> dict:
    return {
        "header": {"version": 1},
        "stamps": {
            "stamp_1": {
                "stamp": {"arch": "sm_70"},
                "canary": {"guard_a": {"id_1": {"ok": True}}},
                "variants": {
                    "var_1": {
                        "kernel": "add_kernel",
                        "passed": passed,
                        "independent": True,
                    }
                },
            }
        },
    }


def test_export_ew_proofs_merges_and_refuses_conflict(tmp_path: Path) -> None:
    """`nbxtensor.tuning.export_ew_proofs` merges kept proofs and raises `TileUnproven` on disagreement."""
    kept = tmp_path / "kept.json"
    shipped = tmp_path / "out" / "ew_tile_proof.json"
    kept.write_text(json.dumps(_sample_proof([64, 128])), encoding="utf-8")

    summary = tuning.export_ew_proofs(kept, shipped)
    assert "1 variant(s) added" in summary
    data = json.loads(shipped.read_text(encoding="utf-8"))
    assert data["stamps"]["stamp_1"]["variants"]["var_1"]["passed"] == [64, 128]

    # Conflict on passed tile list must raise TileUnproven
    conflict = tmp_path / "conflict.json"
    conflict.write_text(json.dumps(_sample_proof([64])), encoding="utf-8")
    with pytest.raises(TileUnproven, match="ZERO FALLBACK"):
        tuning.export_ew_proofs(conflict, shipped)


def test_export_ew_proofs_cli(tmp_path: Path) -> None:
    """`python -m nbxtensor.tuning export-ew-proofs <kept> <shipped>` merges and exits 0."""
    kept = tmp_path / "kept.json"
    shipped = tmp_path / "shipped" / "ew_tile_proof.json"
    kept.write_text(json.dumps(_sample_proof([128, 256])), encoding="utf-8")

    env = dict(os.environ)
    env["PYTHONPATH"] = str(Path(__file__).resolve().parents[1] / "src")
    res = subprocess.run(
        [sys.executable, "-m", "nbxtensor.tuning", "export-ew-proofs", str(kept), str(shipped)],
        env=env,
        capture_output=True,
        text=True,
    )
    assert res.returncode == 0, res.stderr
    assert "1 variant(s) added" in res.stdout
    assert json.loads(shipped.read_text(encoding="utf-8"))["stamps"]["stamp_1"]["variants"]["var_1"]["passed"] == [128, 256]

    bad = subprocess.run(
        [sys.executable, "-m", "nbxtensor.tuning", "unknown-cmd"],
        env=env,
        capture_output=True,
        text=True,
    )
    assert bad.returncode != 0
    assert "export-ew-proofs" in bad.stderr
