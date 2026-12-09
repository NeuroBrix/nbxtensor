"""Tests for the public `nbxtensor.inspect` doors."""
from __future__ import annotations

import subprocess
import sys

import nbxtensor
import nbxtensor.inspect as inspect_mod


def test_inspect_exports_all_public_doors_with_docstrings() -> None:
    expected = {
        "DevicesVisible",
        "allocation_bytes",
        "enable_shadow_devices",
        "first_vmm_replay",
        "host_values",
        "measure_miss_copy",
        "measure_vmm_chunk",
        "shadowed_card",
        "vmm_granularity",
        "without_pool",
    }
    assert set(inspect_mod.__all__) == expected
    assert nbxtensor.inspect is inspect_mod
    for name in expected:
        obj = getattr(inspect_mod, name)
        assert getattr(obj, "__doc__", None), f"nbxtensor.inspect.{name} missing docstring"


def test_importing_inspect_opens_no_runtime() -> None:
    code = (
        "import sys, nbxtensor.inspect; "
        "print(sorted(m for m in sys.modules if m.startswith(('nbxtensor.memory', 'nbxtensor.backend.runtime', 'triton'))))"
    )
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True).stdout.strip()
    assert out == "[]", out
