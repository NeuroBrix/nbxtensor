"""Card-less unit tests for the memory and inspect public doors."""
from __future__ import annotations

import subprocess
import sys

import pytest

pytestmark = pytest.mark.cardless


def test_memory_stacked_slab_promotion_lazy_door() -> None:
    from nbxtensor import memory
    from nbxtensor._impl.ops.moe_fused import StackedSlabPromotion

    assert memory.StackedSlabPromotion is StackedSlabPromotion


def test_inspect_measure_miss_copy_delegates(monkeypatch) -> None:
    from nbxtensor import inspect as nbx_inspect
    from nbxtensor._impl.ops import moe_device_residency as mdr

    calls = []

    def _fake(nbytes, reps, blocks, warps, experts):
        calls.append((nbytes, reps, blocks, warps, experts))
        return {"block": 1024, "warps": 16, "gbps": 5.4, "grid": {}}

    monkeypatch.setattr(mdr, "measure_miss_copy", _fake)
    out = nbx_inspect.measure_miss_copy(4096, 2, (1024,), (16,), 4)
    assert out["block"] == 1024
    assert calls == [(4096, 2, (1024,), (16,), 4)]


def test_importing_memory_and_inspect_opens_no_runtime() -> None:
    code = (
        "import sys, nbxtensor.memory, nbxtensor.inspect; "
        "print(sorted(m for m in sys.modules if m in ('nbxtensor._impl.ops.moe_fused', 'nbxtensor._impl.ops.moe_device_residency')))"
    )
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True).stdout.strip()
    assert out == "[]", out
