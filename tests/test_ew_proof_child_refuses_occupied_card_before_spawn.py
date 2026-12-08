"""The element-wise proof worker must refuse by name before spawning a child CUDA context on an occupied card."""
import subprocess
import pytest

from nbxtensor._impl.ops import ew_proof_child
from nbxtensor import errors as _errors


def test_worker_refuses_low_free_vram_before_spawning_child(monkeypatch):
    spawned = []
    monkeypatch.setattr(ew_proof_child, "proof_device", lambda: (0, 128 * 1024 * 1024))
    monkeypatch.setattr(subprocess, "Popen", lambda *a, **kw: spawned.append((a, kw)))
    w = ew_proof_child._Worker()
    with pytest.raises(_errors.ProofCouldNotRun, match="insufficient free GPU memory"):
        w._start()
    assert not spawned, "Worker must never spawn a child CUDA context when free VRAM is below the floor"
