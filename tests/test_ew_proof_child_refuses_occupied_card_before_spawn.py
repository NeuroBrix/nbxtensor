"""The element-wise proof worker must refuse by name before spawning a child CUDA context on an occupied card."""
import subprocess
from types import SimpleNamespace

import pytest

from nbxtensor._impl.ops import ew_proof_child
from nbxtensor import errors as _errors
from nbxtensor.backend import launcher
from nbxtensor.backend.faults import DeviceStatusError
from nbxtensor.memory.allocator import DeviceAllocator


def test_worker_refuses_low_free_vram_before_spawning_child(monkeypatch):
    spawned = []
    monkeypatch.setattr(ew_proof_child, "proof_device", lambda: (0, 128 * 1024 * 1024))
    monkeypatch.setattr(subprocess, "Popen", lambda *a, **kw: spawned.append((a, kw)))
    w = ew_proof_child._Worker()
    with pytest.raises(_errors.ProofCouldNotRun, match="insufficient free GPU memory"):
        w._start()
    assert not spawned, "Worker must never spawn a child CUDA context when free VRAM is below the floor"


@pytest.fixture
def stack(monkeypatch):
    """The stack's release as the driver answers it: `raises` is what the next call meets, `asked` the devices."""
    state = SimpleNamespace(raises=None, asked=[])

    def release(dev):
        state.asked.append(dev)
        if state.raises is not None:
            raise state.raises
    monkeypatch.setattr(launcher, "_release_stack", release)
    monkeypatch.setattr(DeviceAllocator, "get_device", staticmethod(lambda: 2))
    return state


@pytest.mark.parametrize("refusal", [None, RuntimeError("cuCtxGetLimit: invalid context"),
                                     DeviceStatusError("cuCtxGetLimit failed", "cuCtxGetLimit", 201)], ids=["granted", "refused", "refused_by_status"])
def test_a_driver_that_refuses_the_stack_leaves_the_candidate_its_own_report(stack, refusal):
    stack.raises = refusal
    ew_proof_child._reset_stack_limit()
    assert stack.asked == [2], "the stack of the device in use was not asked back"


def test_the_refusal_does_not_replace_the_fault_on_its_way_up(stack):
    stack.raises = RuntimeError("cuCtxGetLimit: invalid context")
    with pytest.raises(ValueError, match="the candidate's fault"):
        try:
            raise ValueError("the candidate's fault")
        finally:
            ew_proof_child._reset_stack_limit()


def test_an_error_of_our_own_is_not_taken_for_the_driver_s(stack):
    stack.raises = TypeError("a wrong call")
    with pytest.raises(TypeError, match="a wrong call"):
        ew_proof_child._reset_stack_limit()
