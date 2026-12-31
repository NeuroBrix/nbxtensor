"""An idle proof worker keeps its device context up to `ew_proof_child.IDLE_SECONDS` after a job. When an allocation of
the parent is refused in that time, the worker is closed, its end waited for, and the allocation tried once more
(Open-Sora-v2 on 16 GB).

What each test would do if the code were wrong: the parent refused while a worker sat idle on its card (red, on the
expandable range as on the driver's malloc); a worker closed on another card, or in the middle of a job (red); the
allocation retried though nothing was given back, or more than once (red); the retry past the imposed limit (red).

Card-less: the driver, the VMM and the worker's process are stand-ins; the process's context is what the card lacks."""
from types import SimpleNamespace

import pytest

import nbxtensor._impl.ops.wrappers as _wrappers
import nbxtensor.backend.runtime as _nbx_runtime
from nbxtensor import errors as _errors
from nbxtensor._impl.ops import ew_proof_child as C
from nbxtensor.memory.allocator import DeviceAllocator as DA
from nbxtensor.memory.pool import SegmentPool

from test_the_large_class_grows_in_an_expandable_range import CHUNK, MB, FakeRT, FakeVmm


class _Process:
    """The worker's process: alive until killed, its context gone only once its end was waited for."""

    def __init__(self):
        self.killed = self.waited = False
        self.stdin = self.stdout = SimpleNamespace(close=lambda: None)

    def poll(self):
        return -9 if self.waited else None

    def kill(self):
        self.killed = True

    def wait(self, timeout=None):
        assert self.killed, "waited for a worker nobody closed"
        self.waited = True
        return -9


def _worker(card=0):
    """An idle worker living on `card`, registered as a started one is."""
    w = C._Worker()
    w.proc, w.device = _Process(), (card, 1227 * MB)
    DA.register_idle_reclaimer(w.leave)
    return w


@pytest.fixture(params=["range", "driver"])
def full(request, monkeypatch):
    """A card that refuses every mapping (or malloc) while `full.worker`'s context lives; `full.asked` counts them."""
    state = SimpleNamespace(worker=None, asked=0, frees=True)

    def refused():
        state.asked += 1
        proc = state.process
        return not (state.frees and proc is not None and proc.waited)

    class RT(FakeRT):
        def cudaMalloc(self, out, size):
            return 2 if refused() else super().cudaMalloc(out, size)

    class VMM(FakeVmm):
        def create(self, nbytes):
            return (2, 0) if refused() else super().create(nbytes)

    rt, vmm = RT(), VMM()
    monkeypatch.setattr(_nbx_runtime, "gpu_backend", lambda: "cuda")          # no backend probed: runs on any host
    monkeypatch.setattr(_nbx_runtime, "gpu_runtime", lambda: rt)
    monkeypatch.setattr(_nbx_runtime, "backend_table",
                        lambda: {"malloc": "cudaMalloc", "free": "cudaFree", "sync": "cudaDeviceSynchronize",
                                 "driver_libs": ["fake"]})
    chunk = CHUNK if request.param == "range" else 0
    for name, value in (("_pool_enabled_init", True), ("_pool_enabled", True),
                        ("_POOL", SegmentPool(on_block=DA._block_reported)),
                        ("_cuda_ptr_size", {}), ("_cuda_ptr_device", {}), ("_cuda_ptr_epoch", {}),
                        ("_cuda_live_bytes", {}), ("_cuda_peak_bytes", {}), ("_range_size", {}), ("_range_bases", []),
                        ("_pool_cap_bytes", {0: 0}), ("_rung_limit_bytes", {0: None}),
                        ("_VMM", {0: vmm if chunk else None}), ("_idle_reclaimers", [])):
        monkeypatch.setattr(DA, name, value, raising=False)
    monkeypatch.setattr(DA, "get_device", staticmethod(lambda: 0))
    monkeypatch.setattr(DA, "_past_budget", staticmethod(lambda dm, dev, n: None))
    prof = SimpleNamespace(devices=[SimpleNamespace(index=0, memory_mb=64, measured={"vmm_chunk_bytes": chunk})])
    monkeypatch.setattr(_wrappers, "get_hardware_profile", lambda: prof)
    state.process = None
    return state


def _living(full, card=0):
    w = _worker(card)
    full.worker, full.process = w, w.proc
    return w


def test_a_refused_allocation_closes_the_idle_worker_and_is_served(full):
    w = _living(full)
    assert DA.alloc_device(8 * MB) is not None
    assert full.process.waited and w.proc is None


def test_a_worker_on_another_card_is_left_alone(full):
    w = _living(full, card=1)
    with pytest.raises(_errors.OutOfDeviceMemory):
        DA.alloc_device(8 * MB)
    assert not full.process.killed and w.proc is full.process


def test_a_worker_is_never_closed_during_its_job(full):
    w = _living(full)
    with w._busy, pytest.raises(_errors.OutOfDeviceMemory):
        DA.alloc_device(8 * MB)
    assert not full.process.killed


def test_with_no_worker_the_refusal_is_not_retried(full):
    leave, at = C._Worker().leave, []
    DA.register_idle_reclaimer(lambda dev: at.append(full.asked) or leave(dev))
    with pytest.raises(_errors.OutOfDeviceMemory):
        DA.alloc_device(8 * MB)
    assert at == [full.asked], "nothing was given back, yet the driver was asked again"


def test_a_card_still_full_after_the_worker_left_refuses_after_one_more_try(full):
    full.frees = False
    calls = []
    w = _living(full)
    DA._idle_reclaimers.append(lambda dev: calls.append(dev) or 0)
    with pytest.raises(_errors.OutOfDeviceMemory):
        DA.alloc_device(8 * MB)
    assert calls == [0] and w.proc is None


def test_the_retry_stays_under_the_imposed_limit(full):
    full.frees = True
    w = _living(full)
    DA._rung_limit_bytes[0] = 4 * MB
    with pytest.raises(_errors.OutOfDeviceMemory):
        DA.alloc_device(8 * MB)
    assert w.proc is None and DA._cuda_live_bytes.get(0, 0) <= 4 * MB


def test_a_worker_registers_once_however_often_it_starts(monkeypatch):
    monkeypatch.setattr(DA, "_idle_reclaimers", [])
    w = C._Worker()
    DA.register_idle_reclaimer(w.leave)
    DA.register_idle_reclaimer(w.leave)
    assert DA._idle_reclaimers == [w.leave]


def test_a_started_worker_is_registered(monkeypatch):
    monkeypatch.setattr(DA, "_idle_reclaimers", [])
    monkeypatch.setattr(C, "proof_device", lambda: (0, 4096 * MB))
    monkeypatch.setattr(C, "_parked", lambda dev: 0)
    monkeypatch.setattr(C.subprocess, "Popen", lambda *a, **k: _Process())
    w = C._Worker()
    w._start()
    assert DA._idle_reclaimers == [w.leave]
    assert w.leave(0) == C.CONTEXT_BYTES and w.proc is None and w.leave(0) == 0
