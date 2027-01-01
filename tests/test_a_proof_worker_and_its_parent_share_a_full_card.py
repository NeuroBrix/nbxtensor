"""A proof worker and the process that started it on ONE real card: the memory the parent parks goes back to the driver
before the worker starts, and an idle worker leaves the card when an allocation of the parent lacks its room
(Open-Sora-v2 on 16 GB: 7 333 MB parked by the parent, 1 227 MB free, the proof refused).

What each test would do if the code were wrong: the parent still holds its parked block once the proof ran (red); the
idle worker outlives an allocation the card refused (red); on a card filled to its last bytes, the parent is refused
the room of an idle worker's context (red; CUDA only: filling the memory a Mac shares with its system is no test).

The worker's idle bound is a minute here, so that it never leaves by itself during a test."""
import os
import shutil
import sys

import pytest

from nbxtensor import errors as _errors
from nbxtensor._impl.ops import ew_proof_child, ew_synthetic
from nbxtensor._impl.ops.ew_tile import EwTile
from nbxtensor.backend import runtime as _rt
from nbxtensor.memory.allocator import DeviceAllocator as DA

pytestmark = pytest.mark.usefixtures("needs_device")
MB = 1 << 20
TILE = (256, 2, 3)


@pytest.fixture
def worker(monkeypatch):
    """A proof worker of this test's own, able to import the test kernels; this process's pool emptied around it."""
    from nbxtensor.memory.guarded import guard_kind
    if guard_kind() is None:
        pytest.skip("no guard on this device: no proof runs on it")
    here = os.path.dirname(os.path.abspath(__file__))
    monkeypatch.setenv("PYTHONPATH", here + os.pathsep + os.environ.get("PYTHONPATH", ""))
    if here not in sys.path:
        monkeypatch.syspath_prepend(here)
    w = ew_proof_child._Worker(idle=60.0)
    monkeypatch.setattr(ew_proof_child, "_WORKER", w)
    DA.set_device(0)
    DA.return_to_driver(0)
    yield w
    if w.proc is not None:
        w.kill()
    DA.return_to_driver(0)


def _prove_once():
    """One correct kernel proven at one tile in the worker, which stays alive, idle, after it."""
    import _ew_overrun_kernel as K
    from nbxtensor.memory.guarded import guard_kind
    spec = [("*fp32", "D"), ("*fp32", "D"), ("i32", "D"), ("constexpr", EwTile(256, 65536, "tile"))]
    launches = ew_synthetic.synthesise(K.masked_copy_kernel, spec, [TILE])
    where, _n = ew_proof_child.write_job(K.masked_copy_kernel, launches, [TILE], {}, guard_kind())
    try:
        results, _differ = ew_proof_child.run_candidates(where, [TILE])
    finally:
        shutil.rmtree(where, ignore_errors=True)
    assert results[TILE][0] == "ran", results


def test_the_parked_memory_is_back_at_the_driver_once_a_worker_started(worker):
    base_cached = DA.pool_cached_bytes(0)        # what earlier tests of this process left parked
    p = DA.alloc_device(512 * MB, 0)
    DA.free_device(p)
    DA.device_synchronize(0)
    if DA.pool_cached_bytes(0) - base_cached < 512 * MB:
        pytest.skip("the pool is off: nothing is ever parked")
    held = DA.bytes_in_use(0)
    _prove_once()
    assert DA.pool_cached_bytes(0) <= base_cached
    assert DA.bytes_in_use(0) <= held - 512 * MB


def test_an_idle_worker_ends_at_a_refused_allocation_and_the_next_proof_starts_another(worker, monkeypatch):
    """The refusal is an imposed limit's, so it holds on every backend and stays one after the worker left."""
    _prove_once()
    first = worker.proc
    assert first is not None and first.poll() is None                        # alive and idle
    with monkeypatch.context() as m:
        m.setitem(DA._rung_limit_bytes, 0, DA.bytes_in_use(0))               # not one byte more
        with pytest.raises(_errors.OutOfDeviceMemory):
            DA.alloc_device(64 * MB, 0, pooled=False)
    assert worker.proc is None and first.poll() is not None                  # closed, and its end waited for
    _prove_once()
    assert worker.proc is not None and worker.proc.pid != first.pid


def test_on_a_full_card_the_parent_is_served_the_room_of_an_idle_worker(worker):
    if _rt.gpu_backend() != "cuda":
        pytest.skip("fills the card: only where the card's memory is its own")
    _prove_once()
    first = worker.proc
    free = DA._mem_get_info(0)[0]
    hog = DA.alloc_device(free - 64 * MB, 0, pooled=False)
    late = 0
    try:
        assert first.poll() is None                                          # the card had room for the first block
        left = DA._mem_get_info(0)[0]
        assert left < 160 * MB, f"{left} bytes still free: the card is not full, the test would prove nothing"
        late = DA.alloc_device(160 * MB, 0, pooled=False)                    # only the worker's context can give it
        assert late and worker.proc is None and first.poll() is not None
    finally:
        for p in (late, hog):
            if p:
                DA.free_device(p)
