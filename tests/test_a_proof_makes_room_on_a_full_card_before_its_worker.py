"""An element-wise proof on a card the run has filled (a certification run had
46 keys refused because the guard's canary worker could not open a context on a full card).

Three claims, each red before the fix:
  * with ONE visible card the proof reads that card's free memory (it used to answer "unread", so the room check
    never ran where a run sees a single card, and the worker started on a full card and died allocating one byte);
  * what this process keeps parked in its pool goes back to the driver before EVERY start, whatever the card's free
    memory (Open-Sora-v2 on 16 GB: a launch refused in the worker with 1 227 MiB free at its start and 7 333 MiB
    parked by the parent), and the card is read again: the worker starts when it then has room, and is refused naming
    the free bytes when it does not. The room is the worker's own plus the job's largest launch;
  * a canary that could not run (no room) is not the run's verdict: the next proof asks it again.

No card is touched: the allocator, the free-memory reader and the child process are stand-ins."""
import json
import pathlib
import shutil

import pytest

from nbxtensor import errors as _errors
from nbxtensor._impl.ops import ew_proof, ew_proof_child as C

MIB = 1024 * 1024


@pytest.fixture
def one_card(monkeypatch):
    from nbxtensor.memory.allocator import DeviceAllocator
    monkeypatch.setattr(DeviceAllocator, "device_count", staticmethod(lambda: 1))
    return DeviceAllocator


def test_one_visible_card_has_its_free_memory_read(one_card, monkeypatch):
    monkeypatch.setattr(C, "_card_free_bytes", lambda ordinals: {i: 123 * MIB for i in ordinals})
    assert C.proof_device() == (0, 123 * MIB)


def test_one_visible_card_unread_by_the_driver_stays_unread(one_card, monkeypatch):
    monkeypatch.setattr(C, "_card_free_bytes", lambda ordinals: None)
    assert C.proof_device() == (0, -1)


class _Started(Exception):
    """The stand-in for the child process: reaching it means the worker was allowed to start."""


def _start_with(monkeypatch, readings, parked=0):
    """`_Worker._start` with the free-memory readings given in turn and `parked` bytes in this process's pool, the
    give-backs it asked recorded."""
    import nbxtensor.memory as M
    from nbxtensor.backend import runtime
    from nbxtensor.memory.allocator import DeviceAllocator
    gave = []
    seq = iter(readings)
    monkeypatch.setattr(C, "proof_device", lambda: (0, next(seq)))
    held = {0: parked}
    monkeypatch.setattr(C, "_parked", lambda dev: held[dev])
    monkeypatch.setattr(M, "return_to_driver", lambda dev: (gave.append(dev), held.update({dev: 0})))

    def popen(*a, **k):
        raise _Started()
    monkeypatch.setattr(C.subprocess, "Popen", popen)
    monkeypatch.setattr(DeviceAllocator, "device_count", staticmethod(lambda: 1))
    monkeypatch.setattr(DeviceAllocator, "_idle_reclaimers", [])
    monkeypatch.setattr(runtime, "gpu_backend", lambda: "cuda")               # no backend probed: runs on any host
    return gave


def test_a_full_card_gets_back_the_parked_pool_and_the_worker_starts(monkeypatch):
    gave = _start_with(monkeypatch, [100 * MIB, 2048 * MIB], parked=1948 * MIB)
    with pytest.raises(_Started):
        C._Worker()._start()
    assert gave == [0]


def test_a_card_still_full_after_the_give_back_is_refused_naming_its_free_memory(monkeypatch):
    gave = _start_with(monkeypatch, [100 * MIB, 200 * MIB], parked=100 * MIB)
    with pytest.raises(_errors.ProofCouldNotRun, match="200 MiB free"):
        C._Worker()._start()
    assert gave == [0]


def test_a_card_with_room_gets_back_the_parked_pool_too(monkeypatch):
    """Open-Sora-v2's own numbers: above the worker's room, and the parent still holds 7 333 MiB it does not use."""
    gave = _start_with(monkeypatch, [1227 * MIB, 8560 * MIB], parked=7333 * MIB)
    w = C._Worker()
    with pytest.raises(_Started):
        w._start()
    assert gave == [0] and w.device == (0, 8560 * MIB)


def test_a_process_with_nothing_parked_gives_nothing_back(monkeypatch):
    gave = _start_with(monkeypatch, [4096 * MIB])
    with pytest.raises(_Started):
        C._Worker()._start()
    assert gave == []


@pytest.mark.parametrize("room, starts", [(400 * MIB, True), (600 * MIB, False)])
def test_the_refusal_counts_the_job_s_room_with_the_worker_s(monkeypatch, room, starts):
    """1 000 MiB free: the worker's 512 fit with a 400 MiB job, not with a 600 MiB one."""
    _start_with(monkeypatch, [1000 * MIB])
    w = C._Worker()
    w.room = room
    with pytest.raises(_Started if starts else _errors.ProofCouldNotRun):
        w._start()


def test_a_card_still_short_gets_the_application_s_idle_memory_before_the_refusal(monkeypatch):
    from nbxtensor.memory.allocator import DeviceAllocator
    asked = []
    _start_with(monkeypatch, [100 * MIB, 1000 * MIB])
    monkeypatch.setattr(DeviceAllocator, "_idle_reclaimers", [lambda dev: asked.append(dev) or 900 * MIB])
    with pytest.raises(_Started):
        C._Worker()._start()
    assert asked == [0]


def test_a_job_says_the_room_of_its_largest_launch():
    """The worker holds one launch at a time: launches of 4 096 and 1 024 bytes take 4 096, and the sum is still what
    the caller counts."""
    from nbxtensor._impl.ops.ew_synthetic import Buf, Launch

    def launch(elements):
        return Launch({"x_ptr": Buf("x_ptr", "*fp32", elements, 4, True, ("data",), "s")}, (1,), elements, None)

    def kernel():
        """The stand-in kernel: only its name and module are written."""
    kernel.fn = kernel
    where, total = C.write_job(kernel, [launch(1024), launch(256)], [(256, 4, 3)], {}, "vmm")
    try:
        assert (pathlib.Path(where) / C._ROOM).read_text() == "4096" and total == 5120
    finally:
        shutil.rmtree(where)


@pytest.mark.parametrize("fresh, parked, asked", [(False, 7333 * MIB, 2), (False, 0, 1), (True, 7333 * MIB, 1)])
def test_a_job_refused_in_a_worker_older_than_the_parent_s_cache_is_asked_again_once(monkeypatch, tmp_path, fresh,
                                                                                    parked, asked):
    """The parent ran after that worker started and parks memory on its card: the job resumes, at the same candidate,
    in a fresh worker (whose start gives the memory back). Never for a worker started for the job, never with nothing
    parked, never twice."""
    calls = []
    monkeypatch.setattr(C._WORKER, "fresh", fresh)
    monkeypatch.setattr(C._WORKER, "device", (0, 1227 * MIB))
    monkeypatch.setattr(C, "_parked", lambda dev: parked)

    def child(argv):
        calls.append(int(argv[2]))
        assert len(calls) <= 2, "asked again without end"
        if len(calls) > 1:
            C._WORKER.fresh = True                              # the refused worker ended: this one is new
        with open(tmp_path / f"out{argv[2]}.jsonl", "a") as fh:
            fh.write(json.dumps({"start": 0}) + "\n")
            fh.write(json.dumps({"unrun": 0, "text": "out of memory"}) + "\n")
        return C.UNRUN_EXIT, ""
    monkeypatch.setattr(C, "_child", child)
    with pytest.raises(_errors.ProofCouldNotRun, match="out of memory"):
        C.run_candidates(str(tmp_path), [(256, 4, 3)])
    assert calls == [0] * asked


def test_a_canary_that_could_not_run_is_asked_again(monkeypatch, tmp_path):
    from nbxtensor._impl.ops import ew_synthetic
    from _proof_table import isolate
    isolate(monkeypatch, tmp_path)
    monkeypatch.setattr(ew_proof, "_CANARY", {})
    monkeypatch.setattr(ew_proof, "_CANARY_UNRUN", set())
    monkeypatch.setattr(ew_synthetic, "synthesise", lambda kernel, spec, cands: [object()])
    monkeypatch.setattr(C, "write_job", lambda *a, **k: ("/nonexistent-proof-job", 0))
    outcomes = iter([_errors.ProofCouldNotRun("no room for the worker"), {(256, 4, 3): ("fault", "")}])

    def run(where, cands):
        o = next(outcomes)
        if isinstance(o, Exception):
            raise o
        return o, None
    monkeypatch.setattr(C, "run_candidates", run)
    first = ew_proof.canary("vmm")
    assert "could not run" in first and "vmm" in ew_proof._CANARY_UNRUN
    assert ew_proof.canary("vmm") == ""                # asked again, and seen
    assert "vmm" not in ew_proof._CANARY_UNRUN
    assert ew_proof.canary("vmm") == ""                # a seen guard is kept: not asked a third time
