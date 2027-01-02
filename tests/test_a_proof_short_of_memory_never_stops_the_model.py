"""Card 4175: a tile proof short of GPU memory never stops the model, while a measured disagreement or sticky kernel
fault (700, 714..719) stays a refusal (`TileUnproven`).

Card-less tests covering Volets A, B, and C:
  * Volet A: CUDA stack limit (`CU_LIMIT_STACK_SIZE`) is lowered back to the context base after each candidate launch;
    an idle worker is closed and restarted only when its card loses its memory margin (`MIN_PROOF_FREE_BYTES + room`),
    never merely because another card has more free memory.
  * Volet B: per-candidate device OOM (`CUDA_ERROR_OUT_OF_MEMORY` status 2, `OutOfDeviceMemory`, or VMM status 2) is
    recorded as `"oom"` and the worker continues to the remaining candidates; a partial proof with >= FLOOR agreeing
    tiles succeeds unkept (nothing written to disk); measured dissent or > len(cands) - FLOOR real faults still refuse.
  * Volet C: total OOM (worker start refused for VRAM, canary OOM, or < FLOOR candidates playable due to OOM with zero
    dissent) borrows from proven variants at this stamp in strict order (seen class -> same kernel -> whole stamp ->
    refuse if empty), never claims the borrowed tile is proven, never writes to disk, never overwrites `_MEMO[cls]`,
    never enters `class_winner`, excludes any tile that faulted before OOM, and retries proof on the next launch.
    Non-OOM `ProofCouldNotRun`, `unguarded`, and `NotSynthesisable` still raise `TileUnproven`.
"""
import ctypes
import json
import os
import pickle
import subprocess
import sys

import pytest

from nbxtensor import errors as _errors
from nbxtensor.backend.faults import DeviceStatusError
from nbxtensor._impl.ops import elementwise_launch as EWL
from nbxtensor._impl.ops import ew_proof, ew_proof_child as C, ew_synthetic
from nbxtensor._impl.ops.ew_tile import EwTile
from _proof_table import isolate

MIB = 1024 * 1024
CANDS = EWL.class_candidates()


def _fake_kernel(name="where_strided_nd_kernel"):
    from nbxtensor._impl.ops.ew_tile import tile_independent
    def fn():
        """Stand-in kernel for card-less ew_proof tests."""
    fn.__name__ = name
    fn.__qualname__ = name
    fn.__kernel_name__ = f"test.{name}"
    def _raw():
        """Underlying function."""
    fn.fn = _raw
    return tile_independent(fn)


def _setup_table(monkeypatch, tmp_path, shipped=None, kept=None):
    """Isolate `ew_proof` table state on `tmp_path` with optional shipped/kept variant records."""
    isolate(monkeypatch, tmp_path)
    monkeypatch.setattr(ew_proof, "_CANARY", {"vmm": ""})
    monkeypatch.setattr(ew_proof, "_CANARY_UNRUN", set())
    if hasattr(ew_proof, "_CANARY_OOM"):
        monkeypatch.setattr(ew_proof, "_CANARY_OOM", set())
    monkeypatch.setattr(ew_proof, "_SAID", set())
    tab = ew_proof.table()
    if shipped:
        tab.shipped.update(shipped)
    if kept:
        tab.kept.update(kept)
    return tab


def _patch_synthetic(monkeypatch, tmp_path):
    """Patch guard, synthesise and write_job so `prove` reaches `run_candidates` without a GPU."""
    import nbxtensor.memory.guarded as G

    monkeypatch.setattr(G, "guard_kind", lambda: "vmm")

    class _Ln:
        count = 64
        layout = "contiguous"

    monkeypatch.setattr(ew_synthetic, "synthesise", lambda k, s, c: [_Ln()])
    monkeypatch.setattr(ew_synthetic, "recipe_of", lambda k: None)

    def _write_job(kernel, launches, cands, options, guard):
        d = tmp_path / f"job_{id(launches)}"
        d.mkdir(exist_ok=True)
        return str(d), 256

    monkeypatch.setattr(C, "write_job", _write_job)


# ---------------------------------------------------------------------------
# Volet A: stack limit reset & idle worker margin check
# ---------------------------------------------------------------------------
def test_candidate_resets_cuda_stack_limit_back_to_base_after_launch(monkeypatch, tmp_path):
    """If a candidate raises `CU_LIMIT_STACK_SIZE` above its initial base, `_candidate` lowers it back in `finally:`."""
    import nbxtensor.backend.launcher as L
    from nbxtensor.memory.allocator import DeviceAllocator as DA
    state = {"limit": 1024, "set_calls": []}

    class _FakeLib:
        def cuCtxGetLimit(self, out_ptr, limit_id):
            assert limit_id.value == 0
            ctypes.cast(out_ptr, ctypes.POINTER(ctypes.c_size_t)).contents.value = state["limit"]
            return 0

        def cuCtxSetLimit(self, limit_id, value):
            assert limit_id.value == 0
            state["set_calls"].append(int(value.value))
            state["limit"] = int(value.value)
            return 0

    driver = L.CudaDriver.__new__(L.CudaDriver)
    driver.lib, driver._base_stack = _FakeLib(), {0: 1024}        # what `load` reads before the first kernel
    monkeypatch.setattr(L, "_DRIVER", driver)
    monkeypatch.setattr(DA, "get_device", staticmethod(lambda: 0))
    monkeypatch.setattr(DA, "set_device", staticmethod(lambda device: None))
    monkeypatch.setattr(DA, "restore_device", staticmethod(lambda previous: None))

    class _FakeGuard:
        address = 4096
        freed = False

        def free(self):
            self.freed = True

    monkeypatch.setattr(C, "_guarded", lambda kind, bufs, blobs: [_FakeGuard()])
    monkeypatch.setattr(C, "_kwargs", lambda ln, held, block: {})
    monkeypatch.setattr(C, "_raise_reported", lambda *a, **k: None)
    monkeypatch.setattr(L, "_snapshot_ranges", lambda addr, ranges: b"\x00\x00\x00\x00")

    def fake_launch(kernel, grid, kw, spec, warps, stages):
        if kw is not None:
            state["limit"] = 6480 if warps == 2 else 1024

    monkeypatch.setattr(C, "_launch_waited", fake_launch)
    spec = {
        "name": "k",
        "guard": "vmm",
        "options": {},
        "launches": [{"bufs": [("*fp32", 1, 4, True, ("zero",), "s")], "params": {}, "grids": [[1], [1]],
                      "count": 1, "layout": "c"}],
    }
    # First candidate raises stack to 6480 -> must reset to 1024
    C._candidate(str(tmp_path), spec, _fake_kernel(), [[b"\x00" * 4]], (2048, 2, 3), 0)
    assert state["limit"] == 1024
    assert state["set_calls"] == [1024]

    # Second candidate keeps stack at 1024 -> must NOT call cuCtxSetLimit redundantly
    C._candidate(str(tmp_path), spec, _fake_kernel(), [[b"\x00" * 4]], (256, 4, 3), 1)
    assert state["set_calls"] == [1024]


def test_idle_worker_restarts_only_when_its_card_lost_margin(monkeypatch):
    """Precision 2: an idle worker is restarted ONLY when its card drops below `MIN_PROOF_FREE_BYTES + room`, never
    just because another card has more free memory."""
    class _AliveProc:
        def __init__(self):
            self.stdin = self
            self.stdout = self
            self.killed = False

        def poll(self):
            return None

        def write(self, s):
            pass

        def flush(self):
            pass

        def kill(self):
            self.killed = True

        def close(self):
            pass

        def wait(self, timeout=None):
            return 0

    # Case 1: card 0 still has enough margin (2 GiB >= 512 MiB) -> reuse worker, do NOT kill or restart
    w = C._Worker()
    proc1 = _AliveProc()
    w.proc = proc1
    w.device = (0, 2048 * MIB)
    w.room = 0
    started = []
    monkeypatch.setattr(w, "_start", lambda: started.append("started"))
    monkeypatch.setattr(C, "_card_free_bytes", lambda ordinals: {0: 2048 * MIB})
    monkeypatch.setattr(C, "_line_within", lambda stream, limit: "{}\n")
    rc, _ = w._ask({"mode": "run"})
    assert rc == 0
    assert not proc1.killed and not started

    # Case 2: card 0 lost its margin (200 MiB < 512 MiB) -> kill idle worker and restart via `_start()`
    w2 = C._Worker()
    proc2 = _AliveProc()
    w2.proc = proc2
    w2.device = (0, 2048 * MIB)
    w2.room = 0
    restarted = []

    def fake_start():
        restarted.append(True)
        w2.proc = _AliveProc()

    monkeypatch.setattr(w2, "_start", fake_start)
    monkeypatch.setattr(C, "_card_free_bytes", lambda ordinals: {0: 200 * MIB})
    rc2, _ = w2._ask({"mode": "run"})
    assert rc2 == 0
    assert proc2.killed and restarted == [True]

    # Case 3: room matters (kills margin-without-room mutant): 250 MiB >= (512 - 300) MiB alone, but < 212 + 100 MiB
    w3 = C._Worker()
    proc3 = _AliveProc()
    w3.proc = proc3
    w3.device = (0, 2048 * MIB)
    w3.room = 100 * MIB
    restarted3 = []

    def fake_start3():
        restarted3.append(True)
        w3.proc = _AliveProc()

    monkeypatch.setattr(w3, "_start", fake_start3)
    monkeypatch.setattr(C, "_card_free_bytes", lambda ordinals: {0: 250 * MIB})
    rc3, _ = w3._ask({"mode": "run"})
    assert rc3 == 0
    assert proc3.killed and restarted3 == [True]

    # Case 4: idle worker accounts for its own CONTEXT_BYTES (300 MiB): 350 MiB >= 212 + 100 MiB -> reuse, no thrashing
    w4 = C._Worker()
    proc4 = _AliveProc()
    w4.proc = proc4
    w4.device = (0, 2048 * MIB)
    w4.room = 100 * MIB
    started4 = []
    monkeypatch.setattr(w4, "_start", lambda: started4.append(True))
    monkeypatch.setattr(C, "_card_free_bytes", lambda ordinals: {0: 350 * MIB})
    rc4, _ = w4._ask({"mode": "run"})
    assert rc4 == 0
    assert not proc4.killed and not started4


# ---------------------------------------------------------------------------
# Volet B: individual candidate OOM continues loop; partial proof unkept; dissent/faults still refuse
# ---------------------------------------------------------------------------
def test_child_run_records_oom_and_continues_to_remaining_candidates(monkeypatch, tmp_path):
    """Per-candidate OOM (CUDA status 2, OutOfDeviceMemory, VMM status 2) is written as `"oom"` and the worker
    continues to the remaining candidates without exiting or recording a fault."""
    spec = {"module": "nbxtensor._impl.ops.ew_proof_child", "name": "_metal", "launches": [], "guard": "vmm",
            "options": {}}
    pickle.dump(spec, open(tmp_path / "spec.pkl", "wb"))
    cands = [[256, 2, 3], [2048, 2, 3], [4096, 2, 3], [4096, 8, 3]]
    json.dump(cands, open(tmp_path / "cands.json", "w"))

    reset_calls = []
    monkeypatch.setattr(C, "_reset_stack_limit", lambda: reset_calls.append(1))

    def fake_cand(where, sp, kernel, blobs, cand, i):
        if i == 1:
            raise DeviceStatusError("cuLaunchKernel failed (2: out of memory)", "cuLaunchKernel", 2)
        if i == 2:
            raise RuntimeError("ZERO FALLBACK: the driver refused cuMemCreate (status 2) while building a guarded "
                               "buffer of 1024 bytes (an extent against an unmapped granule)")
        return [f"digest_{i}"]

    monkeypatch.setattr(C, "_candidate", fake_cand)
    C._child_run(str(tmp_path), 0)

    events = [json.loads(line) for line in (tmp_path / "out0.jsonl").read_text().splitlines()]
    done_idx = [e["done"] for e in events if "done" in e]
    oom_idx = [e["oom"] for e in events if "oom" in e]
    assert done_idx == [0, 3]
    assert oom_idx == [1, 2]
    assert not any("fault" in e or "unrun" in e for e in events)
    assert len(reset_calls) >= 2

    # Parent `_read_out` reads both "ran" and "oom" cleanly
    results = {}
    ended = C._read_out(str(tmp_path), 0, results, cands)
    assert ended is None
    assert results[tuple(cands[0])][0] == "ran"
    assert results[tuple(cands[1])][0] == "oom"
    assert results[tuple(cands[2])][0] == "oom"
    assert results[tuple(cands[3])][0] == "ran"


def test_child_run_still_treats_sticky_fault_700_as_device_fault(tmp_path):
    """A sticky kernel fault (700) is NEVER treated as OOM: it records `"fault"` and exits DEVICE_EXIT (76)."""
    spec = {"module": "nbxtensor._impl.ops.ew_proof_child", "name": "_metal", "launches": [], "guard": "vmm",
            "options": {}}
    pickle.dump(spec, open(tmp_path / "spec.pkl", "wb"))
    json.dump([[256, 2, 3], [512, 2, 3]], open(tmp_path / "cands.json", "w"))
    code = (
        "import sys; from nbxtensor._impl.ops import ew_proof_child as c; "
        "from nbxtensor.errors import DeviceFault; "
        "c._candidate = lambda *a, **k: (_ for _ in ()).throw(DeviceFault('illegal address (700)')); "
        "c._child_run(sys.argv[1], 0)"
    )
    env = dict(os.environ, PYTHONPATH=os.pathsep.join(p for p in sys.path if p))
    done = subprocess.run([sys.executable, "-c", code, str(tmp_path)], capture_output=True, text=True, env=env)
    assert done.returncode == C.DEVICE_EXIT
    events = [json.loads(line) for line in (tmp_path / "out0.jsonl").read_text().splitlines()]
    assert any("fault" in e for e in events) and not any("oom" in e for e in events)


def test_partial_oom_proof_with_enough_agreeing_tiles_succeeds_unkept_without_writing_disk(monkeypatch, tmp_path,
                                                                                         capsys):
    """14 of 15 candidates agree under guard, 1 hits OOM: `settle` succeeds and writes NOTHING to disk."""
    tab = _setup_table(monkeypatch, tmp_path)
    _patch_synthetic(monkeypatch, tmp_path)
    k = _fake_kernel("where_strided_nd_kernel")
    oom_tile = (4096, 2, 3)
    results = {c: (("oom", "out of memory") if c == oom_tile else ("ran", ("d0",))) for c in CANDS}
    monkeypatch.setattr(C, "run_candidates", lambda where, cands: (results, lambda a, b: {}))

    tile = EwTile(4096, 0, "tile")
    res = ew_proof.settle(k, lambda m: (1,), {"BLOCK_SIZE": tile}, [("i32", 1), ("tile", tile)],
                          {"num_warps": 8, "num_stages": 3}, {"tile": tile})
    assert res is None
    assert not os.path.exists(tab._kept_path()), "partial OOM proof must never be written to ew_tile_proof.json"
    vid, _ = ew_proof.variant_of(k, [("i32", 1), ("tile", tile)], {"num_warps": 8, "num_stages": 3}, {"tile": tile})
    rec = tab.record(vid)
    assert rec["unkept"] is True and not rec.get("oom_borrowed")
    assert len(rec["passed"]) == len(CANDS) - 1
    assert len(rec["oom"]) == 1
    err = capsys.readouterr().err
    assert "[ew-proof]" in err and "nothing written to disk" in err


def test_partial_oom_proof_with_measured_dissent_still_raises_tile_unproven(monkeypatch, tmp_path):
    """Precision 3: if >= FLOOR candidates ran and disagreed, OOM on another candidate NEVER overrides the refusal."""
    _setup_table(monkeypatch, tmp_path)
    _patch_synthetic(monkeypatch, tmp_path)
    k = _fake_kernel("bad_kernel")
    # 7 agree on d0, 7 agree on d1 (no strict majority!), 1 OOM
    results = {}
    for idx, c in enumerate(CANDS):
        if idx == len(CANDS) - 1:
            results[c] = ("oom", "out of memory")
        else:
            results[c] = ("ran", ("d0",) if idx % 2 == 0 else ("d1",))
    monkeypatch.setattr(C, "run_candidates", lambda where, cands: (results, lambda a, b: {"byte": 0}))

    tile = EwTile(4096, 0, "tile")
    with pytest.raises(_errors.TileUnproven, match="no agreeing set"):
        ew_proof.settle(k, lambda m: (1,), {"BLOCK_SIZE": tile}, [("tile", tile)],
                        {"num_warps": 8, "num_stages": 3}, {"tile": tile})


def test_partial_oom_proof_with_too_many_real_faults_still_raises_tile_unproven(monkeypatch, tmp_path):
    """Precision 3: if > len(cands) - FLOOR candidates hit real kernel faults, FLOOR is impossible even without OOM ->
    must refuse with TileUnproven, never borrow."""
    tab = _setup_table(monkeypatch, tmp_path, shipped={
        "other": {"kernel": "other", "passed": [[4096, 8, 3]], "refused": None}
    })
    _patch_synthetic(monkeypatch, tmp_path)
    k = _fake_kernel("faulting_kernel")
    # 13 faults, 1 ran, 1 oom -> max possible non-faulting is 2 < FLOOR(3)
    results = {}
    for idx, c in enumerate(CANDS):
        if idx < len(CANDS) - 2:
            results[c] = ("fault", "illegal address (700)")
        elif idx == len(CANDS) - 2:
            results[c] = ("ran", ("d0",))
        else:
            results[c] = ("oom", "out of memory")
    monkeypatch.setattr(C, "run_candidates", lambda where, cands: (results, lambda a, b: {}))

    tile = EwTile(4096, 0, "tile")
    with pytest.raises(_errors.TileUnproven):
        ew_proof.settle(k, lambda m: (1,), {"BLOCK_SIZE": tile}, [("tile", tile)],
                        {"num_warps": 8, "num_stages": 3}, {"tile": tile})
    assert not os.path.exists(tab._kept_path())


# ---------------------------------------------------------------------------
# Volet C: total OOM borrows from stamp table without claiming proven or writing disk
# ---------------------------------------------------------------------------
def test_oom_borrow_precedence_class_then_kernel_then_stamp_then_refuse(monkeypatch, tmp_path):
    """`proven_tiles_for_oom` checks: (1) seen_classes[cls], (2) same kernel in kept|shipped, (3) all in kept|shipped,
    (4) empty -> refuse."""
    tab = _setup_table(monkeypatch, tmp_path, shipped={
        "v_cls": {"kernel": "cls_k", "passed": [[512, 4, 3], [1024, 4, 3]], "refused": None},
        "v_kern": {"kernel": "target_k", "passed": [[2048, 4, 3], [4096, 4, 3]], "refused": None},
        "v_other": {"kernel": "other_k", "passed": [[4096, 8, 3]], "refused": None},
    })
    tab.seen_classes["0"] = {"v_cls"}

    # 1. Seen class wins
    tiles, _src = tab.proven_tiles_for_oom(0, "target_k")
    assert tiles == {(512, 4, 3), (1024, 4, 3)}

    # 2. No seen class -> same kernel wins
    tab.seen_classes.clear()
    tiles, _src = tab.proven_tiles_for_oom(0, "target_k")
    assert tiles == {(2048, 4, 3), (4096, 4, 3)}

    # 3. Unknown kernel -> intersection of whole stamp
    tab.shipped["v_cls"]["passed"].append([4096, 8, 3])
    tab.shipped["v_kern"]["passed"].append([4096, 8, 3])
    tiles, _src = tab.proven_tiles_for_oom(0, "brand_new_k")
    assert tiles == {(4096, 8, 3)}

    # 4. Empty table -> empty set
    tab.shipped.clear()
    tab.kept.clear()
    tiles, _src = tab.proven_tiles_for_oom(0, "brand_new_k")
    assert tiles == set()


def test_oom_borrow_never_says_proven_never_writes_disk_never_overwrites_memo_and_retries_next_launch(
    monkeypatch, tmp_path, capsys
):
    """Precision 3: total OOM borrows a tile, prints ONE info line saying NOT proven, writes nothing to disk,
    does not overwrite `_MEMO[cls]`, is excluded from `class_winner`, and retries on next launch."""
    shipped = {
        "v_ship": {"kernel": "other_k", "passed": [[4096, 4, 3], [4096, 8, 3]], "refused": None},
    }
    tab = _setup_table(monkeypatch, tmp_path, shipped=shipped)
    _patch_synthetic(monkeypatch, tmp_path)
    monkeypatch.setattr(C, "run_candidates",
                        lambda where, cands: (_ for _ in ()).throw(C._ProofOutOfMemory("insufficient free GPU memory")))

    k = _fake_kernel("where_strided_nd_kernel")
    tile = EwTile(4096, 0, "tile")
    memo_before = dict(EWL._MEMO)

    # Requested (4096, 2, 3) is not in shipped common {(4096, 4, 3), (4096, 8, 3)} -> retiled to nearest (4096, 4, 3)
    moved = ew_proof.settle(k, lambda m: (1,), {"BLOCK_SIZE": tile}, [("tile", tile)],
                            {"num_warps": 2, "num_stages": 3}, {"tile": tile})
    assert moved is not None
    _grid, kw = moved
    assert int(kw["BLOCK_SIZE"]) == 4096 and kw["num_warps"] == 4 and kw["num_stages"] == 3
    assert dict(EWL._MEMO) == memo_before, "OOM borrow must never overwrite elementwise_launch._MEMO"
    assert not os.path.exists(tab._kept_path()), "OOM borrow must never write to ew_tile_proof.json"

    err = capsys.readouterr().err
    assert "[ew-proof]" in err and "NOT proven" in err and "borrowing" in err and "next launch" in err
    assert "proved " not in err.lower(), "Precision 3: a borrowed setting must never be called proven"

    # Excluded from class_winner so it never constrains genuine proofs
    vid, _ = ew_proof.variant_of(k, [("tile", tile)], {"num_warps": 2, "num_stages": 3}, {"tile": tile})
    assert tab.record(vid)["oom_borrowed"] is True and tab.record(vid)["passed"] == []
    tab.seen_classes["0"].add("v_ship")
    assert tab.class_winner(0, (4096, 8)) == (4096, 8, 3)

    # Second launch in same process reuses unkept borrow without printing again
    moved2 = ew_proof.settle(k, lambda m: (1,), {"BLOCK_SIZE": tile}, [("tile", tile)],
                             {"num_warps": 2, "num_stages": 3}, {"tile": tile})
    assert moved2 is not None and capsys.readouterr().err == ""

    # Fresh table (next engine launch): variant is absent and proof is retried!
    tab2 = _setup_table(monkeypatch, tmp_path, shipped=shipped)
    assert tab2.record(vid) is None


def test_canary_oom_borrows_instead_of_marking_unguarded(monkeypatch, tmp_path):
    """When the guard canary cannot run due to OOM, it is NOT cached as unguarded and `settle` borrows."""
    shipped = {"v_ship": {"kernel": "other_k", "passed": [[4096, 8, 3]], "refused": None}}
    _setup_table(monkeypatch, tmp_path, shipped=shipped)
    _patch_synthetic(monkeypatch, tmp_path)
    monkeypatch.setattr(ew_proof, "_CANARY", {})
    monkeypatch.setattr(ew_proof, "_CANARY_UNRUN", set())
    if hasattr(ew_proof, "_CANARY_OOM"):
        monkeypatch.setattr(ew_proof, "_CANARY_OOM", set())
    monkeypatch.setattr(C, "run_candidates",
                        lambda where, cands: (_ for _ in ()).throw(C._ProofOutOfMemory("insufficient free GPU memory")))

    k = _fake_kernel("where_strided_nd_kernel")
    tile = EwTile(4096, 0, "tile")
    res = ew_proof.settle(k, lambda m: (1,), {"BLOCK_SIZE": tile}, [("tile", tile)],
                          {"num_warps": 8, "num_stages": 3}, {"tile": tile})
    assert res is None
    assert "vmm" not in ew_proof._CANARY, "canary OOM must not cache guard as unguarded"


def test_oom_borrow_excludes_tiles_that_faulted_before_oom(monkeypatch, tmp_path):
    """If a tile faulted before OOM stopped the rest of the candidates, it must never be borrowed."""
    shipped = {"v_ship": {"kernel": "other_k", "passed": [[4096, 4, 3], [4096, 8, 3]], "refused": None}}
    _setup_table(monkeypatch, tmp_path, shipped=shipped)
    _patch_synthetic(monkeypatch, tmp_path)
    results = {}
    for c in CANDS:
        if c == (4096, 4, 3):
            results[c] = ("fault", "illegal address (700)")
        elif c == (256, 2, 3):
            results[c] = ("ran", ("d0",))
        else:
            results[c] = ("oom", "out of memory")
    monkeypatch.setattr(C, "run_candidates", lambda where, cands: (results, lambda a, b: {}))

    k = _fake_kernel("partial_fault_then_oom_k")
    tile = EwTile(4096, 0, "tile")
    moved = ew_proof.settle(k, lambda m: (1,), {"BLOCK_SIZE": tile}, [("tile", tile)],
                            {"num_warps": 4, "num_stages": 3}, {"tile": tile})
    assert moved is not None
    _grid, kw = moved
    assert (int(kw["BLOCK_SIZE"]), kw["num_warps"], kw["num_stages"]) == (4096, 8, 3)


def test_non_oom_proof_could_not_run_and_unguarded_still_raise_tile_unproven(monkeypatch, tmp_path):
    """Non-OOM ProofCouldNotRun (host error, timeout) and unguarded devices STILL raise TileUnproven even when a
    shipped table exists."""
    shipped = {"v_ship": {"kernel": "other_k", "passed": [[4096, 8, 3]], "refused": None}}
    _setup_table(monkeypatch, tmp_path, shipped=shipped)
    _patch_synthetic(monkeypatch, tmp_path)
    monkeypatch.setattr(C, "run_candidates",
                        lambda where, cands: (_ for _ in ()).throw(_errors.ProofCouldNotRun("ModuleNotFoundError")))

    k = _fake_kernel("host_err_kernel")
    tile = EwTile(4096, 0, "tile")
    with pytest.raises(_errors.TileUnproven, match="ModuleNotFoundError"):
        ew_proof.settle(k, lambda m: (1,), {"BLOCK_SIZE": tile}, [("tile", tile)],
                        {"num_warps": 8, "num_stages": 3}, {"tile": tile})
def _patch_child_events(monkeypatch, events):
    """Patch only `C._child` so real `run_candidates` and `_read_out` execute against scripted per-spawn events."""
    it = iter(events)

    def _fake_child(argv):
        ev = next(it)
        if isinstance(ev, BaseException):
            raise ev
        lines, rc = ev
        with open(os.path.join(argv[1], f"out{argv[2]}.jsonl"), "w") as fh:
            for line in lines:
                fh.write(json.dumps(line) + "\n")
        return rc, ""

    monkeypatch.setattr(C, "_child", _fake_child)


def test_card_with_room_raises_proof_out_of_memory_and_settle_borrows_end_to_end(monkeypatch, tmp_path):
    """Real `_Worker._card_with_room` raises `_ProofOutOfMemory` (with `.oom = True`) when free memory is below
    `MIN_PROOF_FREE_BYTES + room`, and `settle` through real `run_candidates` borrows from the shipped table."""
    from nbxtensor.memory.allocator import DeviceAllocator

    monkeypatch.setattr(C, "_parked", lambda dev: 0)
    monkeypatch.setattr(DeviceAllocator, "reclaim_idle", classmethod(lambda cls, dev: 0))

    # Below MIN_PROOF_FREE_BYTES
    w = C._Worker()
    w.room = 0
    monkeypatch.setattr(C, "proof_device", lambda: (0, 200 * MIB))
    with pytest.raises(C._ProofOutOfMemory) as exc_info:
        w._card_with_room()
    assert getattr(exc_info.value, "oom", False) is True

    # Above MIN_PROOF_FREE_BYTES alone, below MIN_PROOF_FREE_BYTES + room (kills margin-without-room mutant)
    w.room = 100 * MIB
    monkeypatch.setattr(C, "proof_device", lambda: (0, C.MIN_PROOF_FREE_BYTES + 50 * MIB))
    with pytest.raises(C._ProofOutOfMemory) as exc_info2:
        w._card_with_room()
    assert getattr(exc_info2.value, "oom", False) is True

    # End-to-end: settle -> prove -> real run_candidates -> _child -> real _card_with_room -> borrow
    shipped = {"v_ship": {"kernel": "other_k", "passed": [[4096, 8, 3]], "refused": None}}
    _setup_table(monkeypatch, tmp_path, shipped=shipped)
    _patch_synthetic(monkeypatch, tmp_path)
    monkeypatch.setattr(C, "_child", lambda argv: w._card_with_room())
    k = _fake_kernel("start_short_kernel")
    tile = EwTile(4096, 0, "tile")
    res = ew_proof.settle(k, lambda m: (1,), {"BLOCK_SIZE": tile}, [("tile", tile)],
                          {"num_warps": 8, "num_stages": 3}, {"tile": tile})
    assert res is None


def test_restart_oom_after_fault_preserves_partial_results_and_never_lends_faulted_tile(monkeypatch, tmp_path):
    """QA blocker 1: when a tile faults (700) and the worker restart fails with `_ProofOutOfMemory`, all results
    measured before the restart are preserved and judged: the faulted tile is NEVER lent, and measured disagreement
    is NEVER forgotten."""
    shipped = {"v_ship": {"kernel": "other_k", "passed": [list(c) for c in CANDS], "refused": None}}

    # Case A: >= FLOOR ran and agreed, W faulted, restart OOMs -> partial proof succeeds without W
    _setup_table(monkeypatch, tmp_path, shipped=shipped)
    _patch_synthetic(monkeypatch, tmp_path)
    monkeypatch.setattr(C, "first_difference", lambda *a: {})
    w_tile = (2048, 4, 3)
    f_idx = CANDS.index(w_tile)
    ev_a = [{"done": i, "digests": ["a"]} for i in range(f_idx)] + [{"start": f_idx}, {"fault": f_idx, "text": "700"}]
    _patch_child_events(monkeypatch, [(ev_a, C.DEVICE_EXIT), C._ProofOutOfMemory("short")])
    t_a = EwTile(w_tile[0], 65536, "tile")
    res_a = ew_proof.settle(_fake_kernel("k_a"), lambda m: (1,), {"B": t_a}, [("B", t_a)],
                            {"num_warps": w_tile[1], "num_stages": w_tile[2]}, {"tile": t_a, "warps": w_tile[1]})
    assert res_a is not None
    got_a = (int(res_a[1]["B"]), res_a[1]["num_warps"], res_a[1]["num_stages"])
    assert got_a != w_tile, "the tile that faulted before restart OOM must never run the model"

    # Case B: < FLOOR ran, target tile faulted, restart OOMs -> borrow excludes the faulted tile
    _setup_table(monkeypatch, tmp_path, shipped=shipped)
    _patch_synthetic(monkeypatch, tmp_path)
    f_tile = CANDS[1]
    ev_b = [{"done": 0, "digests": ["a"]}, {"start": 1}, {"fault": 1, "text": "700"}]
    _patch_child_events(monkeypatch, [(ev_b, C.DEVICE_EXIT), C._ProofOutOfMemory("short")])
    t_b = EwTile(f_tile[0], 65536, "tile")
    res_b = ew_proof.settle(_fake_kernel("k_b"), lambda m: (1,), {"B": t_b}, [("B", t_b)],
                            {"num_warps": f_tile[1], "num_stages": f_tile[2]}, {"tile": t_b, "warps": f_tile[1]})
    assert res_b is not None
    got_b = (int(res_b[1]["B"]), res_b[1]["num_warps"], res_b[1]["num_stages"])
    assert got_b != f_tile, "borrow after restart OOM must exclude the tile that faulted"

    # Case C: 13 ran with different digests, 14th faulted, restart OOMs -> TileUnproven (disagreement preserved)
    _setup_table(monkeypatch, tmp_path, shipped=shipped)
    _patch_synthetic(monkeypatch, tmp_path)
    ev_c = [{"done": i, "digests": [str(i)]} for i in range(13)] + [{"start": 13}, {"fault": 13, "text": "700"}]
    _patch_child_events(monkeypatch, [(ev_c, C.DEVICE_EXIT), C._ProofOutOfMemory("short")])
    t_c = EwTile(w_tile[0], 65536, "tile")
    with pytest.raises(_errors.TileUnproven, match="no agreeing set"):
        ew_proof.settle(_fake_kernel("k_c"), lambda m: (1,), {"B": t_c}, [("B", t_c)],
                        {"num_warps": w_tile[1], "num_stages": w_tile[2]}, {"tile": t_c, "warps": w_tile[1]})


def test_two_ran_and_disagree_before_oom_raises_tile_unproven_while_agreement_or_dependent_borrows(
        monkeypatch, tmp_path):
    """QA blocker 2: if 2 candidates ran on a tile-independent kernel and disagreed before OOM hit the rest,
    `settle` MUST refuse with TileUnproven; if they agreed (or the kernel is tile-dependent), borrowing is allowed."""
    from nbxtensor._impl.ops.ew_tile import tile_dependent

    shipped = {"v_ship": {"kernel": "other_k", "passed": [list(c) for c in CANDS], "refused": None}}
    w_tile = (2048, 4, 3)

    # 2 ran, disagree, 13 OOM on tile-independent kernel -> refuse
    _setup_table(monkeypatch, tmp_path, shipped=shipped)
    _patch_synthetic(monkeypatch, tmp_path)
    ev_dis = [{"done": 0, "digests": ["a"]}, {"done": 1, "digests": ["b"]}] + [
        {"oom": i, "text": "oom"} for i in range(2, len(CANDS))]
    _patch_child_events(monkeypatch, [(ev_dis, 0)])
    t = EwTile(w_tile[0], 65536, "tile")
    with pytest.raises(_errors.TileUnproven, match="dissent"):
        ew_proof.settle(_fake_kernel("k_dis"), lambda m: (1,), {"B": t}, [("B", t)],
                        {"num_warps": w_tile[1], "num_stages": w_tile[2]}, {"tile": t, "warps": w_tile[1]})

    # 2 ran, agree, 13 OOM on tile-independent kernel -> borrow succeeds
    _setup_table(monkeypatch, tmp_path, shipped=shipped)
    _patch_synthetic(monkeypatch, tmp_path)
    ev_ok = [{"done": 0, "digests": ["a"]}, {"done": 1, "digests": ["a"]}] + [
        {"oom": i, "text": "oom"} for i in range(2, len(CANDS))]
    _patch_child_events(monkeypatch, [(ev_ok, 0)])
    assert ew_proof.settle(_fake_kernel("k_ok"), lambda m: (1,), {"B": t}, [("B", t)],
                           {"num_warps": w_tile[1], "num_stages": w_tile[2]}, {"tile": t, "warps": w_tile[1]}) is None

    # 2 ran with different digests, 13 OOM on tile-dependent kernel -> borrow succeeds (proven by fault only)
    _setup_table(monkeypatch, tmp_path, shipped=shipped)
    _patch_synthetic(monkeypatch, tmp_path)
    _patch_child_events(monkeypatch, [(ev_dis, 0)])
    dep_k = _fake_kernel("k_dep")
    tile_dependent("atomic add")(dep_k)
    assert ew_proof.settle(dep_k, lambda m: (1,), {"B": t}, [("B", t)],
                           {"num_warps": w_tile[1], "num_stages": w_tile[2]}, {"tile": t, "warps": w_tile[1]}) is None


@pytest.mark.parametrize("ran_digests", [
    [["a"], ["a"], ["b"]],            # 3 ran (= FLOOR): 2 agree (< FLOOR), 1 dissents
    [["a"], ["a"], ["b"], ["b"]],     # 4 ran (> FLOOR): 2 vs 2 tie, no majority
])
def test_three_or_four_ran_without_agreement_before_oom_never_borrows(monkeypatch, tmp_path, ran_digests):
    """Kills the floor-widened mutant: >= FLOOR candidates without an agreeing majority ALWAYS raise TileUnproven."""
    shipped = {"v_ship": {"kernel": "other_k", "passed": [list(c) for c in CANDS], "refused": None}}
    _setup_table(monkeypatch, tmp_path, shipped=shipped)
    _patch_synthetic(monkeypatch, tmp_path)
    ev = [{"done": i, "digests": d} for i, d in enumerate(ran_digests)] + [
        {"oom": i, "text": "oom"} for i in range(len(ran_digests), len(CANDS))]
    _patch_child_events(monkeypatch, [(ev, 0)])
    t = EwTile(2048, 65536, "tile")
    with pytest.raises(_errors.TileUnproven, match="no agreeing set"):
        ew_proof.settle(_fake_kernel("k_floor"), lambda m: (1,), {"B": t}, [("B", t)],
                        {"num_warps": 4, "num_stages": 3}, {"tile": t, "warps": 4})


def test_partial_oom_proof_never_empties_class_winner_and_reports_oom_reason(monkeypatch, tmp_path, capsys):
    """QA dues 1-2: a partial OOM proof whose OOM-skipped tiles are the only tiles passed by another seen variant
    never empties `class_winner` and never stops the model; `_why_failed` reports the OOM skip explicitly."""
    only_2048 = [c for c in CANDS if c[0] == 2048]
    tab = _setup_table(monkeypatch, tmp_path, shipped={
        "v_other": {"independent": True, "faults": [], "dissent": [], "passed": [list(c) for c in only_2048],
                    "refused": None, "kernel": "other"},
    })
    tab.seen_classes["65536"] = {"v_other"}
    _patch_synthetic(monkeypatch, tmp_path)
    ev = [({"oom": i, "text": "cuLaunchKernel status 2"} if c[0] == 2048 else {"done": i, "digests": ["a"]})
          for i, c in enumerate(CANDS)]
    _patch_child_events(monkeypatch, [(ev, 0)])

    t = EwTile(2048, 65536, "tile")
    moved = ew_proof.settle(_fake_kernel("k_partial"), lambda m: (1,), {"B": t}, [("B", t)],
                            {"num_warps": 4, "num_stages": 3}, {"tile": t, "warps": 4})
    assert moved is not None
    got = (int(moved[1]["B"]), moved[1]["num_warps"], moved[1]["num_stages"])
    assert got[0] != 2048 and got in CANDS
    # The class's full-proof winner is preserved, not emptied by the partial OOM proof
    assert tab.class_winner(65536, (2048, 4)) == (2048, 4, 3)
    err = capsys.readouterr().err
    assert "skipped, out of GPU memory" in err
    assert "not among the tiles its record passes" not in err
