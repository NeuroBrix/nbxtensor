"""The guard's canary verdict is a fact of the proof table's stamp: a guard SEEN once is kept in the table and every
later run of the same stamp reads it there and spawns no canary worker; a guard NOT seen, or a canary that could not
run, is that run's alone and never written (a later library may guard what this one does not); the shipped table
takes the kept verdict with the kept proofs."""
import json

import pytest

from nbxtensor.ops import ew_proof, ew_proof_child as C, ew_synthetic

from _proof_table import STAMP as ST, isolate


@pytest.fixture
def run(monkeypatch, tmp_path):
    """A fresh process's view: the stamp, the kept and shipped tables under tmp, no verdict in memory; the canary's
    job files stubbed and its worker counted."""
    kept, shipped = isolate(monkeypatch, tmp_path)
    monkeypatch.setattr(ew_synthetic, "synthesise", lambda kernel, spec, cands: [object()])
    monkeypatch.setattr(C, "write_job", lambda *a, **k: ("/nonexistent-proof-job", 0))
    workers = []

    def fresh(outcome):
        """A new process of the same stamp whose canary worker, if one is spawned, meets `outcome`."""
        monkeypatch.setattr(ew_proof, "_TABLE", [None])
        monkeypatch.setattr(ew_proof, "_CANARY", {})
        monkeypatch.setattr(ew_proof, "_CANARY_UNRUN", set())

        def worker(where, cands):
            workers.append(outcome)
            if isinstance(outcome, Exception):
                raise outcome
            return {tuple(c): outcome for c in cands}, None
        monkeypatch.setattr(C, "run_candidates", worker)
    return fresh, workers, kept, shipped


def _block(path):
    return json.loads(path.read_text())["stamps"][ew_proof.stamp_key(ST)]


def test_a_seen_guard_is_kept_and_a_later_run_of_the_stamp_spawns_no_canary(run):
    fresh, workers, kept, _ = run
    fresh(("fault", "700"))
    assert ew_proof.canary("vmm") == "" and len(workers) == 1
    assert _block(kept)["canary"] == {"vmm": {"seen": True}}
    fresh(("ran", ("x",)))                     # a later run: had it spawned a canary, this one would say NOT seen
    assert ew_proof.canary("vmm") == "" and len(workers) == 1


def test_a_guard_not_seen_is_said_and_never_written(run):
    fresh, workers, kept, _ = run
    fresh(("ran", ("x",)))
    assert "NOT seen" in ew_proof.canary("vmm")
    assert not kept.exists()
    fresh(("fault", "700"))                    # a later run asks again
    assert ew_proof.canary("vmm") == "" and len(workers) == 2


def test_a_canary_that_could_not_run_is_never_written(run):
    fresh, workers, kept, _ = run
    fresh(C.ProofCouldNotRun("no room for the worker"))
    assert "could not run" in ew_proof.canary("vmm")
    assert not kept.exists()


def test_the_shipped_table_takes_the_kept_verdict_and_a_run_reading_it_spawns_none(run, tmp_path):
    fresh, workers, kept, shipped = run
    fresh(("fault", "700"))
    ew_proof.canary("vmm")
    ew_proof.export(str(kept), str(shipped))
    assert _block(shipped)["canary"] == {"vmm": {"seen": True}}
    kept.unlink()                              # a machine with the shipped table alone
    fresh(("ran", ("x",)))
    assert ew_proof.canary("vmm") == "" and len(workers) == 1


def test_a_verdict_is_read_at_its_own_stamp_only(run, monkeypatch):
    fresh, workers, kept, _ = run
    fresh(("fault", "700"))
    ew_proof.canary("vmm")
    other = dict(ST, generator="another compiler")
    monkeypatch.setattr(ew_proof, "stamp", lambda: other)
    fresh(("fault", "700"))
    ew_proof.canary("vmm")
    assert len(workers) == 2                   # another compiler: the canary runs again
