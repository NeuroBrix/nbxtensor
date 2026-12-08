"""A test's own proof table: the stamp fixed, the kept and shipped tables under the test's tmp directory, nothing in
memory. A test that runs the guard's canary uses it, since a seen guard is written to the kept table (`canary`)."""
from nbxtensor._impl.ops import ew_proof

STAMP = {"vendor": "v", "profile": "p", "generator": "g", "assembler": "a", "method": "m"}
IDENTITY = {"guard_code": "c0de", "driver": "cuda 12080"}


def isolate(monkeypatch, tmp_path, stamp=STAMP, identity=IDENTITY):
    """Point the proof table at tmp, the guard's identity fixed; returns (kept path, shipped path)."""
    kept, shipped = tmp_path / "kept" / ew_proof.TABLE, tmp_path / "shipped" / ew_proof.TABLE
    monkeypatch.setattr(ew_proof, "stamp", lambda: stamp)
    monkeypatch.setattr(ew_proof._Table, "_kept_path", staticmethod(lambda: str(kept)))
    monkeypatch.setattr(ew_proof._Table, "_shipped_path", staticmethod(lambda: shipped))
    monkeypatch.setattr(ew_proof, "_TABLE", [None])
    monkeypatch.setattr(ew_proof, "guard_identity", lambda: identity)
    return kept, shipped
