"""The element-wise tile proof's stamp names the compiler through the SAME validated generator alias the certified
entries are served through (`ops/ew_proof.stamp`, `ops/autotune_certified.generator_aliases`).

The fault it cures: `ew_proof.stamp()` wrote the raw `generator_identity()`, so a build whose alias to a published
build is proven byte-identical (the same compiled binaries) found none of that build's tile proofs, and every
published pair of the same compiler needed its own proofs. The alias holds for the tile proof for the same reason it
holds for a certificate: the same binaries.

What each test does if the code is wrong:
1. an aliased build stamps its raw identity (the shipped proofs of the alias's target are not read);
2. a build with no alias, or an alias file the gate refuses, is stamped under another identity than its own;
3. `ew_proof` reads the alias file itself (a second reader of the table beside `autotune_certified`).
Device-free: no kernel runs.
"""
import inspect
import json

import pytest

from nbxtensor.ops import autotune_certified as C
from nbxtensor._impl.ops import ew_proof

FROM = {"triton": "3.8.0+gitabc.nbx1", "name": "mps", "backend_hash": "content-1111111111111111"}
TO = {"triton": "3.8.0+gitabc.nbx1", "name": "mps", "backend_hash": "content-2222222222222222"}
OTHER = {"triton": "3.8.0+gitabc.nbx1", "name": "mps", "backend_hash": "content-3333333333333333"}


def _profile_dir(root, alias_ok=True):
    prof = root / "apple" / "test_profile"
    prof.mkdir(parents=True)
    entry = {"config": {"BLOCK": 64}, "proof": {"backend": TO, "date": "2026-12-01T00:00:00"}}
    (prof / "some_kernel.fp32.json").write_text(json.dumps({"format": C.FORMAT, "entries": {"k": entry}}))
    alias = {"from": FROM, "to": TO, "evidence": {"path": "proof.txt", "sha256": "0" * 64},
             "date": "2026-12-01", "decided_by": "the owner"}
    if not alias_ok:
        alias.pop("evidence")
    (prof / C.GENERATOR_ALIASES).write_text(json.dumps({"aliases": [alias]}))
    return prof


@pytest.fixture
def running(tmp_path, monkeypatch):
    """Point the certified directory at tmp, the profile at it, and let the test choose the running compiler."""
    monkeypatch.setenv("NEUROBRIX_AUTOTUNE_CERTIFIED_DIR", str(tmp_path))
    monkeypatch.setattr(C, "active_profile", lambda: ("apple", "test_profile"))
    monkeypatch.setattr(ew_proof, "_assembler", lambda: "in the backend (mps): see generator.backend_hash")
    C.reset()
    ew_proof._STAMP[0] = None
    ident = {}
    monkeypatch.setattr(C, "generator_identity", lambda: dict(ident["v"]))
    yield ident
    ew_proof._STAMP[0] = None
    C.reset()


def test_an_aliased_build_is_stamped_under_the_alias_target(running, tmp_path):
    _profile_dir(tmp_path)
    running["v"] = FROM
    assert ew_proof.stamp()["generator"] == TO


def test_the_alias_target_and_its_aliased_build_share_one_stamp_key(running, tmp_path):
    _profile_dir(tmp_path)
    running["v"] = TO
    key_to = ew_proof.stamp_key(ew_proof.stamp())
    ew_proof._STAMP[0] = None
    running["v"] = FROM
    assert ew_proof.stamp_key(ew_proof.stamp()) == key_to


def test_a_build_with_no_alias_is_stamped_under_its_own_identity(running, tmp_path):
    _profile_dir(tmp_path)
    running["v"] = OTHER
    assert ew_proof.stamp()["generator"] == OTHER


def test_an_alias_file_the_gate_refuses_aliases_nothing(running, tmp_path):
    _profile_dir(tmp_path, alias_ok=False)
    running["v"] = FROM
    assert ew_proof.stamp()["generator"] == FROM


def test_the_tile_proof_never_reads_the_alias_file_itself():
    src = inspect.getsource(ew_proof)
    assert "GENERATOR_ALIASES" not in src and "generator_aliases.json" not in src
