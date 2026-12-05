"""A certificate proven on one memory class of a profile serves the other class of the same profile.

The V100 16 GB and 32 GB cards are one die at one locked clock: of the keys certified on both classes, 8,208 hold the
same configuration and 6,458 differ with a winners' best_ms ratio of median 1.015 (near-ties within noise). The rule
that an entry serves only the class it was proven on (2026-09-13) is reversed: the running class's own proof is served
first, else the other class's proof from the same file (one file = one profile / die). Unchanged: the proof served
must name the running code generator, and a key in the running class's size-refusal register
(`refused.<cls>g.jsonl`, beside the proof files) is not served another class's proof.

What this test would do if the code were wrong: a 16 GB proof not served on a 32 GB card or the reverse (red); a key
refused by size here served from the other class (red); a proof under another generator served or counted as
coverage (red); the register's key text not matching the key text entries are filed under (red)."""
from __future__ import annotations

import json

import pytest

from nbxtensor.ops import autotune_certified as C
from nbxtensor.ops import certified_index as CI

GEN = "triton 3.6.0"
OTHER_GEN = "triton 3.8.0"
QUAL = "nbxtensor.ops.matmul.matmul_kernel"
KEY = (61440, 131072, 3072, True, True, "fp32", "fp16", "fp32")
KTEXT = C.key_repr(KEY)
# a line exactly as the certifier's register writes it (engine `record_refusal`; nvidia/volta/refused.32g.jsonl)
REAL_LINE = ('{"asked_bytes": 33773060096, "card_bytes": 34359738368, "date": "2026-11-28T23:38:15+00:00", '
             '"kernel": "nbxtensor.ops.matmul.matmul_kernel", "key": "(61440, 131072, 3072, True, True, \'fp32\', '
             '\'fp16\', \'fp32\')", "reason": "the key\'s operands and output ask 33773060096 bytes of the 32641751449 '
             'bytes a 34359738368-byte card plans against (matmul_kernel)", "usable_bytes": 32641751449}')


def _cert(cls_gb: int, block: int, gen: str = GEN) -> dict:
    ver = gen.split()[1]
    return {"config": {"BLOCK_M": block},
            "proof": {"backend": {"triton": ver, "name": "cuda"},
                      "machine": {"device": {"memory_mb": cls_gb * 1024}}}}


def _only(cls_gb: int, block: int = 64, gen: str = GEN) -> dict:
    return _cert(cls_gb, block, gen)


def _both(primary_gb: int, other_gb: int) -> dict:
    e = _cert(primary_gb, 64)
    e["variants"] = {f"{other_gb}g": _cert(other_gb, 128)}
    return e


@pytest.fixture
def store(tmp_path, monkeypatch):
    """A certified directory with one nvidia/volta matmul file whose entries the test gives."""
    root = tmp_path / "certified"
    prof = root / "nvidia" / "volta"
    prof.mkdir(parents=True)
    monkeypatch.setenv("NEUROBRIX_AUTOTUNE_CERTIFIED_DIR", str(root))
    monkeypatch.setattr(CI, "directory", lambda: tmp_path / "index")
    monkeypatch.setattr(C, "_tolerance_for", lambda *a: None)
    monkeypatch.setattr(C, "_LOADED_CLASS", {})
    monkeypatch.setattr(C, "_LOADED", {})
    held = {}
    monkeypatch.setattr(C, "_load", lambda v, p, k, d, tuner=None: held.get("entries"))

    def put(entry: dict, refused: dict = None):
        held["entries"] = {KTEXT: entry}
        (prof / "matmul_kernel.fp32.json").write_text(json.dumps({"entries": held["entries"]}), encoding="utf-8")
        for cls_gb, line in (refused or {}).items():
            (prof / f"refused.{cls_gb}g.jsonl").write_text(line + "\n", encoding="utf-8")
    return put


def _served(cls_gb: int, gen: str = GEN):
    return C.served_certification("nvidia", "volta", QUAL, "fp32", KTEXT, cls_gb, generator=gen)


def test_a_key_proven_on_16g_serves_on_32g(store):
    store(_only(16))
    got = _served(32)
    assert got is not None and C.proof_memory_gb(got["proof"]) == 16


def test_a_key_proven_on_32g_serves_on_16g(store):
    store(_only(32))
    got = _served(16)
    assert got is not None and C.proof_memory_gb(got["proof"]) == 32


def test_the_running_class_own_proof_is_served_first(store):
    store(_both(16, 32))
    assert _served(32)["config"] == {"BLOCK_M": 128}
    assert _served(16)["config"] == {"BLOCK_M": 64}


def test_the_serving_lookup_answers_the_other_class_after_its_own(store):
    assert C.entry_for_memory_gb(_only(16), 32, other_class=True)["config"] == {"BLOCK_M": 64}
    assert C.entry_for_memory_gb(_both(16, 32), 32, other_class=True)["config"] == {"BLOCK_M": 128}
    # the strict question (the certifier's: this class's own head) is unchanged
    assert C.entry_for_memory_gb(_only(16), 32) is None


def test_a_key_refused_by_size_on_the_running_class_is_not_served_the_other_class(store):
    store(_only(16), refused={32: REAL_LINE})
    assert _served(32) is None
    assert _served(16) is not None                       # the register of 32 GB says nothing of a 16 GB card


def test_a_proof_under_another_generator_does_not_serve_across_classes(store):
    store(_only(16, gen=OTHER_GEN))
    assert _served(32, GEN) is None


def test_the_running_class_under_another_generator_falls_to_the_other_class_under_the_running_one(store):
    e = _cert(32, 64, OTHER_GEN)
    e["variants"] = {"16g": _cert(16, 128, GEN)}
    store(e)
    assert _served(32, GEN)["config"] == {"BLOCK_M": 128}


def test_any_class_proof_under_the_running_generator_covers_the_key():
    entries = {KTEXT: _only(16)}
    for cls_gb in (16, 32):
        assert C.entry_covers(entries, KTEXT, cls_gb, need_generator=GEN)
        assert C.coverage_asked(entries, KTEXT, cls_gb, True, False, False, GEN)
    entries = {KTEXT: _only(32)}
    assert C.coverage_asked(entries, KTEXT, 16, True, False, False, GEN)


def test_a_proof_under_another_generator_does_not_cover_on_either_class():
    entries = {KTEXT: _only(16, gen=OTHER_GEN)}
    for cls_gb in (16, 32):
        assert not C.entry_covers(entries, KTEXT, cls_gb, need_generator=GEN)
        assert not C.coverage_asked(entries, KTEXT, cls_gb, True, False, False, GEN)


def test_the_register_key_text_is_the_entries_key_text(tmp_path):
    path = C.refused_path("nvidia", "volta", 32, root=tmp_path)
    assert path == C.file_for("nvidia", "volta", QUAL, "fp32", root=tmp_path).parent / "refused.32g.jsonl"
    assert C.read_refused(path) == {}                    # an absent register is an empty one
    path.parent.mkdir(parents=True)
    path.write_text(REAL_LINE + "\n\n", encoding="utf-8")
    got = C.read_refused(path)
    assert list(got) == [(QUAL, KTEXT)]
    assert C.key_repr(C.parse_key(got[(QUAL, KTEXT)]["key"])) == got[(QUAL, KTEXT)]["key"]


def test_an_unparseable_register_line_is_refused_by_name(tmp_path):
    path = tmp_path / "refused.16g.jsonl"
    path.write_text(REAL_LINE + "\n{not json\n", encoding="utf-8")
    with pytest.raises(ValueError, match=r"refused\.16g\.jsonl:2"):
        C.read_refused(path)
