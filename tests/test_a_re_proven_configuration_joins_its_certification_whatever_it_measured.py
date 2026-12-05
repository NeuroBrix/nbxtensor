"""A configuration re-proven under another code generator JOINS its certification (`also_proven`): the identity of a
certification is its configuration and its matrix-unit choice (the unit's tile, as the readers serve it), never what a
run measured. Before, the placement compared the whole `unit` dict, which carries the run's floats (`deviation`,
`best_ms`, `fma_best_ms`), so the same configuration and tile re-measured under a new Triton was filed as an ALTERNATE:
10 101 of the 10 607 alternates of the Volta Triton 3.9.0 re-certification were such duplicates. A different tile is a
different choice and stays an alternate. Card-less: no kernel runs."""
import copy

from nbxtensor.ops import autotune_certified as C

KEY = "(1024, 1024, 2048, False, True, 'fp16', 'fp16', 'fp16')"
CONFIG = {"kwargs": {"BLOCK_M": 32, "BLOCK_N": 128, "BLOCK_K": 32, "GROUP_M": 8}, "num_warps": 4, "num_stages": 3}
TILE = {"block_m": 64, "block_n": 64, "block_k": 32, "warps_m": 2, "warps_n": 2, "group_m": 8}


def _cert(triton, best_ms, tile=TILE, deviation=1e-4):
    proof = {"date": "2026-12-05T12:00:00", "engine_version": "test", "backend": {"triton": triton, "name": "cuda"},
             "shape": [1024, 1024, 2048], "deviation": deviation, "tolerance": 2e-2, "oracle": "fp64",
             "machine": {"device": {"memory_mb": 16384}}}
    unit = {"tile": dict(tile), "deviation": deviation, "best_ms": best_ms, "fma_best_ms": best_ms * 1.7}
    return {"config": copy.deepcopy(CONFIG), "proof": proof, "excluded": [], "unit": unit}


def test_the_same_configuration_and_tile_re_measured_under_another_generator_is_also_proven():
    entries = {}
    C.file_certification(entries, KEY, _cert("3.8.0", 0.210))
    C.file_certification(entries, KEY, _cert("3.9.0", 0.197, deviation=2e-4))
    e = entries[KEY]
    assert C.ALTERNATES not in e, "an identical configuration and tile, re-measured, was filed as an alternate"
    assert [p["backend"]["triton"] for p in [e["proof"]] + e.get(C.ALSO_PROVEN, [])] == ["3.8.0", "3.9.0"]


def test_another_tile_of_the_same_configuration_is_an_alternate():
    entries = {}
    C.file_certification(entries, KEY, _cert("3.8.0", 0.210))
    C.file_certification(entries, KEY, _cert("3.9.0", 0.180, tile={**TILE, "block_n": 128}))
    e = entries[KEY]
    assert len(e.get(C.ALTERNATES, [])) == 1 and e[C.ALTERNATES][0]["unit"]["tile"]["block_n"] == 128
    assert C.ALSO_PROVEN not in e


def test_a_unit_choice_and_the_fma_choice_of_one_configuration_stay_apart():
    entries = {}
    C.file_certification(entries, KEY, _cert("3.8.0", 0.210))
    fma = _cert("3.9.0", 0.250)
    del fma["unit"]
    C.file_certification(entries, KEY, fma)
    assert len(entries[KEY].get(C.ALTERNATES, [])) == 1


def test_a_fresh_head_proof_brings_its_own_unit_figures_and_a_later_one_keeps_the_stored():
    entries = {}
    C.file_certification(entries, KEY, _cert("3.8.0", 0.210))
    C.file_certification(entries, KEY, _cert("3.9.0", 0.197))
    assert entries[KEY]["unit"]["best_ms"] == 0.210, "a further proof replaced the head proof's unit figures"
    C.file_certification(entries, KEY, _cert("3.8.0", 0.205))
    e = entries[KEY]
    assert e["proof"]["backend"]["triton"] == "3.8.0" and e["unit"]["best_ms"] == 0.205
    assert C.ALTERNATES not in e and len(e[C.ALSO_PROVEN]) == 1
