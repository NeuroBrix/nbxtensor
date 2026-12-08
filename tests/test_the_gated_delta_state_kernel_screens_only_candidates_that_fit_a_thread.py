"""The gated delta rule's state kernel screens only the candidates whose loop fits the registers of a thread.

Truly cold on a V100, the two candidates holding 448 values a thread (BV 64 over 2 warps) compiled in 76 s and 78 s
each, over half the case's 334 s; every candidate that fits compiled in 1 to 9 s, and the run's winner fits. Since the
kernel sums its two products in BS-wide slices, a candidate holds one slice of each product's operands, not the whole
axis: only BV 64 over 2 warps stays past the bound at dk 128."""
import ast
import inspect
from pathlib import Path

import pytest
import yaml

import nbxtensor
import nbxtensor._impl.ops.wrappers as W
from nbxtensor._impl.ops import gated_delta_rule_chunked as G

VOLTA = Path(nbxtensor.__file__).resolve().parent / "backend" / "devices" / "nvidia" / "volta.yml"
PROBE = {"BT": G.GATED_DELTA_RULE_CHUNK, "BLOCK_K": 128}          # the cold probe's key: dk 128
WINNER = (16, 8)                                                    # the cold probe's chosen tile: BV 16, 8 warps


def _facts(monkeypatch, memory):
    real = W._arch_param
    monkeypatch.setattr(W, "_arch_param",
                        lambda section, key, default: memory.get(key, default) if section == "memory"
                        else real(section, key, default))


@pytest.fixture
def volta(monkeypatch):
    memory = yaml.safe_load(VOLTA.read_text())["memory"]
    assert memory["max_registers_per_thread"] == 255 and memory["warp_size"] == 32
    _facts(monkeypatch, memory)


def _kept(**key):
    return [(dict(c.kwargs), c.num_warps, c.num_stages) for c in G.prune_state_configs(list(G._STATE_CONFIGS), {}, **key)]


def test_on_volta_no_candidate_past_the_registers_of_a_thread_is_screened(volta):
    kept = _kept(**PROBE)
    assert kept and all(w in (4, 8) or kw["BV"] < 64 for kw, w, _ in kept)
    assert len(kept) == len(G._STATE_CONFIGS) - 2
    for kw, w, _ in kept:
        assert G.state_loop_elements(PROBE["BT"], PROBE["BLOCK_K"], kw["BV"], kw["BS"]) <= 255 * 32 * w


def test_the_cold_runs_winner_is_still_a_candidate(volta):
    assert {kw["BS"] for kw, w, _ in _kept(**PROBE) if (kw["BV"], w) == WINNER} == {16, 32}


def test_the_spilling_candidates_are_the_ones_removed(volta):
    removed = {(c.kwargs["BV"], c.kwargs["BS"], c.num_warps) for c in G._STATE_CONFIGS} - \
        {(kw["BV"], kw["BS"], w) for kw, w, _ in _kept(**PROBE)}
    assert removed == {(64, 16, 2), (64, 32, 2)}


def test_a_profile_without_a_per_thread_bound_prunes_nothing(monkeypatch):
    _facts(monkeypatch, {"warp_size": 32})
    assert len(_kept(**PROBE)) == len(G._STATE_CONFIGS)


def test_a_key_no_candidate_fits_runs_the_lightest_candidate(volta):
    kept = _kept(BT=PROBE["BT"], BLOCK_K=4096)
    assert [(kw["BV"], kw["BS"], w) for kw, w, _ in kept] == [(16, 16, 8)]


def test_the_state_kernel_is_screened_through_the_rule():
    tuner = G.gated_delta_rule_chunk_state_kernel
    assert getattr(tuner, "early_config_prune", None) is G.prune_state_configs


def test_no_gated_delta_loop_is_a_static_unroll():
    """Every loop of the module's kernels has a trip count read at run time: no `tl.static_range`, and no bound made
    of constexprs alone (the two ways Triton unrolls a loop at compile time)."""
    tree = ast.parse(inspect.getsource(G))
    loops = 0
    for fn in (n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)):
        if not any("jit" in ast.unparse(d) for d in fn.decorator_list):
            continue
        constexpr = {a.arg for a in fn.args.args if a.annotation is not None and "constexpr" in ast.unparse(a.annotation)}
        for loop in (n for n in ast.walk(fn) if isinstance(n, ast.For)):
            loops += 1
            it = loop.iter
            assert isinstance(it, ast.Call) and ast.unparse(it.func) == "range", f"{fn.name}: {ast.unparse(it)}"
            names = {n.id for a in it.args for n in ast.walk(a) if isinstance(n, ast.Name)}
            runtime = names - constexpr - {"tl"}
            assert runtime, f"{fn.name}: {ast.unparse(it)} has a trip count known at compile time (a static unroll)"
    assert loops >= 5
