"""Where the host has no room to keep them (`_host_has_room`, pinned here), the float64 references of a row-wise family
(softmax, row norm, group norm) on row windows are held one at a time, computed when their window is measured, and a comparison takes its float64 copies a chunk at a time. Held together, with
whole-length copies, they kept a 16 777 216 x 128 row norm out of an 18 GB Mac's certified tables: Sana 4K's decoder
then swept it at its first launch (2026-12-22).

What this test would do if the code were wrong: two references alive at once, or a comparison of whole-length copies,
fails the counts and the measured peak; a chunk dropped, or a scale taken per chunk, fails the equality with the whole
comparison written here. numpy only, no card."""
from __future__ import annotations

import gc
import tracemalloc
import weakref

import numpy as np
import pytest

from nbxtensor.ops.oracles import fp64 as F


def _whole(out, ref) -> float:
    """The comparison with whole-length float64 copies, as it was."""
    x = np.asarray(out, dtype=np.float64).reshape(-1)
    y = np.asarray(ref, dtype=np.float64).reshape(-1)
    finite = np.isfinite(y)
    if not np.array_equal(np.isfinite(x), finite):
        return float("inf")
    if not finite.any():
        return 0.0
    scale = float(np.abs(y[finite]).max())
    if scale == 0.0:
        return 0.0 if np.array_equal(x, y) else float("inf")
    if isinstance(ref, F.Bracketed):
        lo, hi = ref.lo.reshape(-1)[finite], ref.hi.reshape(-1)[finite]
        return float(np.maximum(np.maximum(lo - x[finite], x[finite] - hi), 0.0).max() / scale)
    return float(np.abs(x[finite] - y[finite]).max() / scale)


def test_one_reference_is_alive_at_a_time(monkeypatch):
    monkeypatch.setattr(F, "_host_has_room", lambda more: False)
    alive, most = [], []

    class Reference(np.ndarray):
        pass

    def window(r0, r1):
        gc.collect()
        most.append(sum(r() is not None for r in alive))                                     # those still held when the next is asked for
        ref = np.ones((r1 - r0, 4)).view(Reference)
        alive.append(weakref.ref(ref))
        return ref

    wins = [(0, 5), (10, 15), (25, 30)]
    oracle = F.RowWindowedOracle([((a, b), lambda a=a, b=b: window(a, b)) for a, b in wins], 30)
    out = np.ones((30, 4), dtype=np.float32)
    for _candidate in range(2):
        assert F.deviation_against(out, oracle) == 0.0
    assert F.oracle_deviation(out, oracle) == 0.0
    assert most == [0] * 9
    out[27, 2] = 3.0                                                # the last window is measured too
    assert F.deviation_against(out, oracle) == 2.0


@pytest.mark.parametrize("make", [
    lambda x: F.rownorm_oracle(x, None, None, False), lambda x: F.rownorm_oracle(x, None, None, True),
    lambda x: F.softmax_oracle(x, False), lambda x: F.groupnorm_oracle(x, None, None)],
    ids=["rms norm", "layer norm", "softmax", "group norm"])
def test_the_row_wise_families_compute_a_window_when_it_is_measured(monkeypatch, make):
    x = np.random.default_rng(3).standard_normal((3000, 16)).astype(np.float32)
    whole = make(x)()
    monkeypatch.setattr(F, "ORACLE_MAX_MACS", 200_000)
    oracle = make(x)()
    assert isinstance(oracle, F.RowWindowedOracle) and all(callable(ref) for _w, ref in oracle.blocks)
    assert F.deviation_against(np.asarray(whole), oracle) == 0.0
    wrong = np.asarray(whole).copy()
    wrong[1500] += 1.0                                              # a row of the middle window
    assert F.deviation_against(wrong, oracle) > 0.1


@pytest.mark.parametrize("chunk", [1, 7, 64, 10_000])
def test_a_comparison_by_chunks_is_the_whole_comparison(monkeypatch, chunk):
    monkeypatch.setattr(F, "_DEVIATION_CHUNK", chunk)
    rng = np.random.default_rng(5)
    ref = rng.standard_normal((40, 25)) * np.linspace(1e-3, 50, 40)[:, None]        # each chunk its own magnitude
    out = (ref + 1e-4 * rng.standard_normal(ref.shape)).astype(np.float32)
    band = F.Bracketed(ref, ref - 5e-5, ref + 5e-5)
    infinite, ref_inf = out.copy(), ref.copy()
    infinite[3, 4] = ref_inf[3, 4] = np.inf
    one_side = out.copy()
    one_side[39, 24] = np.nan                                       # the last element of the last chunk
    zeros = np.zeros((40, 25))
    cases = [(out, ref), (out, band), (infinite, ref_inf), (one_side, ref), (zeros, zeros), (out, zeros),
             (np.full((3, 3), np.nan), np.full((3, 3), np.nan))]
    assert [F.oracle_deviation(o, r) for o, r in cases] == [_whole(o, r) for o, r in cases]
    assert F.oracle_deviation(out, ref[:-1]) == float("inf")


def test_measuring_a_windowed_row_norm_holds_less_than_its_three_references(monkeypatch):
    monkeypatch.setattr(F, "_host_has_room", lambda more: False)
    monkeypatch.setattr(F, "ORACLE_MAX_MACS", 48_000_000)
    x = np.random.default_rng(7).standard_normal((60_000, 128)).astype(np.float32)
    oracle = F.rownorm_oracle(x, np.ones(128, dtype=np.float32), None, False)()
    rows = oracle.blocks[0][0][1] - oracle.blocks[0][0][0]
    out = np.zeros_like(x)
    one = rows * 128 * 8                                            # one window's reference, bytes
    monkeypatch.setattr(F, "_DEVIATION_CHUNK", rows * 128 // 50)
    tracemalloc.start()
    F.deviation_against(out, oracle)
    peak = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    assert peak <= (1 + F.ROW_F64_ARRAYS) * one * 1.05, peak / one   # the figure a planner prices one window at
