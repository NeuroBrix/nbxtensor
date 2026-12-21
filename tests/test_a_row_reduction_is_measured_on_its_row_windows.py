"""A row reduction's reference was computed WHOLE whatever its size, and its output measured whole: every candidate of
a key copied the entire [rows] result to the host and compared it in float64. On the MoE combine (a sum over the top-k
experts of rows = tokens x hidden, up to 537 million rows on a 32 GB V100) that was 230 s of `runs` for a 243 s key
whose kernel takes 21 ms (certification r5, 2026-12-21, card 3702).

Above the oracle's cap the reference now takes the same three row windows every other row-wise reference takes (the
first, the middle and the last rows, `row_windows`), and the output is cut on those rows where it lives. Its rows are
the output's LAST axis (`RowWindowedOracle(row_axis=-1)`): a reduction keeps one value a row.

What this test would do if the code were wrong: a reference built on the wrong rows, or a cut taken on the wrong axis,
makes the exact output deviate (or compare shapes that differ, which reads as inf), so the "exact output is 0" case
fails; a window that is not read makes a wrong value in it pass, so the "loud" case fails.

Shapes: 30 rows of 7 under a cap lowered to 168 bytes (a third of it is one row of 7 float64), which gives windows of
1 row at rows 0, 14 and 29: the tail row is where a masked last program block shows, the middle one is an interior
block. Whole case: the same input under the real cap, whose reference must equal the plain reduction of every row.
"""
from __future__ import annotations

import numpy as np
import pytest

import nbxtensor.ops.oracles.fp64 as F


def _draw(rows=30, feat=7, seed=31):
    return np.random.default_rng(seed).standard_normal((rows, feat)).astype(np.float32)


_OPS = {"sum": np.sum, "mean": np.mean, "amax": np.max}


@pytest.mark.parametrize("red", sorted(_OPS))
def test_under_the_cap_the_reference_is_every_row(red):
    x = _draw()
    ref = F.row_reduce_oracle(x, red)()
    assert isinstance(ref, np.ndarray) and ref.shape == (30,)
    assert np.array_equal(ref, _OPS[red](x.astype(np.float64), axis=-1))


@pytest.fixture
def small_cap(monkeypatch):
    monkeypatch.setattr(F, "ORACLE_MAX_MACS", 3 * 7 * 8 * 1)      # one row of 7 float64 a window
    return F.ORACLE_MAX_MACS


@pytest.mark.parametrize("red", sorted(_OPS))
def test_above_the_cap_the_reference_is_three_row_windows_of_the_output(red, small_cap):
    x = _draw()
    ref = F.row_reduce_oracle(x, red)()
    assert isinstance(ref, F.RowWindowedOracle) and ref.row_axis == -1
    wins = [w for w, _ in ref.blocks]
    assert wins == F.row_windows(30, 7, 8), wins
    assert wins[0][0] == 0 and wins[-1][1] == 30, wins             # the first and the LAST rows are read
    for (r0, r1), block in ref.blocks:
        assert np.array_equal(block, _OPS[red](x[r0:r1].astype(np.float64), axis=-1))


def test_the_exact_output_measures_zero_on_the_host_and_on_the_device_cut(small_cap):
    x = _draw()
    out = np.sum(x.astype(np.float64), axis=-1).astype(np.float32)
    ref = F.row_reduce_oracle(x, "sum")()
    host = [np.asarray(p) for p, _ in ref.slices(out)]
    dev = [np.asarray(p) for p, _ in ref.device_slices(out)]
    assert [h.shape for h in host] == [d.shape for d in dev] == [(r1 - r0,) for (r0, r1), _ in ref.blocks]
    assert F.deviation_against(out, ref) == F.oracle_deviation(out, ref)
    assert F.deviation_against(out, ref) < 1e-6


def test_a_wrong_value_in_a_window_is_loud(small_cap):
    x = _draw()
    out = np.sum(x.astype(np.float64), axis=-1).astype(np.float32)
    ref = F.row_reduce_oracle(x, "sum")()
    (r0, _r1), _ = ref.blocks[-1]
    out[r0] += 1.0                                                  # the tail window
    assert F.deviation_against(out, ref) > 1e-3


def test_a_row_window_cuts_only_the_last_or_the_second_to_last_axis():
    with pytest.raises(ValueError):
        F.RowWindowedOracle([], 4, row_axis=0)
