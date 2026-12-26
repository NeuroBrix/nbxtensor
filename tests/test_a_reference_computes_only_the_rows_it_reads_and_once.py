"""A row-windowed float64 reference computes what it reads, once: the residual norm sums x + r on its windows' rows only,
a product casts its second operand to float64 once for all its windows, and the windows' references are kept from one
candidate of a key to the next where the host has room. On a 163 840 x 8 192 residual norm the whole sum was a 10.7 GB
float64 array read on 6 % of its rows, and every candidate computed the three windows again (2026-12-26).

What these tests would do if the code were wrong: a row summed or cast that no window reads fails the counts; a value
that moved by one bit fails the byte comparisons with the reference written here as it was before; references kept on a
host without room, or on one whose memory cannot be read, fail the count of computations. numpy only, no card."""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from nbxtensor.ops import autotune_harness as H
from nbxtensor.ops.oracles import fp64 as F

pytestmark = pytest.mark.cardless

ROWS, FEAT = 3000, 16


def _draws(dtype=np.float32):
    rng = np.random.default_rng(11)
    return [rng.standard_normal((ROWS, FEAT)).astype(dtype) for _ in range(2)]


def _bytes(ref):
    return [a.tobytes() for a in (np.asarray(ref), getattr(ref, "lo", None), getattr(ref, "hi", None)) if a is not None]


def _references(oracle):
    """The bytes of every window's reference, the band included."""
    return [_bytes(ref) for _rows, ref in oracle.slices(np.zeros((ROWS, FEAT)))]


@pytest.mark.parametrize("dtype, w_dtype", [("fp32", "fp32"), ("fp32", "fp16"), ("fp16", "fp16")])
@pytest.mark.parametrize("cap", [200_000, 2_000_000_000], ids=["windowed", "whole"])
def test_the_residual_norm_sums_the_rows_it_reads_and_moves_no_bit(monkeypatch, dtype, w_dtype, cap):
    monkeypatch.setattr(F, "ORACLE_MAX_MACS", cap)
    monkeypatch.setattr(H, "upload", lambda a: a)
    np_of = {"fp32": np.float32, "fp16": np.float16}
    x, r = _draws(np_of[dtype])
    w = np.random.default_rng(12).standard_normal(FEAT).astype(np_of[w_dtype])
    arrays, dtypes = iter([x, r, w]), (dtype, dtype, w_dtype, dtype)
    round_to = "fp16" if w_dtype == "fp16" else None
    before = F.rownorm_oracle(F.oracle_rows(F.sum_in_fp32(x, r)), w, None, False, round_to=round_to)()
    summed, add = [], F.sum_in_fp32
    monkeypatch.setattr(F, "sum_in_fp32", lambda a, b: summed.append(a.shape[0]) or add(a, b))
    k = SimpleNamespace(key=(ROWS, FEAT, True), d=lambda i, default: dtypes[i], room=H.Room(), short=False, values=True,
                        arr=lambda shape, dt: next(arrays))
    after = H._residual_rms_norm(k)[1]()
    wins = F.row_windows(ROWS, FEAT, F.ROW_F64_ARRAYS * 8)
    if wins is None:
        assert summed == [ROWS] and _bytes(after) == _bytes(before)
        return
    assert summed == [r1 - r0 for r0, r1 in wins] and sum(summed) < ROWS / 2
    assert [b[0] for b in after.blocks] == [b[0] for b in before.blocks] == wins
    assert _references(after) == _references(before)


@pytest.mark.parametrize("batch", [(), (2,)], ids=["2-D", "batched"])
@pytest.mark.parametrize("bias_shape", [None, (8,), (40, 8)], ids=["no bias", "bias over N", "bias a row"])
def test_a_product_casts_its_second_operand_once_and_moves_no_bit(monkeypatch, batch, bias_shape):
    monkeypatch.setattr(F, "ORACLE_MAX_MACS", 1000)
    rng = np.random.default_rng(13)
    a = rng.standard_normal(batch + (40, 8)).astype(np.float32)
    b = rng.standard_normal(batch + (8, 8)).astype(np.float32)
    bias = None if bias_shape is None else rng.standard_normal(bias_shape).astype(np.float32)
    casts, f64 = [], F.f64
    monkeypatch.setattr(F, "f64", lambda z: casts.append(z) or f64(z))
    oracle = F.matmul_oracle(a, b, bias)()
    assert isinstance(oracle, F.RowWindowedOracle) and len(oracle.blocks) == 3
    assert sum(z is b for z in casts) == 1
    if bias_shape == (40, 8):
        assert not any(z is bias for z in casts)                    # its windows' rows only
    for (r0, r1), ref in oracle.blocks:
        was = a[..., r0:r1, :].astype(np.float64) @ b.astype(np.float64)
        if bias is not None:
            bb = bias.astype(np.float64)
            was = was + (bb[r0:r1] if bias.ndim == 2 else bb)
        assert ref.tobytes() == was.tobytes()


def _counted(monkeypatch, state):
    """An oracle of three windows whose computations are counted, on a host whose memory reads `state` MB."""
    from nbxtensor.backend import host_memory
    reads, computed = [], []
    monkeypatch.setattr(host_memory, "memory_state",
                        lambda *a, **k: reads.append(1) or SimpleNamespace(available_mb=state))
    wins = [(0, 5), (10, 15), (25, 30)]
    x = np.random.default_rng(14).standard_normal((30, 4))
    oracle = F.RowWindowedOracle([((a, b), lambda a=a, b=b: computed.append((a, b)) or x[a:b].copy()) for a, b in wins], 30)
    return oracle, x, wins, computed, reads


@pytest.mark.parametrize("state, kept", [(1e6, True), (100, False), (None, False)], ids=["room", "no room", "unreadable"])
def test_the_references_of_a_key_are_kept_between_candidates_where_the_host_has_room(monkeypatch, state, kept):
    oracle, x, wins, computed, reads = _counted(monkeypatch, state)
    for _candidate in range(4):
        assert F.deviation_against(x, oracle) == 0.0
    wrong = x.copy()
    wrong[27, 2] += 100.0                                           # a kept reference still judges
    assert F.deviation_against(wrong, oracle) > 0.5
    assert computed == wins * (1 if kept else 5)
    assert len(reads) == 1                                          # the host is asked once a key, not once a window


def test_room_is_the_kept_bytes_and_a_window_s_working_arrays(monkeypatch):
    from nbxtensor.backend import host_memory
    monkeypatch.setattr(F, "ORACLE_MAX_MACS", 3 * 2 ** 20)
    monkeypatch.setattr(host_memory, "memory_state", lambda *a, **k: SimpleNamespace(available_mb=10))
    assert F._host_has_room(7 * 2 ** 20) and not F._host_has_room(7 * 2 ** 20 + 1)
    band = F.Bracketed(np.zeros((4, 2)), np.zeros((4, 2)), np.zeros((4, 2)))
    asked = []
    monkeypatch.setattr(F, "_host_has_room", lambda more: asked.append(more) or True)
    F.deviation_against(np.zeros((12, 2)), F.RowWindowedOracle([((i, i + 4), lambda: band) for i in (0, 4, 8)], 12))
    assert asked == [2 * 3 * 4 * 2 * 8]                             # the two to come, each with its band's two sides
