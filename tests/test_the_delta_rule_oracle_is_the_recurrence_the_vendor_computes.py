"""`nbxtensor.ops.oracles.fp64.delta_rule_oracle`: the float64 reference of the gated delta rule, numpy only, from
un-expanded q, k (Hk heads) and v (Hv heads), with its L2 norm flag, eps and query scale, from a zero or a given state.

Against independent float32 witnesses (the token-by-token recurrence and the chunked closed form in float32, written
apart from `nbxtensor.ops.oracles.fp64`), at L = 1 and L = 23, from a zero AND a non-zero state, with Hv / Hk = 1 and
> 1. The bounds are the measured float32 arithmetic deviations on these draws (worst 4.4e-07 recurrent, 9.8e-07 chunked,
out or state, 2026-11-16) with a margin of about three: the oracle is the exact float64 side.

Against this file's float64 witness, the token recurrence (decay, correction, rank-one write, read after the write): the
oracle, which is the chunked form's three stages chained, equals it at lengths shorter than, equal to and longer than
one chunk, from zeros and from a state, at any chunk; and it is exactly its three public stages chained. Also: a prompt
cut in two (the oracle's state handed from one call to the next) equals one call, the head windows above the cap are the
whole reference's cut, and value heads that are not a whole multiple of the key heads are refused by name.

What this test does if the code is wrong: a value head reading the wrong key head (h % Hk instead of h // (Hv / Hk)),
the norm or the scale skipped or applied twice, the read taken BEFORE the write, the decay applied after the write, the
starting state ignored, a window over rows instead of heads - red."""
import numpy as np
import pytest

from _delta_rule_draw import draw
from _delta_rule_witness import recurrence
from nbxtensor.ops.oracles import fp64 as O

SCALE = 128 ** -0.5
ATTRS = dict(qk_l2norm=True, eps=1e-6, scale=SCALE)
CASES = [(L, hk, hv, nz) for L in (1, 23) for hk, hv in ((2, 2), (2, 6)) for nz in (False, True)]
IDS = [f"L{L}-Hv{hv}-Hk{hk}-{'state' if nz else 'zeros'}" for L, hk, hv, nz in CASES]
BOUND = {"recurrent": 1.5e-6, "chunked": 3e-6}


def _recurrent_f32(q, k, v, g, beta, state):
    """Independent float32 token-by-token gated delta rule witness (pure NumPy, never the library's code)."""
    q = np.asarray(q, dtype=np.float32)
    k = np.asarray(k, dtype=np.float32)
    v = np.asarray(v, dtype=np.float32)
    g = np.asarray(g, dtype=np.float32)
    beta = np.asarray(beta, dtype=np.float32)
    q = q / np.sqrt((q * q).sum(-1, keepdims=True) + np.float32(1e-6)) * np.float32(SCALE)
    k = k / np.sqrt((k * k).sum(-1, keepdims=True) + np.float32(1e-6))
    B, L, Hv, dk = q.shape
    dv = v.shape[-1]
    s = np.zeros((B, Hv, dk, dv), dtype=np.float32) if state is None else np.asarray(state, dtype=np.float32).copy()
    out = np.empty((B, L, Hv, dv), dtype=np.float32)
    for t in range(L):
        s = s * np.exp(g[:, t])[:, :, None, None]
        u = (v[:, t] - np.einsum("bhkv,bhk->bhv", s, k[:, t])) * beta[:, t][:, :, None]
        s = s + np.einsum("bhk,bhv->bhkv", k[:, t], u)
        out[:, t] = np.einsum("bhkv,bhk->bhv", s, q[:, t])
    return out, s


def _chunked_f32(q, k, v, g, beta, state, chunk=64):
    """Independent float32 chunked closed-form gated delta rule witness (pure NumPy, never the library's code)."""
    q = np.asarray(q, dtype=np.float32)
    k = np.asarray(k, dtype=np.float32)
    v = np.asarray(v, dtype=np.float32)
    g = np.asarray(g, dtype=np.float32)
    beta = np.asarray(beta, dtype=np.float32)
    q = q / np.sqrt((q * q).sum(-1, keepdims=True) + np.float32(1e-6)) * np.float32(SCALE)
    k = k / np.sqrt((k * k).sum(-1, keepdims=True) + np.float32(1e-6))
    B, L, Hv, dk = q.shape
    dv = v.shape[-1]
    pad = -L % chunk
    if pad:
        q, k, v, g, beta = (np.concatenate([x, np.zeros((B, pad) + x.shape[2:], dtype=np.float32)], axis=1)
                            for x in (q, k, v, g, beta))
    s = np.zeros((B, Hv, dk, dv), dtype=np.float32) if state is None else np.asarray(state, dtype=np.float32).copy()
    out = np.empty(v.shape, dtype=np.float32)
    eye = np.eye(chunk, dtype=np.float32)
    for c0 in range(0, L + pad, chunk):
        sl = slice(c0, c0 + chunk)
        for b in range(B):
            for h in range(Hv):
                qc, kc, vc = q[b, sl, h], k[b, sl, h], v[b, sl, h]
                bc = beta[b, sl, h]
                cs = np.cumsum(g[b, sl, h], dtype=np.float32)
                D = np.tril(np.exp(cs[:, None] - cs[None, :])).astype(np.float32)
                A = np.tril(bc[:, None] * (kc @ kc.T) * D, -1).astype(np.float32)
                rhs = bc[:, None] * vc - (bc * np.exp(cs))[:, None] * (kc @ s[b, h])
                U = np.linalg.solve(eye + A, rhs).astype(np.float32)
                out[b, sl, h] = np.exp(cs)[:, None] * (qc @ s[b, h]) + ((qc @ kc.T) * D) @ U
                s[b, h] = np.exp(cs[-1]) * s[b, h] + (np.exp(cs[-1] - cs)[:, None] * kc).T @ U
    return out[:, :L], s


@pytest.mark.parametrize("L,hk,hv,nonzero", CASES, ids=IDS)
@pytest.mark.parametrize("fn", ["recurrent", "chunked"])
def test_the_oracle_is_the_vendors_function(fn, L, hk, hv, nonzero):
    fns = {"recurrent": _recurrent_f32, "chunked": _chunked_f32}
    q, k, v, g, beta, s = draw(2, L, hk, hv, 128, 128, 11, nonzero)
    ref_o, ref_s = O.delta_rule_oracle(q, k, v, g, beta, s, **ATTRS)()
    eq, ek = (np.repeat(x, hv // hk, axis=2) for x in (q, k))
    o, st = fns[fn](eq, ek, v, g, beta, s)
    dev_o, dev_s = O.oracle_deviation(o, ref_o), O.oracle_deviation(st, ref_s)
    print(f"{fn} L={L} Hv/Hk={hv // hk} {'state' if nonzero else 'zeros'}: out {dev_o:.2e} state {dev_s:.2e}")
    assert dev_o <= BOUND[fn] and dev_s <= BOUND[fn]


def test_a_starting_state_is_read():
    q, k, v, g, beta, s = draw(1, 4, 2, 4, 16, 8, 3, True)
    with_state = O.delta_rule_oracle(q, k, v, g, beta, s, **ATTRS)()
    from_zeros = O.delta_rule_oracle(q, k, v, g, beta, None, **ATTRS)()
    assert not np.allclose(with_state[0], from_zeros[0]) and not np.allclose(with_state[1], from_zeros[1])


@pytest.mark.parametrize("cut", [1, 9, 22])
def test_a_prompt_cut_in_two_equals_one_pass(cut):
    q, k, v, g, beta, s = draw(2, 23, 2, 6, 32, 16, 5, True)
    whole_o, whole_s = O.delta_rule_oracle(q, k, v, g, beta, s, **ATTRS)()
    head = O.delta_rule_oracle(*(x[:, :cut] for x in (q, k, v, g, beta)), s, **ATTRS)()
    tail = O.delta_rule_oracle(*(x[:, cut:] for x in (q, k, v, g, beta)), head[1], **ATTRS)()
    np.testing.assert_allclose(np.concatenate([head[0], tail[0]], axis=1), whole_o, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(tail[1], whole_s, rtol=1e-12, atol=1e-12)


def test_value_head_h_reads_key_head_h_over_the_group():
    q, k, v, g, beta, s = draw(1, 3, 2, 6, 8, 4, 9, True)
    out, st = O.delta_rule_oracle(q, k, v, g, beta, s, **ATTRS)()
    eo, es = O.delta_rule_oracle(np.repeat(q, 3, axis=2), np.repeat(k, 3, axis=2), v, g, beta, s, **ATTRS)()
    np.testing.assert_array_equal(out, eo)
    np.testing.assert_array_equal(st, es)


def test_above_the_cap_the_windows_are_heads_of_the_whole_reference(monkeypatch):
    q, k, v, g, beta, s = draw(3, 5, 2, 8, 16, 8, 13, True)
    whole_o, whole_s = O.delta_rule_oracle(q, k, v, g, beta, s, **ATTRS)()
    per_head = 5 * 16 * 8 * 3
    monkeypatch.setattr(O, "ORACLE_MAX_MACS", 6 * per_head)        # two heads a window
    wo, ws = O.delta_rule_oracle(q, k, v, g, beta, s, **ATTRS)()
    assert isinstance(wo, O.HeadWindowedOracle) and isinstance(ws, O.HeadWindowedOracle)
    assert [w for w, _ in wo.blocks] == [(0, 0, 2), (1, 3, 5), (2, 6, 8)]
    assert O.oracle_deviation(whole_o, wo) == 0.0 and O.oracle_deviation(whole_s, ws) == 0.0
    wrong = whole_s.copy()
    wrong[2, 7] += 1.0
    assert O.oracle_deviation(wrong, ws) > 0.0
    assert "batch 1 heads 3-5" in wo.describe


def test_value_heads_not_a_multiple_of_the_key_heads_are_refused_by_name():
    q, k, v, g, beta, _ = draw(1, 1, 2, 5, 8, 4, 1, False)
    with pytest.raises(ValueError, match="5 value heads are not a whole multiple of 2 key heads"):
        O.delta_rule_oracle(q, k, v, g, beta, **ATTRS)


WITNESS = [(L, nz) for L in (1, 23, 64, 65, 150) for nz in (False, True)]


@pytest.mark.parametrize("L,nonzero", WITNESS, ids=[f"L{L}-{'state' if nz else 'zeros'}" for L, nz in WITNESS])
def test_the_oracle_is_the_token_recurrence(L, nonzero):
    q, k, v, g, beta, s = draw(2, L, 2, 6, 32, 16, 21, nonzero, decay_max=0.2)
    out, st = O.delta_rule_oracle(q, k, v, g, beta, s, **ATTRS)()
    want_o, want_s = recurrence(q, k, v, g, beta, s, **ATTRS)
    np.testing.assert_allclose(out, want_o, rtol=1e-9, atol=1e-10)
    np.testing.assert_allclose(st, want_s, rtol=1e-9, atol=1e-10)


def _chained(q, k, v, g, beta, s, chunk):
    a = dict(qk_l2norm=ATTRS["qk_l2norm"], eps=ATTRS["eps"], chunk=chunk)
    w, u, gc = O.delta_rule_prepare_oracle(k, v, g, beta, **a)
    starts, vp, st = O.delta_rule_state_oracle(k, w, u, gc, s, **a)
    return O.delta_rule_output_oracle(q, k, vp, gc, starts, scale=ATTRS["scale"], **a), st, (w, u, gc, starts, vp)


@pytest.mark.parametrize("chunk", [16, 64, 100])
def test_the_chained_stages_are_the_recurrence_at_any_chunk(chunk):
    q, k, v, g, beta, s = draw(1, 150, 2, 4, 16, 8, 23, True, decay_max=0.2)
    out, st, _ = _chained(q, k, v, g, beta, s, chunk)
    want_o, want_s = recurrence(q, k, v, g, beta, s, **ATTRS)
    np.testing.assert_allclose(out, want_o, rtol=1e-9, atol=1e-10)
    np.testing.assert_allclose(st, want_s, rtol=1e-9, atol=1e-10)


def test_the_oracle_is_its_three_stages_chained_at_the_kernels_chunk():
    from nbxtensor._impl.ops.gated_delta_rule_chunked import GATED_DELTA_RULE_CHUNK
    q, k, v, g, beta, s = draw(2, 150, 2, 6, 32, 16, 25, True)
    out, st, (w, u, gc, starts, vp) = _chained(q, k, v, g, beta, s, GATED_DELTA_RULE_CHUNK)
    ref_o, ref_s = O.delta_rule_oracle(q, k, v, g, beta, s, **ATTRS)()
    np.testing.assert_array_equal(out, ref_o)
    np.testing.assert_array_equal(st, ref_s)
    n = -(-150 // GATED_DELTA_RULE_CHUNK)
    assert w.shape == (2, 150, 6, 32) and u.shape == vp.shape == (2, 150, 6, 16) and gc.shape == (2, 150, 6)
    assert starts.shape == (2, n, 6, 32, 16)

