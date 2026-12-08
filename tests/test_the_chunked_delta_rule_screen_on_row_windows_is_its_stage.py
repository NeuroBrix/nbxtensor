"""A long call of the chunked gated delta rule (its arguments over the screening budget) is screened on ROW WINDOWS of
each kernel's main output against that kernel's own float64 stage (`oracles.delta_rule_rows`), never by consensus.
Before, the three kernels had whole-buffer stage oracles only (#88), the windowed screen found no row oracle for them,
and it fell back to agreement between candidates (`[AUTOTUNE_SCREEN_WINDOWED] ... falling back to consensus`, the
V100 path-choice run, 2026-12-08).

- Each window's reference is exactly the same rows of the whole-buffer stage reference (`screen_oracle._gdr_*`), for
  windows that straddle chunks, batch rows and heads, while reading only the slices those rows need.
- The state kernel writes V' over its input U: the windowed screen gives U back before every candidate and before the
  oracle reads it (as Triton's own sweep restores `restore_value`). Two faithful candidates are both kept and a wrong
  one refused; before, the second faithful candidate read the first one's V' as its U.
- An operand that cannot be read is a refusal by name, never a missing reference."""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from nbxtensor._impl.ops import screen_oracle as S
from nbxtensor.ops.oracles import delta_rule_rows as RR
from nbxtensor.ops.oracles import fp64 as O
from nbxtensor.tensor import Tensor

B, L, HK, HV, DK, DV, CHUNK, EPS = 2, 150, 2, 4, 8, 8, 64, 1e-6
ROUNDOFF = 1e-12


def _up(a):
    return Tensor.from_numpy(np.ascontiguousarray(a, dtype=np.float32))


@pytest.fixture(scope="module")
def named():
    """One call's live operands of the three kernels (fp32), W, U, gc and the chunk states their stages."""
    r = np.random.default_rng(7)
    q, k = r.standard_normal((B, L, HK, DK)), r.standard_normal((B, L, HK, DK))
    v = r.standard_normal((B, L, HV, DV))
    g, beta = -np.abs(r.standard_normal((B, L, HV))) * 0.1, np.abs(r.standard_normal((B, L, HV)))
    s_in = 0.5 * r.standard_normal((B, HV, DK, DV))
    attrs = dict(qk_l2norm=True, eps=EPS, chunk=CHUNK)
    f32 = lambda a: np.asarray(a, dtype=np.float32).astype(np.float64)
    q, k, v, g, beta, s_in = map(f32, (q, k, v, g, beta, s_in))
    w, u, gc = (f32(x) for x in O.delta_rule_prepare_oracle(k, v, g, beta, **attrs))
    starts, vp, s_out = (f32(x) for x in O.delta_rule_state_oracle(k, w, u, gc, s_in, **attrs))
    nt = -(-L // CHUNK)
    return {"q_ptr": _up(q), "k_ptr": _up(k), "v_ptr": _up(v), "g_ptr": _up(g), "beta_ptr": _up(beta),
            "w_ptr": _up(w), "u_ptr": _up(u), "gc_ptr": _up(gc), "hs_ptr": _up(starts.reshape(B, nt, HV, DK, DV)),
            "s_in_ptr": _up(s_in), "s_out_ptr": _up(s_out), "o_ptr": _up(np.zeros((B, L, HV, DV))),
            "QK_L2NORM": True, "eps": EPS, "BT": CHUNK, "scale": DK ** -0.5, "HAS_STATE": True}


def _whole(short, named):
    fn, main = S.ORACLES[short]
    ref = fn(named)
    ref = ref[main] if isinstance(ref, dict) else ref
    return ref.reshape(-1, ref.shape[-1])


@pytest.mark.parametrize("short", sorted(RR.ROWS))
def test_every_window_is_the_same_rows_of_the_whole_stage(named, short):
    whole = _whole(short, named)
    M = whole.shape[0]
    for rows in [(0, 7), (M // 2 - 5, M // 2 + 9), (M - 13, M), (0, M)]:       # straddling chunks, batches, heads
        got = RR.ROWS[short](named, rows, S._slice_reader)
        assert got.shape == (rows[1] - rows[0], whole.shape[1])
        assert np.abs(got - whole[rows[0]:rows[1]]).max() <= ROUNDOFF * max(1.0, np.abs(whole).max())


def test_the_screen_reaches_the_row_oracles_by_the_kernel_s_name(named):
    for short in RR.ROWS:
        assert short in S.ROW_WINDOWABLE
        tuner = SimpleNamespace(fn=SimpleNamespace(__kernel_name__=short), nargs=named)
        assert S.windowed_reference(tuner, {}, (0, 3)) is not None
        assert S.oracle_row_bytes(tuner, {}) > 0


def test_an_operand_that_cannot_be_read_is_refused_by_name(named, monkeypatch):
    monkeypatch.setattr(S, "_to_f64", lambda t: None)
    S.set_last_refusal(None)
    tuner = SimpleNamespace(fn=SimpleNamespace(__kernel_name__="gated_delta_rule_chunked.state"), nargs=named)
    assert S.windowed_reference(tuner, {}, (0, 3)) is None
    assert "row-windowed oracle refused" in S.last_refusal() and "could not be read" in S.last_refusal()


class _StateStage:
    """The state kernel on the host: its stage from the launch's own operands, written (V' over U included); "bad"
    moves one element of the final state."""

    def __init__(self, names):
        self.names = names
        self.__kernel_name__ = "gated_delta_rule_chunked.state"      # the identity the kernel declares

    def run(self, *args, MODE="good", **kwargs):
        live = {**dict(zip(self.names, args)), **kwargs}
        refs = S._gdr_state(live)
        if MODE == "bad":
            refs["s_out_ptr"] = refs["s_out_ptr"].copy()
            refs["s_out_ptr"].reshape(-1)[-1] += 1.0
        for n, ref in refs.items():
            live[n].copy_(_up(ref))


class _Cfg:
    def __init__(self, mode):
        self.mode = mode

    def all_kwargs(self):
        return {"MODE": self.mode}


def test_the_windowed_screen_gives_the_written_input_back_to_every_candidate(named, monkeypatch):
    from nbxtensor.backend import launcher as L_
    names = [n for n, v in named.items() if hasattr(v, "data_ptr")]
    meta = {n: v for n, v in named.items() if n not in names}
    u0 = O.host_values(named["u_ptr"]).copy()
    args = tuple(named[n] for n in names)
    tuner = SimpleNamespace(nargs=dict(zip(names, args)), fn=_StateStage(names), restore_value=["u_ptr"])
    buffers = [(int(a.data_ptr()), int(a.nbytes()), "fp32") for a in args]
    total = sum(b[1] for b in buffers)
    try:
        kept = L_._screen_on_windows(tuner, "gated_delta_rule_chunked.state", "k", [_Cfg("good"), _Cfg("good"),
                                     _Cfg("bad")], args, meta, buffers, 4096, total)
    finally:
        named["u_ptr"].copy_(_up(u0))
    assert [c.mode for c in kept] == ["good", "good"]
    assert L_.screen_windows_of("k")["adjudicated_by"] == "fp64 oracle"          # judged by the stage, not a vote
    assert np.array_equal(O.host_values(named["u_ptr"]), u0.astype(np.float32))
