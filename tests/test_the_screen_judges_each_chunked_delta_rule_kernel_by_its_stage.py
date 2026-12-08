"""The screen's oracle provider judges each kernel of the chunked gated delta rule against its own float64 stage
(`oracles.fp64.delta_rule_prepare_oracle`, `_state_oracle`, `_output_oracle`), read from the kernel's own live
operands, and EVERY buffer a kernel writes against its own reference: before, the provider had no oracle for these
kernels, and it read every buffer but one as an unchanged input."""
from types import SimpleNamespace

import numpy as np
import pytest

from _delta_rule_draw import draw
from nbxtensor._impl.kernel_identity import name_of
from nbxtensor._impl.ops import gated_delta_rule_chunked as G
from nbxtensor._impl.ops import screen_oracle as S
from nbxtensor.ops.oracles import fp64 as O

CHUNK, EPS, L2 = 16, 1e-6, True


class _Live:
    """A host operand as the provider reads it: its address, its elements, contiguous."""
    _next = 0x10000

    def __init__(self, a):
        self.a = np.ascontiguousarray(a)
        self.shape, self._device, self._dtype = self.a.shape, "cpu", None
        self.addr, _Live._next = _Live._next, _Live._next + self.a.nbytes + 4096

    def data_ptr(self):
        return self.addr

    def numpy(self):
        return self.a


def _tuner(kernel, named):
    """A tuner around the op's real kernel: the screen finds the oracle by the identity that kernel declares."""
    return SimpleNamespace(fn=getattr(G, kernel), nargs=named)


def _buffers(named, args):
    return [(named[a].addr, named[a].a.nbytes, "fp32") for a in args]


def _operands():
    q, k, v, g, beta, s = draw(1, 40, 2, 4, 16, 8, 31, True, decay_max=0.2)
    return q, k, v, g, beta, s


def test_the_prepare_kernel_is_judged_on_w_u_and_gc_its_inputs_unchanged():
    q, k, v, g, beta, _ = _operands()
    B, L, Hv, dk, dv = 1, 40, 4, 16, 8
    named = {"k_ptr": _Live(k), "v_ptr": _Live(v), "g_ptr": _Live(g), "beta_ptr": _Live(beta),
             "w_ptr": _Live(np.zeros((B, L, Hv, dk), np.float32)), "u_ptr": _Live(np.zeros((B, L, Hv, dv), np.float32)),
             "gc_ptr": _Live(np.zeros((B, L, Hv), np.float32))}
    meta = {"QK_L2NORM": L2, "BT": CHUNK, "eps": EPS}
    order = ["w_ptr", "u_ptr", "gc_ptr", "k_ptr"]
    got = S.provider(_tuner("gated_delta_rule_chunk_prepare_kernel", named), "k", _buffers(named, order), meta)
    w, u, gc = O.delta_rule_prepare_oracle(k, v, g, beta, qk_l2norm=L2, eps=EPS, chunk=CHUNK)
    assert got is not None
    for raw, want in zip(got, (w, u, gc)):
        np.testing.assert_array_equal(np.frombuffer(raw, np.float32), want.astype(np.float32).ravel())
    assert got[3] == named["k_ptr"].a.tobytes()                     # an input: unchanged


@pytest.mark.parametrize("has_state", [True, False])
def test_the_state_kernel_is_judged_on_its_states_and_v_prime(has_state):
    q, k, v, g, beta, s = _operands()
    w, u, gc = O.delta_rule_prepare_oracle(k, v, g, beta, qk_l2norm=L2, eps=EPS, chunk=CHUNK)
    nt = -(-40 // CHUNK)
    s_out = _Live(np.zeros((1, 4, 16, 8), np.float32))
    named = {"k_ptr": _Live(k), "w_ptr": _Live(w.astype(np.float32)), "u_ptr": _Live(u.astype(np.float32)),
             "gc_ptr": _Live(gc.astype(np.float32)), "hs_ptr": _Live(np.zeros((1, nt, 4, 16, 8), np.float32)),
             "s_out_ptr": s_out, "s_in_ptr": _Live(s) if has_state else s_out}
    meta = {"QK_L2NORM": L2, "BT": CHUNK, "eps": EPS, "HAS_STATE": has_state}
    got = S.provider(_tuner("gated_delta_rule_chunk_state_kernel", named), "k",
                     _buffers(named, ["s_out_ptr", "hs_ptr", "u_ptr"]), meta)
    starts, vp, st = O.delta_rule_state_oracle(named["k_ptr"].a, named["w_ptr"].a, named["u_ptr"].a,
                                               named["gc_ptr"].a, s if has_state else None,
                                               qk_l2norm=L2, eps=EPS, chunk=CHUNK)
    for raw, want in zip(got, (st, starts, vp)):
        np.testing.assert_array_equal(np.frombuffer(raw, np.float32), want.astype(np.float32).ravel())


def test_a_written_argument_missing_from_the_launch_is_refused_by_name(monkeypatch):
    said = []
    monkeypatch.setattr(S, "announce_no_oracle", lambda name, key, why="": said.append(why))
    q, k, v, g, beta, _ = _operands()
    named = {"k_ptr": _Live(k), "v_ptr": _Live(v), "g_ptr": _Live(g), "beta_ptr": _Live(beta),
             "w_ptr": _Live(np.zeros((1, 40, 4, 16), np.float32))}
    meta = {"QK_L2NORM": L2, "BT": CHUNK, "eps": EPS}
    assert S.provider(_tuner("gated_delta_rule_chunk_prepare_kernel", named), "k-missing",
                      _buffers(named, ["w_ptr"]), meta) is None
    assert said == ["its written argument 'u_ptr' is not among the live arguments"]


@pytest.mark.parametrize("kernel", ["gated_delta_rule_chunk_prepare_kernel", "gated_delta_rule_chunk_state_kernel",
                                    "gated_delta_rule_chunk_output_kernel"])
def test_each_kernel_has_its_oracle(kernel):
    assert name_of(getattr(G, kernel)) in S.ORACLES
