"""A product no graph op names is never under the fp16 precision contract.

The contract (`activations_fp16_safe`) is the engine's word for the op outputs its census MEASURED. A library composite
has products of its own that no graph op names: `_math_attention` (the route scaled-dot-product attention takes on
hardware whose flash kernel cannot serve the shape) forms the raw scores q.k^T before the scale. The census sees the
attention's OUTPUT only, so it never measured those scores, and the reference computes them inside its fused kernel,
never stored half. Under the contract `bmm` stored them fp16 on hardware without native bf16: Granite 3.1 (attention
scale 1/64, so raw dot products 8x those of a 1/sqrt(64) model) lost its prompt and answered end-of-text (Volta,
2026-12-21; the class bisection kept every product under the contract but this one and got the vendor answer back).

The rule: the scores product passes contract_half=False; the second product, p.v, IS the attention's output and stays
under the bound contract. The census key (`math_attention_launches`) and the route agree.

What it would do if the claim were wrong: the scores launch is keyed (and stored) fp16 under the contract - red."""
import dataclasses

import numpy as np
import pytest

from nbxtensor.dtype import policy as P
from nbxtensor.ops import launch_keys as LK
from nbxtensor.ops.launch_keys import F16, F32

B, H, HK, TQ, TK, D = 1, 2, 2, 5, 7, 16


def _store_key(launch):
    return launch[1][8]


def test_the_census_keys_the_scores_conservative_and_the_output_under_the_contract():
    if LK.matrix_unit_takes(F16, F16, TQ):
        pytest.skip("the matrix unit takes this product here: no key either way")
    scores, softmax_launch, out = None, None, None
    launches = LK.math_attention_launches(B, H, HK, TQ, TK, D, D, F16, F16, F16, False, contract_half=True)
    bmms = [l for l in launches if l[0] == LK.BADDBMM]
    assert len(bmms) == 2, launches
    assert _store_key(bmms[0]) == LK.key_dtype_name(F32)    # the scores: never measured, never narrowed
    assert _store_key(bmms[1]) == LK.key_dtype_name(F16)    # the output: measured, under the contract


def test_the_contract_still_narrows_a_plain_bmm():
    """The exemption is the composite's, not bmm's: a bmm a graph op names keeps the contract."""
    if LK.matrix_unit_takes(F16, F16, TQ):
        pytest.skip("the matrix unit takes this product here")
    assert LK.bmm_out(TQ, F16, F16, False, contract_half=True) == F16


@pytest.fixture
def no_native_bf16_under_the_contract():
    before = P.compute()
    P.set_compute(native_bf16=False, activations_fp16_safe=True)
    yield
    P.set_compute(**{f.name: getattr(before, f.name) for f in dataclasses.fields(before)})


class _Stop(Exception):
    pass


def test_the_route_asks_the_scores_outside_the_contract(no_native_bf16_under_the_contract, monkeypatch):
    """The route's call: the first product it asks of `bmm` carries contract_half=False, decided at the call site and
    not by the bound policy (which says True here)."""
    from nbxtensor._impl.ops import attention_wrappers as A
    from nbxtensor.tensor import Tensor
    asked = []

    def _bmm(a, b, allow_strided_b=False, _epilogue=0, contract_half=None):
        asked.append(contract_half)
        raise _Stop

    monkeypatch.setattr(A._la, "bmm", _bmm)
    q = Tensor.from_numpy(np.zeros((B, H, TQ, D), np.float16))
    k = Tensor.from_numpy(np.zeros((B, HK, TK, D), np.float16))
    v = Tensor.from_numpy(np.zeros((B, HK, TK, D), np.float16))
    with pytest.raises(_Stop):
        A._math_attention(q, k, v, is_causal=True)
    assert asked == [False]


def test_the_wrapper_reads_the_policy_when_not_told(no_native_bf16_under_the_contract, monkeypatch):
    """`bmm` without contract_half keeps reading the bound policy, so every graph-op bmm is unchanged."""
    from nbxtensor._impl.ops import linalg_wrappers as W
    from nbxtensor.tensor import Tensor
    stored = []
    monkeypatch.setattr(W, "_gemm_unit_tile", lambda a, b, m, n: (64, 64, 32))
    monkeypatch.setattr(W, "_gemm_m8n8k4", lambda a, b, bias, c, *rest: stored.append(c.nbx_dtype))
    a = Tensor.from_numpy(np.zeros((2, 64, 32), np.float16))
    b = Tensor.from_numpy(np.zeros((2, 32, 48), np.float16))
    W.bmm(a, b)
    W.bmm(a, b, contract_half=False)
    assert stored == [LK.bmm_out(64, F16, F16, False, contract_half=True),
                      LK.bmm_out(64, F16, F16, False, contract_half=False)]
    assert stored[1] == F32


def test_the_cost_model_prices_the_scores_as_the_route_stores_them():
    """`math_attention_cost` prices the scores at the width the route stores (conservative under the contract)."""
    if LK.matrix_unit_takes(F16, F16, TQ):
        pytest.skip("the matrix unit takes this product here")
    from nbxtensor._impl.ops import _cost as C
    from nbxtensor._impl.ops import attention_wrappers as A
    q = C.Spec.contiguous((B, H, TQ, D), "float16")
    k = C.Spec.contiguous((B, HK, TK, D), "float16")
    v = C.Spec.contiguous((B, HK, TK, D), "float16")
    under = A.math_attention_cost(q, k, v, None, True, native_bf16=False, force_accum=False, contract_half=True)
    (scores,) = [b for b in under.buffers if b.name == "scores: output"]
    assert scores.nbytes == B * H * TQ * TK * 4, under.buffers
