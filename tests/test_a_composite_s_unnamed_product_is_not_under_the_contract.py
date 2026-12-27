"""A product no graph op names is never under the fp16 precision contract.

The contract (`contract_half=True`, passed per call) is the engine's word for the op outputs its census MEASURED. A library composite
has products of its own that no graph op names: `_math_attention` (the route scaled-dot-product attention takes on
hardware whose flash kernel cannot serve the shape) forms the raw scores q.k^T before the scale. The census sees the
attention's OUTPUT only, so it never measured those scores, and the reference computes them inside its fused kernel,
never stored half. Under the contract `bmm` stored them fp16 on hardware without native bf16: Granite 3.1 (attention
scale 1/64, so raw dot products 8x those of a 1/sqrt(64) model) lost its prompt and answered end-of-text (Volta,
2026-12-21; the class bisection kept every product under the contract but this one and got the vendor answer back).

The rule: the scores product passes contract_half=False; the second product, p.v, IS the attention's output and takes
the argument the attention's caller passes. The census key (`math_attention_launches`) and the route agree.

What it would do if the claim were wrong: the scores launch is keyed (and stored) fp16 under the contract - red."""
import dataclasses

import numpy as np
import pytest

from nbxtensor.dtype import policy as P
from nbxtensor.ops import launch_keys as LK
from nbxtensor.ops.launch_keys import F16, F32
from nbxtensor.shape import contiguous_strides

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
    (soft,) = [l for l in launches if l[0].startswith("softmax")]
    assert soft[1][-2:] == (LK.key_dtype_name(F32),) * 2    # the softmax runs at the scores' (conservative) dtype


def test_the_contract_still_narrows_a_plain_bmm():
    """The exemption is the composite's, not bmm's: a bmm a graph op names keeps the contract."""
    if LK.matrix_unit_takes(F16, F16, TQ):
        pytest.skip("the matrix unit takes this product here")
    assert LK.bmm_out(TQ, F16, F16, False, contract_half=True) == F16


@pytest.fixture
def no_native_bf16():
    before = P.compute()
    P.set_compute(native_bf16=False)
    yield
    P.set_compute(**{f.name: getattr(before, f.name) for f in dataclasses.fields(before)})


class _Stop(Exception):
    pass


class _Fake:
    """A shape-only stand-in for a tensor: the route reads shapes and builds views before its first product, which is
    all this test needs (device-free; the product itself is intercepted)."""

    def __init__(self, shape):
        self.shape = tuple(shape)

    def reshape(self, *shape):
        return _Fake(shape)

    def merge_dims(self, a, b):
        s = self.shape
        return _Fake(s[:a] + (s[a] * s[b],) + s[b + 1:])

    def transpose(self, a, b):
        s = list(self.shape)
        s[a], s[b] = s[b], s[a]
        return _Fake(s)


def test_the_route_asks_the_scores_outside_the_contract(no_native_bf16, monkeypatch):
    """The route's call: the first product it asks of `bmm` carries contract_half=False, decided at the call site
    whatever the attention's caller passed (True here)."""
    from nbxtensor._impl.ops import attention_wrappers as A
    asked = []

    def _bmm(a, b, allow_strided_b=False, _epilogue=0, contract_half=None):
        asked.append(contract_half)
        raise _Stop

    monkeypatch.setattr(A._la, "bmm", _bmm)
    with pytest.raises(_Stop):
        A._math_attention(_Fake((B, H, TQ, D)), _Fake((B, HK, TK, D)), _Fake((B, HK, TK, D)), is_causal=True,
                          contract_half=True)
    assert asked == [False]


def test_the_wrapper_stores_conservative_when_not_told(no_native_bf16, monkeypatch):
    """`bmm` without contract_half stores the conservative width; told True, the half one. Device-free: the operands are shape-only stand-ins, the allocation and the matrix
    unit's launch are intercepted, the store dtype is what the wrapper decided."""
    from nbxtensor._impl.ops import linalg_wrappers as W
    stored = []

    class _Op:
        def __init__(self, shape, dt):
            self.shape, self.nbx_dtype, self.device = tuple(shape), dt, "cuda:0"
            self._device, self._device_idx = "cuda", 0

        def stride(self, dim=None):                         # row-major: `bmm` asks whether one matrix is spread
            steps = tuple(contiguous_strides(self.shape))
            return steps if dim is None else steps[dim]

        def contiguous(self):
            return self

    monkeypatch.setattr(W._core, "_ensure_cuda", lambda t: t)
    monkeypatch.setattr(W._nt, "empty", lambda shape, device=None, dtype=None: _Op(shape, dtype))
    monkeypatch.setattr(W, "_gemm_unit_tile", lambda a, b, m, n: (64, 64, 32))
    monkeypatch.setattr(W, "_gemm_m8n8k4", lambda a, b, bias, c, *rest: stored.append(c.nbx_dtype))
    a, b = _Op((2, 64, 32), F16), _Op((2, 32, 48), F16)
    W.bmm(a, b, contract_half=True)
    W.bmm(a, b)
    assert stored == [LK.bmm_out(64, F16, F16, False, contract_half=True),
                      LK.bmm_out(64, F16, F16, False, contract_half=False)] == [F16, F32]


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


UNIT = {"mm": [{"block_m": 16}], "operand_dtype": "float16",
        "fp32_split": {"mm": [{"block_m": 16}], "operands": ["float32"]}}


@pytest.mark.parametrize("Bz, M, K, N, a, b, unit", [
    (2, TQ, D, TK, "float16", "float16", None),     # off the unit: fp16 operands widened for the launch
    (2, 64, 32, 48, "float16", "float32", UNIT),    # on the unit: an fp16 activation over an fp32 operand
])
def test_bmm_cost_stores_what_the_wrapper_stores(Bz, M, K, N, a, b, unit):
    """`bmm_cost` prices the store `bmm_out` decides from the caller's dtypes (the wrapper's), never the copy it
    widens for the launch: under the contract without native bf16 an fp16 product stores fp16 off the unit, and a
    mixed product stores the widest on it."""
    from nbxtensor._impl.ops import _cost as C
    from nbxtensor._impl.ops import linalg_wrappers as W
    from nbxtensor.dtype.nbx_dtype import dtype_size
    if unit is None and LK.matrix_unit_takes(F16, F16, M):
        pytest.skip("the matrix unit takes this product here")
    cost = W.bmm_cost(C.Spec.contiguous((Bz, M, K), a), C.Spec.contiguous((Bz, K, N), b),
                      native_bf16=False, force_accum=False, contract_half=True, unit=unit)
    (out,) = [x for x in cost.buffers if x.returned]
    want = LK.bmm_out(M, LK.DType[a], LK.DType[b], False, contract_half=True)
    assert out.nbytes == Bz * M * N * dtype_size(want), (cost.buffers, want)
