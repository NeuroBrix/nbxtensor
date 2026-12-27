"""A product no graph op names is never under the fp16 precision contract.

The contract (`contract_half=True`, passed per call) is the engine's word for the op outputs its census MEASURED. A library composite
has products of its own that no graph op names: `_math_attention` (the route scaled-dot-product attention takes on
hardware whose flash kernel cannot serve the shape) forms the raw scores q.k^T before the scale. The census sees the
attention's OUTPUT only, so it never measured those scores, and the reference computes them inside its fused kernel,
never stored half. Under the contract `bmm` stored them fp16 on hardware without native bf16: Granite 3.1 (attention
scale 1/64, so raw dot products 8x those of a 1/sqrt(64) model) lost its prompt and answered end-of-text (Volta,
2026-12-21; the class bisection kept every product under the contract but this one and got the vendor answer back).

The same scores overflowed on hardware WITH native bf16, whatever the contract: there an fp16 product is stored fp16
past the decode rows, q and k near 32 over 72 columns give 73 700 before the scale, past fp16's 65504, and the attention
answered zeros without an error (the infinite scores' NaN softmax is scrubbed as a fully masked row's).

The rule: the scores product passes contract_half=False and keep_range=True (fp32 from fp16 operands on every hardware,
bf16 keeping its width: its range is fp32's); the second product, p.v, IS the attention's output and takes
the argument the attention's caller passes. The census key (`math_attention_launches`) and the route agree.

What it would do if the claim were wrong: the scores launch is keyed (and stored) fp16 under the contract - red."""
import dataclasses

import numpy as np
import pytest

from nbxtensor.dtype import policy as P
from nbxtensor.ops import launch_keys as LK
from nbxtensor.ops.launch_keys import BF16, F16, F32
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


@pytest.mark.parametrize("native", [False, True])
@pytest.mark.parametrize("dt, scores", [(F16, F32), (BF16, None)])
@pytest.mark.parametrize("rows", [None, 6])
def test_the_scores_keep_their_range_on_every_hardware(native, dt, scores, rows):
    """The predicted keys: an fp16 attention's scores and its softmax are fp32 with native bf16 as without; a bf16 one
    keeps what `bmm` stores for it. Whole, and in chunks of query rows (each past the decode rows)."""
    tq = 12
    want = LK.key_dtype_name(scores or LK.bmm_out(tq, dt, dt, native))
    if rows is None:
        launches = LK.math_attention_launches(B, H, HK, tq, TK, D, D, dt, dt, dt, native)
    else:
        launches = LK.chunked_math_attention_launches(B, H, HK, tq, TK, D, D, dt, dt, dt, native, rows)
    softs = [l for l in launches if l[0].startswith("softmax")]
    assert softs and all(l[1][-2:] == (want, want) for l in softs), launches
    if not LK.matrix_unit_takes(dt, dt, rows or tq):
        first, second = [l for l in launches if l[0] == LK.BADDBMM]
        assert _store_key(first) == want
        assert _store_key(second) == LK.key_dtype_name(LK.bmm_out(tq, dt, dt, native))


def test_a_product_a_graph_op_names_keeps_its_width_with_native_bf16():
    """The range is the scores' own rule: `bmm`'s default is unchanged, and the rule widens nothing but fp16."""
    assert LK.bmm_out(12, F16, F16, True) == F16
    assert LK.bmm_out(12, BF16, BF16, True) == BF16
    assert LK.bmm_out(12, F16, F16, True, keep_range=True) == F32
    assert LK.bmm_out(12, F16, F16, True, contract_half=True, keep_range=True) == F32
    assert LK.bmm_out(12, BF16, BF16, True, keep_range=True) == BF16


@pytest.fixture
def bf16_native(request):
    before = P.compute()
    P.set_compute(native_bf16=request.param)
    yield request.param
    P.set_compute(**{f.name: getattr(before, f.name) for f in dataclasses.fields(before)})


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
    """The route's call: the first product it asks of `bmm` carries contract_half=False and keep_range=True, decided at
    the call site whatever the attention's caller passed (True here)."""
    from nbxtensor._impl.ops import attention_wrappers as A
    asked = []

    def _bmm(a, b, allow_strided_b=False, _epilogue=0, contract_half=None, keep_range=False):
        asked.append((contract_half, keep_range))
        raise _Stop

    monkeypatch.setattr(A._la, "bmm", _bmm)
    with pytest.raises(_Stop):
        A._math_attention(_Fake((B, H, TQ, D)), _Fake((B, HK, TK, D)), _Fake((B, HK, TK, D)), is_causal=True,
                          contract_half=True)
    assert asked == [(False, True)]


@pytest.mark.parametrize("bf16_native, stores", [(False, [F16, F32, F32]), (True, [F16, F16, F32])],
                         indirect=["bf16_native"])
def test_the_wrapper_stores_conservative_when_not_told(bf16_native, stores, monkeypatch):
    """`bmm` without contract_half stores the conservative width; told True, the half one; told keep_range, fp32 on
    every hardware, a product without a value included. Device-free: the operands are shape-only stand-ins, the
    allocation and the matrix unit's launch are intercepted, the store dtype is what the wrapper decided."""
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
    W.bmm(a, b, keep_range=True)
    assert stored == [LK.bmm_out(64, F16, F16, bf16_native, contract_half=True),
                      LK.bmm_out(64, F16, F16, bf16_native),
                      LK.bmm_out(64, F16, F16, bf16_native, keep_range=True)] == stores
    assert W.bmm(a, _Op((2, 32, 0), F16), keep_range=True).nbx_dtype == F32


@pytest.mark.parametrize("native", [False, True])
@pytest.mark.parametrize("unit", [None, "UNIT"])
@pytest.mark.parametrize("dt", ["float16", "bfloat16"])
def test_the_cost_model_prices_the_scores_range(native, unit, dt):
    """With native bf16 as without, off the matrix unit and on it: 4 bytes a score from fp16, `bmm`'s own from bf16."""
    from nbxtensor._impl.ops import _cost as C
    from nbxtensor._impl.ops import attention_wrappers as A
    from nbxtensor.dtype.nbx_dtype import dtype_size
    tq = 32
    q, k = C.Spec.contiguous((B, H, tq, D), dt), C.Spec.contiguous((B, HK, TK, D), dt)
    cost = A.math_attention_cost(q, k, k, None, False, native_bf16=native, force_accum=False,
                                 unit=UNIT if unit else {})
    (scores,) = [b for b in cost.buffers if b.name == "scores: output"]
    each = 4 if dt == "float16" else dtype_size(LK.bmm_out(tq, BF16, BF16, native))
    assert scores.nbytes == B * H * tq * TK * each, cost.buffers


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


@pytest.mark.parametrize("route", ["math", "chunked", "dispatch"])
def test_an_fp16_attention_whose_raw_scores_pass_fp16_answers_the_exact_attention(route):
    """q and k near 32 over 72 columns, scale 1/64: the raw scores reach 73 700. Against the attention computed in
    float64, on the accelerator; 5e-3 is ten fp16 steps of the largest value. Stored fp16 the answer is all zeros."""
    from nbxtensor.memory.allocator import DeviceAllocator
    if DeviceAllocator.device_count() == 0:
        pytest.skip("no accelerator")
    from nbxtensor._impl.ops import attention_wrappers as A
    from nbxtensor.tensor import Tensor
    rng, scale = np.random.default_rng(0), 1.0 / 64.0
    q, k = ((32.0 + 0.5 * rng.standard_normal((1, 4, 32, 72))).astype(np.float16) for _ in range(2))
    v = rng.standard_normal((1, 4, 32, 72)).astype(np.float16)
    raw = q.astype(np.float64) @ k.astype(np.float64).swapaxes(-1, -2)
    assert raw.max() > np.finfo(np.float16).max
    p = np.exp(raw * scale - (raw * scale).max(-1, keepdims=True))
    want = (p / p.sum(-1, keepdims=True)) @ v.astype(np.float64)
    dq, dk, dv = (Tensor.from_numpy(np.ascontiguousarray(x)).to(device="cuda:0") for x in (q, k, v))
    if route == "math":
        out = A._math_attention(dq, dk, dv, scale=scale)
    elif route == "chunked":
        out = A._math_attention_chunked(dq, dk, dv, None, False, scale, 8)
    else:
        out = A.scaled_dot_product_attention_wrapper(dq, dk, dv, scale=scale)
    got = out.to(device="cpu").numpy()
    assert got.dtype == np.float16
    assert np.abs(got.astype(np.float64) - want).max() <= 5e-3
