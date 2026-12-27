"""An attention's softmaxed weights meet a half V at the dtype the device declares (`precision.attention_weights`): the
fp32 they are computed in on Apple, V's own elsewhere. Rounding them first cost 1.4-1.6 ulp on an M4 Pro where one
rounding costs 0.25."""
from __future__ import annotations

import numpy as np
import pytest

import nbxtensor.nn.functional as F
from nbxtensor import tuning
from nbxtensor._impl.ops import _cost as C, attention_wrappers as aw, linalg_wrappers as lw
from nbxtensor._impl.ops._configs import active_vendor_profile
from nbxtensor.backend import device_files
from nbxtensor.dtype.operands import ATTENTION_WEIGHTS, attention_weights_precision
from nbxtensor.ops import launch_keys as lk
from nbxtensor.dtype.nbx_dtype import DType
from nbxtensor.memory.allocator import DeviceAllocator
from nbxtensor.tensor import Tensor

F16, BF16, F32 = DType.float16, DType.bfloat16, DType.float32
FACTS = dict(native_bf16=True, force_accum=False)


@pytest.mark.cardless
def test_an_unnamed_or_unknown_declaration_is_refused_by_name():
    for said in ({"architecture": "x"}, {"architecture": "x", "precision": {"attention_weights": "half"}}):
        with pytest.raises(ValueError, match="precision.attention_weights"):
            attention_weights_precision(said)
    assert attention_weights_precision({}) == device_files.unbound()["precision"]["attention_weights"] == "operand"


@pytest.mark.cardless
@pytest.mark.parametrize("scores,v,said,want", [
    (F32, F16, "single", F32), (F32, BF16, "single", F32), (F32, F32, "single", F32),
    (F32, F16, "operand", F16), (F32, BF16, "operand", BF16), (BF16, BF16, "single", BF16)])
def test_the_weights_keep_fp32_only_against_a_half_v_on_a_single_device(scores, v, said, want):
    assert lk.attention_weights_dtype(scores, v, said) == want


@pytest.mark.cardless
@pytest.mark.parametrize("native_bf16", [True, False])
@pytest.mark.parametrize("v", [F16, BF16])
def test_a_wide_product_widens_b_in_the_kernel_and_stores_what_b_by_b_stores(v, native_bf16):
    a, b, promoted = lk.bmm_dtypes(F32, v, native_bf16, wide_a=True)
    assert (a, b, promoted) == (F32, v, True)
    for contract_half in (False, True):
        assert (lk.bmm_out(32, F32, v, native_bf16, contract_half=contract_half, wide_a=True)
                == lk.bmm_out(32, v, v, native_bf16, contract_half=contract_half))


@pytest.mark.cardless
@pytest.mark.parametrize("said", ATTENTION_WEIGHTS)
def test_the_keys_and_the_cost_follow_the_declaration(said):
    shape = dict(B=1, H=2, Hk=2, Tq=48, Tk=40, D=24, Dv=24)
    keys = lk.math_attention_launches(**shape, q=F16, k=F16, v=F16, **FACTS, weights=said)
    want = F32 if said == "single" else F16
    product = lk.bmm_launches(48, 40, 24, want, F16, True, wide_a=said == "single")
    assert product and keys[-len(product):] == product
    q, k = (C.Spec.contiguous((1, 2, t, 24), "float16") for t in (48, 40))
    cost = repr(aw.math_attention_cost(q, k, k, weights=said, **FACTS))
    cast = "probabilities cast to the value's dtype" in cost
    assert cast == (said == "operand"), "a cast is charged only where the weights are rounded"


@pytest.mark.cardless
@pytest.mark.parametrize("contract_half", [False, True])
@pytest.mark.parametrize("said", ATTENTION_WEIGHTS)
def test_only_the_scores_are_priced_with_their_range_kept(said, contract_half, monkeypatch):
    """The output's product is priced at the caller's store, never `keep_range`, as `_math_attention` launches it."""
    asked, real = [], lw.bmm_cost

    def bmm_cost(*specs, **kw):
        asked.append((kw.get("contract_half", False), kw.get("keep_range", False), kw.get("wide_a", False)))
        return real(*specs, **kw)
    monkeypatch.setattr(lw, "bmm_cost", bmm_cost)
    q, k = (C.Spec.contiguous((1, 2, t, 24), "float16") for t in (48, 40))
    aw.math_attention_cost(q, k, k, weights=said, contract_half=contract_half, **FACTS)
    assert asked == [(False, True, False), (contract_half, False, said == "single")]


@pytest.mark.cardless
@pytest.mark.parametrize("rows", [None, 16])
@pytest.mark.parametrize("said", ATTENTION_WEIGHTS)
def test_a_padded_flash_call_prices_its_math_route_with_the_weights_it_is_given(said, rows, monkeypatch):
    asked, real = [], lw.bmm_cost

    def bmm_cost(*specs, **kw):
        asked.append(kw.get("wide_a", False))
        return real(*specs, **kw)
    monkeypatch.setattr(lw, "bmm_cost", bmm_cost)
    monkeypatch.setattr(lk, "flash_headdim_detour", lambda d: 32)
    monkeypatch.setattr(lk, "sdpa_route", lambda *a, **kw: ("chunked", rows) if rows else ("math", None))
    q, k = (C.Spec.contiguous((1, 2, t, 24), "float16") for t in (48, 40))
    tuning.flash_attention_cost(q, k, k, 0, weights=said, **FACTS)
    assert asked and asked[1::2] == [said == "single"] * (len(asked) // 2)


def _gpu() -> bool:
    try:
        DeviceAllocator.set_device(0)
        return True
    except Exception:
        return False


gpu = pytest.mark.skipif(not _gpu(), reason="no device")


@gpu
@pytest.mark.parametrize("dtype", [np.float16], ids=["fp16"])
@pytest.mark.parametrize("route", ["math", "flash"])
@pytest.mark.parametrize("d", [64, 72])
def test_a_half_attention_is_rounded_once_on_the_device(d, route, dtype):
    """Mean error in ulps of fp16 against the attention recomputed in fp64 on the CPU: a single rounding gives 0.25."""
    if attention_weights_precision(active_vendor_profile()) != "single":
        pytest.skip("this device rounds the weights to V's dtype, as torch does on it")
    # a value head of another width takes the math route on every device (`launch_keys.sdpa_route`)
    t, dv = (32, d // 2) if route == "math" else (256, d)
    heads = 2 if route == "math" else aw.flash_route_heads(t, t, d, "fp16", "fp16", "fp16")
    rng = np.random.default_rng(4120)
    q, k, v = (rng.standard_normal((1, heads, t, width)).astype(dtype) for width in (d, d, dv))
    out = F.scaled_dot_product_attention(*(Tensor.from_numpy(x).to_device(0) for x in (q, k, v))).contiguous().numpy()
    assert out.dtype == dtype
    q, k, v = (x.astype(np.float64) for x in (q, k, v))
    s = q @ k.swapaxes(-1, -2) / np.sqrt(d)
    p = np.exp(s - s.max(-1, keepdims=True))
    exact = p / p.sum(-1, keepdims=True) @ v
    off = np.abs(out - exact) / np.spacing(np.abs(exact).astype(dtype)).astype(np.float64)
    assert off.mean() <= 0.30, f"{route} d {d}, {heads} heads: {off.mean():.3f} ulp"
