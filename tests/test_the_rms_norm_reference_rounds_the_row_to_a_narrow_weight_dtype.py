"""The float64 reference of an RMS norm rounds the normalised row to the weight's declared dtype when that is narrower.

The kernels (`rms_norm`, `fused_residual_rms_norm`) round the normalised row to the weight's declared fp16 / bf16 before
the weight multiplies it (the reference RMSNorm: `x_normed.to(weight.dtype) * weight`). A reference that does not
model it cannot judge a key with an fp32 output and a half weight at the fp32 tolerance: the certifier refused those keys.

What this test does if the code is wrong:
1. `round_to` is ignored, or rounds to another dtype than named: red;
2. a weightless norm is rounded (nothing multiplies the row), or `round_to=None` changes the reference: red;
3. an unknown dtype is accepted: red;
4. the residual family hands `round_to` for a pure fp32 key (its tolerance must stay untouched), or omits it for a half
   weight: red.
Host only. Run: python -m pytest tests/test_the_rms_norm_reference_rounds_the_row_to_a_narrow_weight_dtype.py
"""
import numpy as np
import pytest

from nbxtensor.dtype.convert import bf16_bits_to_f32, f32_to_bf16_bits
from nbxtensor.ops import autotune_harness as H
from nbxtensor.ops.oracles import fp64 as F


def _norm(x):
    return x / np.sqrt((x * x).mean(axis=-1, keepdims=True) + 1e-6)


@pytest.fixture
def operands():
    rng = np.random.default_rng(3)
    return rng.standard_normal((6, 64)).astype(np.float32), (rng.standard_normal(64) * 0.5).astype(np.float32)


def _ref(x, w, **kw):
    return np.asarray(F.rownorm_oracle(x, w, None, False, **kw)(), dtype=np.float64)


def test_a_half_weight_rounds_the_row_to_fp16_before_the_multiply(operands):
    x, w = operands
    z = _norm(x.astype(np.float64)).astype(np.float32).astype(np.float16).astype(np.float64)
    assert np.array_equal(_ref(x, w, round_to="fp16"), z * w.astype(np.float64))
    assert not np.array_equal(_ref(x, w, round_to="fp16"), _ref(x, w))


def test_a_bf16_weight_rounds_the_row_to_bf16(operands):
    x, w = operands
    z32 = _norm(x.astype(np.float64)).astype(np.float32)
    want = bf16_bits_to_f32(f32_to_bf16_bits(z32)).astype(np.float64) * w.astype(np.float64)
    assert np.array_equal(_ref(x, w, round_to="bf16"), want)


def test_nothing_is_rounded_without_a_weight_or_without_the_argument(operands):
    x, w = operands
    assert np.array_equal(_ref(x, None, round_to="fp16"), _ref(x, None))
    assert np.array_equal(_ref(x, w, round_to=None), _ref(x, w))


def test_an_unknown_rounding_dtype_is_refused(operands):
    x, w = operands
    with pytest.raises(ValueError):
        _ref(x, w, round_to="fp8")


@pytest.mark.parametrize("key,rounded", [
    ((8, 64, True, False, "fp32", "fp16", "fp16", "fp32", "fp16"), True),
    ((8, 64, True, True, "fp16", "fp16", "bf16", "fp16", "fp16"), True),
    ((8, 64, True, False, "fp32", "fp32", "fp32", "fp32", "fp32"), False),
])
def test_the_residual_family_rounds_for_a_half_weight_only(monkeypatch, key, rounded):
    seen = []
    real = F.rownorm_oracle
    monkeypatch.setattr(F, "rownorm_oracle", lambda *a, **k: seen.append(k.get("round_to")) or real(*a, **k))
    monkeypatch.setattr(H, "upload", lambda a: a)
    H.synthesize("rmsnorm.residual_fused", None, key, np.random.default_rng(0))[1]()
    want = {"fp16": "fp16", "bf16": "bf16"}.get(key[6]) if rounded else None
    assert seen == [want]
