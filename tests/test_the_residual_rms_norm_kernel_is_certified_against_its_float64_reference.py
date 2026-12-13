"""The fused residual add + RMS norm (`rmsnorm.residual_fused`) is certifiable: the harness synthesises a census key
(`autotune_harness.synthesize`, its `_residual_rms_norm` family) and judges every candidate against the float64 norm of
the sum of its two operands. Before, the table had no family for it, the certifier stopped on "no synthesizer for
rmsnorm.residual_fused", and every first request of a model that fuses the residual (granite-3.1-1b on --triton)
swept it at run time (2026-12-13, 8 uncertified row buckets).

What this test does if the code is wrong:
1. the family is missing from the table: red;
2. the wrapper is handed operands at other dtypes or shapes than the key names (x, residual, weight, output): red;
3. the reference is the norm of x alone, or of the residual alone, or ignores the weight: red;
4. a key without a weight is drawn with one (or the reverse): red.
Host only: the upload and the wrapper are stand-ins that record what they are handed and compute the answer in numpy.
Run: python -m pytest tests/test_the_residual_rms_norm_kernel_is_certified_against_its_float64_reference.py
"""
import numpy as np
import pytest

from nbxtensor.ops import autotune_harness as H


@pytest.fixture
def seen(monkeypatch):
    calls = []
    monkeypatch.setattr(H, "upload", lambda a: a)
    import nbxtensor.fused_ops as FO

    def fused(x, residual, weight=None, eps=1e-6, *, out_dtype=None, weight_dtype=None):
        calls.append((x.shape, residual.shape, None if weight is None else weight.shape,
                      (x.dtype.name, residual.dtype.name, None if weight is None else weight.dtype.name, out_dtype.name)))
        s = x.astype(np.float64) + residual.astype(np.float64)
        out = s / np.sqrt((s * s).mean(axis=-1, keepdims=True) + eps)
        if weight is not None and weight.dtype == np.float16:      # the kernel's contract: row rounded to the weight's dtype
            out = out.astype(np.float32).astype(np.float16).astype(np.float64)
        out = out * weight.astype(np.float64) if weight is not None else out
        return out, s
    monkeypatch.setattr(FO, "fused_residual_rms_norm", fused)
    return calls


def _run(key):
    call, oracle, name = H.synthesize("rmsnorm.residual_fused", None, key, np.random.default_rng(0))
    return call(), oracle(), name


def test_the_family_is_in_the_table():
    assert "rmsnorm.residual_fused" in H._FAMILIES


@pytest.mark.parametrize("key", [(8, 64, True, True, "fp16", "fp32", "fp16", "fp16", "fp32"),
                                 (48, 128, True, False, "fp32", "fp16", "fp16", "fp16", "fp16"),
                                 (4, 32, False, False, "fp32", "fp32", "fp32", "fp32", "fp32")])
def test_the_wrapper_is_handed_the_keys_operands_and_agrees_with_the_reference(seen, key):
    got, want, name = _run(key)
    rows, feat, has_w = key[0], key[1], key[2]
    assert name == "out_ptr"
    dts = [{"fp16": "float16", "fp32": "float32"}[d] for d in key[4:8]]
    assert seen == [((rows, feat), (rows, feat), (feat,) if has_w else None,
                     (dts[0], dts[1], dts[2] if has_w else None, dts[3]))]
    assert np.allclose(np.asarray(got, dtype=np.float64), np.asarray(want, dtype=np.float64), rtol=1e-6, atol=1e-6)
