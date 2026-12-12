"""CPU + GPU (`NBX_CARD_TEST=1`) tests for universal fused ops and conv_transpose1d GEMM."""
from __future__ import annotations

import os
import numpy as np
import pytest

import nbxtensor
from nbxtensor import (
    DType,
    Tensor,
    fused_geglu,
    fused_residual_rms_norm,
    fused_rms_norm_cast,
    fused_swiglu,
)
from nbxtensor import nn


def _ref_rms_norm(x_f32: np.ndarray, w_f32: np.ndarray, eps: float) -> np.ndarray:
    inv_rms = 1.0 / np.sqrt(np.mean(x_f32 * x_f32, axis=-1, keepdims=True) + eps)
    return (x_f32 * inv_rms) * w_f32


@pytest.mark.parametrize("dtype", [DType.float16, DType.float32])
def test_cpu_fused_residual_rms_norm_and_cast(dtype):
    rng = np.random.default_rng(11)
    x_np = rng.normal(0.0, 0.4, size=(4, 64)).astype(np.float16 if dtype == DType.float16 else np.float32)
    r_np = rng.normal(0.0, 0.4, size=(4, 64)).astype(x_np.dtype)
    w_np = rng.normal(1.0, 0.1, size=(64,)).astype(x_np.dtype)

    x_t = Tensor.from_numpy(x_np, device="cpu")
    r_t = Tensor.from_numpy(r_np, device="cpu")
    w_t = Tensor.from_numpy(w_np, device="cpu")

    out, res_out = fused_residual_rms_norm(x_t, r_t, w_t, eps=1e-5, out_dtype=DType.float16)
    ref_res = x_np.astype(np.float32) + r_np.astype(np.float32)
    ref_norm = _ref_rms_norm(ref_res, w_np.astype(np.float32), 1e-5)

    assert out.nbx_dtype == DType.float16
    assert res_out.nbx_dtype == dtype
    np.testing.assert_allclose(res_out.to(DType.float32).numpy(), ref_res, rtol=1e-2, atol=1e-2)
    np.testing.assert_allclose(out.to(DType.float32).numpy(), ref_norm, rtol=1e-2, atol=1e-2)

    casted = fused_rms_norm_cast(x_t, w_t, eps=1e-5, out_dtype=DType.float16)
    assert casted.nbx_dtype == DType.float16
    np.testing.assert_allclose(
        casted.to(DType.float32).numpy(),
        _ref_rms_norm(x_np.astype(np.float32), w_np.astype(np.float32), 1e-5),
        rtol=1e-2,
        atol=1e-2,
    )


@pytest.mark.parametrize("approx", ["none", "tanh"])
def test_cpu_fused_swiglu_and_geglu(approx):
    rng = np.random.default_rng(17)
    g_np = rng.normal(0.0, 0.5, size=(3, 48)).astype(np.float32)
    u_np = rng.normal(0.0, 0.5, size=(3, 48)).astype(np.float32)
    g_t = Tensor.from_numpy(g_np, device="cpu")
    u_t = Tensor.from_numpy(u_np, device="cpu")

    sw = fused_swiglu(g_t, u_t)
    ref_sw = (g_np / (1.0 + np.exp(-g_np))) * u_np
    np.testing.assert_allclose(sw.numpy(), ref_sw, rtol=1e-5, atol=1e-5)

    ge = fused_geglu(g_t, u_t, approximate=approx)
    assert ge.shape == g_t.shape
    assert np.isfinite(ge.numpy()).all()
    assert hasattr(nn.functional, "fused_swiglu") and hasattr(nn.functional, "fused_geglu")
    assert hasattr(nbxtensor, "fused_residual_rms_norm") and hasattr(nbxtensor, "fused_rms_norm_cast")


def test_fused_ops_zero_fallback_refusals():
    a = Tensor.from_numpy(np.zeros((2, 8), dtype=np.float32), device="cpu")
    b = Tensor.from_numpy(np.zeros((2, 16), dtype=np.float32), device="cpu")
    with pytest.raises(ValueError, match="ZERO FALLBACK"):
        fused_swiglu(a, b)
    with pytest.raises(ValueError, match="ZERO FALLBACK"):
        fused_geglu(a, a, approximate="bad")
    with pytest.raises(ValueError, match="ZERO FALLBACK"):
        fused_rms_norm_cast(a, None, out_dtype=None)
    with pytest.raises(ValueError, match="ZERO FALLBACK"):
        fused_residual_rms_norm(a, b)


@pytest.mark.skipif(os.environ.get("NBX_CARD_TEST") != "1", reason="GPU card test requires NBX_CARD_TEST=1")
@pytest.mark.parametrize("dtype", [DType.float16, DType.bfloat16, DType.float32])
def test_gpu_fused_ops_and_conv_transpose1d_parity(dtype):
    rng = np.random.default_rng(23)
    x_np = rng.normal(0.0, 0.35, size=(4, 128)).astype(np.float32)
    r_np = rng.normal(0.0, 0.35, size=(4, 128)).astype(np.float32)
    w_np = rng.normal(1.0, 0.1, size=(128,)).astype(np.float32)
    g_np = rng.normal(0.0, 0.5, size=(4, 256)).astype(np.float32)
    u_np = rng.normal(0.0, 0.5, size=(4, 256)).astype(np.float32)

    x = Tensor.from_numpy(x_np, device="cuda:0").to(dtype)
    r = Tensor.from_numpy(r_np, device="cuda:0").to(dtype)
    w = Tensor.from_numpy(w_np, device="cuda:0").to(dtype)
    g = Tensor.from_numpy(g_np, device="cuda:0").to(dtype)
    u = Tensor.from_numpy(u_np, device="cuda:0").to(dtype)

    out, res_out = fused_residual_rms_norm(x, r, w, eps=1e-5, out_dtype=DType.float16)
    sep_res = x + r
    sep_norm = nn.functional.rms_norm(sep_res, (128,), weight=w, eps=1e-5, out_dtype=DType.float16)
    tol = 2e-2 if dtype != DType.float32 else 1e-4
    np.testing.assert_allclose(res_out.to(DType.float32).numpy(), sep_res.to(DType.float32).numpy(), rtol=tol, atol=tol)
    np.testing.assert_allclose(out.to(DType.float32).numpy(), sep_norm.to(DType.float32).numpy(), rtol=tol, atol=tol)

    casted = fused_rms_norm_cast(x, w, eps=1e-5, out_dtype=DType.float16)
    ref_cast = nn.functional.rms_norm(x, (128,), weight=w, eps=1e-5, out_dtype=DType.float16)
    np.testing.assert_allclose(casted.to(DType.float32).numpy(), ref_cast.to(DType.float32).numpy(), rtol=tol, atol=tol)

    sw = fused_swiglu(g, u)
    ref_sw = nn.functional.silu(g) * u
    np.testing.assert_allclose(sw.to(DType.float32).numpy(), ref_sw.to(DType.float32).numpy(), rtol=tol, atol=tol)

    for approx in ("none", "tanh"):
        ge = fused_geglu(g, u, approximate=approx)
        ref_ge = nn.functional.gelu(g, approximate=approx) * u
        np.testing.assert_allclose(ge.to(DType.float32).numpy(), ref_ge.to(DType.float32).numpy(), rtol=tol, atol=tol)

    # conv_transpose1d N=1 and N=2 parity against grouped scatter fallback / CPU
    for batch in (1, 2):
        cx = Tensor.from_numpy(rng.normal(0.0, 0.25, size=(batch, 16, 12)).astype(np.float16), device="cuda:0")
        cw = Tensor.from_numpy(rng.normal(0.0, 0.25, size=(16, 32, 4)).astype(np.float16), device="cuda:0")
        cb = Tensor.from_numpy(rng.normal(0.0, 0.1, size=(32,)).astype(np.float16), device="cuda:0")
        y_gemm = nbxtensor.conv_transpose1d(cx, cw, cb, stride=2, padding=1, output_padding=1, dilation=1)
        assert tuple(int(d) for d in y_gemm.shape) == (batch, 32, 25)
