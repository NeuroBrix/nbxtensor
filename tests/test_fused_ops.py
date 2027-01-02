"""CPU + GPU (`NBX_CARD_TEST=1`) tests for universal fused ops and conv_transpose1d GEMM."""
from __future__ import annotations

import math
import os
from types import SimpleNamespace
import numpy as np
import pytest

import nbxtensor
from nbxtensor import (
    DType,
    Tensor,
    fused_geglu,
    fused_residual_rms_norm,
    fused_swiglu,
)
from nbxtensor import nn


def test_fused_ops_zero_fallback_refusals():
    a = Tensor.from_numpy(np.zeros((2, 8), dtype=np.float32), device="cpu")
    b = Tensor.from_numpy(np.zeros((2, 16), dtype=np.float32), device="cpu")
    with pytest.raises(ValueError, match="ZERO FALLBACK"):
        fused_swiglu(a, b)
    with pytest.raises(ValueError, match="ZERO FALLBACK"):
        fused_geglu(a, a, approximate="bad")
    with pytest.raises(ValueError, match="ZERO FALLBACK"):
        fused_residual_rms_norm(a, b)
    # host tensors are refused by the one refusal of the library, which names them (no separate NumPy implementation)
    host = "computed on a device and got a tensor of the host"
    with pytest.raises(RuntimeError, match=host):
        fused_swiglu(a, a)
    with pytest.raises(RuntimeError, match=host):
        fused_geglu(a, a)
    with pytest.raises(RuntimeError, match=host):
        fused_residual_rms_norm(a, a)
    assert hasattr(nbxtensor, "fused_residual_rms_norm")


def test_conv_transpose1d_batched_col2im2d_arg_mapping(monkeypatch):
    pytest.importorskip("triton")
    import nbxtensor._impl.ops.conv_wrappers as cw
    from nbxtensor.backend import launcher as nbx_launcher

    captured = []
    monkeypatch.setattr(
        cw,
        "_ct2d_imports",
        lambda: (
            lambda x2d, w2d, _store_fp32: SimpleNamespace(shape=(x2d.shape[0], w2d.shape[1]), _device_idx=0, device="cpu"),
            "col2im1d",
            "col2im2d",
            lambda rows, n, meta: ((rows, 1), meta),
        ),
    )
    monkeypatch.setattr(cw, "_ew_meta", lambda _n: {"BLOCK_SIZE": 64})
    monkeypatch.setattr(cw, "set_device", lambda _t: None)
    monkeypatch.setattr(cw._rt, "_cached_device_idx", lambda: 0)
    monkeypatch.setattr(cw._nt, "empty", lambda shape, **_kw: SimpleNamespace(shape=shape))
    monkeypatch.setattr(nbx_launcher, "launch", lambda k, grid, *args, **kw: captured.append((k, grid, args, kw)))

    x = Tensor.from_numpy(np.zeros((2, 4, 8), dtype=np.float16), device="cpu")
    w = Tensor.from_numpy(np.zeros((4, 6, 3), dtype=np.float16), device="cpu")
    out = cw._conv_transpose1d_gemm(x, w, None, stride=2, padding=1, output_padding=1, dilation=1)
    assert out.shape == (2, 6, 16)
    assert len(captured) == 1
    k, grid, args, kw = captured[0]
    assert k == "col2im2d"
    assert grid == (12, 1)
    assert args[2] is None                               # no bias
    # args[3:16] = C_out, KH=1, KW=3, IH=1, IW=8, OW=16, hw_out=16, sh=1, sw=2, ph=0, pw=1, dh=1, dw=1
    assert args[3:16] == (6, 1, 3, 1, 8, 16, 16, 1, 2, 0, 1, 1, 1)
    assert kw["TAPS_H"] == 1 and kw["TAPS_W"] == 2


@pytest.mark.skipif(os.environ.get("NBX_CARD_TEST") != "1", reason="GPU card test requires NBX_CARD_TEST=1")
@pytest.mark.parametrize("dtype", [DType.float16, DType.bfloat16, DType.float32])
def test_gpu_fused_ops_and_conv_transpose1d_parity(dtype):
    rng = np.random.default_rng(23)
    x_np = rng.normal(0.0, 0.35, size=(4, 128)).astype(np.float32)
    r_np = rng.normal(0.0, 0.35, size=(4, 128)).astype(np.float32)
    w_np = rng.normal(1.0, 0.1, size=(128,)).astype(np.float32)
    g_np = rng.normal(0.0, 0.5, size=(4, 256)).astype(np.float32)
    u_np = rng.normal(0.0, 0.5, size=(4, 256)).astype(np.float32)

    x = Tensor.from_numpy(x_np, device=0).to(dtype)
    r = Tensor.from_numpy(r_np, device=0).to(dtype)
    w = Tensor.from_numpy(w_np, device=0).to(dtype)
    g = Tensor.from_numpy(g_np, device=0).to(dtype)
    u = Tensor.from_numpy(u_np, device=0).to(dtype)

    out, res_out = fused_residual_rms_norm(x, r, w, eps=1e-5, out_dtype=DType.float16)
    sep_res = x + r
    sep_norm = nn.functional.rms_norm(sep_res, (128,), weight=w, eps=1e-5, out_dtype=DType.float16)
    tol = 2e-2 if dtype != DType.float32 else 1e-4
    np.testing.assert_allclose(res_out.to(DType.float32).numpy(), sep_res.to(DType.float32).numpy(), rtol=tol, atol=tol)
    np.testing.assert_allclose(out.to(DType.float32).numpy(), sep_norm.to(DType.float32).numpy(), rtol=tol, atol=tol)

    sw = fused_swiglu(g, u)
    ref_sw = nn.functional.silu(g) * u
    np.testing.assert_allclose(sw.to(DType.float32).numpy(), ref_sw.to(DType.float32).numpy(), rtol=tol, atol=tol)

    for approx in ("none", "tanh"):
        ge = fused_geglu(g, u, approximate=approx)
        ref_ge = nn.functional.gelu(g, approximate=approx) * u
        np.testing.assert_allclose(ge.to(DType.float32).numpy(), ref_ge.to(DType.float32).numpy(), rtol=tol, atol=tol)

    for batch in (1, 2):
        cx = Tensor.from_numpy(rng.normal(0.0, 0.25, size=(batch, 16, 12)).astype(np.float16), device=0)
        cw = Tensor.from_numpy(rng.normal(0.0, 0.25, size=(16, 32, 4)).astype(np.float16), device=0)
        cb = Tensor.from_numpy(rng.normal(0.0, 0.1, size=(32,)).astype(np.float16), device=0)
        y_gemm = nbxtensor.conv_transpose1d(cx, cw, cb, stride=2, padding=1, output_padding=1, dilation=1)
        assert tuple(int(d) for d in y_gemm.shape) == (batch, 32, 25)


@pytest.mark.skipif(os.environ.get("NBX_CARD_TEST") != "1", reason="a device test: NBX_CARD_TEST=1")
def test_an_fp32_geglu_is_its_gate_to_two_steps():
    """`fused_geglu(gate, up, approximate="none")` in fp32 is up * gate * (1 + erf(gate / sqrt(2))) / 2 within two steps
    of its last place, beside the standard library's erf and erfc in float64, the left tail (where erf alone cancels)
    included."""
    rng = np.random.default_rng(5)
    gate = np.concatenate([rng.uniform(-9.0, 9.0, 60000), rng.normal(0.0, 1.0, 60000),
                           rng.choice([-1.0, 1.0], 8000) * 10.0 ** rng.uniform(-12.0, 0.0, 8000)]).astype(np.float32)
    gate = gate.reshape(1000, 128)
    up = rng.uniform(0.5, 2.0, gate.shape).astype(np.float32)
    half = np.array([0.5 * math.erfc(-g / math.sqrt(2.0)) for g in gate.ravel().tolist()]).reshape(gate.shape)
    want = gate.astype(np.float64) * half * up.astype(np.float64)
    got = fused_geglu(Tensor.from_numpy(gate, device=0), Tensor.from_numpy(up, device=0), approximate="none").numpy()
    steps = np.abs(got.astype(np.float64) - want) / np.spacing(np.abs(want).astype(np.float32)).astype(np.float64)
    at = np.unravel_index(int(steps.argmax()), steps.shape)
    assert steps.max() <= 2.0, (float(steps.max()), float(gate[at]), float(up[at]))
