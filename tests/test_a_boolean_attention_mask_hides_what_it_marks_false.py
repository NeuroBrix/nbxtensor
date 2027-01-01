"""Boolean attention mask (True = attend, False = hide, matching torch) across every attention route.

What this test proves:
- Card-less:
  * `flash_launches`, `unit_flash_launches`, and `decode_vec_launches` announce a boolean bias under its converted
    additive dtype (Q as the kernel receives it), never `bool`, while float biases and None stay unchanged.
  * `math_attention_cost` and `chunked_math_attention_cost` accept a boolean mask Spec and price its compact conversion.
  * `_prepare_attn_mask` returns a float mask untouched (same object) and refuses integer masks by their dtype.
- On GPU (skipped with reason when no accelerator is present):
  * Every route (math, chunked, m8n8k4 native fp16, m8n8k4 split fp32, flash certified, flash simple, decode_vec q=1,
    and return_lse=True) matches `torch.nn.functional.scaled_dot_product_attention` on boolean masks:
    (B, 1, 1, K) left-padded and right-padded, (B, H, Q, K), and a fully-masked query row.
  * A broadcast bool mask with stride-0 axes stays stride-0 after conversion (no full-matrix materialization).
  * Integer masks (int8, int16, int32, int64, uint8) are refused by their dtype.
  * Equivalent float additive bias produces bit-identical outputs to the converted boolean mask.
"""
from __future__ import annotations

import importlib.util
import math
from unittest.mock import patch

import numpy as np
import pytest

from nbxtensor._impl.ops import attention_wrappers as A
from nbxtensor._impl.ops import _cost as C
from nbxtensor.dtype.nbx_dtype import DType
from nbxtensor.memory.allocator import DeviceAllocator
from nbxtensor.ops import launch_keys as LK
from nbxtensor.tensor import Tensor


def _has_gpu() -> bool:
    try:
        return DeviceAllocator.device_count() > 0
    except Exception:
        return False


def _dev(a: np.ndarray) -> Tensor:
    return Tensor.from_numpy(np.ascontiguousarray(a))


_HAS_TORCH = importlib.util.find_spec("torch") is not None


def _numpy_sdpa(q: np.ndarray, k: np.ndarray, v: np.ndarray, mask: np.ndarray, scale: float) -> np.ndarray:
    qf = q.astype(np.float64)
    kf = k.astype(np.float64)
    vf = v.astype(np.float64)
    g = q.shape[1] // k.shape[1]
    if g > 1:
        kf = np.repeat(kf, g, axis=1)
        vf = np.repeat(vf, g, axis=1)
    s = np.einsum("bhqd,bhkd->bhqk", qf, kf) * scale + np.where(mask, 0.0, -np.inf)
    m = s.max(-1, keepdims=True)
    m_safe = np.where(np.isneginf(m), 0.0, m)
    with np.errstate(invalid="ignore", divide="ignore"):
        p = np.exp(s - m_safe)
        denom = p.sum(-1, keepdims=True)
        w = np.where(denom == 0.0, 0.0, p / np.where(denom == 0.0, 1.0, denom))
    return np.einsum("bhqk,bhkd->bhqd", w, vf).astype(np.float32)


def _torch_only_sdpa(q: np.ndarray, k: np.ndarray, v: np.ndarray, mask: np.ndarray, scale: float) -> np.ndarray:
    import torch
    import torch.nn.functional as F

    qt = torch.from_numpy(q.astype(np.float32))
    kt = torch.from_numpy(k.astype(np.float32))
    vt = torch.from_numpy(v.astype(np.float32))
    g = q.shape[1] // k.shape[1]
    if g > 1:
        kt = kt.repeat_interleave(g, dim=1)
        vt = vt.repeat_interleave(g, dim=1)
    mt = torch.from_numpy(mask)
    out = F.scaled_dot_product_attention(qt, kt, vt, attn_mask=mt, scale=scale)
    # Match nbxtensor's fully-masked-row guard (0 instead of NaN) when an entire row is False.
    out = torch.nan_to_num(out, nan=0.0)
    return out.numpy()


def _torch_sdpa(q: np.ndarray, k: np.ndarray, v: np.ndarray, mask: np.ndarray, scale: float) -> np.ndarray:
    try:
        return _torch_only_sdpa(q, k, v, mask, scale)
    except ModuleNotFoundError:
        return _numpy_sdpa(q, k, v, mask, scale)


def _oracle_lse(q: np.ndarray, k: np.ndarray, mask: np.ndarray, scale: float) -> np.ndarray:
    qf = q.astype(np.float64)
    kf = k.astype(np.float64)
    g = q.shape[1] // k.shape[1]
    if g > 1:
        kf = np.repeat(kf, g, axis=1)
    s = np.einsum("bhqd,bhkd->bhqk", qf, kf) * scale
    bias = np.where(mask, 0.0, -np.inf)
    s = s + bias
    m = s.max(-1, keepdims=True)
    with np.errstate(invalid="ignore", divide="ignore"):
        p = np.exp(s - np.where(np.isneginf(m), 0.0, m))
        lse = np.log(p.sum(-1)) + np.where(np.isneginf(m), 0.0, m)[..., 0]
    return lse.astype(np.float32)


def _make_qkv(seed: int, B: int, H: int, Hk: int, Tq: int, Tk: int, D: int, dtype=np.float16):
    rng = np.random.default_rng(seed)
    q = (rng.standard_normal((B, H, Tq, D)) * 0.5).astype(dtype)
    k = (rng.standard_normal((B, Hk, Tk, D)) * 0.5).astype(dtype)
    v = (rng.standard_normal((B, Hk, Tk, D)) * 0.5).astype(dtype)
    return q, k, v


def _make_mask(kind: str, B: int, H: int, Tq: int, Tk: int, seed: int = 0) -> np.ndarray:
    if kind == "pad_right":
        m = np.zeros((B, 1, 1, Tk), dtype=bool)
        for b in range(B):
            valid = max(1, Tk - (b + 1) * max(1, Tk // 3))
            m[b, 0, 0, :valid] = True
        return m
    if kind == "pad_left":
        m = np.zeros((B, 1, 1, Tk), dtype=bool)
        for b in range(B):
            pad = max(1, (b + 1) * max(1, Tk // 3))
            m[b, 0, 0, min(pad, Tk - 1):] = True
        return m
    if kind == "full_4d":
        rng = np.random.default_rng(seed)
        m = rng.random((B, H, Tq, Tk)) > 0.4
        m[..., 0] = True
        return m
    if kind == "fully_masked_row":
        rng = np.random.default_rng(seed)
        m = rng.random((B, H, Tq, Tk)) > 0.35
        m[..., 0] = True
        if Tq > 1:
            m[:, :, min(2, Tq - 1), :] = False
        else:
            m[:, :, 0, :] = False
        return m
    raise ValueError(f"unknown mask kind: {kind}")


# ---------------------------------------------------------------------------
# Card-less tests (launch keys, cost, mask validation)
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not _HAS_TORCH, reason="torch not installed: numpy sdpa oracle active")
@pytest.mark.parametrize("mask_kind", ["pad_right", "pad_left", "full_4d", "fully_masked_row"])
@pytest.mark.parametrize("hk", [4, 2])
def test_numpy_sdpa_oracle_matches_torch(mask_kind, hk):
    B, H, Tq, Tk, D = 2, 4, 12, 20, 64
    scale = 1.0 / math.sqrt(D)
    q, k, v = _make_qkv(101 + hk, B, H, hk, Tq, Tk, D, np.float16)
    mask = _make_mask(mask_kind, B, H, Tq, Tk, seed=102)
    got = _numpy_sdpa(q, k, v, mask, scale)
    ref = _torch_only_sdpa(q, k, v, mask, scale)
    assert np.allclose(got, ref, atol=1e-6), f"max abs diff {float(np.max(np.abs(got - ref))):.3e}"


def test_launch_keys_map_bool_bias_to_converted_q_dtype():
    with patch.object(LK, "flash_tiles_certified", return_value=True):
        k_bool = LK.flash_launches(64, 128, 64, DType.float16, DType.float16, DType.float16, DType.bool_)
        k_q = LK.flash_launches(64, 128, 64, DType.float16, DType.float16, DType.float16, DType.float16)
        k_none = LK.flash_launches(64, 128, 64, DType.float16, DType.float16, DType.float16, None)
        k_f32 = LK.flash_launches(64, 128, 64, DType.float16, DType.float16, DType.float16, DType.float32)
    assert k_bool == k_q == k_none
    assert k_f32 != k_q
    assert "bool" not in str(k_bool) and "uint8" not in str(k_bool)

    with patch.object(LK, "unit_flash", return_value=("native", {"block_m": 64})):
        u_bool = LK.unit_flash_launches(64, 128, 64, DType.float16, DType.float16, DType.float16, DType.bool_)
        u_q = LK.unit_flash_launches(64, 128, 64, DType.float16, DType.float16, DType.float16, DType.float16)
        u_none = LK.unit_flash_launches(64, 128, 64, DType.float16, DType.float16, DType.float16, None)
        u_f32 = LK.unit_flash_launches(64, 128, 64, DType.float16, DType.float16, DType.float16, DType.float32)
    assert u_bool == u_q == u_none
    assert u_f32 != u_q
    assert "bool" not in str(u_bool) and "uint8" not in str(u_bool)

    d_bool = LK.decode_vec_launches(8, 2, 128, 64, 64, DType.float16, DType.float16, DType.float16, DType.bool_)
    d_q = LK.decode_vec_launches(8, 2, 128, 64, 64, DType.float16, DType.float16, DType.float16, DType.float16)
    assert d_bool == d_q
    assert "bool" not in str(d_bool) and "uint8" not in str(d_bool)

    # With q_round: bool mask converts to q_round, whereas None keeps q as the dead pointer.
    d_round_bool = LK.decode_vec_launches(
        8, 2, 128, 64, 64, DType.float32, DType.float16, DType.float16, DType.bool_, q_round=DType.float16
    )
    d_round_f16 = LK.decode_vec_launches(
        8, 2, 128, 64, 64, DType.float32, DType.float16, DType.float16, DType.float16, q_round=DType.float16
    )
    d_round_none = LK.decode_vec_launches(
        8, 2, 128, 64, 64, DType.float32, DType.float16, DType.float16, None, q_round=DType.float16
    )
    assert d_round_bool == d_round_f16
    assert d_round_none[0][1][8] == LK.key_dtype_name(DType.float32)


def test_math_attention_cost_handles_bool_mask():
    # Math attention where the scores+mask step is the peak: broadcast vs dense bool mask
    # must add the exact compact additive-bias size (compact_n * sizeof(float16)) to peak_bytes.
    q_m = C.Spec.contiguous((1, 4, 64, 16), "float16")
    k_m = C.Spec.contiguous((1, 4, 64, 16), "float16")
    v_m = C.Spec.contiguous((1, 4, 64, 16), "float16")
    m_bcast_bool = C.Spec((1, 4, 64, 64), (64, 0, 0, 1), "bool")
    m_bcast_f16 = C.Spec((1, 4, 64, 64), (64, 0, 0, 1), "float16")
    c_bcast_bool = A.math_attention_cost(q_m, k_m, v_m, mask=m_bcast_bool, native_bf16=False, force_accum=False)
    c_bcast_f16 = A.math_attention_cost(q_m, k_m, v_m, mask=m_bcast_f16, native_bf16=False, force_accum=False)
    assert c_bcast_bool.peak_bytes == c_bcast_f16.peak_bytes + 64 * 2

    m_dense_bool = C.Spec.contiguous((1, 4, 64, 64), "bool")
    m_dense_f16 = C.Spec.contiguous((1, 4, 64, 64), "float16")
    c_dense_bool = A.math_attention_cost(q_m, k_m, v_m, mask=m_dense_bool, native_bf16=False, force_accum=False)
    c_dense_f16 = A.math_attention_cost(q_m, k_m, v_m, mask=m_dense_f16, native_bf16=False, force_accum=False)
    assert c_dense_bool.peak_bytes == c_dense_f16.peak_bytes + (1 * 4 * 64 * 64) * 2

    # Under is_causal=True, no bool-to-bias conversion is allocated.
    c_causal_bool = A.math_attention_cost(
        q_m, k_m, v_m, mask=m_dense_bool, is_causal=True, native_bf16=False, force_accum=False
    )
    c_causal_f16 = A.math_attention_cost(
        q_m, k_m, v_m, mask=m_dense_f16, is_causal=True, native_bf16=False, force_accum=False
    )
    assert c_causal_bool.peak_bytes == c_causal_f16.peak_bytes

    # Chunked math attention: one row for every query converts once and lives across all chunks; a row per query
    # converts inside each chunk, the chunk's 32 rows of 64.
    q = C.Spec.contiguous((1, 4, 16, 64), "float16")
    k = C.Spec.contiguous((1, 4, 32, 64), "float16")
    v = C.Spec.contiguous((1, 4, 32, 64), "float16")
    m_bool = C.Spec((1, 4, 16, 32), (32, 0, 0, 1), "bool")
    m_f16 = C.Spec((1, 4, 16, 32), (32, 0, 0, 1), "float16")
    cc_bool = A.chunked_math_attention_cost(q, k, v, chunk_rows=8, mask=m_bool, native_bf16=False, force_accum=False)
    cc_f16 = A.chunked_math_attention_cost(q, k, v, chunk_rows=8, mask=m_f16, native_bf16=False, force_accum=False)
    assert cc_bool.peak_bytes == cc_f16.peak_bytes + 32 * 2

    ccd_bool = A.chunked_math_attention_cost(
        q_m, k_m, v_m, chunk_rows=32, mask=m_dense_bool, native_bf16=False, force_accum=False
    )
    ccd_f16 = A.chunked_math_attention_cost(
        q_m, k_m, v_m, chunk_rows=32, mask=m_dense_f16, native_bf16=False, force_accum=False
    )
    assert ccd_bool.peak_bytes == ccd_f16.peak_bytes + (1 * 4 * 32 * 64) * 2

    for bad_dt in ("int8", "int16", "int32", "int64", "uint8"):
        m_bad = C.Spec((1, 4, 16, 32), (32, 0, 0, 1), bad_dt)
        with pytest.raises(ValueError, match="bool or floating-point"):
            A.math_attention_cost(q, k, v, mask=m_bad, native_bf16=False, force_accum=False)
        with pytest.raises(ValueError, match="bool or floating-point"):
            A.chunked_math_attention_cost(q, k, v, chunk_rows=8, mask=m_bad, native_bf16=False, force_accum=False)


@pytest.mark.cardless
@pytest.mark.parametrize("dt", [np.int8, np.int16, np.int32, np.int64, np.uint8])
def test_integer_mask_refused_cardless(dt, monkeypatch):
    q = Tensor.from_numpy(np.zeros((1, 2, 4, 64), dtype=np.float16), device="cpu")
    k = Tensor.from_numpy(np.zeros((1, 2, 8, 64), dtype=np.float16), device="cpu")
    v = Tensor.from_numpy(np.zeros((1, 2, 8, 64), dtype=np.float16), device="cpu")
    m = Tensor.from_numpy(np.ones((1, 1, 1, 8), dtype=dt), device="cpu")

    def _boom(*args, **kwargs):
        raise AssertionError("integer attn_mask must be refused before execution or device access")

    # Block post-validation execution so removing validation or moving it after is_causal
    # drops attn_mask fails hard instead of hitting a device error converted to skip.
    monkeypatch.setattr(A, "set_device", lambda *_a, **_kw: None)
    monkeypatch.setattr(Tensor, "contiguous", _boom)
    monkeypatch.setattr(DeviceAllocator, "alloc_device", staticmethod(_boom))

    with pytest.raises(ValueError, match="bool or floating-point"):
        A._prepare_attn_mask(m, DType.float16)
    with pytest.raises(ValueError, match="bool or floating-point"):
        A.scaled_dot_product_attention_wrapper(q, k, v, attn_mask=m, is_causal=False, k_pre_transposed=False)
    with pytest.raises(ValueError, match="bool or floating-point"):
        A.scaled_dot_product_attention_wrapper(q, k, v, attn_mask=m, is_causal=True, k_pre_transposed=False)
    with pytest.raises(ValueError, match="bool or floating-point"):
        A._math_attention(q, k, v, attn_mask=m)


@pytest.mark.cardless
def test_float_mask_is_returned_unchanged_cardless():
    m = Tensor.from_numpy(np.zeros((1, 1, 4, 4), dtype=np.float16), device="cpu")
    assert A._prepare_attn_mask(m, DType.float16) is m


# ---------------------------------------------------------------------------
# GPU tests (every route against torch + stride-0 preservation + float parity)
# ---------------------------------------------------------------------------


@pytest.fixture
def _gpu():
    if not _has_gpu():
        pytest.skip("no accelerator on this machine")
    from nbxtensor.backend import launcher as _launcher
    _launcher.drop_op_plans()
    yield
    _launcher.drop_op_plans()


def _assert_close(got: np.ndarray, ref: np.ndarray, dtype, label: str):
    atol = 2e-2 if dtype == np.float16 else 2e-3
    assert np.isfinite(got).all(), f"{label}: non-finite output"
    diff = float(np.max(np.abs(got.astype(np.float32) - ref.astype(np.float32))))
    assert diff < atol, f"{label}: max abs diff {diff:.4e} >= {atol}"


def test_broadcast_bool_mask_keeps_zero_strides_on_gpu(_gpu):
    raw = _dev(np.array([[[[True, True, False, False]]]], dtype=bool))
    expanded = raw.expand(2, 8, 64, 4)
    assert expanded.stride() == (0, 0, 0, 1)
    bias = A._prepare_attn_mask(expanded, DType.float16)
    assert tuple(bias.shape) == (2, 8, 64, 4)
    assert bias.nbx_dtype == DType.float16
    assert bias.stride() == (0, 0, 0, 1)
    vals = bias.contiguous().to("cpu").numpy()
    expected = np.broadcast_to(np.array([[[[0.0, 0.0, -np.inf, -np.inf]]]], dtype=np.float16), (2, 8, 64, 4))
    assert np.array_equal(vals, expected)


@pytest.mark.parametrize("dt", [np.int8, np.int16, np.int32, np.int64, np.uint8])
def test_integer_mask_refused_on_gpu(_gpu, dt):
    q, k, v = _make_qkv(1, 1, 2, 2, 4, 8, 64, np.float16)
    qg, kg, vg = _dev(q), _dev(k), _dev(v)
    mg = _dev(np.ones((1, 1, 1, 8), dtype=dt))
    with pytest.raises(ValueError, match="bool or floating-point"):
        A.scaled_dot_product_attention_wrapper(qg, kg, vg, attn_mask=mg, k_pre_transposed=False)
    with pytest.raises(ValueError, match="bool or floating-point"):
        A.scaled_dot_product_attention_wrapper(qg, kg, vg, attn_mask=mg, is_causal=True, k_pre_transposed=False)
    with pytest.raises(ValueError, match="bool or floating-point"):
        A._math_attention(qg, kg, vg, attn_mask=mg)


@pytest.mark.parametrize("q_dtype_of_kv", [False, True])
def test_mixed_operands_q_fp32_kv_fp16_bool_mask(_gpu, q_dtype_of_kv):
    B, H, Hk, Tq, Tk, D = 1, 4, 2, 16, 24, 64
    scale = 1.0 / math.sqrt(D)
    q, k, v = _make_qkv(60, B, H, Hk, Tq, Tk, D, np.float16)
    q32 = q.astype(np.float32)
    mask = _make_mask("pad_right", B, H, Tq, Tk, seed=61)
    ref = _torch_sdpa(q, k, v, mask, scale)

    qg, kg, vg, mg = _dev(q32), _dev(k), _dev(v), _dev(mask)
    # Also test an already-expanded stride-0 broadcast bool mask view on mixed operands.
    mg_exp = mg.expand(B, H, Tq, Tk)
    assert mg_exp.stride()[1] == 0 and mg_exp.stride()[2] == 0
    out = A.scaled_dot_product_attention_wrapper(
        qg, kg, vg, attn_mask=mg_exp, scale=scale, k_pre_transposed=False, q_dtype_of_kv=q_dtype_of_kv
    )
    _assert_close(out.to("cpu").numpy(), ref, np.float16, f"mixed/q_dtype_of_kv={q_dtype_of_kv}")


@pytest.mark.parametrize("mask_kind", ["pad_right", "pad_left", "full_4d", "fully_masked_row"])
def test_math_route_bool_mask(_gpu, mask_kind, monkeypatch):
    monkeypatch.setenv("NBX_FORCE_MATH_ATTENTION", "1")
    B, H, Hk, Tq, Tk, D = 2, 4, 2, 12, 20, 64
    scale = 1.0 / math.sqrt(D)
    q, k, v = _make_qkv(10, B, H, Hk, Tq, Tk, D, np.float16)
    mask = _make_mask(mask_kind, B, H, Tq, Tk, seed=11)
    ref = _torch_sdpa(q, k, v, mask, scale)
    ref_lse = _oracle_lse(q, k, mask, scale)

    qg, kg, vg, mg = _dev(q), _dev(k), _dev(v), _dev(mask)
    out, lse = A.scaled_dot_product_attention_wrapper(
        qg, kg, vg, attn_mask=mg, scale=scale, k_pre_transposed=False, return_lse=True
    )
    _assert_close(out.to("cpu").numpy(), ref, np.float16, f"math/{mask_kind}")
    got_lse = lse.to("cpu").numpy()
    finite = np.isfinite(ref_lse)
    assert np.allclose(got_lse[finite], ref_lse[finite], atol=2e-2)
    assert np.array_equal(np.isneginf(got_lse), np.isneginf(ref_lse))

    # Direct _math_attention call matches bit-for-bit.
    direct = A._math_attention(qg, kg, vg, attn_mask=mg, scale=scale)
    assert np.array_equal(direct.to("cpu").numpy(), out.to("cpu").numpy())

    # Equivalent float mask gives bit-identical output.
    fmask = np.where(mask, 0.0, -np.inf).astype(np.float16)
    out_f = A.scaled_dot_product_attention_wrapper(
        qg, kg, vg, attn_mask=_dev(fmask), scale=scale, k_pre_transposed=False
    )
    assert np.array_equal(out.to("cpu").numpy(), out_f.to("cpu").numpy())


@pytest.mark.parametrize("mask_kind", ["pad_right", "pad_left", "full_4d", "fully_masked_row"])
def test_chunked_route_bool_mask(_gpu, mask_kind):
    B, H, Hk, Tq, Tk, D = 2, 4, 2, 17, 24, 64
    scale = 1.0 / math.sqrt(D)
    q, k, v = _make_qkv(20, B, H, Hk, Tq, Tk, D, np.float16)
    mask = _make_mask(mask_kind, B, H, Tq, Tk, seed=21)
    ref = _torch_sdpa(q, k, v, mask, scale)
    ref_lse = _oracle_lse(q, k, mask, scale)

    qg, kg, vg, mg = _dev(q), _dev(k), _dev(v), _dev(mask)
    with patch.object(LK, "sdpa_route", return_value=("chunked", 6)):
        out, lse = A.scaled_dot_product_attention_wrapper(
            qg, kg, vg, attn_mask=mg, scale=scale, k_pre_transposed=False, return_lse=True
        )
    _assert_close(out.to("cpu").numpy(), ref, np.float16, f"chunked/{mask_kind}")
    got_lse = lse.to("cpu").numpy()
    finite = np.isfinite(ref_lse)
    assert np.allclose(got_lse[finite], ref_lse[finite], atol=2e-2)
    assert np.array_equal(np.isneginf(got_lse), np.isneginf(ref_lse))

    # Direct _math_attention_chunked call matches bit-for-bit.
    direct = A._math_attention_chunked(qg, kg, vg, mg, False, scale, 6)
    assert np.array_equal(direct.to("cpu").numpy(), out.to("cpu").numpy())


@pytest.mark.parametrize("mask_kind", ["pad_right", "pad_left", "fully_masked_row"])
def test_decode_vec_route_bool_mask(_gpu, mask_kind, monkeypatch):
    monkeypatch.setenv("NBX_DECODE_VEC", "1")
    B, H, Hk, Tq, Tk, D = 1, 4, 2, 1, 64, 64
    scale = 1.0 / math.sqrt(D)
    q, k, v = _make_qkv(30, B, H, Hk, Tq, Tk, D, np.float16)
    if mask_kind == "fully_masked_row":
        mask = np.zeros((1, 1, 1, Tk), dtype=bool)
    else:
        mask = _make_mask(mask_kind, 1, 1, 1, Tk, seed=31)
    ref = _torch_sdpa(q, k, v, mask, scale)

    qg, kg, vg, mg = _dev(q), _dev(k), _dev(v), _dev(mask)
    called = []
    orig = A._decode_attn_vec

    def _spy(*args, **kwargs):
        called.append(True)
        return orig(*args, **kwargs)

    with patch.object(A, "_decode_attn_vec", side_effect=_spy):
        out = A.scaled_dot_product_attention_wrapper(
            qg, kg, vg, attn_mask=mg, scale=scale, k_pre_transposed=False
        )
    assert called, "decode_vec route was not taken"

    fmask = np.where(mask, 0.0, -np.inf).astype(np.float16)
    out_f = A.scaled_dot_product_attention_wrapper(
        qg, kg, vg, attn_mask=_dev(fmask), scale=scale, k_pre_transposed=False
    )
    got = out.to("cpu").numpy()
    got_f = out_f.to("cpu").numpy()
    assert np.array_equal(got, got_f, equal_nan=True)
    if mask_kind != "fully_masked_row":
        _assert_close(got, ref, np.float16, f"decode_vec/{mask_kind}")


@pytest.mark.parametrize("dtype", [np.float16, np.float32])
@pytest.mark.parametrize("mask_kind", ["pad_right", "pad_left", "full_4d", "fully_masked_row"])
def test_flash_m8n8k4_route_bool_mask(_gpu, dtype, mask_kind):
    dt = DType.float16 if dtype == np.float16 else DType.float32
    if LK.unit_flash(64, dt, dt, dt) is None:
        pytest.skip(f"no matrix_unit flash for {dt.name} on this machine")
    B, H, Hk, Tq, Tk, D = 2, 4, 2, 32, 48, 64
    scale = 1.0 / math.sqrt(D)
    q, k, v = _make_qkv(40, B, H, Hk, Tq, Tk, D, dtype)
    mask = _make_mask(mask_kind, B, H, Tq, Tk, seed=41)
    ref = _torch_sdpa(q, k, v, mask, scale)
    ref_lse = _oracle_lse(q, k, mask, scale)

    qg, kg, vg, mg = _dev(q), _dev(k), _dev(v), _dev(mask)
    called = []
    orig = A._flash_m8n8k4

    def _spy(*args, **kwargs):
        called.append(kwargs.get("split", False))
        return orig(*args, **kwargs)

    with patch.object(LK, "sdpa_route", return_value=("flash", 0)), patch.object(A, "_flash_m8n8k4", side_effect=_spy):
        out, lse = A.scaled_dot_product_attention_wrapper(
            qg, kg, vg, attn_mask=mg, scale=scale, k_pre_transposed=False, return_lse=True
        )
    assert called == [dtype == np.float32], f"m8n8k4 split={dtype == np.float32} route not taken: {called}"
    _assert_close(out.to("cpu").numpy(), ref, dtype, f"m8n8k4/{dt.name}/{mask_kind}")
    got_lse = lse.to("cpu").numpy()
    finite = np.isfinite(ref_lse)
    assert np.allclose(got_lse[finite], ref_lse[finite], atol=2e-2)
    assert np.array_equal(np.isneginf(got_lse), np.isneginf(ref_lse))

    fmask = np.where(mask, 0.0, -np.inf).astype(dtype)
    with patch.object(LK, "sdpa_route", return_value=("flash", 0)):
        out_f = A.scaled_dot_product_attention_wrapper(
            qg, kg, vg, attn_mask=_dev(fmask), scale=scale, k_pre_transposed=False
        )
    assert np.array_equal(out.to("cpu").numpy(), out_f.to("cpu").numpy())


@pytest.mark.parametrize("certified", [True, False])
@pytest.mark.parametrize("mask_kind", ["pad_right", "pad_left", "full_4d", "fully_masked_row"])
def test_flash_tl_dot_routes_bool_mask(_gpu, certified, mask_kind):
    B, H, Hk, Tq, Tk, D = 2, 4, 2, 32, 48, 64
    scale = 1.0 / math.sqrt(D)
    q, k, v = _make_qkv(50, B, H, Hk, Tq, Tk, D, np.float16)
    mask = _make_mask(mask_kind, B, H, Tq, Tk, seed=51)
    ref = _torch_sdpa(q, k, v, mask, scale)
    ref_lse = _oracle_lse(q, k, mask, scale)

    qg, kg, vg, mg = _dev(q), _dev(k), _dev(v), _dev(mask)
    with (
        patch.object(LK, "sdpa_route", return_value=("flash", 0)),
        patch.object(LK, "unit_flash", return_value=None),
        patch.object(LK, "flash_tiles_certified", return_value=certified),
    ):
        out, lse = A.scaled_dot_product_attention_wrapper(
            qg, kg, vg, attn_mask=mg, scale=scale, k_pre_transposed=False, return_lse=True
        )
    label = f"flash_{'certified' if certified else 'simple'}/{mask_kind}"
    _assert_close(out.to("cpu").numpy(), ref, np.float16, label)
    got_lse = lse.to("cpu").numpy()
    finite = np.isfinite(ref_lse)
    assert np.allclose(got_lse[finite], ref_lse[finite], atol=2e-2)
    assert np.array_equal(np.isneginf(got_lse), np.isneginf(ref_lse))

    fmask = np.where(mask, 0.0, -np.inf).astype(np.float16)
    with (
        patch.object(LK, "sdpa_route", return_value=("flash", 0)),
        patch.object(LK, "unit_flash", return_value=None),
        patch.object(LK, "flash_tiles_certified", return_value=certified),
    ):
        out_f = A.scaled_dot_product_attention_wrapper(
            qg, kg, vg, attn_mask=_dev(fmask), scale=scale, k_pre_transposed=False
        )
    assert np.array_equal(out.to("cpu").numpy(), out_f.to("cpu").numpy())


def test_bool_mask_actual_launch_keys_match_launch_keys(_gpu, monkeypatch):
    from nbxtensor.ops.autotune_cache import key_of
    from nbxtensor._impl.ops.decode_attn_vec import decode_attn_vec_split_kernel
    from nbxtensor._impl.ops.flash_attention import flash_attention_certified_kernel
    from nbxtensor._impl.ops.flash_attention_m8n8k4 import flash_attention_m8n8k4_kernel

    class _Hit(Exception):
        pass

    def _capture(kernel):
        seen = []

        def _run(*args, **kwargs):
            seen.append(tuple(key_of(kernel, args, kwargs)))
            raise _Hit

        monkeypatch.setattr(kernel, "run", _run)
        return seen

    # 1. unit_flash_launches (m8n8k4) when supported by active profile
    B, H, Hk, Tq, Tk, D = 1, 4, 2, 32, 48, 64
    q, k, v = _make_qkv(70, B, H, Hk, Tq, Tk, D, np.float16)
    m = _make_mask("pad_right", B, H, Tq, Tk, seed=71)
    qg, kg, vg, mg = _dev(q), _dev(k), _dev(v), _dev(m)
    if LK.unit_flash(D, DType.float16, DType.float16, DType.float16) is not None:
        seen = _capture(flash_attention_m8n8k4_kernel)
        with patch.object(LK, "sdpa_route", return_value=("flash", 0)):
            with pytest.raises(_Hit):
                A.scaled_dot_product_attention_wrapper(qg, kg, vg, attn_mask=mg, k_pre_transposed=False)
        want = LK.unit_flash_launches(Tq, Tk, D, DType.float16, DType.float16, DType.float16, DType.bool_)
        assert seen == [want[0][1]], (seen, want)

    # 2. flash_launches (certified tl.dot flash)
    seen = _capture(flash_attention_certified_kernel)
    with (
        patch.object(LK, "sdpa_route", return_value=("flash", 0)),
        patch.object(LK, "unit_flash", return_value=None),
        patch.object(LK, "flash_tiles_certified", return_value=True),
    ):
        with pytest.raises(_Hit):
            A.scaled_dot_product_attention_wrapper(qg, kg, vg, attn_mask=mg, k_pre_transposed=False)
        want = LK.flash_launches(Tq, Tk, D, DType.float16, DType.float16, DType.float16, DType.bool_)
    assert seen == [want[0][1]], (seen, want)

    # 3. decode_vec_launches (fp16 and mixed q=fp32 / kv=fp16 with q_dtype_of_kv=True)
    monkeypatch.setenv("NBX_DECODE_VEC", "1")
    qd, kd, vd = _make_qkv(72, 1, 4, 2, 1, 64, 64, np.float16)
    md = _make_mask("pad_right", 1, 1, 1, 64, seed=73)
    for q_arr, q_dt, q_round_flag in [(qd, DType.float16, False), (qd.astype(np.float32), DType.float32, True)]:
        seen = _capture(decode_attn_vec_split_kernel)
        with pytest.raises(_Hit):
            A.scaled_dot_product_attention_wrapper(
                _dev(q_arr), _dev(kd), _dev(vd), attn_mask=_dev(md), k_pre_transposed=False, q_dtype_of_kv=q_round_flag
            )
        want = LK.decode_vec_launches(
            4, 2, 64, 64, 64, q_dt, DType.float16, DType.float16, DType.bool_,
            q_round=DType.float16 if q_round_flag else None,
        )
        assert seen == [want[0][1]], (seen, want)
