"""rope_fused_wrapper validates its [B, H, S, D] + [1|B, (1,) S, D] layout before any copy.

What this test proves:
- Card-less:
  * Refuses [B, S, H, D] layout (e.g. chatterbox/MiniCPM-o [11, 47, 20, 64] with cos/sin [1, 47, 1, 64]),
    cos != sin, mismatched B/S/D between q/k or q/cos, 3D q or k, 2D/5D cos/sin, and 4D cos/sin with axis 1 != 1.
  * ValueError names all four received shapes and the expected layout.
  * Validation runs before any copy, cast, or transpose.
- On GPU (skipped with reason when no accelerator is present):
  * Accepts 4D [1|B, 1, S, D] and 3D [1|B, S, D] cos/sin, both cos batch 1 and B, and both MHA and GQA (H_kv < H_q).
  * Matches the unfused rotate_half chain bit for bit, and 3D cos/sin matches 4D cos/sin bit for bit.
"""
from __future__ import annotations

import numpy as np
import pytest

import nbxtensor.tensor as _nt
from nbxtensor._impl.ops import elementwise_wrappers as EW
from nbxtensor.dtype.nbx_dtype import DType
from nbxtensor.memory.allocator import DeviceAllocator
from nbxtensor.tensor import Tensor


def _cpu(shape, dtype=np.float16) -> Tensor:
    return Tensor.from_numpy(np.zeros(shape, dtype=dtype), device="cpu")


def _has_gpu() -> bool:
    try:
        return DeviceAllocator.device_count() > 0
    except Exception:
        return False


def _dev(arr: np.ndarray) -> Tensor:
    return Tensor.from_numpy(np.ascontiguousarray(arr)).to(device="cuda:0")


def _chain(x: Tensor, cos_4d: Tensor, sin_4d: Tensor) -> Tensor:
    h = x.shape[-1] // 2
    rot = _nt.cat([EW.neg(x.narrow(3, h, h)), x.narrow(3, 0, h)], 3)
    return EW.add(EW.mul(x, cos_4d), EW.mul(rot, sin_4d))


# ---------------------------------------------------------------------------
# Card-less refusal tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "label,q_shape,k_shape,cos_shape,sin_shape",
    [
        # [B, S, H, D] layout (chatterbox / MiniCPM-o shape that silently corrupted audio)
        ("bshd_chatterbox", (11, 47, 20, 64), (11, 47, 20, 64), (1, 47, 1, 64), (1, 47, 1, 64)),
        ("bshd_gqa", (2, 16, 8, 64), (2, 16, 2, 64), (2, 16, 1, 64), (2, 16, 1, 64)),
        # cos != sin
        ("cos_ne_sin_rank", (2, 4, 16, 64), (2, 4, 16, 64), (1, 1, 16, 64), (1, 16, 64)),
        ("cos_ne_sin_batch", (2, 4, 16, 64), (2, 4, 16, 64), (1, 1, 16, 64), (2, 1, 16, 64)),
        # S mismatch
        ("k_s_mismatch", (2, 4, 16, 64), (2, 4, 15, 64), (1, 1, 16, 64), (1, 1, 16, 64)),
        ("cos_s_mismatch_4d", (2, 4, 16, 64), (2, 4, 16, 64), (1, 1, 15, 64), (1, 1, 15, 64)),
        ("cos_s_mismatch_3d", (2, 4, 16, 64), (2, 4, 16, 64), (1, 15, 64), (1, 15, 64)),
        # D mismatch
        ("k_d_mismatch", (2, 4, 16, 64), (2, 4, 16, 32), (1, 1, 16, 64), (1, 1, 16, 64)),
        ("cos_d_mismatch_4d", (2, 4, 16, 64), (2, 4, 16, 64), (1, 1, 16, 32), (1, 1, 16, 32)),
        ("cos_d_mismatch_3d", (2, 4, 16, 64), (2, 4, 16, 64), (1, 16, 32), (1, 16, 32)),
        # B mismatch
        ("k_b_mismatch", (2, 4, 16, 64), (3, 4, 16, 64), (1, 1, 16, 64), (1, 1, 16, 64)),
        ("cos_b_mismatch", (2, 4, 16, 64), (2, 4, 16, 64), (3, 1, 16, 64), (3, 1, 16, 64)),
        ("cos_b_mismatch_3d", (2, 4, 16, 64), (2, 4, 16, 64), (3, 16, 64), (3, 16, 64)),
        # Wrong rank for q, k, or cos/sin
        ("q_3d", (1, 16, 64), (1, 4, 16, 64), (1, 1, 16, 64), (1, 1, 16, 64)),
        ("k_3d", (1, 4, 16, 64), (1, 16, 64), (1, 1, 16, 64), (1, 1, 16, 64)),
        ("qk_3d", (1, 16, 64), (1, 16, 64), (1, 16, 64), (1, 16, 64)),
        ("qk_5d", (1, 1, 4, 16, 64), (1, 1, 4, 16, 64), (1, 1, 16, 64), (1, 1, 16, 64)),
        ("cos_2d", (1, 4, 16, 64), (1, 4, 16, 64), (16, 64), (16, 64)),
        ("cos_5d", (1, 4, 16, 64), (1, 4, 16, 64), (1, 1, 1, 16, 64), (1, 1, 1, 16, 64)),
        # 4D cos/sin with non-unit head broadcast dim
        ("cos_axis1_ne_1", (1, 4, 16, 64), (1, 4, 16, 64), (1, 4, 16, 64), (1, 4, 16, 64)),
    ],
)
@pytest.mark.cardless
def test_rope_fused_wrapper_refuses_invalid_shapes_cardless(label, q_shape, k_shape, cos_shape, sin_shape):
    q = _cpu(q_shape)
    k = _cpu(k_shape)
    cos = _cpu(cos_shape)
    sin = _cpu(sin_shape)
    with pytest.raises(ValueError) as exc_info:
        EW.rope_fused_wrapper(q, k, cos, sin)
    msg = str(exc_info.value)
    assert "[B, H_q, S, D]" in msg, f"{label}: missing expected layout in {msg!r}"
    assert "[1|B, S, D]" in msg and "[1|B, 1, S, D]" in msg, f"{label}: missing expected cos/sin layout in {msg!r}"
    for tag, shape in (("q", q_shape), ("k", k_shape), ("cos", cos_shape), ("sin", sin_shape)):
        assert f"{tag}={shape}" in msg, f"{label}: missing {tag}={shape} in {msg!r}"


@pytest.mark.cardless
def test_rope_fused_wrapper_refuses_before_any_copy_cardless(monkeypatch):
    def _boom(*args, **kwargs):
        raise AssertionError("validation must run before any copy, cast, or transpose")

    monkeypatch.setattr(EW, "_widened_once_per_run", _boom)
    monkeypatch.setattr(Tensor, "contiguous", _boom)
    monkeypatch.setattr(Tensor, "to", _boom)
    monkeypatch.setattr(Tensor, "transpose", _boom)

    q = _cpu((11, 47, 20, 64), dtype=np.float32)
    k = _cpu((11, 47, 20, 64), dtype=np.float16)
    cos = _cpu((1, 47, 1, 64), dtype=np.float16)
    sin = _cpu((1, 47, 1, 64), dtype=np.float16)
    with pytest.raises(ValueError, match=r"q=\(11, 47, 20, 64\)"):
        EW.rope_fused_wrapper(q, k, cos, sin)


# ---------------------------------------------------------------------------
# GPU acceptance tests (4D/3D cos/sin, GQA/MHA, cos_b in {1, B})
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("cos_ndim", [4, 3])
@pytest.mark.parametrize("cos_b", [1, 2])
@pytest.mark.parametrize("n_qh,n_kh", [(4, 4), (8, 2)])
def test_rope_fused_wrapper_accepts_valid_layouts_on_gpu(cos_ndim, cos_b, n_qh, n_kh):
    if not _has_gpu():
        pytest.skip("no accelerator on this machine")
    B, S, D = 2, 19, 64
    rng = np.random.default_rng(100 + cos_ndim * 10 + cos_b * 3 + n_kh)
    q_np = (rng.standard_normal((B, n_qh, S, D)) * 0.5).astype(np.float16)
    k_np = (rng.standard_normal((B, n_kh, S, D)) * 0.5).astype(np.float16)
    ang_half = rng.uniform(-np.pi, np.pi, (cos_b, 1, S, D // 2)).astype(np.float32)
    ang = np.concatenate([ang_half, ang_half], axis=-1)
    cos_4d_np = np.cos(ang).astype(np.float16)
    sin_4d_np = np.sin(ang).astype(np.float16)

    q = _dev(q_np)
    k = _dev(k_np)
    cos_4d = _dev(cos_4d_np)
    sin_4d = _dev(sin_4d_np)
    cos = _dev(cos_4d_np[:, 0, :, :]) if cos_ndim == 3 else cos_4d
    sin = _dev(sin_4d_np[:, 0, :, :]) if cos_ndim == 3 else sin_4d

    got_q, got_k = EW.rope_fused_wrapper(q, k, cos, sin)
    want_q, want_k = _chain(q, cos_4d, sin_4d), _chain(k, cos_4d, sin_4d)
    assert tuple(got_q.shape) == (B, n_qh, S, D)
    assert tuple(got_k.shape) == (B, n_kh, S, D)
    assert got_q.nbx_dtype == DType.float16 and got_k.nbx_dtype == DType.float16
    assert np.array_equal(got_q.to("cpu").numpy(), want_q.to("cpu").numpy())
    assert np.array_equal(got_k.to("cpu").numpy(), want_k.to("cpu").numpy())

    if cos_ndim == 3:
        got_q4, got_k4 = EW.rope_fused_wrapper(q, k, cos_4d, sin_4d)
        assert np.array_equal(got_q.to("cpu").numpy(), got_q4.to("cpu").numpy())
        assert np.array_equal(got_k.to("cpu").numpy(), got_k4.to("cpu").numpy())
