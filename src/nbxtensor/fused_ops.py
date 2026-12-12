"""Universal fused operations (`fused_residual_rms_norm`, `fused_rms_norm_cast`, `fused_swiglu`, `fused_geglu`)."""
from __future__ import annotations

import math
from typing import Optional, Tuple

import numpy as np

from nbxtensor.dtype.nbx_dtype import DType, parse_dtype
from nbxtensor.tensor import Tensor

__all__ = [
    "fused_residual_rms_norm",
    "fused_rms_norm_cast",
    "fused_swiglu",
    "fused_geglu",
]

_NUMPY_DTYPES = {
    DType.float16: np.float16,
    DType.float32: np.float32,
}


def _is_cpu_tensor(t: Tensor) -> bool:
    return str(getattr(t, "device", "")).startswith("cpu")


def _to_numpy_dtype(dt: DType):
    if dt in _NUMPY_DTYPES:
        return _NUMPY_DTYPES[dt]
    return np.float32


def _store_numpy_like(arr_f32: np.ndarray, dt: DType, device: str) -> Tensor:
    if dt == DType.bfloat16:
        t_f32 = Tensor.from_numpy(arr_f32.astype(np.float32, copy=False), device=device)
        return t_f32.to(DType.bfloat16)
    return Tensor.from_numpy(arr_f32.astype(_to_numpy_dtype(dt), copy=False), device=device)


def _validate_same_shape_and_device(a: Tensor, b: Tensor, op_name: str) -> None:
    if not isinstance(a, Tensor) or not isinstance(b, Tensor):
        raise TypeError(f"ZERO FALLBACK: {op_name} expects Tensor inputs")
    if tuple(int(d) for d in a.shape) != tuple(int(d) for d in b.shape):
        raise ValueError(
            f"ZERO FALLBACK: {op_name} shape mismatch {tuple(int(d) for d in a.shape)} vs {tuple(int(d) for d in b.shape)}"
        )
    if _is_cpu_tensor(a) != _is_cpu_tensor(b):
        raise ValueError(f"ZERO FALLBACK: {op_name} inputs must reside on the same device family")


def fused_residual_rms_norm(
    x: Tensor,
    residual: Tensor,
    weight: Optional[Tensor] = None,
    eps: float = 1e-6,
    *,
    out_dtype: Optional[DType] = None,
    weight_dtype: Optional[DType] = None,
) -> Tuple[Tensor, Tensor]:
    """Compute `(rms_norm(x + residual, weight, eps, out_dtype=out_dtype), x + residual)` in one pass."""
    _validate_same_shape_and_device(x, residual, "fused_residual_rms_norm")
    if x.ndim < 1:
        raise ValueError("ZERO FALLBACK: fused_residual_rms_norm requires at least 1D input")
    feat_dim = int(x.shape[-1])
    if weight is not None:
        if tuple(int(d) for d in weight.shape) != (feat_dim,):
            raise ValueError(
                f"ZERO FALLBACK: fused_residual_rms_norm weight shape {tuple(int(d) for d in weight.shape)} != ({feat_dim},)"
            )
        if _is_cpu_tensor(weight) != _is_cpu_tensor(x):
            raise ValueError("ZERO FALLBACK: fused_residual_rms_norm weight must reside on the same device family")

    target_out_dt = parse_dtype(out_dtype) if out_dtype is not None else parse_dtype(x.dtype)
    if _is_cpu_tensor(x):
        x_f32 = x.to(DType.float32).numpy()
        r_f32 = residual.to(DType.float32).numpy()
        summed = x_f32 + r_f32
        inv_rms = 1.0 / np.sqrt(np.mean(summed * summed, axis=-1, keepdims=True) + float(eps))
        normed = summed * inv_rms
        if weight is not None:
            w_f32 = weight.to(DType.float32).numpy()
            normed = normed * w_f32
        res_out = _store_numpy_like(summed, parse_dtype(residual.dtype), "cpu")
        out_t = _store_numpy_like(normed, target_out_dt, "cpu")
        return out_t, res_out

    import triton
    from nbxtensor.backend import launcher as _nbx_launcher
    from nbxtensor.tensor import empty as _empty
    from nbxtensor._impl.ops import wrappers as _core
    from nbxtensor._impl.ops.fused_ops import fused_residual_rms_norm_kernel
    from nbxtensor._impl.ops.norm_wrappers import _rms_weight_round_code
    from nbxtensor.tensor import _saturating_cast as _nbx_saturating_cast
    from nbxtensor.ops import launch_keys as _lk

    x = _core._ensure_cuda(x)
    residual = _core._ensure_cuda(residual)
    if weight is not None:
        weight = _core._ensure_cuda(weight)

    batch_dim = x.numel() // feat_dim
    x_2d = x.contiguous().view(batch_dim, feat_dim)
    r_2d = residual.contiguous().view(batch_dim, feat_dim)
    out_2d = _empty(x_2d.shape, dtype=target_out_dt, device=x_2d.device)
    res_out_2d = _empty(r_2d.shape, dtype=r_2d.nbx_dtype, device=r_2d.device)

    has_weight = weight is not None
    w_round = _rms_weight_round_code(weight_dtype if weight_dtype is not None else weight.nbx_dtype) if has_weight else 0
    grid = lambda META: (triton.cdiv(batch_dim, META["BLOCK_SIZE_BATCH"]),)
    _nbx_launcher.launch(
        fused_residual_rms_norm_kernel,
        grid,
        x_2d,
        r_2d,
        weight if has_weight else x_2d,
        out_2d,
        res_out_2d,
        batch_dim,
        feat_dim,
        _lk.bucket_of("M", batch_dim),
        _lk.softmax_feat_bucket(feat_dim),
        x_2d.stride(0),
        x_2d.stride(1),
        r_2d.stride(0),
        r_2d.stride(1),
        out_2d.stride(0),
        out_2d.stride(1),
        res_out_2d.stride(0),
        res_out_2d.stride(1),
        float(eps),
        scale_by_weight=has_weight,
        SATURATE_F16=_nbx_saturating_cast(DType.float32, target_out_dt),
        WEIGHT_ROUND=w_round,
    )
    return out_2d.view_as(x), res_out_2d.view_as(residual)


def fused_rms_norm_cast(
    x: Tensor,
    weight: Optional[Tensor] = None,
    eps: float = 1e-6,
    *,
    out_dtype: DType,
    weight_dtype: Optional[DType] = None,
) -> Tensor:
    """Compute `rms_norm(x, weight, eps)` and store directly into `out_dtype` without a cast copy."""
    if out_dtype is None:
        raise ValueError("ZERO FALLBACK: fused_rms_norm_cast requires an explicit out_dtype")
    if not isinstance(x, Tensor) or x.ndim < 1:
        raise ValueError("ZERO FALLBACK: fused_rms_norm_cast requires at least 1D Tensor input")
    target_out_dt = parse_dtype(out_dtype)
    if _is_cpu_tensor(x):
        x_f32 = x.to(DType.float32).numpy()
        inv_rms = 1.0 / np.sqrt(np.mean(x_f32 * x_f32, axis=-1, keepdims=True) + float(eps))
        normed = x_f32 * inv_rms
        if weight is not None:
            normed = normed * weight.to(DType.float32).numpy()
        return _store_numpy_like(normed, target_out_dt, "cpu")

    from nbxtensor._impl.ops.norm_wrappers import rms_norm as _rms_norm_impl
    return _rms_norm_impl(x, weight, eps=float(eps), out_dtype=target_out_dt, weight_dtype=weight_dtype)


def fused_swiglu(gate: Tensor, up: Tensor) -> Tensor:
    """Compute `silu(gate) * up` in one fused pass."""
    _validate_same_shape_and_device(gate, up, "fused_swiglu")
    if _is_cpu_tensor(gate):
        g = gate.to(DType.float32).numpy()
        u = up.to(DType.float32).numpy()
        out = (g / (1.0 + np.exp(-g))) * u
        return _store_numpy_like(out, parse_dtype(gate.dtype), "cpu")

    from nbxtensor.backend import launcher as _nbx_launcher
    from nbxtensor.tensor import empty_like as _empty_like
    from nbxtensor.backend.runtime import set_device
    from nbxtensor._impl.ops.elementwise_launch import ew_meta as _ew_meta
    from nbxtensor._impl.ops.elementwise_wrappers import _1d_grid
    from nbxtensor._impl.ops.fused_ops import fused_swiglu_kernel

    g_c = gate.contiguous()
    u_c = up.contiguous()
    out = _empty_like(g_c)
    set_device(g_c)
    n = g_c.numel()
    _nbx_launcher.launch(fused_swiglu_kernel, _1d_grid(n), g_c, u_c, out, n, **_ew_meta(n))
    return out


def fused_geglu(gate: Tensor, up: Tensor, *, approximate: str = "none") -> Tensor:
    """Compute `gelu(gate, approximate=approximate) * up` in one fused pass."""
    _validate_same_shape_and_device(gate, up, "fused_geglu")
    if approximate not in ("none", "tanh"):
        raise ValueError(f"ZERO FALLBACK: fused_geglu approximate must be 'none' or 'tanh', got {approximate!r}")
    if _is_cpu_tensor(gate):
        g = gate.to(DType.float32).numpy()
        u = up.to(DType.float32).numpy()
        if approximate == "tanh":
            cdf = 0.5 * (1.0 + np.tanh(0.7978845608 * g * (1.0 + 0.044715 * g * g)))
        else:
            erf_vec = np.vectorize(math.erf, otypes=[np.float64])
            cdf = 0.5 * (1.0 + erf_vec(0.707106781 * g).astype(np.float32))
        return _store_numpy_like((cdf * g) * u, parse_dtype(gate.dtype), "cpu")

    from nbxtensor.backend import launcher as _nbx_launcher
    from nbxtensor.tensor import empty_like as _empty_like
    from nbxtensor.backend.runtime import set_device
    from nbxtensor._impl.ops.elementwise_launch import ew_meta as _ew_meta
    from nbxtensor._impl.ops.elementwise_wrappers import _1d_grid
    from nbxtensor._impl.ops.fused_ops import fused_geglu_kernel

    g_c = gate.contiguous()
    u_c = up.contiguous()
    out = _empty_like(g_c)
    set_device(g_c)
    n = g_c.numel()
    _nbx_launcher.launch(
        fused_geglu_kernel,
        _1d_grid(n),
        g_c,
        u_c,
        out,
        n,
        approximate=(approximate == "tanh"),
        **_ew_meta(n),
    )
    return out
