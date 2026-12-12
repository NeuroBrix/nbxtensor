"""Universal fused operations (`fused_residual_rms_norm`, `fused_rms_norm_cast`, `fused_swiglu`, `fused_geglu`)."""
from __future__ import annotations

from typing import Optional, Tuple

from nbxtensor.dtype.nbx_dtype import DType, parse_dtype
from nbxtensor.tensor import Tensor

__all__ = [
    "fused_residual_rms_norm",
    "fused_swiglu",
    "fused_geglu",
]


def _require_gpu_same_shape(a: Tensor, b: Tensor, op_name: str) -> None:
    if not isinstance(a, Tensor) or not isinstance(b, Tensor):
        raise TypeError(f"ZERO FALLBACK: {op_name} expects Tensor inputs")
    if tuple(int(d) for d in a.shape) != tuple(int(d) for d in b.shape):
        raise ValueError(
            f"ZERO FALLBACK: {op_name} shape mismatch {tuple(int(d) for d in a.shape)} vs {tuple(int(d) for d in b.shape)}"
        )
    if str(getattr(a, "device", "")).startswith("cpu") or str(getattr(b, "device", "")).startswith("cpu"):
        raise RuntimeError(f"ZERO FALLBACK: {op_name} requires GPU tensors (CPU tensors are refused)")


def fused_residual_rms_norm(
    x: Tensor,
    residual: Tensor,
    weight: Optional[Tensor] = None,
    eps: float = 1e-6,
    *,
    out_dtype: Optional[DType] = None,
    weight_dtype: Optional[DType] = None,
) -> Tuple[Tensor, Tensor]:
    """Compute `(rms_norm(x + residual, weight, eps, out_dtype=out_dtype), x + residual)` in one GPU kernel."""
    _require_gpu_same_shape(x, residual, "fused_residual_rms_norm")
    if x.ndim < 1:
        raise ValueError("ZERO FALLBACK: fused_residual_rms_norm requires at least 1D input")
    feat_dim = int(x.shape[-1])
    if weight is not None:
        if tuple(int(d) for d in weight.shape) != (feat_dim,):
            raise ValueError(
                f"ZERO FALLBACK: fused_residual_rms_norm weight shape {tuple(int(d) for d in weight.shape)} != ({feat_dim},)"
            )
        if str(getattr(weight, "device", "")).startswith("cpu"):
            raise RuntimeError("ZERO FALLBACK: fused_residual_rms_norm weight requires a GPU tensor")

    target_out_dt = parse_dtype(out_dtype) if out_dtype is not None else parse_dtype(x.dtype)

    import triton
    from nbxtensor.backend.runtime import set_device
    from nbxtensor.tensor import empty as _empty
    from nbxtensor.tensor import _saturating_cast as _nbx_saturating_cast
    from nbxtensor._impl.ops import wrappers as _core
    from nbxtensor._impl.ops.fused_ops import fused_residual_rms_norm_kernel
    from nbxtensor._impl.ops.norm_wrappers import _rms_weight_round_code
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
    set_device(x_2d)
    fused_residual_rms_norm_kernel[grid](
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


def fused_swiglu(gate: Tensor, up: Tensor) -> Tensor:
    """Compute `silu(gate) * up` in one fused GPU kernel."""
    _require_gpu_same_shape(gate, up, "fused_swiglu")
    from nbxtensor.backend import launcher as _nbx_launcher
    from nbxtensor.backend.runtime import set_device
    from nbxtensor.tensor import empty_like as _empty_like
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
    """Compute `gelu(gate, approximate=approximate) * up` in one fused GPU kernel."""
    if approximate not in ("none", "tanh"):
        raise ValueError(f"ZERO FALLBACK: fused_geglu approximate must be 'none' or 'tanh', got {approximate!r}")
    _require_gpu_same_shape(gate, up, "fused_geglu")
    from nbxtensor.backend import launcher as _nbx_launcher
    from nbxtensor.backend.runtime import set_device
    from nbxtensor.tensor import empty_like as _empty_like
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
