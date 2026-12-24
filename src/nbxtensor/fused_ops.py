"""Universal fused operations (`fused_residual_rms_norm`, `fused_swiglu`, `fused_geglu`)."""
from __future__ import annotations

from typing import Optional, Tuple

from nbxtensor.dtype.itemsize import canonical_name, kind
from nbxtensor.dtype.nbx_dtype import DType, parse_dtype
from nbxtensor.tensor import Tensor

__all__ = [
    "fused_residual_rms_norm",
    "fused_swiglu",
    "fused_geglu",
    "fused_adaln_modulate",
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
    # the launcher's own buckets and store flag: the key `launch_keys.residual_rms_norm_launches` forms
    fused_residual_rms_norm_kernel[grid](
        x_2d,
        r_2d,
        weight if has_weight else x_2d,
        out_2d,
        res_out_2d,
        batch_dim,
        feat_dim,
        _lk.bucket_of(_lk.RMS_NORM_ROWS, batch_dim),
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


def fused_adaln_modulate(x_normed: Tensor, scale: Tensor, shift: Tensor) -> Tensor:
    """Compute `x_normed * (1 + scale) + shift` (the adaLN modulation of a diffusion transformer block) in one kernel.

    `x_normed` is `[B, ..., C]`; `scale` and `shift` carry one row of `C` values per batch (`[B, C]`, `[B, 1, ..., C]`) or
    one row for all batches (`[C]`, `[1, C]`). The three may have different float dtypes: the result is bit for bit the
    chain `add(mul(x, add(scale, 1)), shift)` of the library's element-wise ops, each step rounded to its own dtype -
    `scale + 1` to scale's, the product to the promotion of x's and scale's, the sum to the promotion of the product's
    and shift's, which is the output's dtype (the element-wise ops' one rule, `dtype.promotion.binary_result`). It
    computes in fp32: float64 is taken only when all three are float64. A non-float input, a float64 mixed with
    another dtype or a shape that does not fit is refused by name."""
    _require_gpu_same_shape(x_normed, x_normed, "fused_adaln_modulate")      # three Tensors, none on the host
    _require_gpu_same_shape(scale, scale, "fused_adaln_modulate")
    _require_gpu_same_shape(shift, shift, "fused_adaln_modulate")
    if x_normed.ndim < 2:
        raise ValueError(f"ZERO FALLBACK: fused_adaln_modulate needs x_normed of shape [B, ..., C], got {tuple(x_normed.shape)}")
    dtypes = (x_normed.nbx_dtype, scale.nbx_dtype, shift.nbx_dtype)
    if any(kind(canonical_name(d)) != "float" for d in dtypes):
        raise ValueError(f"ZERO FALLBACK: fused_adaln_modulate needs a float dtype for x_normed, scale and shift, got "
                         f"{', '.join(d.name for d in dtypes)}")
    if DType.float64 in dtypes and len(set(dtypes)) > 1:
        raise ValueError(f"ZERO FALLBACK: fused_adaln_modulate computes in fp32: a float64 dtype mixed with another is "
                         f"refused, got {', '.join(d.name for d in dtypes)}")
    batch, feat = int(x_normed.shape[0]), int(x_normed.shape[-1])
    if tuple(scale.shape) != tuple(shift.shape):
        raise ValueError(f"ZERO FALLBACK: fused_adaln_modulate scale {tuple(scale.shape)} and shift {tuple(shift.shape)} differ")
    mod_shape = tuple(int(d) for d in scale.shape)
    if len(mod_shape) > x_normed.ndim:
        raise ValueError(f"ZERO FALLBACK: fused_adaln_modulate scale/shift {mod_shape} has more dims than x_normed {tuple(x_normed.shape)}")
    if mod_shape[-1:] != (feat,) or any(d != 1 for d in mod_shape[1:-1]):
        raise ValueError(f"ZERO FALLBACK: fused_adaln_modulate scale/shift {mod_shape} must be [B, C], [B, 1.., C] or [C] with C={feat}")
    if len(mod_shape) == 1 or mod_shape[0] == 1:
        mod_batch_stride = 0
    elif mod_shape[0] == batch:
        mod_batch_stride = feat
    else:
        raise ValueError(f"ZERO FALLBACK: fused_adaln_modulate scale/shift batch {mod_shape[0]} is neither 1 nor {batch}")
    if x_normed.device != scale.device or x_normed.device != shift.device:
        raise ValueError("ZERO FALLBACK: fused_adaln_modulate needs x_normed, scale and shift on one device")
    from nbxtensor.backend import launcher as _nbx_launcher
    from nbxtensor.backend.runtime import set_device
    from nbxtensor.tensor import empty_like as _empty_like
    from nbxtensor._impl.ops.elementwise_launch import ew_meta as _ew_meta
    from nbxtensor._impl.ops.elementwise_wrappers import _1d_grid
    from nbxtensor._impl.ops.fused_ops import fused_adaln_modulate_kernel
    from nbxtensor._impl.ops.norm_wrappers import _rms_weight_round_code
    from nbxtensor._impl.ops.wrappers import _wider_dtype

    x_c, s_c, h_c = x_normed.contiguous(), scale.contiguous(), shift.contiguous()
    # the chain's dtypes: `scale + 1` keeps scale's, the multiply and the add promote as the element-wise ops promote
    prod_dtype = _wider_dtype(x_c.nbx_dtype, s_c.nbx_dtype)
    out = _empty_like(x_c, dtype=_wider_dtype(prod_dtype, h_c.nbx_dtype))
    set_device(x_c)
    n = x_c.numel()
    if n == 0:
        return out
    _nbx_launcher.launch(fused_adaln_modulate_kernel, _1d_grid(n), x_c, s_c, h_c, out, n, feat, n // batch,
                         mod_batch_stride, **_ew_meta(n), PROD_ROUND=_rms_weight_round_code(prod_dtype),
                         enable_fp_fusion=False)   # the chain rounds each op: no fma
    return out
