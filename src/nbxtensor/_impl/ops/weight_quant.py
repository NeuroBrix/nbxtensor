"""Native runtime weight quantization and non-autotuned Triton quantized linear/matmul kernels (zero torch)."""
from __future__ import annotations

import math
from typing import Optional, Tuple

import numpy as np
import triton
import nbxtensor._impl.ops._launch_seam  # noqa: F401
import triton.language as tl
from nbxtensor._impl.kernel_identity import kernel_identity

from nbxtensor.dtype.nbx_dtype import DType, parse_dtype
from nbxtensor import tensor as _nt
from nbxtensor.tensor import Tensor

VALID_WEIGHT_QUANT_MODES = ("none", "int8", "int4", "int4_hadamard")


def parse_weight_quant_mode(mode: Optional[str]) -> Tuple[str, bool]:
    """Validate and parse weight quantization mode into `(base_mode, hadamard)`."""
    if mode is None or str(mode).strip() == "":
        return "none", False
    norm = str(mode).strip().lower()
    if norm == "none":
        return "none", False
    if norm == "int8":
        return "int8", False
    if norm == "int4":
        return "int4", False
    if norm == "int4_hadamard":
        return "int4", True
    if norm in ("2-bit", "int2"):
        raise ValueError(f"ZERO FALLBACK: 2-bit/int2 weight quantization is not supported ({mode!r})")
    raise ValueError(f"ZERO FALLBACK: unsupported weight quant mode {mode!r}; expected one of {VALID_WEIGHT_QUANT_MODES}")


def fwht_last_dim_numpy(x: np.ndarray, group_size: int = 64) -> np.ndarray:
    """Apply orthonormal block-`group_size` Walsh-Hadamard transform via O(K log g) butterfly."""
    if group_size <= 0 or (group_size & (group_size - 1)) != 0:
        raise ValueError(f"ZERO FALLBACK: FWHT group_size must be a positive power of 2, got {group_size}")
    if x.shape[-1] % group_size != 0:
        raise ValueError(f"ZERO FALLBACK: last dim {x.shape[-1]} not divisible by FWHT group_size={group_size}")
    orig_shape = x.shape
    y = np.asarray(x, dtype=np.float32).reshape(*orig_shape[:-1], orig_shape[-1] // group_size, group_size).copy()
    h = 1
    while h < group_size:
        y = y.reshape(*y.shape[:-1], group_size // (2 * h), 2, h)
        a = y[..., 0, :]
        b = y[..., 1, :]
        y = np.stack([a + b, a - b], axis=-2).reshape(*orig_shape[:-1], orig_shape[-1] // group_size, group_size)
        h *= 2
    y *= 1.0 / math.sqrt(float(group_size))
    return y.reshape(orig_shape)


@kernel_identity("weight_quant_fwht_block")
@triton.jit
def _fwht_block_kernel(
    x_ptr,
    out_ptr,
    n_groups,
    inv_sqrt_g,
    GROUP_SIZE: tl.constexpr,
    LOG2_G: tl.constexpr,
):
    """Apply orthonormal block-`GROUP_SIZE` FWHT butterfly along the last dimension."""
    pid = tl.program_id(0).to(tl.int64)
    offs = pid * GROUP_SIZE + tl.arange(0, GROUP_SIZE)
    v = tl.load(x_ptr + offs).to(tl.float32)
    # Reshape to [1, GROUP_SIZE] so tl.permute/tl.split/tl.join run O(log g) butterfly stages
    v = tl.reshape(v, (1, GROUP_SIZE))
    for _ in tl.static_range(LOG2_G):
        v = tl.reshape(v, (1, 2, GROUP_SIZE // 2))
        v = tl.permute(v, (0, 2, 1))
        a, b = tl.split(v)
        v = tl.join(a + b, a - b)
        v = tl.reshape(v, (1, GROUP_SIZE))
    v = tl.reshape(v, (GROUP_SIZE,)) * inv_sqrt_g
    tl.store(out_ptr + offs, v.to(out_ptr.dtype.element_ty))


@kernel_identity("weight_quant_dequant_int8")
@triton.jit
def _dequant_int8_kernel(
    w_ptr,
    s_ptr,
    out_ptr,
    N,
    K,
    stride_wn,
    stride_wk,
    stride_sn,
    stride_on,
    stride_ok,
    BLOCK_K: tl.constexpr,
):
    """Dequantize `[N, K]` int8 weights with per-row scale `[N]`."""
    pid_n = tl.program_id(0).to(tl.int64)
    pid_k = tl.program_id(1).to(tl.int64)
    offs_k = pid_k * BLOCK_K + tl.arange(0, BLOCK_K)
    mk = offs_k < K
    s = tl.load(s_ptr + pid_n * stride_sn).to(tl.float32)
    q = tl.load(w_ptr + pid_n * stride_wn + offs_k * stride_wk, mask=mk, other=0).to(tl.float32)
    val = q * s
    tl.store(out_ptr + pid_n * stride_on + offs_k * stride_ok, val.to(out_ptr.dtype.element_ty), mask=mk)


@kernel_identity("weight_quant_dequant_int4")
@triton.jit
def _dequant_int4_kernel(
    w_ptr,
    s_ptr,
    out_ptr,
    N,
    K_HALF,
    stride_wn,
    stride_wk,
    stride_sn,
    stride_sg,
    stride_on,
    stride_ok,
    GROUP_SIZE: tl.constexpr,
):
    """Dequantize packed uint8 int4 weights `(q - 8) * scale` into `[N, K]`."""
    pid_n = tl.program_id(0).to(tl.int64)
    pid_g = tl.program_id(1).to(tl.int64)
    half_g: tl.constexpr = GROUP_SIZE // 2
    offs_h = pid_g * half_g + tl.arange(0, half_g)
    mh = offs_h < K_HALF
    s = tl.load(s_ptr + pid_n * stride_sn + pid_g * stride_sg).to(tl.float32)
    pk = tl.load(w_ptr + pid_n * stride_wn + offs_h * stride_wk, mask=mh, other=0).to(tl.int32)
    lo = ((pk & 15) - 8).to(tl.float32) * s
    hi = (((pk >> 4) & 15) - 8).to(tl.float32) * s
    tl.store(out_ptr + pid_n * stride_on + (offs_h * 2) * stride_ok, lo.to(out_ptr.dtype.element_ty), mask=mh)
    tl.store(out_ptr + pid_n * stride_on + (offs_h * 2 + 1) * stride_ok, hi.to(out_ptr.dtype.element_ty), mask=mh)


@kernel_identity("weight_quant_matmul_int8")
@triton.jit
def _quant_matmul_int8_kernel(
    a_ptr,
    w_ptr,
    s_ptr,
    c_ptr,
    M,
    N,
    K,
    stride_am,
    stride_ak,
    stride_wn,
    stride_wk,
    stride_sn,
    stride_cm,
    stride_cn,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    """Fixed-config int8 weight-only matmul `A[M, K] @ W[N, K].T` with fp32 accumulator."""
    pid_m = tl.program_id(0).to(tl.int64)
    pid_n = tl.program_id(1).to(tl.int64)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    mm = offs_m < M
    mn = offs_n < N

    s = tl.load(s_ptr + offs_n * stride_sn, mask=mn, other=1.0).to(tl.float32)
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k0 in range(0, K, BLOCK_K):
        offs_k = k0 + tl.arange(0, BLOCK_K)
        mk = offs_k < K
        a = tl.load(a_ptr + offs_m[:, None] * stride_am + offs_k[None, :] * stride_ak,
                    mask=mm[:, None] & mk[None, :], other=0.0).to(tl.float16)
        wq = tl.load(w_ptr + offs_n[:, None] * stride_wn + offs_k[None, :] * stride_wk,
                     mask=mn[:, None] & mk[None, :], other=0).to(tl.float32)
        w = (wq * s[:, None]).to(tl.float16)
        acc = tl.dot(a, tl.trans(w), acc)

    tl.store(c_ptr + offs_m[:, None] * stride_cm + offs_n[None, :] * stride_cn,
             acc.to(c_ptr.dtype.element_ty), mask=mm[:, None] & mn[None, :])


@kernel_identity("weight_quant_matmul_int4")
@triton.jit
def _quant_matmul_int4_kernel(
    a_ptr,
    w_ptr,
    s_ptr,
    c_ptr,
    M,
    N,
    K,
    stride_am,
    stride_ak,
    stride_wn,
    stride_wk,
    stride_sn,
    stride_sg,
    stride_cm,
    stride_cn,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    """Fixed-config int4 weight-only matmul `A[M, K] @ W[N, K].T` with `BLOCK_K == group_size`."""
    pid_m = tl.program_id(0).to(tl.int64)
    pid_n = tl.program_id(1).to(tl.int64)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    mm = offs_m < M
    mn = offs_n < N
    half_k: tl.constexpr = BLOCK_K // 2
    k_half_total = K // 2

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    n_groups = K // BLOCK_K
    for g_idx in range(0, n_groups):
        offs_k = g_idx * BLOCK_K + tl.arange(0, BLOCK_K)
        offs_h = g_idx * half_k + tl.arange(0, half_k)
        mk = offs_k < K
        mh = offs_h < k_half_total
        a = tl.load(a_ptr + offs_m[:, None] * stride_am + offs_k[None, :] * stride_ak,
                    mask=mm[:, None] & mk[None, :], other=0.0).to(tl.float16)
        s = tl.load(s_ptr + offs_n * stride_sn + g_idx * stride_sg, mask=mn, other=1.0).to(tl.float32)
        pk = tl.load(w_ptr + offs_n[:, None] * stride_wn + offs_h[None, :] * stride_wk,
                     mask=mn[:, None] & mh[None, :], other=0).to(tl.int32)
        w_lo = ((pk & 15) - 8).to(tl.float32) * s[:, None]
        w_hi = (((pk >> 4) & 15) - 8).to(tl.float32) * s[:, None]
        w = tl.reshape(tl.join(w_lo, w_hi), (BLOCK_N, BLOCK_K)).to(tl.float16)
        acc = tl.dot(a, tl.trans(w), acc)

    tl.store(c_ptr + offs_m[:, None] * stride_cm + offs_n[None, :] * stride_cn,
             acc.to(c_ptr.dtype.element_ty), mask=mm[:, None] & mn[None, :])


def fwht_last_dim_gpu(x: Tensor, group_size: int = 64) -> Tensor:
    """Apply block-`group_size` FWHT on GPU along the last dimension of `x`."""
    from nbxtensor.backend.runtime import set_device
    if group_size <= 0 or (group_size & (group_size - 1)) != 0:
        raise ValueError(f"ZERO FALLBACK: FWHT group_size must be a positive power of 2, got {group_size}")
    if int(x.shape[-1]) % group_size != 0:
        raise ValueError(f"ZERO FALLBACK: last dim {x.shape[-1]} not divisible by group_size={group_size}")
    xc = x.contiguous()
    n_groups = int(xc.numel()) // group_size
    dev = f"cuda:{xc._device_idx}"
    out = _nt.empty(tuple(int(d) for d in xc.shape), dtype=xc._dtype, device=dev)
    log2_g = int(math.log2(group_size))
    inv_sqrt_g = 1.0 / math.sqrt(float(group_size))
    set_device(xc)
    _fwht_block_kernel[(n_groups,)](
        xc, out, n_groups, inv_sqrt_g,
        GROUP_SIZE=group_size, LOG2_G=log2_g, num_warps=1,
    )
    return out


def dequantize_weight_gpu(
    data: Tensor,
    scale: Tensor,
    mode: str,
    orig_shape: Tuple[int, int],
    group_size: int,
    pretransposed: bool,
    out_dtype: DType,
) -> Tensor:
    """Dequantize device `QuantizedWeight` buffers into a 2D `Tensor` of `out_dtype`."""
    from nbxtensor.backend.runtime import set_device
    n_dim, k_dim = int(orig_shape[0]), int(orig_shape[1])
    dev = f"cuda:{data._device_idx}"
    out_n_k = _nt.empty((n_dim, k_dim), dtype=parse_dtype(out_dtype), device=dev)
    s_n, s_k = (int(data.stride(1)), int(data.stride(0))) if pretransposed else (int(data.stride(0)), int(data.stride(1)))
    set_device(data)
    if mode == "int8":
        block_k = 128
        grid_k = (k_dim + block_k - 1) // block_k
        _dequant_int8_kernel[(n_dim, grid_k)](
            data, scale, out_n_k, n_dim, k_dim,
            s_n, s_k, int(scale.stride(0)),
            int(out_n_k.stride(0)), int(out_n_k.stride(1)),
            BLOCK_K=block_k, num_warps=4,
        )
    elif mode == "int4":
        sc_n, sc_g = (int(scale.stride(1)), int(scale.stride(0))) if pretransposed else (int(scale.stride(0)), int(scale.stride(1)))
        n_groups = k_dim // group_size
        _dequant_int4_kernel[(n_dim, n_groups)](
            data, scale, out_n_k, n_dim, k_dim // 2,
            s_n, s_k, sc_n, sc_g,
            int(out_n_k.stride(0)), int(out_n_k.stride(1)),
            GROUP_SIZE=group_size, num_warps=2,
        )
    else:
        raise ValueError(f"ZERO FALLBACK: unsupported mode {mode!r} in dequantize_weight_gpu")
    return out_n_k.t().contiguous() if pretransposed else out_n_k


def quantized_matmul_gpu(
    a_2d: Tensor,
    data: Tensor,
    scale: Tensor,
    mode: str,
    orig_shape: Tuple[int, int],
    group_size: int,
    hadamard: bool,
    pretransposed: bool,
) -> Tensor:
    """Execute `a_2d @ W.T` on GPU using fixed-config quantized matmul Triton kernels."""
    from nbxtensor.backend.runtime import set_device
    m_dim, k_dim = int(a_2d.shape[0]), int(a_2d.shape[1])
    n_dim, w_k = int(orig_shape[0]), int(orig_shape[1])
    if k_dim != w_k:
        raise ValueError(f"ZERO FALLBACK: shape mismatch a={tuple(a_2d.shape)} vs weight orig_shape={orig_shape}")
    a_in = fwht_last_dim_gpu(a_2d, group_size=group_size) if hadamard else a_2d.contiguous()
    dev = f"cuda:{a_in._device_idx}"
    out = _nt.empty((m_dim, n_dim), dtype=a_in._dtype, device=dev)
    s_n, s_k = (int(data.stride(1)), int(data.stride(0))) if pretransposed else (int(data.stride(0)), int(data.stride(1)))
    block_m, block_n = 32, 64
    grid = ((m_dim + block_m - 1) // block_m, (n_dim + block_n - 1) // block_n)
    set_device(a_in)
    if mode == "int8":
        _quant_matmul_int8_kernel[grid](
            a_in, data, scale, out, m_dim, n_dim, k_dim,
            int(a_in.stride(0)), int(a_in.stride(1)),
            s_n, s_k, int(scale.stride(0)),
            int(out.stride(0)), int(out.stride(1)),
            BLOCK_M=block_m, BLOCK_N=block_n, BLOCK_K=64, num_warps=4,
        )
    elif mode == "int4":
        sc_n, sc_g = (int(scale.stride(1)), int(scale.stride(0))) if pretransposed else (int(scale.stride(0)), int(scale.stride(1)))
        _quant_matmul_int4_kernel[grid](
            a_in, data, scale, out, m_dim, n_dim, k_dim,
            int(a_in.stride(0)), int(a_in.stride(1)),
            s_n, s_k, sc_n, sc_g,
            int(out.stride(0)), int(out.stride(1)),
            BLOCK_M=block_m, BLOCK_N=block_n, BLOCK_K=group_size, num_warps=4,
        )
    else:
        raise ValueError(f"ZERO FALLBACK: unsupported mode {mode!r} in quantized_matmul_gpu")
    return out
