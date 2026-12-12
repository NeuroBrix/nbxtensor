"""Native runtime weight quantization and non-autotuned Triton quantized linear/matmul kernels (zero torch)."""
from __future__ import annotations

import math
from typing import Tuple

import triton
import nbxtensor._impl.ops._launch_seam  # noqa: F401
import triton.language as tl
from nbxtensor._impl.kernel_identity import kernel_identity

from nbxtensor import tensor as _nt
from nbxtensor.dtype.nbx_dtype import DType, parse_dtype
from nbxtensor.tensor import Tensor
from nbxtensor.backend.device_facts import host_shares_memory_with_device as _host_shares_memory_with_device
from nbxtensor.backend.runtime import gpu_backend as _gpu_backend

# 32-bit FMA word-width (M * quant_bits <= 32) boundary measured on V100: dispatch Split-K GEMV
# when M * quant_bits <= 32 (int4: M <= 8, int8: M <= 4). Because M_BATCH executes per-row
# dequant/accumulate (cost grows linearly with M on wide N), cutover to Tensor-Core tl.dot
# happens at M * quant_bits > 32.
_GEMV_MAX_BITS_PER_M_STEP = 32
_QUANT_BITS_BY_MODE = {"int4": 4, "int8": 8}
_GEMV_MIN_K = 256             # Minimum reduction length where Split-K launch amortizes reduce kernel
_GEMV_SPLITK_LARGE_K = 1024   # K threshold to use 8-way Split-K instead of 4-way
_GEMV_SPLITK_LARGE = 8        # Split-K factor for K >= 1024
_GEMV_SPLITK_SMALL = 4        # Split-K factor for 256 <= K < 1024
_GEMV_BLOCK_N = 16            # Output columns per GEMV CTA for high SM occupancy on decode
_GEMV_BLOCK_K_INT8 = 128      # Coalesced 128-byte int8 load width per GEMV iteration
_GEMV_REDUCE_BLOCK_N = 128    # Output columns per Split-K fp32 reduction CTA
_UNIFIED_MEMORY_CACHE: dict[tuple[str, int, object], bool] = {}


def _host_shares_memory(backend: str, device_idx: int) -> bool:
    """Return cached `host_shares_memory_with_device()` for `(backend, device_idx)`."""
    reader = _host_shares_memory_with_device
    key = (backend, device_idx, reader)
    cached = _UNIFIED_MEMORY_CACHE.get(key)
    if cached is None:
        cached = bool(reader())
        _UNIFIED_MEMORY_CACHE[key] = cached
    return cached


@kernel_identity("weight_quant_fwht_block")
@triton.jit
def _fwht_block_kernel(
    x_ptr,
    out_ptr,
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
    """Fixed-config int8 weight-only matmul `A[M, K] @ W[N, K].T` in `a_ptr` dtype with fp32 accumulator."""
    pid_m = tl.program_id(0).to(tl.int64)
    pid_n = tl.program_id(1).to(tl.int64)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    mm = offs_m < M
    mn = offs_n < N
    dot_ty = a_ptr.dtype.element_ty

    s = tl.load(s_ptr + offs_n * stride_sn, mask=mn, other=1.0).to(tl.float32)
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k0 in range(0, K, BLOCK_K):
        offs_k = k0 + tl.arange(0, BLOCK_K)
        mk = offs_k < K
        a = tl.load(a_ptr + offs_m[:, None] * stride_am + offs_k[None, :] * stride_ak,
                    mask=mm[:, None] & mk[None, :], other=0.0).to(dot_ty)
        wq = tl.load(w_ptr + offs_n[:, None] * stride_wn + offs_k[None, :] * stride_wk,
                     mask=mn[:, None] & mk[None, :], other=0).to(tl.float32)
        w = (wq * s[:, None]).to(dot_ty)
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
    """Fixed-config int4 weight-only matmul `A[M, K] @ W[N, K].T` in `a_ptr` dtype with `BLOCK_K == group_size`."""
    pid_m = tl.program_id(0).to(tl.int64)
    pid_n = tl.program_id(1).to(tl.int64)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    mm = offs_m < M
    mn = offs_n < N
    half_k: tl.constexpr = BLOCK_K // 2
    k_half_total = K // 2
    dot_ty = a_ptr.dtype.element_ty

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    n_groups = K // BLOCK_K
    for g_idx in range(0, n_groups):
        offs_k = g_idx * BLOCK_K + tl.arange(0, BLOCK_K)
        offs_h = g_idx * half_k + tl.arange(0, half_k)
        mk = offs_k < K
        mh = offs_h < k_half_total
        a = tl.load(a_ptr + offs_m[:, None] * stride_am + offs_k[None, :] * stride_ak,
                    mask=mm[:, None] & mk[None, :], other=0.0).to(dot_ty)
        s = tl.load(s_ptr + offs_n * stride_sn + g_idx * stride_sg, mask=mn, other=1.0).to(tl.float32)
        pk = tl.load(w_ptr + offs_n[:, None] * stride_wn + offs_h[None, :] * stride_wk,
                     mask=mn[:, None] & mh[None, :], other=0).to(tl.int32)
        w_lo = ((pk & 15) - 8).to(tl.float32) * s[:, None]
        w_hi = (((pk >> 4) & 15) - 8).to(tl.float32) * s[:, None]
        w = tl.reshape(tl.join(w_lo, w_hi), (BLOCK_N, BLOCK_K)).to(dot_ty)
        acc = tl.dot(a, tl.trans(w), acc)

    tl.store(c_ptr + offs_m[:, None] * stride_cm + offs_n[None, :] * stride_cn,
             acc.to(c_ptr.dtype.element_ty), mask=mm[:, None] & mn[None, :])


@kernel_identity("weight_quant_gemv_int8_splitk")
@triton.jit
def _quant_gemv_int8_splitk_kernel(
    a_ptr,
    w_ptr,
    s_ptr,
    partial_ptr,
    K,
    N,
    k_per_split,
    stride_am,
    stride_ak,
    stride_wn,
    stride_wk,
    stride_sn,
    stride_pk,
    stride_pm,
    stride_pn,
    M_BATCH: tl.constexpr,
    M_PAD: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    """Deterministic Split-K int8 GEMV tile kernel sharing weight loads across M_BATCH rows.

    Executes per-row dequant/accumulate in a static loop over ``M_BATCH`` (compute/reduction cost
    scales linearly with ``M`` on wide ``N``), so ``quantized_matmul_gpu`` restricts dispatch to
    ``M * quant_bits <= 32`` (``M <= 4`` for int8).
    """
    pid_n = tl.program_id(0).to(tl.int64)
    pid_k = tl.program_id(1).to(tl.int64)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    mn = offs_n < N
    offs_m = tl.arange(0, M_PAD)
    mm = offs_m < M_BATCH
    k_start = pid_k * k_per_split
    k_end = tl.minimum(k_start + k_per_split, K)

    s = tl.load(s_ptr + offs_n * stride_sn, mask=mn, other=1.0).to(tl.float32)
    acc = tl.zeros((M_PAD, BLOCK_N), dtype=tl.float32)
    for k0 in range(k_start, k_end, BLOCK_K):
        offs_k = k0 + tl.arange(0, BLOCK_K)
        mk = offs_k < K
        wq = tl.load(
            w_ptr + offs_n[:, None] * stride_wn + offs_k[None, :] * stride_wk,
            mask=mn[:, None] & mk[None, :],
            other=0,
        ).to(tl.float32)
        for m_idx in tl.static_range(0, M_BATCH):
            a_m = tl.load(
                a_ptr + m_idx * stride_am + offs_k * stride_ak,
                mask=mk,
                other=0.0,
            ).to(tl.float32)
            dot_m = tl.sum(wq * a_m[None, :], axis=1)
            acc = tl.where(offs_m[:, None] == m_idx, acc + dot_m[None, :], acc)

    acc = acc * s[None, :]
    tl.store(
        partial_ptr + pid_k * stride_pk + offs_m[:, None] * stride_pm + offs_n[None, :] * stride_pn,
        acc,
        mask=mm[:, None] & mn[None, :],
    )


@kernel_identity("weight_quant_gemv_int4_splitk")
@triton.jit
def _quant_gemv_int4_splitk_kernel(
    a_ptr,
    w_ptr,
    s_ptr,
    partial_ptr,
    K,
    N,
    k_per_split,
    stride_am,
    stride_ak,
    stride_wn,
    stride_wk,
    stride_sn,
    stride_sg,
    stride_pk,
    stride_pm,
    stride_pn,
    M_BATCH: tl.constexpr,
    M_PAD: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    """Deterministic Split-K int4 GEMV tile kernel sharing weight loads across M_BATCH rows.

    Executes per-row dequant/accumulate in a static loop over ``M_BATCH`` (compute/reduction cost
    scales linearly with ``M`` on wide ``N``), so ``quantized_matmul_gpu`` restricts dispatch to
    ``M * quant_bits <= 32`` (``M <= 8`` for int4).
    """
    pid_n = tl.program_id(0).to(tl.int64)
    pid_k = tl.program_id(1).to(tl.int64)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    mn = offs_n < N
    offs_m = tl.arange(0, M_PAD)
    mm = offs_m < M_BATCH
    half_k: tl.constexpr = BLOCK_K // 2
    k_half_total = K // 2
    k_start = pid_k * k_per_split
    k_end = tl.minimum(k_start + k_per_split, K)

    acc = tl.zeros((M_PAD, BLOCK_N), dtype=tl.float32)
    for k0 in range(k_start, k_end, BLOCK_K):
        g_idx = k0 // BLOCK_K
        offs_h = g_idx * half_k + tl.arange(0, half_k)
        offs_k_lo = k0 + tl.arange(0, half_k) * 2
        offs_k_hi = offs_k_lo + 1
        s = tl.load(s_ptr + offs_n * stride_sn + g_idx * stride_sg, mask=mn, other=1.0).to(tl.float32)
        pk = tl.load(
            w_ptr + offs_n[:, None] * stride_wn + offs_h[None, :] * stride_wk,
            mask=mn[:, None] & (offs_h[None, :] < k_half_total),
            other=0,
        ).to(tl.int32)
        w_lo = ((pk & 15) - 8).to(tl.float32)
        w_hi = (((pk >> 4) & 15) - 8).to(tl.float32)
        for m_idx in tl.static_range(0, M_BATCH):
            a_lo = tl.load(
                a_ptr + m_idx * stride_am + offs_k_lo * stride_ak,
                mask=(offs_k_lo < K),
                other=0.0,
            ).to(tl.float32)
            a_hi = tl.load(
                a_ptr + m_idx * stride_am + offs_k_hi * stride_ak,
                mask=(offs_k_hi < K),
                other=0.0,
            ).to(tl.float32)
            dot_g = tl.sum(w_lo * a_lo[None, :] + w_hi * a_hi[None, :], axis=1) * s
            acc = tl.where(offs_m[:, None] == m_idx, acc + dot_g[None, :], acc)

    tl.store(
        partial_ptr + pid_k * stride_pk + offs_m[:, None] * stride_pm + offs_n[None, :] * stride_pn,
        acc,
        mask=mm[:, None] & mn[None, :],
    )


@kernel_identity("weight_quant_splitk_reduce")
@triton.jit
def _splitk_reduce_kernel(
    partial_ptr,
    out_ptr,
    N,
    stride_pk,
    stride_pm,
    stride_pn,
    stride_om,
    stride_on,
    SPLIT_K: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    """Reduce deterministic Split-K fp32 partials to output dtype."""
    pid_n = tl.program_id(0).to(tl.int64)
    pid_m = tl.program_id(1).to(tl.int64)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    mn = offs_n < N
    acc = tl.zeros((BLOCK_N,), dtype=tl.float32)
    for k_idx in tl.static_range(SPLIT_K):
        acc += tl.load(
            partial_ptr + k_idx * stride_pk + pid_m * stride_pm + offs_n * stride_pn,
            mask=mn,
            other=0.0,
        )
    tl.store(
        out_ptr + pid_m * stride_om + offs_n * stride_on,
        acc.to(out_ptr.dtype.element_ty),
        mask=mn,
    )


def fwht_last_dim_gpu(x: Tensor, group_size: int = 64) -> Tensor:
    """Apply block-`group_size` FWHT on GPU along the last dimension of `x`."""
    from nbxtensor.backend.runtime import set_device
    if group_size <= 0 or (group_size & (group_size - 1)) != 0:
        raise ValueError(f"ZERO FALLBACK: FWHT group_size must be a positive power of 2, got {group_size}")
    if int(x.shape[-1]) % group_size != 0:
        raise ValueError(f"ZERO FALLBACK: last dim {x.shape[-1]} not divisible by group_size={group_size}")
    xc = x.contiguous()
    n_groups = int(xc.numel()) // group_size
    dev = f"{_gpu_backend()}:{xc._device_idx}"
    out = _nt.empty(tuple(int(d) for d in xc.shape), dtype=xc._dtype, device=dev)
    log2_g = int(math.log2(group_size))
    inv_sqrt_g = 1.0 / math.sqrt(float(group_size))
    set_device(xc)
    _fwht_block_kernel[(n_groups,)](
        xc, out, inv_sqrt_g,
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
    dev = f"{_gpu_backend()}:{data._device_idx}"
    out_n_k = _nt.empty((n_dim, k_dim), dtype=parse_dtype(out_dtype), device=dev)
    s_n, s_k = (int(data.stride(1)), int(data.stride(0))) if pretransposed else (int(data.stride(0)), int(data.stride(1)))
    set_device(data)
    if mode == "int8":
        block_k = 128
        grid_k = (k_dim + block_k - 1) // block_k
        _dequant_int8_kernel[(n_dim, grid_k)](
            data, scale, out_n_k, k_dim,
            s_n, s_k, int(scale.stride(0)),
            int(out_n_k.stride(0)), int(out_n_k.stride(1)),
            BLOCK_K=block_k, num_warps=4,
        )
    elif mode == "int4":
        sc_n, sc_g = (int(scale.stride(1)), int(scale.stride(0))) if pretransposed else (int(scale.stride(0)), int(scale.stride(1)))
        n_groups = k_dim // group_size
        _dequant_int4_kernel[(n_dim, n_groups)](
            data, scale, out_n_k, k_dim // 2,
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
    """Execute `a_2d @ W.T` on GPU using Split-K GEMV (`M * quant_bits <= 32, K >= 256`) or `tl.dot` matmul.

    Roofline dispatch: `32` is the 32-bit FMA word-width (`M * quant_bits <= 32`) boundary
    measured on discrete-VRAM GPUs (V100). While `M * quant_bits <= 32` (`int4`: `M <= 8`;
    `int8`: `M <= 4`), Split-K GEMV avoids `tl.dot` M-padding and shares weight loads across
    `M_BATCH` rows; because `M_BATCH` executes per-row dequant/accumulate (cost grows linearly
    with `M` on wide `N`), Tensor-Core `tl.dot` takes over above `32` (`int8` `M > 4`,
    `int4` `M > 8`). On unified-memory devices (`host_shares_memory_with_device()`, cached per
    `(backend, device_idx)`), `int4` Split-K was measured slower than `tl.dot` on one Apple
    GPU (`M4 Pro 2048x2048 fp16`: `0.59x-0.94x` vs `tl.dot`, compared to `2.38x-13.56x` on
    V100); `host_shares_memory_with_device()` is the hardware-property proxy chosen to route
    `int4` to `tl.dot` there while keeping `int8` Split-K (`M <= 4`) enabled on all GPUs.
    Note on batch invariance: Split-K accumulates in fp32 without fp16 rounding of `w*s`, while `tl.dot`
    uses the fixed-config Tensor-Core path, producing small numeric differences across the dispatch boundary.
    The temporary `(split_k, M, N)` fp32 `partial` buffer uses `nbxtensor` pooled allocation and is reused
    at fixed addresses under CUDA graph / FrozenPlan replay.
    """
    from nbxtensor.backend.runtime import set_device
    if a_2d._dtype not in (DType.float16, DType.bfloat16, DType.float32):
        raise ValueError(f"ZERO FALLBACK: quantized_matmul_gpu requires float16/bfloat16/float32 activation, got {a_2d._dtype}")
    m_dim, k_dim = int(a_2d.shape[0]), int(a_2d.shape[1])
    n_dim, w_k = int(orig_shape[0]), int(orig_shape[1])
    if k_dim != w_k:
        raise ValueError(f"ZERO FALLBACK: shape mismatch a={tuple(a_2d.shape)} vs weight orig_shape={orig_shape}")
    a_in = fwht_last_dim_gpu(a_2d, group_size=group_size) if hadamard else a_2d.contiguous()
    backend = _gpu_backend()
    dev_idx = int(a_in._device_idx)
    dev = f"{backend}:{dev_idx}"
    out = _nt.empty((m_dim, n_dim), dtype=a_in._dtype, device=dev)
    s_n, s_k = (int(data.stride(1)), int(data.stride(0))) if pretransposed else (int(data.stride(0)), int(data.stride(1)))
    set_device(a_in)
    quant_bits = _QUANT_BITS_BY_MODE.get(mode)
    if quant_bits is None:
        raise ValueError(f"ZERO FALLBACK: unsupported mode {mode!r} in quantized_matmul_gpu")
    use_splitk = m_dim >= 1 and m_dim * quant_bits <= _GEMV_MAX_BITS_PER_M_STEP and k_dim >= _GEMV_MIN_K
    if use_splitk and mode == "int4" and _host_shares_memory(backend, dev_idx):
        # Unified-memory proxy (`host_shares_memory_with_device()`, measured 0.59x-0.94x on
        # Apple M4 Pro 2048x2048 fp16 vs tl.dot): route int4 to tl.dot on unified memory.
        use_splitk = False
    if use_splitk:
        split_k = _GEMV_SPLITK_LARGE if k_dim >= _GEMV_SPLITK_LARGE_K else _GEMV_SPLITK_SMALL
        gemv_bn = _GEMV_BLOCK_N
        red_bn = _GEMV_REDUCE_BLOCK_N
        m_pad = 1 << (m_dim - 1).bit_length()
        partial = _nt.empty((split_k, m_dim, n_dim), dtype=DType.float32, device=dev)
        grid_gemv = ((n_dim + gemv_bn - 1) // gemv_bn, split_k)
        if mode == "int8":
            gemv_bk = _GEMV_BLOCK_K_INT8
            k_per_split = ((k_dim + split_k - 1) // split_k + gemv_bk - 1) // gemv_bk * gemv_bk
            _quant_gemv_int8_splitk_kernel[grid_gemv](
                a_in, data, scale, partial, k_dim, n_dim, k_per_split,
                int(a_in.stride(0)), int(a_in.stride(1)),
                s_n, s_k, int(scale.stride(0)),
                int(partial.stride(0)), int(partial.stride(1)), int(partial.stride(2)),
                M_BATCH=m_dim, M_PAD=m_pad, BLOCK_N=gemv_bn, BLOCK_K=gemv_bk, num_warps=4,
            )
        elif mode == "int4":
            gemv_bk = group_size
            k_per_split = ((k_dim + split_k - 1) // split_k + gemv_bk - 1) // gemv_bk * gemv_bk
            sc_n, sc_g = (int(scale.stride(1)), int(scale.stride(0))) if pretransposed else (int(scale.stride(0)), int(scale.stride(1)))
            _quant_gemv_int4_splitk_kernel[grid_gemv](
                a_in, data, scale, partial, k_dim, n_dim, k_per_split,
                int(a_in.stride(0)), int(a_in.stride(1)),
                s_n, s_k, sc_n, sc_g,
                int(partial.stride(0)), int(partial.stride(1)), int(partial.stride(2)),
                M_BATCH=m_dim, M_PAD=m_pad, BLOCK_N=gemv_bn, BLOCK_K=gemv_bk, num_warps=4,
            )
        grid_red = ((n_dim + red_bn - 1) // red_bn, m_dim)
        _splitk_reduce_kernel[grid_red](
            partial, out, n_dim,
            int(partial.stride(0)), int(partial.stride(1)), int(partial.stride(2)),
            int(out.stride(0)), int(out.stride(1)),
            SPLIT_K=split_k, BLOCK_N=red_bn, num_warps=4,
        )
        return out

    block_m, block_n = 32, 64
    grid = ((m_dim + block_m - 1) // block_m, (n_dim + block_n - 1) // block_n)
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
