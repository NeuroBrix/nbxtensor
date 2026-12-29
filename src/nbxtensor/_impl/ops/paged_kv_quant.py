"""Native quantized PagedKVCache Triton kernels and wrappers (`int8`, `int4_asymmetric` & `fp8` e4m3fn: its kernels
are in `paged_kv_fp8`, launched here with the int8 twins' signatures).

Every kernel in this module is launched with a fixed config (zero `@triton.autotune`, zero `torch`).
`int8` and `int4_asymmetric` use separate `@triton.jit` kernels so neither variant carries dead
pointer arguments (which would shift Metal `setBuffer` indices under dead-argument elimination).
"""
from __future__ import annotations

import numpy as np
import triton
import triton.language as tl

import nbxtensor._impl.ops._launch_seam  # noqa: F401
from nbxtensor import tensor as _nt
from nbxtensor._impl.kernel_identity import kernel_identity
from nbxtensor._impl.ops.decode_attn_vec import _round_q
from nbxtensor._impl.ops.fixed_order import col_dot_fixed_order, row_dot_fixed_order, row_sum_fixed_order
from nbxtensor._impl.ops.paged_decode_attn import (
    PAGED_DECODE_SPLIT_ALIGN,
    PAGED_DECODE_TILE_CANDIDATES,
    paged_decode_splits,
)
from nbxtensor._impl.ops.paged_kv_fp8 import (
    dequantize_fp8_numpy,
    quantize_fp8_numpy,
    paged_decode_attn_split_quant_fp8_kernel,
    paged_kv_append_quant_fp8_kernel,
    paged_kv_append_step_quant_fp8_kernel,
    paged_kv_gather_quant_fp8_kernel,
)
from nbxtensor.backend.launch_grid import axis_spans
from nbxtensor.backend.runtime import gpu_backend as _gpu_backend, set_device
from nbxtensor.dtype import DType, parse_dtype
from nbxtensor.tensor import Tensor

VALID_KV_QUANT_MODES = ("none", "int8", "int4_asymmetric", "fp8")
_FP8_NAMES = ("fp8", "fp8_e4m3", "fp8_e4m3fn", "float8_e4m3fn")      # the one float8 format the pool stores


def validate_kv_quant_mode(mode: str, k_head_dim: int = 0, v_head_dim: int = 0) -> str:
    """Validate `kv_quant` (any name of float8 e4m3fn is `fp8`), refusing `2-bit`/`int2`, other float8 formats, and odd
    head dims for `int4_asymmetric`."""
    norm = str(mode or "none").strip().lower()
    if norm in ("2-bit", "int2", "2bit"):
        raise ValueError("ZERO FALLBACK: 2-bit / int2 KV quantization is not supported")
    if norm in _FP8_NAMES:
        norm = "fp8"
    if norm not in VALID_KV_QUANT_MODES:
        raise ValueError(f"ZERO FALLBACK: unsupported kv_quant mode {mode!r}; expected {VALID_KV_QUANT_MODES}")
    if norm == "int4_asymmetric":
        if (k_head_dim and int(k_head_dim) % 2 != 0) or (v_head_dim and int(v_head_dim) % 2 != 0):
            raise ValueError(
                f"ZERO FALLBACK: int4_asymmetric requires even head_dim, got k={k_head_dim}, v={v_head_dim}"
            )
    return norm


@kernel_identity("paged_kv_quant.append")
@triton.jit
def paged_kv_append_quant_kernel(
    new_ptr,
    pool_ptr,
    scale_ptr,
    zp_ptr,
    slot_ptr,
    page_tokens,
    stride_nt, stride_nh,
    stride_pp, stride_ph, stride_ps,
    stride_sp, stride_sh, stride_ss,
    BLOCK_D: tl.constexpr,
    D: tl.constexpr,
):
    """Quantize `[N_tok, H_kv, D]` into packed `uint8` (`int4_asymmetric`) + `scale_ptr` + `zp_ptr`."""
    pid_t = tl.program_id(0).to(tl.int64)
    pid_h = tl.program_id(1).to(tl.int64)
    slot = tl.load(slot_ptr + pid_t).to(tl.int64)
    page = slot // page_tokens
    pos = slot % page_tokens
    offs_h = tl.arange(0, BLOCK_D)
    mask_h = offs_h < (D // 2)
    base_in = pid_t * stride_nt + pid_h * stride_nh
    x_lo = tl.load(new_ptr + base_in + offs_h * 2, mask=mask_h, other=0.0).to(tl.float32)
    x_hi = tl.load(new_ptr + base_in + offs_h * 2 + 1, mask=mask_h, other=0.0).to(tl.float32)
    # the range holds 0, or the zero point of a row of one sign leaves 0..15 and the row's far end is clipped
    x_min = tl.minimum(tl.minimum(tl.min(x_lo, 0), tl.min(x_hi, 0)), 0.0)
    x_max = tl.maximum(tl.maximum(tl.max(x_lo, 0), tl.max(x_hi, 0)), 0.0)
    scale = tl.maximum((x_max - x_min) / 15.0, 1e-8)
    zp = tl.minimum(tl.maximum(tl.floor((-x_min) / scale + 0.5), 0.0), 15.0)
    q_lo = tl.minimum(tl.maximum(tl.floor(x_lo / scale + zp + 0.5), 0.0), 15.0).to(tl.uint8)
    q_hi = tl.minimum(tl.maximum(tl.floor(x_hi / scale + zp + 0.5), 0.0), 15.0).to(tl.uint8)
    packed = q_lo | (q_hi << 4)
    tl.store(pool_ptr + page * stride_pp + pid_h * stride_ph + pos * stride_ps + offs_h, packed, mask=mask_h)
    s_off = page * stride_sp + pid_h * stride_sh + pos * stride_ss
    tl.store(scale_ptr + s_off, scale)
    tl.store(zp_ptr + s_off, zp)


@kernel_identity("paged_kv_quant.append_int8")
@triton.jit
def paged_kv_append_quant_int8_kernel(
    new_ptr,
    pool_ptr,
    scale_ptr,
    slot_ptr,
    page_tokens,
    stride_nt, stride_nh,
    stride_pp, stride_ph, stride_ps,
    stride_sp, stride_sh, stride_ss,
    BLOCK_D: tl.constexpr,
    D: tl.constexpr,
):
    """Quantize `[N_tok, H_kv, D]` into `int8` `pool_ptr` + `scale_ptr` (zero dead pointer args)."""
    pid_t = tl.program_id(0).to(tl.int64)
    pid_h = tl.program_id(1).to(tl.int64)
    slot = tl.load(slot_ptr + pid_t).to(tl.int64)
    page = slot // page_tokens
    pos = slot % page_tokens
    offs_h = tl.arange(0, BLOCK_D)
    m_lo = (offs_h * 2) < D
    m_hi = (offs_h * 2 + 1) < D
    base_in = pid_t * stride_nt + pid_h * stride_nh
    x_lo = tl.load(new_ptr + base_in + offs_h * 2, mask=m_lo, other=0.0).to(tl.float32)
    x_hi = tl.load(new_ptr + base_in + offs_h * 2 + 1, mask=m_hi, other=0.0).to(tl.float32)
    x_min = tl.minimum(tl.min(tl.where(m_lo, x_lo, 1e30), 0), tl.min(tl.where(m_hi, x_hi, 1e30), 0))
    x_max = tl.maximum(tl.max(tl.where(m_lo, x_lo, -1e30), 0), tl.max(tl.where(m_hi, x_hi, -1e30), 0))
    scale = tl.maximum(tl.maximum(x_max, -x_min) / 127.0, 1e-8)
    q_lo = tl.minimum(tl.maximum(tl.floor(x_lo / scale + 0.5), -127.0), 127.0).to(tl.int8)
    q_hi = tl.minimum(tl.maximum(tl.floor(x_hi / scale + 0.5), -127.0), 127.0).to(tl.int8)
    base_out = page * stride_pp + pid_h * stride_ph + pos * stride_ps
    tl.store(pool_ptr + base_out + offs_h * 2, q_lo, mask=m_lo)
    tl.store(pool_ptr + base_out + offs_h * 2 + 1, q_hi, mask=m_hi)
    tl.store(scale_ptr + page * stride_sp + pid_h * stride_sh + pos * stride_ss, scale)


@kernel_identity("paged_kv_quant.append_step")
@triton.jit
def paged_kv_append_step_quant_kernel(
    k_new_ptr, v_new_ptr,
    k_pool_ptr, k_scale_ptr, k_zp_ptr,
    v_pool_ptr, v_scale_ptr, v_zp_ptr,
    block_table_ptr,
    lens_ptr,
    page_tokens,
    stride_kb, stride_kh, stride_vb, stride_vh,
    stride_kp, stride_kph, stride_ks,
    stride_ksp, stride_ksh, stride_kss,
    stride_vp, stride_vph, stride_vs,
    stride_vsp, stride_vsh, stride_vss,
    stride_bt,
    BLOCK_D: tl.constexpr,
    D_K: tl.constexpr,
    D_V: tl.constexpr,
    NUM_KV_HEADS: tl.constexpr,
):
    """Quantize one decode step of K/V tokens into `int4_asymmetric` packed pools and advance `lens`."""
    pid_b = tl.program_id(0).to(tl.int64)
    pos = tl.load(lens_ptr + pid_b).to(tl.int64)
    page = tl.load(block_table_ptr + pid_b * stride_bt + pos // page_tokens).to(tl.int64)
    slot = pos % page_tokens
    offs = tl.arange(0, BLOCK_D)
    mk = offs < (D_K // 2)
    mv = offs < (D_V // 2)
    for h in range(0, NUM_KV_HEADS):
        k_lo = tl.load(k_new_ptr + pid_b * stride_kb + h * stride_kh + offs * 2, mask=mk, other=0.0).to(tl.float32)
        k_hi = tl.load(k_new_ptr + pid_b * stride_kb + h * stride_kh + offs * 2 + 1, mask=mk, other=0.0).to(tl.float32)
        # the ranges hold 0: see `paged_kv_append_quant_kernel`
        k_min = tl.minimum(tl.minimum(tl.min(k_lo, 0), tl.min(k_hi, 0)), 0.0)
        k_max = tl.maximum(tl.maximum(tl.max(k_lo, 0), tl.max(k_hi, 0)), 0.0)
        k_s = tl.maximum((k_max - k_min) / 15.0, 1e-8)
        k_zp = tl.minimum(tl.maximum(tl.floor((-k_min) / k_s + 0.5), 0.0), 15.0)
        kq_lo = tl.minimum(tl.maximum(tl.floor(k_lo / k_s + k_zp + 0.5), 0.0), 15.0).to(tl.uint8)
        kq_hi = tl.minimum(tl.maximum(tl.floor(k_hi / k_s + k_zp + 0.5), 0.0), 15.0).to(tl.uint8)
        tl.store(k_pool_ptr + page * stride_kp + h * stride_kph + slot * stride_ks + offs, kq_lo | (kq_hi << 4), mask=mk)
        ks_off = page * stride_ksp + h * stride_ksh + slot * stride_kss
        tl.store(k_scale_ptr + ks_off, k_s)
        tl.store(k_zp_ptr + ks_off, k_zp)

        v_lo = tl.load(v_new_ptr + pid_b * stride_vb + h * stride_vh + offs * 2, mask=mv, other=0.0).to(tl.float32)
        v_hi = tl.load(v_new_ptr + pid_b * stride_vb + h * stride_vh + offs * 2 + 1, mask=mv, other=0.0).to(tl.float32)
        v_min = tl.minimum(tl.minimum(tl.min(v_lo, 0), tl.min(v_hi, 0)), 0.0)
        v_max = tl.maximum(tl.maximum(tl.max(v_lo, 0), tl.max(v_hi, 0)), 0.0)
        v_s = tl.maximum((v_max - v_min) / 15.0, 1e-8)
        v_zp = tl.minimum(tl.maximum(tl.floor((-v_min) / v_s + 0.5), 0.0), 15.0)
        vq_lo = tl.minimum(tl.maximum(tl.floor(v_lo / v_s + v_zp + 0.5), 0.0), 15.0).to(tl.uint8)
        vq_hi = tl.minimum(tl.maximum(tl.floor(v_hi / v_s + v_zp + 0.5), 0.0), 15.0).to(tl.uint8)
        tl.store(v_pool_ptr + page * stride_vp + h * stride_vph + slot * stride_vs + offs, vq_lo | (vq_hi << 4), mask=mv)
        vs_off = page * stride_vsp + h * stride_vsh + slot * stride_vss
        tl.store(v_scale_ptr + vs_off, v_s)
        tl.store(v_zp_ptr + vs_off, v_zp)
    tl.store(lens_ptr + pid_b, (pos + 1).to(tl.int32))


@kernel_identity("paged_kv_quant.append_step_int8")
@triton.jit
def paged_kv_append_step_quant_int8_kernel(
    k_new_ptr, v_new_ptr,
    k_pool_ptr, k_scale_ptr,
    v_pool_ptr, v_scale_ptr,
    block_table_ptr,
    lens_ptr,
    page_tokens,
    stride_kb, stride_kh, stride_vb, stride_vh,
    stride_kp, stride_kph, stride_ks,
    stride_ksp, stride_ksh, stride_kss,
    stride_vp, stride_vph, stride_vs,
    stride_vsp, stride_vsh, stride_vss,
    stride_bt,
    BLOCK_D: tl.constexpr,
    D_K: tl.constexpr,
    D_V: tl.constexpr,
    NUM_KV_HEADS: tl.constexpr,
):
    """Quantize one decode step of K/V tokens into `int8` pools and advance `lens` (zero dead pointer args)."""
    pid_b = tl.program_id(0).to(tl.int64)
    pos = tl.load(lens_ptr + pid_b).to(tl.int64)
    page = tl.load(block_table_ptr + pid_b * stride_bt + pos // page_tokens).to(tl.int64)
    slot = pos % page_tokens
    offs = tl.arange(0, BLOCK_D)
    mk_lo, mk_hi = (offs * 2) < D_K, (offs * 2 + 1) < D_K
    mv_lo, mv_hi = (offs * 2) < D_V, (offs * 2 + 1) < D_V
    for h in range(0, NUM_KV_HEADS):
        k_lo = tl.load(k_new_ptr + pid_b * stride_kb + h * stride_kh + offs * 2, mask=mk_lo, other=0.0).to(tl.float32)
        k_hi = tl.load(k_new_ptr + pid_b * stride_kb + h * stride_kh + offs * 2 + 1, mask=mk_hi, other=0.0).to(tl.float32)
        k_min = tl.minimum(tl.min(tl.where(mk_lo, k_lo, 1e30), 0), tl.min(tl.where(mk_hi, k_hi, 1e30), 0))
        k_max = tl.maximum(tl.max(tl.where(mk_lo, k_lo, -1e30), 0), tl.max(tl.where(mk_hi, k_hi, -1e30), 0))
        k_s = tl.maximum(tl.maximum(k_max, -k_min) / 127.0, 1e-8)
        kq_lo = tl.minimum(tl.maximum(tl.floor(k_lo / k_s + 0.5), -127.0), 127.0).to(tl.int8)
        kq_hi = tl.minimum(tl.maximum(tl.floor(k_hi / k_s + 0.5), -127.0), 127.0).to(tl.int8)
        kp_base = page * stride_kp + h * stride_kph + slot * stride_ks
        tl.store(k_pool_ptr + kp_base + offs * 2, kq_lo, mask=mk_lo)
        tl.store(k_pool_ptr + kp_base + offs * 2 + 1, kq_hi, mask=mk_hi)
        tl.store(k_scale_ptr + page * stride_ksp + h * stride_ksh + slot * stride_kss, k_s)

        v_lo = tl.load(v_new_ptr + pid_b * stride_vb + h * stride_vh + offs * 2, mask=mv_lo, other=0.0).to(tl.float32)
        v_hi = tl.load(v_new_ptr + pid_b * stride_vb + h * stride_vh + offs * 2 + 1, mask=mv_hi, other=0.0).to(tl.float32)
        v_min = tl.minimum(tl.min(tl.where(mv_lo, v_lo, 1e30), 0), tl.min(tl.where(mv_hi, v_hi, 1e30), 0))
        v_max = tl.maximum(tl.max(tl.where(mv_lo, v_lo, -1e30), 0), tl.max(tl.where(mv_hi, v_hi, -1e30), 0))
        v_s = tl.maximum(tl.maximum(v_max, -v_min) / 127.0, 1e-8)
        vq_lo = tl.minimum(tl.maximum(tl.floor(v_lo / v_s + 0.5), -127.0), 127.0).to(tl.int8)
        vq_hi = tl.minimum(tl.maximum(tl.floor(v_hi / v_s + 0.5), -127.0), 127.0).to(tl.int8)
        vp_base = page * stride_vp + h * stride_vph + slot * stride_vs
        tl.store(v_pool_ptr + vp_base + offs * 2, vq_lo, mask=mv_lo)
        tl.store(v_pool_ptr + vp_base + offs * 2 + 1, vq_hi, mask=mv_hi)
        tl.store(v_scale_ptr + page * stride_vsp + h * stride_vsh + slot * stride_vss, v_s)
    tl.store(lens_ptr + pid_b, (pos + 1).to(tl.int32))


@kernel_identity("paged_kv_quant.split")
@triton.jit
def paged_decode_attn_split_quant_kernel(
    q_ptr,
    k_pool_ptr, k_scale_ptr, k_zp_ptr,
    v_pool_ptr, v_scale_ptr, v_zp_ptr,
    block_table_ptr,
    seq_lens_ptr,
    opart_ptr, mpart_ptr, lpart_ptr,
    n_seqs,
    page_tokens,
    sm_scale,
    H_Q,
    stride_qh,
    stride_kp, stride_kh, stride_ks,
    stride_ksp, stride_ksh, stride_kss,
    stride_vp, stride_vh, stride_vs,
    stride_vsp, stride_vsh, stride_vss,
    stride_bt,
    stride_oh, stride_os,
    stride_mh,
    GQA_GROUPS: tl.constexpr,
    BLOCK_D: tl.constexpr,
    D: tl.constexpr,
    D_V: tl.constexpr,
    SPLIT_ALIGN: tl.constexpr,
    Q_TO: tl.constexpr = None,
    Q_SATURATE: tl.constexpr = False,
    q_scale=1.0,
    HAS_Q_SCALE: tl.constexpr = False,
    WINDOW: tl.constexpr = 0,         # > 0: the row at position q reads the keys k > q - WINDOW only; 0: every key
):
    """Split-KV decode attention over `int4_asymmetric` pools (fixed config, no autotune)."""
    pid_q = tl.program_id(0).to(tl.int64)
    pid_s = tl.program_id(1).to(tl.int64)
    b = pid_q // H_Q
    h_kv = (pid_q % H_Q) // GQA_GROUPS

    T_b = tl.load(seq_lens_ptr + b).to(tl.int32)
    longest = tl.load(seq_lens_ptr).to(tl.int32)
    for i in range(1, n_seqs):
        longest = tl.maximum(longest, tl.load(seq_lens_ptr + i).to(tl.int32))
    longest = tl.maximum(longest, 1)
    n_split = tl.num_programs(1)
    seg_len = tl.cdiv(tl.cdiv(longest, n_split), SPLIT_ALIGN) * SPLIT_ALIGN
    seg_start = (pid_s * seg_len).to(tl.int32)
    seg_end = tl.minimum(seg_start + seg_len, T_b)
    if WINDOW > 0:                    # the tiles wholly before the window hold no key this row reads
        seg_start = tl.maximum(seg_start, tl.maximum(T_b - WINDOW, 0) // SPLIT_ALIGN * SPLIT_ALIGN)

    offs_h = tl.arange(0, BLOCK_D)
    mk = offs_h < (D // 2)
    mv = offs_h < (D_V // 2)
    q_lo = _round_q(tl.load(q_ptr + pid_q * stride_qh + offs_h * 2, mask=mk, other=0.0), Q_TO, Q_SATURATE).to(tl.float32)
    q_hi = _round_q(tl.load(q_ptr + pid_q * stride_qh + offs_h * 2 + 1, mask=mk, other=0.0), Q_TO, Q_SATURATE).to(tl.float32)
    if HAS_Q_SCALE:
        q_lo = q_lo * q_scale
        q_hi = q_hi * q_scale
    m_i = float("-inf")
    l_i = 0.0
    acc_lo = tl.zeros([BLOCK_D], dtype=tl.float32)
    acc_hi = tl.zeros([BLOCK_D], dtype=tl.float32)
    for n0 in range(seg_start, seg_end, SPLIT_ALIGN):
        page = tl.load(block_table_ptr + b * stride_bt + n0 // page_tokens).to(tl.int64)
        in_page = (n0 % page_tokens) + tl.arange(0, SPLIT_ALIGN)
        mask_n = (n0 + tl.arange(0, SPLIT_ALIGN)) < seg_end
        if WINDOW > 0:
            mask_n = mask_n & ((n0 + tl.arange(0, SPLIT_ALIGN)) >= T_b - WINDOW)

        ks_off = page * stride_ksp + h_kv * stride_ksh + in_page * stride_kss
        k_s = tl.load(k_scale_ptr + ks_off, mask=mask_n, other=1.0).to(tl.float32)
        k_zp = tl.load(k_zp_ptr + ks_off, mask=mask_n, other=0.0).to(tl.float32)
        k_pk = tl.load(k_pool_ptr + page * stride_kp + h_kv * stride_kh + in_page[:, None] * stride_ks + offs_h[None, :],
                       mask=mask_n[:, None] & mk[None, :], other=0).to(tl.int32)
        k_lo = ((k_pk & 15).to(tl.float32) - k_zp[:, None]) * k_s[:, None]
        k_hi = (((k_pk >> 4) & 15).to(tl.float32) - k_zp[:, None]) * k_s[:, None]
        s = (
            row_dot_fixed_order(tl.broadcast_to(q_lo[None, :], (SPLIT_ALIGN, BLOCK_D)), k_lo, SPLIT_ALIGN, BLOCK_D)
            + row_dot_fixed_order(tl.broadcast_to(q_hi[None, :], (SPLIT_ALIGN, BLOCK_D)), k_hi, SPLIT_ALIGN, BLOCK_D)
        ) * sm_scale
        s = tl.where(mask_n, s, float("-inf"))

        m_new = tl.maximum(m_i, tl.max(s, 0))
        m_safe = tl.where(m_new == float("-inf"), 0.0, m_new)
        corr = tl.exp(tl.where(m_i == float("-inf"), float("-inf"), m_i - m_safe))
        p = tl.exp(s - m_safe)
        p = tl.where(mask_n, p, 0.0)
        p_bcast = tl.broadcast_to(p[:, None], (SPLIT_ALIGN, BLOCK_D))

        vs_off = page * stride_vsp + h_kv * stride_vsh + in_page * stride_vss
        v_s = tl.load(v_scale_ptr + vs_off, mask=mask_n, other=1.0).to(tl.float32)
        v_zp = tl.load(v_zp_ptr + vs_off, mask=mask_n, other=0.0).to(tl.float32)
        v_pk = tl.load(v_pool_ptr + page * stride_vp + h_kv * stride_vh + in_page[:, None] * stride_vs + offs_h[None, :],
                       mask=mask_n[:, None] & mv[None, :], other=0).to(tl.int32)
        v_lo = ((v_pk & 15).to(tl.float32) - v_zp[:, None]) * v_s[:, None]
        v_hi = (((v_pk >> 4) & 15).to(tl.float32) - v_zp[:, None]) * v_s[:, None]
        acc_lo = tl.fma(acc_lo, corr, col_dot_fixed_order(p_bcast, v_lo, SPLIT_ALIGN, BLOCK_D))
        acc_hi = tl.fma(acc_hi, corr, col_dot_fixed_order(p_bcast, v_hi, SPLIT_ALIGN, BLOCK_D))
        l_i = tl.fma(l_i, corr, tl.sum(row_sum_fixed_order(tl.reshape(p, (1, SPLIT_ALIGN)), 1, SPLIT_ALIGN), 0))
        m_i = m_new

    tl.store(opart_ptr + pid_q * stride_oh + pid_s * stride_os + offs_h * 2, acc_lo, mask=mv)
    tl.store(opart_ptr + pid_q * stride_oh + pid_s * stride_os + offs_h * 2 + 1, acc_hi, mask=mv)
    tl.store(mpart_ptr + pid_q * stride_mh + pid_s, m_i)
    tl.store(lpart_ptr + pid_q * stride_mh + pid_s, l_i)


@kernel_identity("paged_kv_quant.split_int8")
@triton.jit
def paged_decode_attn_split_quant_int8_kernel(
    q_ptr,
    k_pool_ptr, k_scale_ptr,
    v_pool_ptr, v_scale_ptr,
    block_table_ptr,
    seq_lens_ptr,
    opart_ptr, mpart_ptr, lpart_ptr,
    n_seqs,
    page_tokens,
    sm_scale,
    H_Q,
    stride_qh,
    stride_kp, stride_kh, stride_ks,
    stride_ksp, stride_ksh, stride_kss,
    stride_vp, stride_vh, stride_vs,
    stride_vsp, stride_vsh, stride_vss,
    stride_bt,
    stride_oh, stride_os,
    stride_mh,
    GQA_GROUPS: tl.constexpr,
    BLOCK_D: tl.constexpr,
    D: tl.constexpr,
    D_V: tl.constexpr,
    SPLIT_ALIGN: tl.constexpr,
    Q_TO: tl.constexpr = None,
    Q_SATURATE: tl.constexpr = False,
    q_scale=1.0,
    HAS_Q_SCALE: tl.constexpr = False,
    WINDOW: tl.constexpr = 0,         # > 0: the row at position q reads the keys k > q - WINDOW only; 0: every key
):
    """Split-KV decode attention over `int8` pools (fixed config, zero dead pointer args)."""
    pid_q = tl.program_id(0).to(tl.int64)
    pid_s = tl.program_id(1).to(tl.int64)
    b = pid_q // H_Q
    h_kv = (pid_q % H_Q) // GQA_GROUPS

    T_b = tl.load(seq_lens_ptr + b).to(tl.int32)
    longest = tl.load(seq_lens_ptr).to(tl.int32)
    for i in range(1, n_seqs):
        longest = tl.maximum(longest, tl.load(seq_lens_ptr + i).to(tl.int32))
    longest = tl.maximum(longest, 1)
    n_split = tl.num_programs(1)
    seg_len = tl.cdiv(tl.cdiv(longest, n_split), SPLIT_ALIGN) * SPLIT_ALIGN
    seg_start = (pid_s * seg_len).to(tl.int32)
    seg_end = tl.minimum(seg_start + seg_len, T_b)
    if WINDOW > 0:                    # the tiles wholly before the window hold no key this row reads
        seg_start = tl.maximum(seg_start, tl.maximum(T_b - WINDOW, 0) // SPLIT_ALIGN * SPLIT_ALIGN)

    offs_h = tl.arange(0, BLOCK_D)
    mk_lo, mk_hi = (offs_h * 2) < D, (offs_h * 2 + 1) < D
    mv_lo, mv_hi = (offs_h * 2) < D_V, (offs_h * 2 + 1) < D_V
    q_lo = _round_q(tl.load(q_ptr + pid_q * stride_qh + offs_h * 2, mask=mk_lo, other=0.0), Q_TO, Q_SATURATE).to(tl.float32)
    q_hi = _round_q(tl.load(q_ptr + pid_q * stride_qh + offs_h * 2 + 1, mask=mk_hi, other=0.0), Q_TO, Q_SATURATE).to(tl.float32)
    if HAS_Q_SCALE:
        q_lo = q_lo * q_scale
        q_hi = q_hi * q_scale
    m_i = float("-inf")
    l_i = 0.0
    acc_lo = tl.zeros([BLOCK_D], dtype=tl.float32)
    acc_hi = tl.zeros([BLOCK_D], dtype=tl.float32)
    for n0 in range(seg_start, seg_end, SPLIT_ALIGN):
        page = tl.load(block_table_ptr + b * stride_bt + n0 // page_tokens).to(tl.int64)
        in_page = (n0 % page_tokens) + tl.arange(0, SPLIT_ALIGN)
        mask_n = (n0 + tl.arange(0, SPLIT_ALIGN)) < seg_end
        if WINDOW > 0:
            mask_n = mask_n & ((n0 + tl.arange(0, SPLIT_ALIGN)) >= T_b - WINDOW)

        k_s = tl.load(k_scale_ptr + page * stride_ksp + h_kv * stride_ksh + in_page * stride_kss,
                      mask=mask_n, other=1.0).to(tl.float32)
        kp_base = page * stride_kp + h_kv * stride_kh + in_page[:, None] * stride_ks
        k_lo = tl.load(k_pool_ptr + kp_base + offs_h[None, :] * 2,
                       mask=mask_n[:, None] & mk_lo[None, :], other=0).to(tl.float32) * k_s[:, None]
        k_hi = tl.load(k_pool_ptr + kp_base + offs_h[None, :] * 2 + 1,
                       mask=mask_n[:, None] & mk_hi[None, :], other=0).to(tl.float32) * k_s[:, None]
        s = (
            row_dot_fixed_order(tl.broadcast_to(q_lo[None, :], (SPLIT_ALIGN, BLOCK_D)), k_lo, SPLIT_ALIGN, BLOCK_D)
            + row_dot_fixed_order(tl.broadcast_to(q_hi[None, :], (SPLIT_ALIGN, BLOCK_D)), k_hi, SPLIT_ALIGN, BLOCK_D)
        ) * sm_scale
        s = tl.where(mask_n, s, float("-inf"))

        m_new = tl.maximum(m_i, tl.max(s, 0))
        m_safe = tl.where(m_new == float("-inf"), 0.0, m_new)
        corr = tl.exp(tl.where(m_i == float("-inf"), float("-inf"), m_i - m_safe))
        p = tl.exp(s - m_safe)
        p = tl.where(mask_n, p, 0.0)
        p_bcast = tl.broadcast_to(p[:, None], (SPLIT_ALIGN, BLOCK_D))

        v_s = tl.load(v_scale_ptr + page * stride_vsp + h_kv * stride_vsh + in_page * stride_vss,
                      mask=mask_n, other=1.0).to(tl.float32)
        vp_base = page * stride_vp + h_kv * stride_vh + in_page[:, None] * stride_vs
        v_lo = tl.load(v_pool_ptr + vp_base + offs_h[None, :] * 2,
                       mask=mask_n[:, None] & mv_lo[None, :], other=0).to(tl.float32) * v_s[:, None]
        v_hi = tl.load(v_pool_ptr + vp_base + offs_h[None, :] * 2 + 1,
                       mask=mask_n[:, None] & mv_hi[None, :], other=0).to(tl.float32) * v_s[:, None]
        acc_lo = tl.fma(acc_lo, corr, col_dot_fixed_order(p_bcast, v_lo, SPLIT_ALIGN, BLOCK_D))
        acc_hi = tl.fma(acc_hi, corr, col_dot_fixed_order(p_bcast, v_hi, SPLIT_ALIGN, BLOCK_D))
        l_i = tl.fma(l_i, corr, tl.sum(row_sum_fixed_order(tl.reshape(p, (1, SPLIT_ALIGN)), 1, SPLIT_ALIGN), 0))
        m_i = m_new

    tl.store(opart_ptr + pid_q * stride_oh + pid_s * stride_os + offs_h * 2, acc_lo, mask=mv_lo)
    tl.store(opart_ptr + pid_q * stride_oh + pid_s * stride_os + offs_h * 2 + 1, acc_hi, mask=mv_hi)
    tl.store(mpart_ptr + pid_q * stride_mh + pid_s, m_i)
    tl.store(lpart_ptr + pid_q * stride_mh + pid_s, l_i)


@kernel_identity("paged_kv_quant.gather")
@triton.jit
def paged_kv_gather_quant_kernel(
    pool_ptr, scale_ptr, zp_ptr,
    block_table_ptr,
    out_ptr,
    page_tokens,
    stride_pp, stride_ph, stride_ps,
    stride_sp, stride_sh, stride_ss,
    stride_bt,
    stride_ob, stride_oh, stride_ot,
    GQA_GROUPS: tl.constexpr,
    BLOCK_D: tl.constexpr,
    D: tl.constexpr,
):
    """Gather and dequantize `[B, H_out, positions, D]` from `int4_asymmetric` KV pools."""
    pid_b = tl.program_id(0).to(tl.int64)
    pid_h = tl.program_id(1).to(tl.int64)
    pid_t = tl.program_id(2).to(tl.int64)
    h_kv = pid_h // GQA_GROUPS
    page = tl.load(block_table_ptr + pid_b * stride_bt + pid_t // page_tokens).to(tl.int64)
    pos = pid_t % page_tokens
    s_off = page * stride_sp + h_kv * stride_sh + pos * stride_ss
    scale = tl.load(scale_ptr + s_off).to(tl.float32)
    zp = tl.load(zp_ptr + s_off).to(tl.float32)
    offs_h = tl.arange(0, BLOCK_D)
    mh = offs_h < (D // 2)
    pk = tl.load(pool_ptr + page * stride_pp + h_kv * stride_ph + pos * stride_ps + offs_h, mask=mh, other=0).to(tl.int32)
    x_lo = ((pk & 15).to(tl.float32) - zp) * scale
    x_hi = (((pk >> 4) & 15).to(tl.float32) - zp) * scale
    out_base = pid_b * stride_ob + pid_h * stride_oh + pid_t * stride_ot
    tl.store(out_ptr + out_base + offs_h * 2, x_lo.to(out_ptr.dtype.element_ty), mask=mh)
    tl.store(out_ptr + out_base + offs_h * 2 + 1, x_hi.to(out_ptr.dtype.element_ty), mask=mh)


@kernel_identity("paged_kv_quant.gather_int8")
@triton.jit
def paged_kv_gather_quant_int8_kernel(
    pool_ptr, scale_ptr,
    block_table_ptr,
    out_ptr,
    page_tokens,
    stride_pp, stride_ph, stride_ps,
    stride_sp, stride_sh, stride_ss,
    stride_bt,
    stride_ob, stride_oh, stride_ot,
    GQA_GROUPS: tl.constexpr,
    BLOCK_D: tl.constexpr,
    D: tl.constexpr,
):
    """Gather and dequantize `[B, H_out, positions, D]` from `int8` KV pools (zero dead pointer args)."""
    pid_b = tl.program_id(0).to(tl.int64)
    pid_h = tl.program_id(1).to(tl.int64)
    pid_t = tl.program_id(2).to(tl.int64)
    h_kv = pid_h // GQA_GROUPS
    page = tl.load(block_table_ptr + pid_b * stride_bt + pid_t // page_tokens).to(tl.int64)
    pos = pid_t % page_tokens
    s_off = page * stride_sp + h_kv * stride_sh + pos * stride_ss
    scale = tl.load(scale_ptr + s_off).to(tl.float32)
    offs_h = tl.arange(0, BLOCK_D)
    m_lo, m_hi = (offs_h * 2) < D, (offs_h * 2 + 1) < D
    p_base = page * stride_pp + h_kv * stride_ph + pos * stride_ps
    x_lo = tl.load(pool_ptr + p_base + offs_h * 2, mask=m_lo, other=0).to(tl.float32) * scale
    x_hi = tl.load(pool_ptr + p_base + offs_h * 2 + 1, mask=m_hi, other=0).to(tl.float32) * scale
    out_base = pid_b * stride_ob + pid_h * stride_oh + pid_t * stride_ot
    tl.store(out_ptr + out_base + offs_h * 2, x_lo.to(out_ptr.dtype.element_ty), mask=m_lo)
    tl.store(out_ptr + out_base + offs_h * 2 + 1, x_hi.to(out_ptr.dtype.element_ty), mask=m_hi)


def paged_kv_append_quant(new_kv: Tensor, pool: Tensor, scale: Tensor, zp: Tensor | None,
                          slot_mapping: Tensor, kv_quant: str, head_dim: int) -> None:
    """Quantize and scatter prefill KV rows into paged pools and scale/zero-point tensors."""
    n_tok, n_kv, _ = (int(x) for x in new_kv.shape)
    page_tokens = int(pool.shape[2])
    is_int4 = kv_quant == "int4_asymmetric"
    is_fp8 = kv_quant == "fp8"
    block_d = max(16, triton.next_power_of_2(head_dim if is_fp8 else (head_dim + 1) // 2))
    set_device(pool)
    if is_int4:
        paged_kv_append_quant_kernel[(n_tok, n_kv)](
            new_kv, pool, scale, zp, slot_mapping, page_tokens,
            new_kv.stride(0), new_kv.stride(1),
            pool.stride(0), pool.stride(1), pool.stride(2),
            scale.stride(0), scale.stride(1), scale.stride(2),
            BLOCK_D=block_d, D=head_dim, num_warps=1,
        )
    else:
        (paged_kv_append_quant_fp8_kernel if is_fp8 else paged_kv_append_quant_int8_kernel)[(n_tok, n_kv)](
            new_kv, pool, scale, slot_mapping, page_tokens,
            new_kv.stride(0), new_kv.stride(1),
            pool.stride(0), pool.stride(1), pool.stride(2),
            scale.stride(0), scale.stride(1), scale.stride(2),
            BLOCK_D=block_d, D=head_dim, num_warps=1,
        )


def paged_kv_append_step_quant(
    k_new: Tensor, v_new: Tensor,
    k_pool: Tensor, k_scale: Tensor, k_zp: Tensor | None,
    v_pool: Tensor, v_scale: Tensor, v_zp: Tensor | None,
    block_table: Tensor, lens: Tensor, page_tokens: int,
    kv_quant: str, k_head_dim: int, v_head_dim: int, num_kv_heads: int,
) -> None:
    """Quantize and append one decode step of K/V tokens into paged pools."""
    batch = int(k_new.shape[0])
    is_int4 = kv_quant == "int4_asymmetric"
    is_fp8 = kv_quant == "fp8"
    max_d = max(k_head_dim, v_head_dim)
    block_d = max(16, triton.next_power_of_2(max_d if is_fp8 else (max_d + 1) // 2))
    set_device(k_pool)
    if is_int4:
        paged_kv_append_step_quant_kernel[(batch, 1)](
            k_new, v_new,
            k_pool, k_scale, k_zp,
            v_pool, v_scale, v_zp,
            block_table, lens, page_tokens,
            k_new.stride(0), k_new.stride(1), v_new.stride(0), v_new.stride(1),
            k_pool.stride(0), k_pool.stride(1), k_pool.stride(2),
            k_scale.stride(0), k_scale.stride(1), k_scale.stride(2),
            v_pool.stride(0), v_pool.stride(1), v_pool.stride(2),
            v_scale.stride(0), v_scale.stride(1), v_scale.stride(2),
            block_table.stride(0),
            BLOCK_D=block_d, D_K=k_head_dim, D_V=v_head_dim,
            NUM_KV_HEADS=num_kv_heads, num_warps=1,
        )
    else:
        (paged_kv_append_step_quant_fp8_kernel if is_fp8 else paged_kv_append_step_quant_int8_kernel)[(batch, 1)](
            k_new, v_new,
            k_pool, k_scale,
            v_pool, v_scale,
            block_table, lens, page_tokens,
            k_new.stride(0), k_new.stride(1), v_new.stride(0), v_new.stride(1),
            k_pool.stride(0), k_pool.stride(1), k_pool.stride(2),
            k_scale.stride(0), k_scale.stride(1), k_scale.stride(2),
            v_pool.stride(0), v_pool.stride(1), v_pool.stride(2),
            v_scale.stride(0), v_scale.stride(1), v_scale.stride(2),
            block_table.stride(0),
            BLOCK_D=block_d, D_K=k_head_dim, D_V=v_head_dim,
            NUM_KV_HEADS=num_kv_heads, num_warps=1,
        )


def paged_decode_attention_quant(
    q: Tensor,
    k_pool: Tensor, k_scale: Tensor, k_zp: Tensor | None,
    v_pool: Tensor, v_scale: Tensor, v_zp: Tensor | None,
    block_table: Tensor, seq_lens: Tensor,
    softmax_scale: float, max_seq_len: int,
    kv_quant: str, k_head_dim: int, v_head_dim: int,
    *, q_round=None, host_partial=None, q_scale=None, k_scale_scalar=None,
    window: int | None = None,
) -> Tensor:
    """Split-K paged decode attention with on-the-fly int8, fp8 or int4_asymmetric dequantization. `window`: as
    `paged_decode_attention`."""
    from nbxtensor._impl.ops.attention_wrappers import decode_reduce, _TL_DTYPE, _fa_min_tile
    from nbxtensor.memory.pages import key_window
    batch, nheads, tq, headdim = (int(x) for x in q.shape)
    _, nheads_k, page_tokens, _ = (int(x) for x in k_pool.shape)
    if tq != 1 or k_head_dim != headdim or nheads % nheads_k:
        raise ValueError(f"paged_decode_attention_quant: q {list(q.shape)} against k_head_dim={k_head_dim}")
    if page_tokens % PAGED_DECODE_SPLIT_ALIGN:
        raise ValueError(
            f"ZERO FALLBACK: page_tokens={page_tokens} not divisible by {PAGED_DECODE_SPLIT_ALIGN} ({PAGED_DECODE_TILE_CANDIDATES})"
        )
    groups = nheads // nheads_k
    bhq = batch * nheads
    is_int4 = kv_quant == "int4_asymmetric"
    is_fp8 = kv_quant == "fp8"
    max_d = max(headdim, v_head_dim)
    block_d = max(triton.next_power_of_2(max_d if is_fp8 else (max_d + 1) // 2), _fa_min_tile())
    split = paged_decode_splits(max(int(max_seq_len), 1))
    q2 = q.reshape(bhq, headdim)
    dev = f"{_gpu_backend()}:{q._device_idx}"
    cols = split + (host_partial is not None)
    opart = _nt.empty((bhq, cols, v_head_dim), dtype=DType.float32, device=dev)
    mpart = _nt.empty((bhq, cols), dtype=DType.float32, device=dev)
    lpart = _nt.empty((bhq, cols), dtype=DType.float32, device=dev)
    out_dtype = q_round if q_round is not None else q.nbx_dtype
    q_to = _TL_DTYPE[q_round] if q_round is not None else None
    q_saturate = (q_round == DType.float16 and q.nbx_dtype in (DType.float32, DType.float64, DType.bfloat16))
    eff_scale = float(softmax_scale) * (float(k_scale_scalar) if k_scale_scalar is not None else 1.0)
    has_q_scale = q_scale is not None
    out = _nt.empty((bhq, 1, v_head_dim), dtype=out_dtype, device=dev)
    set_device(q)
    if is_int4:
        paged_decode_attn_split_quant_kernel[(bhq, split)](
            q2,
            k_pool, k_scale, k_zp,
            v_pool, v_scale, v_zp,
            block_table, seq_lens,
            opart, mpart, lpart,
            batch, page_tokens, eff_scale, nheads,
            q2.stride(0),
            k_pool.stride(0), k_pool.stride(1), k_pool.stride(2),
            k_scale.stride(0), k_scale.stride(1), k_scale.stride(2),
            v_pool.stride(0), v_pool.stride(1), v_pool.stride(2),
            v_scale.stride(0), v_scale.stride(1), v_scale.stride(2),
            block_table.stride(0),
            opart.stride(0), opart.stride(1), mpart.stride(0),
            GQA_GROUPS=groups, BLOCK_D=block_d, D=headdim, D_V=v_head_dim,
            SPLIT_ALIGN=PAGED_DECODE_SPLIT_ALIGN, Q_TO=q_to, Q_SATURATE=q_saturate,
            q_scale=float(q_scale) if has_q_scale else 1.0, HAS_Q_SCALE=has_q_scale,
            WINDOW=key_window(window), num_warps=4,
        )
    else:
        (paged_decode_attn_split_quant_fp8_kernel if is_fp8 else paged_decode_attn_split_quant_int8_kernel)[(bhq, split)](
            q2,
            k_pool, k_scale,
            v_pool, v_scale,
            block_table, seq_lens,
            opart, mpart, lpart,
            batch, page_tokens, eff_scale, nheads,
            q2.stride(0),
            k_pool.stride(0), k_pool.stride(1), k_pool.stride(2),
            k_scale.stride(0), k_scale.stride(1), k_scale.stride(2),
            v_pool.stride(0), v_pool.stride(1), v_pool.stride(2),
            v_scale.stride(0), v_scale.stride(1), v_scale.stride(2),
            block_table.stride(0),
            opart.stride(0), opart.stride(1), mpart.stride(0),
            GQA_GROUPS=groups, BLOCK_D=block_d, D=headdim, D_V=v_head_dim,
            SPLIT_ALIGN=PAGED_DECODE_SPLIT_ALIGN, Q_TO=q_to, Q_SATURATE=q_saturate,
            q_scale=float(q_scale) if has_q_scale else 1.0, HAS_Q_SCALE=has_q_scale,
            WINDOW=key_window(window), num_warps=4,
        )
    if host_partial is not None:
        acc, m, l = (np.ascontiguousarray(x, dtype=np.float32) for x in host_partial)
        for part, host in ((opart, acc.reshape(bhq, 1, v_head_dim)), (mpart, m.reshape(bhq, 1)), (lpart, l.reshape(bhq, 1))):
            part.narrow(1, split, 1).copy_(Tensor.from_numpy(host, device=dev))
    decode_reduce(opart, mpart, lpart, out)
    return out.reshape(batch, nheads, 1, v_head_dim)


def paged_kv_gather_quant(
    pool: Tensor, scale: Tensor, zp: Tensor | None,
    block_table: Tensor, positions: int, heads: int, out_dtype: DType,
    kv_quant: str, head_dim: int,
) -> Tensor:
    """Gather and dequantize paged KV cache entries into a dense tensor."""
    batch = int(block_table.shape[0])
    num_kv_heads = int(pool.shape[1])
    page_tokens = int(pool.shape[2])
    if heads % num_kv_heads:
        raise ValueError(f"paged_kv_gather_quant: heads={heads} not divisible by num_kv_heads={num_kv_heads}")
    groups = heads // num_kv_heads
    is_int4 = kv_quant == "int4_asymmetric"
    is_fp8 = kv_quant == "fp8"
    block_d = max(16, triton.next_power_of_2(head_dim if is_fp8 else (head_dim + 1) // 2))
    dev = f"{_gpu_backend()}:{pool._device_idx}"
    out = _nt.empty((batch, heads, int(positions), head_dim), dtype=parse_dtype(out_dtype), device=dev)
    set_device(pool)
    for start, span in axis_spans(positions, step=page_tokens):          # whole pages a launch: the table's own columns
        table, out_s = (block_table, out) if span == int(positions) else (
            block_table.narrow(1, start // page_tokens, -(-span // page_tokens)), out.narrow(2, start, span))
        if is_int4:
            paged_kv_gather_quant_kernel[(batch, heads, span)](
                pool, scale, zp, table, out_s, page_tokens,
                pool.stride(0), pool.stride(1), pool.stride(2),
                scale.stride(0), scale.stride(1), scale.stride(2),
                block_table.stride(0),
                out.stride(0), out.stride(1), out.stride(2),
                GQA_GROUPS=groups, BLOCK_D=block_d, D=head_dim, num_warps=1,
            )
        else:
            (paged_kv_gather_quant_fp8_kernel if is_fp8 else paged_kv_gather_quant_int8_kernel)[(batch, heads, span)](
                pool, scale, table, out_s, page_tokens,
                pool.stride(0), pool.stride(1), pool.stride(2),
                scale.stride(0), scale.stride(1), scale.stride(2),
                block_table.stride(0),
                out.stride(0), out.stride(1), out.stride(2),
                GQA_GROUPS=groups, BLOCK_D=block_d, D=head_dim, num_warps=1,
            )
    return out


# the two values an int4 byte holds, the low nibble first
_NIBBLES = np.stack([np.arange(256) & 15, np.arange(256) >> 4], axis=-1).astype(np.float32)


def quantize_pages_numpy(x: np.ndarray, kv_quant: str) -> "tuple[np.ndarray, np.ndarray, np.ndarray | None]":
    """The host twin of the append kernels, by their own formulas: float values `[..., D]` -> (codes `[..., D stored]`,
    scales `[...]` float32, zero points `[...]` float32 for `int4_asymmetric`, else None)."""
    x = np.asarray(x, np.float32)
    if kv_quant == "int8":
        scale = np.maximum(np.abs(x).max(axis=-1) / np.float32(127.0), np.float32(1e-8))
        q = np.floor(x / scale[..., None] + np.float32(0.5))
        return np.clip(q, -127, 127, out=q).astype(np.int8), scale, None
    if kv_quant == "fp8":
        return (*quantize_fp8_numpy(x), None)
    if kv_quant == "int4_asymmetric":
        low, high = np.minimum(x.min(axis=-1), np.float32(0)), np.maximum(x.max(axis=-1), np.float32(0))
        scale = np.maximum((high - low) / np.float32(15.0), np.float32(1e-8))
        zp = np.clip(np.floor(-low / scale + np.float32(0.5)), 0, 15).astype(np.float32)
        q = np.floor(x / scale[..., None] + zp[..., None] + np.float32(0.5))
        q = np.clip(q, 0, 15, out=q).astype(np.uint8)
        return q[..., 0::2] | (q[..., 1::2] << 4), scale, zp
    raise ValueError(f"ZERO FALLBACK: unsupported kv_quant {kv_quant!r} in quantize_pages_numpy")


def dequantize_pages_numpy(
    pool_np: np.ndarray, scale_np: np.ndarray, zp_np: np.ndarray | None,
    kv_quant: str, out_dtype: DType,
) -> np.ndarray:
    """The host twin of the gather kernels: codes `[..., D stored]`, scales and zero points `[...]` -> `[..., D]`
    float16 or float32. What a slice takes beside its result is the codes' own size at most."""
    dt = np.float16 if out_dtype == DType.float16 else np.float32
    if kv_quant == "int8":
        x = pool_np.astype(np.float32)
        x *= scale_np[..., None]
        return x.astype(dt, copy=False)
    if kv_quant == "fp8":
        return dequantize_fp8_numpy(pool_np, scale_np, dt)
    if kv_quant == "int4_asymmetric":
        x = _NIBBLES[pool_np].reshape(*pool_np.shape[:-1], pool_np.shape[-1] * 2)
        if zp_np is not None:
            x -= zp_np[..., None]
        x *= scale_np[..., None]
        return x.astype(dt, copy=False)
    raise ValueError(f"ZERO FALLBACK: unsupported kv_quant {kv_quant!r} in dequantize_pages_numpy")
