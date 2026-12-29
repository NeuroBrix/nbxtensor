"""fp8 (e4m3fn) paged KV cache kernels: one byte a value, one float32 scale a row.

A row of K or V (`[D]` values of one token of one KV head) is stored as `D` bytes holding float8 e4m3fn codes
(1 sign, 4 exponent bits with bias 7, 3 mantissa bits, no infinity, max 448) of `x / scale`, with
`scale = max(|x|) / 448`. The codes are made and read with integer and float32 arithmetic only, so the same bytes
come out on every card (Volta has no fp8 unit, Apple Metal has none, a native-fp8 card would round the same way:
round to nearest even); no capability gate and no per-backend branch.

The four kernels carry the launch signatures of their int8 twins in `paged_kv_quant`, so the wrappers there pick
them by mode. Fixed launch configuration, no `@triton.autotune`, no `torch`.
"""
from __future__ import annotations

import numpy as np
import triton
import triton.language as tl

import nbxtensor._impl.ops._launch_seam  # noqa: F401
from nbxtensor._impl.kernel_identity import kernel_identity
from nbxtensor._impl.ops.decode_attn_vec import _round_q
from nbxtensor._impl.ops.fixed_order import col_dot_fixed_order, row_dot_fixed_order, row_sum_fixed_order

FP8_MAX = 448.0                     # the largest finite e4m3fn value (0x7E)


@kernel_identity("paged_kv_quant.e4m3_encode")
@triton.jit
def e4m3_encode(x):
    """float32 values already divided by their row scale -> e4m3fn codes (uint8), rounded to nearest even. A row's scale
    is its own max / 448, so |x| never exceeds 448 (the code 0x7F, not-a-number, cannot be reached): nothing to clip."""
    a = tl.abs(x)
    bits = a.to(tl.int32, bitcast=True)
    # normal range: keep the top 3 mantissa bits, rounding the 20 dropped ones to even, and rebias 127 -> 7
    normal = ((bits + 0x7FFFF + ((bits >> 20) & 1)) >> 20) - 960
    # below 2^-6 the code is the multiple of 2^-9 nearest to the value (ties to even)
    t = a * 512.0
    whole = tl.floor(t)
    frac = t - whole
    w = whole.to(tl.int32)
    sub = w + ((frac > 0.5) | ((frac == 0.5) & ((w & 1) == 1))).to(tl.int32)
    code = tl.where(a < 0.015625, sub, normal)
    return (code | ((x < 0.0).to(tl.int32) << 7)).to(tl.uint8)


@kernel_identity("paged_kv_quant.e4m3_decode")
@triton.jit
def e4m3_decode(code):
    """e4m3fn codes (any integer type) -> float32; the code 0x7F (not-a-number) is never written."""
    b = code.to(tl.int32)
    e = (b >> 3) & 15
    m = b & 7
    normal = (((e + 120) << 23) | (m << 20)).to(tl.float32, bitcast=True)
    v = tl.where(e > 0, normal, m.to(tl.float32) * 0.001953125)
    return tl.where((b & 128) != 0, -v, v)


@kernel_identity("paged_kv_quant.store_row_fp8")
@triton.jit
def _store_row(x_ptr, pool_ptr, scale_ptr, offs, mask, pool_off, scale_off):
    """Quantize the row at `x_ptr + offs`, store its codes at `pool_ptr + pool_off + offs` and its scale."""
    x = tl.load(x_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    # both divisions correctly rounded (`tl.div_rn`): a plain `/` is the approximate division on some cards (sm_70), which moves
    # the stored scale by an ulp and a value across a code midpoint, so the bytes would differ from numpy's and Metal's
    scale = tl.maximum(tl.div_rn(tl.max(tl.abs(x), 0), 448.0), 1e-8)
    tl.store(pool_ptr + pool_off + offs, e4m3_encode(tl.div_rn(x, scale)), mask=mask)
    tl.store(scale_ptr + scale_off, scale)


@kernel_identity("paged_kv_quant.append_fp8")
@triton.jit
def paged_kv_append_quant_fp8_kernel(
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
    """Quantize `[N_tok, H_kv, D]` into `uint8` e4m3fn `pool_ptr` + `scale_ptr`."""
    pid_t = tl.program_id(0).to(tl.int64)
    pid_h = tl.program_id(1).to(tl.int64)
    slot = tl.load(slot_ptr + pid_t).to(tl.int64)
    page = slot // page_tokens
    pos = slot % page_tokens
    offs = tl.arange(0, BLOCK_D)
    _store_row(new_ptr + pid_t * stride_nt + pid_h * stride_nh, pool_ptr, scale_ptr, offs, offs < D,
               page * stride_pp + pid_h * stride_ph + pos * stride_ps,
               page * stride_sp + pid_h * stride_sh + pos * stride_ss)


@kernel_identity("paged_kv_quant.append_step_fp8")
@triton.jit
def paged_kv_append_step_quant_fp8_kernel(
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
    """Quantize one decode step of K/V tokens into `uint8` e4m3fn pools and advance `lens`."""
    pid_b = tl.program_id(0).to(tl.int64)
    pos = tl.load(lens_ptr + pid_b).to(tl.int64)
    page = tl.load(block_table_ptr + pid_b * stride_bt + pos // page_tokens).to(tl.int64)
    slot = pos % page_tokens
    offs = tl.arange(0, BLOCK_D)
    for h in range(0, NUM_KV_HEADS):
        _store_row(k_new_ptr + pid_b * stride_kb + h * stride_kh, k_pool_ptr, k_scale_ptr, offs, offs < D_K,
                   page * stride_kp + h * stride_kph + slot * stride_ks,
                   page * stride_ksp + h * stride_ksh + slot * stride_kss)
        _store_row(v_new_ptr + pid_b * stride_vb + h * stride_vh, v_pool_ptr, v_scale_ptr, offs, offs < D_V,
                   page * stride_vp + h * stride_vph + slot * stride_vs,
                   page * stride_vsp + h * stride_vsh + slot * stride_vss)
    tl.store(lens_ptr + pid_b, (pos + 1).to(tl.int32))


@kernel_identity("paged_kv_quant.split_fp8")
@triton.jit
def paged_decode_attn_split_quant_fp8_kernel(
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
    """Split-KV decode attention over `uint8` e4m3fn pools: the codes are decoded and scaled as they are read."""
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

    offs = tl.arange(0, BLOCK_D)
    mk = offs < D
    mv = offs < D_V
    q = _round_q(tl.load(q_ptr + pid_q * stride_qh + offs, mask=mk, other=0.0), Q_TO, Q_SATURATE).to(tl.float32)
    if HAS_Q_SCALE:
        q = q * q_scale
    m_i = float("-inf")
    l_i = 0.0
    acc = tl.zeros([BLOCK_D], dtype=tl.float32)
    for n0 in range(seg_start, seg_end, SPLIT_ALIGN):
        page = tl.load(block_table_ptr + b * stride_bt + n0 // page_tokens).to(tl.int64)
        in_page = (n0 % page_tokens) + tl.arange(0, SPLIT_ALIGN)
        mask_n = (n0 + tl.arange(0, SPLIT_ALIGN)) < seg_end
        if WINDOW > 0:
            mask_n = mask_n & ((n0 + tl.arange(0, SPLIT_ALIGN)) >= T_b - WINDOW)

        k_s = tl.load(k_scale_ptr + page * stride_ksp + h_kv * stride_ksh + in_page * stride_kss,
                      mask=mask_n, other=1.0).to(tl.float32)
        kp_base = page * stride_kp + h_kv * stride_kh + in_page[:, None] * stride_ks
        k = e4m3_decode(tl.load(k_pool_ptr + kp_base + offs[None, :], mask=mask_n[:, None] & mk[None, :],
                                other=0)) * k_s[:, None]
        s = row_dot_fixed_order(tl.broadcast_to(q[None, :], (SPLIT_ALIGN, BLOCK_D)), k, SPLIT_ALIGN, BLOCK_D) * sm_scale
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
        v = e4m3_decode(tl.load(v_pool_ptr + vp_base + offs[None, :], mask=mask_n[:, None] & mv[None, :],
                                other=0)) * v_s[:, None]
        acc = tl.fma(acc, corr, col_dot_fixed_order(p_bcast, v, SPLIT_ALIGN, BLOCK_D))
        l_i = tl.fma(l_i, corr, tl.sum(row_sum_fixed_order(tl.reshape(p, (1, SPLIT_ALIGN)), 1, SPLIT_ALIGN), 0))
        m_i = m_new

    tl.store(opart_ptr + pid_q * stride_oh + pid_s * stride_os + offs, acc, mask=mv)
    tl.store(mpart_ptr + pid_q * stride_mh + pid_s, m_i)
    tl.store(lpart_ptr + pid_q * stride_mh + pid_s, l_i)


@kernel_identity("paged_kv_quant.gather_fp8")
@triton.jit
def paged_kv_gather_quant_fp8_kernel(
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
    """Gather and dequantize `[B, H_out, positions, D]` from `uint8` e4m3fn KV pools."""
    pid_b = tl.program_id(0).to(tl.int64)
    pid_h = tl.program_id(1).to(tl.int64)
    pid_t = tl.program_id(2).to(tl.int64)
    h_kv = pid_h // GQA_GROUPS
    page = tl.load(block_table_ptr + pid_b * stride_bt + pid_t // page_tokens).to(tl.int64)
    pos = pid_t % page_tokens
    scale = tl.load(scale_ptr + page * stride_sp + h_kv * stride_sh + pos * stride_ss).to(tl.float32)
    offs = tl.arange(0, BLOCK_D)
    m = offs < D
    x = e4m3_decode(tl.load(pool_ptr + page * stride_pp + h_kv * stride_ph + pos * stride_ps + offs,
                            mask=m, other=0)) * scale
    tl.store(out_ptr + pid_b * stride_ob + pid_h * stride_oh + pid_t * stride_ot + offs,
             x.to(out_ptr.dtype.element_ty), mask=m)


def _e4m3_values() -> np.ndarray:
    """The float32 value of each of the 256 codes: the arithmetic of `e4m3_decode`."""
    b = np.arange(256, dtype=np.int32)
    e, m = (b >> 3) & 15, b & 7
    v = np.where(e > 0, (((e + 120) << 23) | (m << 20)).astype(np.uint32).view(np.float32),
                 m.astype(np.float32) * np.float32(0.001953125))
    return np.where((b & 128) != 0, -v, v).astype(np.float32)


_E4M3_VALUES = _e4m3_values()


def dequantize_fp8_numpy(codes, scale, out_dtype):
    """The host twin of `e4m3_decode` x scale: `codes` uint8 `[..., D]`, `scale` `[...]` -> `[..., D]` in `out_dtype`
    (a numpy dtype)."""
    x = _E4M3_VALUES[codes]
    x *= scale[..., None].astype(np.float32)
    return x.astype(out_dtype, copy=False)


def quantize_fp8_numpy(x):
    """The host twin of the append kernel (`e4m3_encode` of x / scale): float32 `[..., D]` -> (codes uint8 `[..., D]`,
    scales float32 `[...]`)."""
    scale = np.maximum(np.abs(x).max(axis=-1) / np.float32(FP8_MAX), np.float32(1e-8))
    a = np.abs(x) / scale[..., None]
    bits = a.view(np.int32)
    normal = ((bits + 0x7FFFF + ((bits >> 20) & 1)) >> 20) - 960
    # np.rint rounds a tie to even, as the kernel's three lines do
    code = np.where(a < np.float32(0.015625), np.rint(a * np.float32(512.0)).astype(np.int32), normal)
    return (code | ((x < 0).astype(np.int32) << 7)).astype(np.uint8), scale
