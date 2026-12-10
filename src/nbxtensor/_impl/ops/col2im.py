"""aten::col2im (nn.Fold) — pure @triton.jit kernel.

Combines an array of sliding local blocks into a large containing tensor:
    input  [N, C*KH*KW, L]   with L = BH * BW
    output [N, C, OH, OW]

Output-stationary gather over (n, c, oh, ow) looping over (kh, kw):
    for each (kh, kw):
        bh = (oh + pad_h - kh * dil_h) / stride_h   (must be integer in [0, BH))
        bw = (ow + pad_w - kw * dil_w) / stride_w   (must be integer in [0, BW))
        out[n, c, oh, ow] += input[n, c*KH*KW + kh*KW + kw, bh*BW + bw]

Zero atomic_add; accumulates in tl.float32 and casts to out.dtype.element_ty
on store. Handles fp32/fp16/bf16 and arbitrary strided inputs.
"""

import triton
import nbxtensor._impl.ops._launch_seam  # noqa: F401  this module's launches go through nbxtensor's launcher
import triton.language as tl
from nbxtensor._impl.kernel_identity import kernel_identity


@kernel_identity("col2im")
@triton.jit
def col2im_kernel(
    col_ptr,
    out_ptr,
    C,
    OH,
    OW,
    BH,
    BW,
    KH: tl.constexpr,
    KW: tl.constexpr,
    stride_h: tl.constexpr,
    stride_w: tl.constexpr,
    pad_h: tl.constexpr,
    pad_w: tl.constexpr,
    dil_h: tl.constexpr,
    dil_w: tl.constexpr,
    stride_n,
    stride_ckk,
    stride_l,
    BLOCK_SIZE: tl.constexpr,
):
    """Output-stationary 2D col2im (fold) kernel without atomics."""
    pid_nc = tl.program_id(0).to(tl.int64)
    pid_hw = tl.program_id(1).to(tl.int64)

    n = pid_nc // C
    c = pid_nc % C

    hw = pid_hw * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    hw_mask = hw < (OH * OW)
    oh = hw // OW
    ow = hw % OW

    col_base_n = n * stride_n
    c_kk_base = c * (KH * KW)

    acc = tl.zeros((BLOCK_SIZE,), dtype=tl.float32)

    for kh in range(KH):
        bh_num = oh + pad_h - kh * dil_h
        bh_valid = (bh_num >= 0) & ((bh_num % stride_h) == 0)
        bh = bh_num // stride_h
        bh_in = bh_valid & (bh < BH)
        for kw in range(KW):
            bw_num = ow + pad_w - kw * dil_w
            bw_valid = (bw_num >= 0) & ((bw_num % stride_w) == 0)
            bw = bw_num // stride_w
            bw_in = bw_valid & (bw < BW)

            valid = hw_mask & bh_in & bw_in
            l = bh * BW + bw
            ckk = c_kk_base + kh * KW + kw
            col_off = col_base_n + ckk * stride_ckk + l * stride_l
            val = tl.load(col_ptr + col_off, mask=valid, other=0.0).to(tl.float32)
            acc += tl.where(valid, val, 0.0)

    out_base = n * (C * OH * OW) + c * (OH * OW)
    tl.store(out_ptr + out_base + hw, acc.to(out_ptr.dtype.element_ty), mask=hw_mask)
