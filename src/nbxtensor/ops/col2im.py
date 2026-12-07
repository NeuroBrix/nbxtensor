"""aten::col2im (nn.Fold) — pure @triton.jit kernel, the inverse of `im2col`.

Sums sliding local blocks back into a batched NCHW tensor:
    input  [N, C*KH*KW, L]   with L = BH*BW blocks
    output [N, C, OH, OW]

    out[n, c, y, x] = sum over (kh, kw) of input[n, c*KH*KW + kh*KW + kw, bh*BW + bw]
        where y = bh*stride_h - pad_h + kh*dil_h and x = bw*stride_w - pad_w + kw*dil_w

Gather form: each program owns output pixels and reads the entries that land on them, so no two programs write one
address (no atomics, a deterministic sum). The (kh, kw) loop runs kh then kw, the order torch's col2im adds in; the
sum is kept in float32 and stored in the input's dtype.
"""

import triton
import nbxtensor.ops._launch_seam  # noqa: F401  this module's launches go through nbxtensor's launcher
import triton.language as tl


@triton.jit
def col2im_kernel(
    inp_ptr, out_ptr,
    C, OH, OW,
    BH, BW, L,
    KH: tl.constexpr, KW: tl.constexpr,
    stride_h: tl.constexpr, stride_w: tl.constexpr,
    pad_h: tl.constexpr, pad_w: tl.constexpr,
    dil_h: tl.constexpr, dil_w: tl.constexpr,
    BLOCK: tl.constexpr,
):
    # program (n*C + c, tile): BLOCK output pixels of one (n, c) plane
    plane = tl.program_id(0).to(tl.int64)
    tile = tl.program_id(1).to(tl.int64)
    n = plane // C
    c = plane % C
    p = tile * BLOCK + tl.arange(0, BLOCK)
    mask_p = p < OH * OW
    y = p // OW
    x = p % OW
    in_base = n * (C * KH * KW * L) + c * (KH * KW * L)
    acc = tl.zeros((BLOCK,), dtype=tl.float32)
    for kh in tl.static_range(KH):
        ty = y + pad_h - kh * dil_h
        bh = ty // stride_h
        ok_h = (ty >= 0) & (ty % stride_h == 0) & (bh < BH)
        for kw in tl.static_range(KW):
            tx = x + pad_w - kw * dil_w
            bw = tx // stride_w
            ok = mask_p & ok_h & (tx >= 0) & (tx % stride_w == 0) & (bw < BW)
            offs = in_base + (kh * KW + kw) * L + bh * BW + bw
            acc += tl.load(inp_ptr + offs, mask=ok, other=0.0).to(tl.float32)
    tl.store(out_ptr + plane * (OH * OW) + p, acc.to(out_ptr.dtype.element_ty), mask=mask_p)
