"""ConvTranspose2d - pure @triton.jit kernel.

Transposed convolution (deconvolution) used in decoder/upsampling paths.
Implements the scatter-based approach: for each output pixel, accumulate
contributions from all input pixels whose receptive field covers it.

No reference project had a Triton conv_transpose2d, so this is written
from first principles using the standard relationship:
    output[n, co, oh, ow] = sum over ci,kh,kw of:
        input[n, ci, ih, iw] * weight[ci, co, kh, kw]
    where ih = (oh + pad_h - kh) / stride_h  (must be integer)
          iw = (ow + pad_w - kw) / stride_w  (must be integer)

Grid: (N * C_out, ceil(OH * OW / BLOCK_SIZE))
"""

import triton
import nbxtensor._impl.ops._launch_seam  # noqa: F401  this module's launches go through nbxtensor's launcher
import triton.language as tl


from nbxtensor._impl.ops.ew_tile import synthetic, tile_dependent, tile_independent  # noqa: F401  (ops/ew_tile.py)
from nbxtensor._impl.ops.ew_synthetic import holds  # noqa: E402  helpers of the synthetic recipes
from nbxtensor._impl.kernel_identity import kernel_identity


@kernel_identity("conv_transpose2d")
@triton.jit
def conv_transpose2d_kernel(
    input_ptr,       # (N, C_in, IH, IW) contiguous
    weight_ptr,      # (C_in, C_out/groups, KH, KW) contiguous
    output_ptr,      # (N, C_out, OH, OW) contiguous
    bias_ptr,        # (C_out,) contiguous, None without HAS_BIAS
    N, C_in, IH, IW,
    C_out, KH, KW,
    OH, OW,
    stride_h, stride_w,
    pad_h, pad_w,
    dil_h, dil_w,
    C_in_per_g, C_out_per_g,
    BLOCK_SIZE: tl.constexpr,
    HAS_BIAS: tl.constexpr = False,
):
    """Scatter-based transposed convolution kernel (groups + dilation aware).

    Each program computes a block of output pixels for one (batch, out_channel).
    For each output pixel (oh, ow), it iterates over the (c_in, kh, kw) of the
    output channel's group and checks if the corresponding input pixel exists
    (integer division constraint). Weight layout is the transposed one:
    (C_in, C_out/groups, KH, KW). groups=1 (C_in_per_g=C_in, C_out_per_g=C_out)
    reduces exactly to the original full-sum behaviour. The bias is added in the
    fp32 accumulator: the store is the one rounding.
    """
    # pid_0 = n * C_out + co
    pid_nc = tl.program_id(0).to(tl.int64)
    pid_spatial = tl.program_id(1).to(tl.int64)

    n = pid_nc // C_out
    co = pid_nc % C_out

    # Group mapping: which input-channel block + local out-channel index this
    # output channel belongs to (groups split both channel axes into equal runs).
    group = co // C_out_per_g
    co_local = co % C_out_per_g
    ci_start = group * C_in_per_g

    # Output spatial offsets for this block
    out_base = pid_spatial * BLOCK_SIZE
    out_offsets = out_base + tl.arange(0, BLOCK_SIZE)
    out_mask = out_offsets < (OH * OW)

    oh = out_offsets // OW
    ow = out_offsets % OW

    # Accumulate in float32 for numerical stability
    acc = tl.zeros((BLOCK_SIZE,), dtype=tl.float32)

    # Iterate over the group's input channels and kernel positions
    for ci_local in range(C_in_per_g):
        ci = ci_start + ci_local
        for kh in range(KH):
            for kw in range(KW):
                # Inverse mapping: ih = (oh + pad_h - kh*dil_h) / stride_h
                ih_num = oh + pad_h - kh * dil_h
                iw_num = ow + pad_w - kw * dil_w

                # Check divisibility and bounds
                ih_valid = (ih_num % stride_h) == 0
                iw_valid = (iw_num % stride_w) == 0
                ih = ih_num // stride_h
                iw = iw_num // stride_w

                valid = (
                    ih_valid & iw_valid
                    & (ih >= 0) & (ih < IH)
                    & (iw >= 0) & (iw < IW)
                    & out_mask
                )

                # Load input[n, ci, ih, iw]
                in_offset = (
                    n * (C_in * IH * IW)
                    + ci * (IH * IW)
                    + ih * IW
                    + iw
                )
                # Upcast AT THE LOAD, for every dtype. The accumulator is already
                # fp32, so an fp32 product costs nothing and is strictly more accurate
                # than a narrow one. Multiplying in the operands' own dtype is the shape
                # that made depthwise_conv2d return 0.754 relative error in bf16 with
                # padding on Metal (metal-first-light 393570c6, 2026-09-22): there the
                # fp16 arm upcast and every other dtype did not, and bf16 took the
                # native path. This kernel had no fp16 arm at all - neither operand was
                # upcast - so it carries the same defect for any narrow dtype.
                # Invisible on CUDA, which is not a reason to leave it.
                in_val = tl.load(input_ptr + in_offset, mask=valid, other=0.0).to(tl.float32)

                # Load weight[ci, co_local, kh, kw] - layout (C_in, C_out/groups, KH, KW)
                w_offset = (
                    ci * (C_out_per_g * KH * KW)
                    + co_local * (KH * KW)
                    + kh * KW
                    + kw
                )
                # w_offset is scalar (one weight element for the whole output
                # block) - load unmasked; per-position validity is applied below.
                w_val = tl.load(weight_ptr + w_offset).to(tl.float32)

                acc += tl.where(valid, in_val * w_val, 0.0)

    if HAS_BIAS:
        acc += tl.load(bias_ptr + co).to(tl.float32)

    # Store output[n, co, oh, ow]
    out_offset = (
        n * (C_out * OH * OW)
        + co * (OH * OW)
        + out_offsets
    )
    tl.store(output_ptr + out_offset, acc, mask=out_mask)


def _bias_of(S, C_out):
    """The bias operand of a synthetic overlap-add: one element per output channel, None for a variant without one."""
    return S.buf("bias_ptr", C_out) if S.attr("HAS_BIAS")[1] else None


def _col2im1d_recipe(S):
    """The synthetic launch of `col2im1d_kernel` (`ops/ew_synthetic.py`), as `_conv_transpose1d_gemm` launches it:
    C_out the fewest channels of its specialization (1, 2 or 16); stride, K and pad the smallest of their
    specializations (pad 0 for 'D') with ceil(K / stride) = the variant's TAPS; L_in the input positions whose output
    length L_out = (L_in - 1) x stride - 2 x pad + K (the transposed convolution's own relation) comes nearest the
    ladder's count (a rung just below or past a tile stays on its side), both in their specializations. A variant
    whose flags admit no such geometry within 2 x stride + 16 of the count (an L_in fixed at its constant 1, say)
    gets L_out = the count and L_in the largest of its specialization not past the relation's (the smallest
    otherwise): the kernel's masks (i < L_in, k < K) keep its reads in the same matrix.
    A lane of channel c < C_out at o < L_out reads Y[i, c x K + k] with i < L_in, k < K and writes out[c, o]: Y is
    exactly L_in x C_out x K elements (the GEMM's [L_in, C_out x K]), the output exactly C_out x L_out, and, where the variant
    has one, a bias of C_out elements. Grid
    (C_out, cdiv(L_out, tile)), the call site's `ew_grid_of(C_out, per_tile(L_out))`."""
    from nbxtensor._impl.ops.elementwise_launch import per_tile
    from nbxtensor.errors import NotSynthesisable
    taps = int(S.attr("TAPS")[1])
    C_out = int(S.int("C_out", 2))
    strides = [v for v in range(1, 400) if holds(S.attr("stride"), v)][:20]
    pads = [v for v in range(0, 64) if holds(S.attr("pad"), v)][:16]
    geoms = [(st, k) for st in strides for k in range((taps - 1) * st + 1, taps * st + 1) if holds(S.attr("K"), k)]
    if not geoms or not pads:
        raise NotSynthesisable(f"col2im1d_kernel: no (stride, K, pad) of TAPS {taps} specialises as the variant "
                               f"({ {n: S.attr(n) for n in ('stride', 'K', 'pad')} })")

    def launch(stride, K, pad, L_in, L_out):
        """The launch of that geometry."""
        args = {name: S.carry(name, v) for name, v in
                (("C_out", C_out), ("K", K), ("L_in", L_in), ("L_out", L_out), ("stride", stride), ("pad", pad))}
        for name in ("dilation", "g", "s_prime", "inv_d"):
            args[name] = S.int(name, 2)
        args["y_ptr"] = S.buf("y_ptr", L_in * C_out * K)
        args["out_ptr"] = S.buf("out_ptr", C_out * L_out)
        args["bias_ptr"] = _bias_of(S, C_out)
        return args, (C_out, per_tile(L_out))

    n = int(S.n)
    for stride, K in geoms:
        for pad in pads:
            rel = (n + 2 * pad - K) // stride + 1
            fits = [(abs(L_out - n), L_out, L_in) for L_in in range(max(1, rel - 32), rel + 33)
                    for L_out in ((L_in - 1) * stride - 2 * pad + K,)
                    if L_out >= 1 and abs(L_out - n) <= 2 * stride + 16 and holds(S.attr("L_in"), L_in)
                    and holds(S.attr("L_out"), L_out)]
            if fits:
                _d, L_out, L_in = min(fits)
                return launch(stride, K, pad, L_in, L_out)
    (stride, K), pad = geoms[0], pads[0]
    rel = max(1, (n + 2 * pad - K) // stride + 1)
    below = [v for v in range(rel, 0, -1) if holds(S.attr("L_in"), v)][:1]
    L_in = below[0] if below else next(v for v in range(rel, rel + 64) if holds(S.attr("L_in"), v))
    return launch(stride, K, pad, L_in, n)


_col2im1d_recipe.count = "L_out"
_col2im1d_recipe.description = ("col2im1d: L_out nearest the count by the transposed-conv relation (else = count), "
                                "Y [L_in, C_out x K], bias [C_out], grid (C_out, per_tile(L_out))")


@synthetic(_col2im1d_recipe)
@tile_independent
@kernel_identity("conv_transpose2d.col2im1d")
@triton.jit
def col2im1d_kernel(y_ptr, out_ptr, bias_ptr, C_out, K, L_in, L_out, stride, pad, dilation, g, s_prime, inv_d,
                    BLOCK_SIZE: tl.constexpr, TAPS: tl.constexpr, HAS_BIAS: tl.constexpr = False):
    """The overlap-add of a 1-D transposed convolution computed as a GEMM (`conv_wrappers._conv_transpose1d_gemm`):
    Y [L_in, C_out * K] holds, for every input position, each output channel and tap k's products; output position o of
    channel c gathers the TAPS = ceil(K / s_prime) taps k = r + j * s_prime (where g = gcd(stride, dilation),
    s_prime = stride // g, and r = (((o + pad) // g) * inv_d) mod s_prime when (o + pad) % g == 0) whose input
    position i = (o + pad - k * dilation) / stride exists - no atomics, fp32 accumulation, the channel's bias
    added there (`HAS_BIAS`), one rounding to the output dtype."""
    c = tl.program_id(0).to(tl.int64)
    o = tl.program_id(1).to(tl.int64) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    o_ok = o < L_out
    op = o + pad
    g_ok = (op % g) == 0
    r = ((op // g) * inv_d) % s_prime
    acc = tl.zeros((BLOCK_SIZE,), dtype=tl.float32)
    for j in tl.static_range(TAPS):
        k = r + j * s_prime
        num = op - k * dilation
        i = num // stride
        m = o_ok & g_ok & (k < K) & (num >= 0) & (i < L_in)
        acc += tl.load(y_ptr + i * (C_out * K) + c * K + k, mask=m, other=0.0).to(tl.float32)
    if HAS_BIAS:
        acc += tl.load(bias_ptr + c).to(tl.float32)
    tl.store(out_ptr + c * L_out + o, acc.to(out_ptr.dtype.element_ty), mask=o_ok)


def _col2im2d_recipe(S):
    """The synthetic launch of `col2im2d_kernel` (`ops/ew_synthetic.py`), as `_conv_transpose2d_gemm` launches it:
    Y is `N * IH * IW * C_out * KH * KW` elements and `out` is `N * C_out * OH * OW` elements, the bias
    `C_out` where the variant has one; grid `(N * C_out, per_tile(OH * OW))`."""
    from nbxtensor._impl.ops.elementwise_launch import per_tile
    from nbxtensor.errors import NotSynthesisable
    taps_h = int(S.attr("TAPS_H")[1])
    taps_w = int(S.attr("TAPS_W")[1])
    N = 1
    C_out = int(S.int("C_out", 2))
    sh_vals = [v for v in range(1, 64) if holds(S.attr("sh"), v)][:8]
    sw_vals = [v for v in range(1, 64) if holds(S.attr("sw"), v)][:8]
    kh_vals = [(sh, kh) for sh in sh_vals for kh in range((taps_h - 1) * sh + 1, taps_h * sh + 1) if holds(S.attr("KH"), kh)]
    kw_vals = [(sw, kw) for sw in sw_vals for kw in range((taps_w - 1) * sw + 1, taps_w * sw + 1) if holds(S.attr("KW"), kw)]
    if not kh_vals or not kw_vals:
        raise NotSynthesisable(f"col2im2d_kernel: no (stride, K) of TAPS=({taps_h}, {taps_w}) specialises")
    sh, KH = kh_vals[0]
    sw, KW = kw_vals[0]
    ph = next((v for v in range(0, 32) if holds(S.attr("ph"), v)), 0)
    pw = next((v for v in range(0, 32) if holds(S.attr("pw"), v)), 0)
    n = int(S.n)
    per_nc = max(1, n // max(1, N * C_out))
    ow_cand = int(S.int("OW", max(1, int(per_nc ** 0.5))))
    OW = ow_cand if holds(S.attr("OW"), ow_cand) else next(v for v in range(1, per_nc + 64) if holds(S.attr("OW"), v))
    oh_cand = max(1, -(-per_nc // max(1, OW)))
    if holds(S.attr("hw_out"), oh_cand * OW):
        OH = oh_cand
    else:
        OH = next((v for v in range(max(1, oh_cand - 16), oh_cand + 32) if holds(S.attr("hw_out"), v * OW)), oh_cand)
    ih_rel = max(1, (OH + 2 * ph - KH) // sh + 1)
    iw_rel = max(1, (OW + 2 * pw - KW) // sw + 1)
    IH = ih_rel if holds(S.attr("IH"), ih_rel) else next(v for v in range(1, ih_rel + 64) if holds(S.attr("IH"), v))
    IW = iw_rel if holds(S.attr("IW"), iw_rel) else next(v for v in range(1, iw_rel + 64) if holds(S.attr("IW"), v))

    args = {
        name: S.carry(name, v)
        for name, v in (
            ("C_out", C_out), ("KH", KH), ("KW", KW),
            ("IH", IH), ("IW", IW), ("OW", OW),
            ("sh", sh), ("sw", sw), ("ph", ph), ("pw", pw),
        )
    }
    args["hw_out"] = S.carry("hw_out", OH * OW)
    for name in ("dh", "dw", "gh", "sh_prime", "inv_dh", "gw", "sw_prime", "inv_dw"):
        args[name] = S.int(name, 2)
    args["y_ptr"] = S.buf("y_ptr", N * IH * IW * C_out * KH * KW)
    args["out_ptr"] = S.buf("out_ptr", N * C_out * OH * OW)
    args["bias_ptr"] = _bias_of(S, C_out)
    return args, (N * C_out, per_tile(OH * OW))


_col2im2d_recipe.count = "hw_out"
_col2im2d_recipe.description = "col2im2d: Y [N*IH*IW, C_out*KH*KW], out [N*C_out, OH*OW], bias [C_out], grid (N*C_out, per_tile(OH*OW))"


@synthetic(_col2im2d_recipe)
@tile_independent
@kernel_identity("conv_transpose2d.col2im2d")
@triton.jit
def col2im2d_kernel(
    y_ptr, out_ptr, bias_ptr,
    C_out, KH, KW, IH, IW, OW, hw_out,
    sh, sw, ph, pw, dh, dw,
    gh, sh_prime, inv_dh, gw, sw_prime, inv_dw,
    BLOCK_SIZE: tl.constexpr, TAPS_H: tl.constexpr, TAPS_W: tl.constexpr,
    HAS_BIAS: tl.constexpr = False,
):
    """Overlap-add a 2-D transposed convolution GEMM `Y [N*IH*IW, C_out*KH*KW]` into `[N, C_out, OH, OW]`, the channel's bias
    added in the fp32 accumulator (`HAS_BIAS`): one rounding to the output dtype."""
    pid0 = tl.program_id(0).to(tl.int64)
    n = pid0 // C_out
    c = pid0 % C_out
    o = tl.program_id(1).to(tl.int64) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    o_ok = o < hw_out
    oh = o // OW
    ow = o % OW
    oph = oh + ph
    opw = ow + pw
    gh_ok = (oph % gh) == 0
    gw_ok = (opw % gw) == 0
    rh = ((oph // gh) * inv_dh) % sh_prime
    rw = ((opw // gw) * inv_dw) % sw_prime
    acc = tl.zeros((BLOCK_SIZE,), dtype=tl.float32)
    ckw = C_out * KH * KW
    for jh in tl.static_range(TAPS_H):
        kh = rh + jh * sh_prime
        num_h = oph - kh * dh
        ih = num_h // sh
        mh = (kh < KH) & (num_h >= 0) & (ih < IH)
        for jw in tl.static_range(TAPS_W):
            kw = rw + jw * sw_prime
            num_w = opw - kw * dw
            iw = num_w // sw
            m = o_ok & gh_ok & gw_ok & mh & (kw < KW) & (num_w >= 0) & (iw < IW)
            y_off = ((n * IH + ih) * IW + iw) * ckw + c * (KH * KW) + kh * KW + kw
            acc += tl.load(y_ptr + y_off, mask=m, other=0.0).to(tl.float32)
    if HAS_BIAS:
        acc += tl.load(bias_ptr + c).to(tl.float32)
    tl.store(out_ptr + pid0 * hw_out + o, acc.to(out_ptr.dtype.element_ty), mask=o_ok)
