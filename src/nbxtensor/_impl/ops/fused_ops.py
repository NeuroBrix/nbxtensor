"""Universal fused Triton kernels (`fused_residual_rms_norm`, `fused_swiglu`, `fused_geglu`, `fused_adaln_modulate`)."""
from __future__ import annotations

import triton
import triton.language as tl
from triton import next_power_of_2

import nbxtensor._impl.ops._launch_seam  # noqa: F401
from nbxtensor._impl.kernel_identity import kernel_identity
from nbxtensor._impl.ops._common import sigmoid, tanh_fn
from nbxtensor._impl.ops._configs import nbx_autotune, prune_row_programs, row_program_configs
from nbxtensor._impl.ops.ew_tile import synthetic, tile_independent
from nbxtensor._impl.ops.fixed_order import row_dot_fixed_order


@nbx_autotune(
    configs=row_program_configs(),
    key=["BATCH_BUCKET", "FEAT_BUCKET", "scale_by_weight", "SATURATE_F16"],
    prune_configs_by={"early_config_prune": prune_row_programs},
    cache_results=True,
)
@triton.heuristics({"BLOCK_SIZE_FEAT": lambda args: next_power_of_2(args["feat_dim"])})
@kernel_identity("rmsnorm.residual_fused")
@triton.jit
def fused_residual_rms_norm_kernel(
    x_ptr,
    res_ptr,
    weight_ptr,
    out_ptr,
    res_out_ptr,
    batch_dim,
    feat_dim,
    BATCH_BUCKET,
    FEAT_BUCKET,
    x_batch_stride,
    x_feat_stride,
    res_batch_stride,
    res_feat_stride,
    out_batch_stride,
    out_feat_stride,
    res_out_batch_stride,
    res_out_feat_stride,
    eps,
    scale_by_weight: tl.constexpr,
    BLOCK_SIZE_BATCH: tl.constexpr,
    BLOCK_SIZE_FEAT: tl.constexpr,
    SATURATE_F16: tl.constexpr = False,
    WEIGHT_ROUND: tl.constexpr = 0,
):
    """Fused residual add (`x + residual` -> `res_out`) followed by RMSNorm (`out`)."""
    batch_pid = tl.program_id(0).to(tl.int64)
    batch_offset = batch_pid * BLOCK_SIZE_BATCH + tl.arange(0, BLOCK_SIZE_BATCH)
    feat_offset = tl.arange(0, BLOCK_SIZE_FEAT)
    mask = (batch_offset < batch_dim)[:, None] & (feat_offset < feat_dim)[None, :]

    x_tile = tl.load(
        x_ptr + x_batch_stride * batch_offset[:, None] + x_feat_stride * feat_offset[None, :],
        mask=mask,
    ).to(tl.float32)
    r_tile = tl.load(
        res_ptr + res_batch_stride * batch_offset[:, None] + res_feat_stride * feat_offset[None, :],
        mask=mask,
    ).to(tl.float32)
    summed = x_tile + r_tile
    tl.store(
        res_out_ptr + res_out_batch_stride * batch_offset[:, None] + res_out_feat_stride * feat_offset[None, :],
        summed.to(res_out_ptr.dtype.element_ty),
        mask=mask,
    )

    inv_rms = tl.rsqrt(
        tl.div_rn(row_dot_fixed_order(summed, summed, BLOCK_SIZE_BATCH, BLOCK_SIZE_FEAT), tl.cast(feat_dim, tl.float32))
        + eps
    )
    output = summed * inv_rms[:, None]

    if scale_by_weight:
        weight = tl.load(weight_ptr + feat_offset, mask=(feat_offset < feat_dim)).to(tl.float32)
        if WEIGHT_ROUND == 1:
            output = output.to(tl.bfloat16).to(tl.float32)
        elif WEIGHT_ROUND == 2:
            output = output.to(tl.float16).to(tl.float32)
        output *= weight

    if SATURATE_F16:
        is_finite = (output == output) & (output != float("inf")) & (output != float("-inf"))
        clamped = tl.minimum(tl.maximum(output, -65504.0), 65504.0)
        output = tl.where(is_finite, clamped, output)

    tl.store(
        out_ptr + out_batch_stride * batch_offset[:, None] + out_feat_stride * feat_offset[None, :],
        output.to(out_ptr.dtype.element_ty),
        mask=mask,
    )


@tile_independent
@kernel_identity("glu.swiglu")
@triton.jit
def fused_swiglu_kernel(
    gate_ptr,
    up_ptr,
    out_ptr,
    n_elements,
    BLOCK_SIZE: tl.constexpr,
):
    """Fused SwiGLU (`silu(gate) * up`) in one pass."""
    pid = tl.program_id(0).to(tl.int64)
    offset = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offset < n_elements
    gate = tl.load(gate_ptr + offset, mask=mask).to(tl.float32)
    up = tl.load(up_ptr + offset, mask=mask).to(tl.float32)
    out = gate * sigmoid(gate) * up
    tl.store(out_ptr + offset, out.to(out_ptr.dtype.element_ty), mask=mask)


@tile_independent
@kernel_identity("glu.geglu")
@triton.jit
def fused_geglu_kernel(
    gate_ptr,
    up_ptr,
    out_ptr,
    n_elements,
    approximate: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    """Fused GeGLU (`gelu(gate) * up`) in one pass."""
    pid = tl.program_id(0).to(tl.int64)
    offset = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offset < n_elements
    gate = tl.load(gate_ptr + offset, mask=mask).to(tl.float32)
    up = tl.load(up_ptr + offset, mask=mask).to(tl.float32)
    if approximate:
        cdf = 0.5 * (1.0 + tanh_fn(0.7978845608 * gate * (1.0 + 0.044715 * gate * gate)))
    else:
        cdf = 0.5 * (1.0 + tl.math.erf(0.707106781 * gate))
    out = (cdf * gate) * up
    tl.store(out_ptr + offset, out.to(out_ptr.dtype.element_ty), mask=mask)


def _adaln_recipe(S):
    """The synthetic launch of `fused_adaln_modulate_kernel` (`ops/ew_synthetic.py`): `n_elements` of x and out, one feature
    row `feat`, a batch of `per_batch` elements, a modulation stride `mod_batch_stride` (each honouring its own
    specialization, none zero); `scale` and `shift` are exactly as long as the last element's batch reaches."""
    feat = S.int("feat", 4)
    per_batch = S.int("per_batch", feat)
    stride = S.int("mod_batch_stride", feat)
    reach = ((S.n - 1) // per_batch) * stride + feat
    return {"n_elements": S.n, "feat": feat, "per_batch": per_batch, "mod_batch_stride": stride,
            "x_ptr": S.buf("x_ptr", S.n), "out_ptr": S.buf("out_ptr", S.n),
            "scale_ptr": S.buf("scale_ptr", reach), "shift_ptr": S.buf("shift_ptr", reach)}, None


_adaln_recipe.count = "n_elements"
_adaln_recipe.description = "adaln(n_elements, feat, per_batch, mod_batch_stride; scale and shift as long as the batches reach)"


@synthetic(_adaln_recipe)
@tile_independent
@kernel_identity("modulate.adaln")
@triton.jit
def fused_adaln_modulate_kernel(
    x_ptr,
    scale_ptr,
    shift_ptr,
    out_ptr,
    n_elements,
    feat,
    per_batch,
    mod_batch_stride,
    BLOCK_SIZE: tl.constexpr,
):
    """Fused adaLN modulation, `x * (1 + scale) + shift`, in one pass.

    Each step is rounded to the stored dtype where the three separate ops (`1 + scale`, the product, the sum) round it, and
    the launch allows no fp contraction, so the result equals that chain bit for bit. `scale` and `shift` carry one row of `feat` values per batch
    (`mod_batch_stride == feat`) or one row for all batches (`0`); `per_batch` is the element count of one batch of `x`."""
    pid = tl.program_id(0).to(tl.int64)
    offset = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offset < n_elements
    batch = offset // per_batch
    mod = batch * mod_batch_stride + (offset - batch * per_batch) % feat
    # THE CHAIN'S ROUNDINGS (a fusion computes what its chain computes): `1 + scale`, the product and the sum are each
    # rounded to the stored dtype as the three separate ops round them, in the fp32 the element-wise kernels compute in;
    # the launch compiles with no fp contraction (`enable_fp_fusion=False`), else an fma rounds once where the chain
    # rounds twice.
    dt = out_ptr.dtype.element_ty
    x = tl.load(x_ptr + offset, mask=mask).to(tl.float32)
    scale = tl.load(scale_ptr + mod, mask=mask).to(tl.float32)
    shift = tl.load(shift_ptr + mod, mask=mask).to(tl.float32)
    gain = (1.0 + scale).to(dt).to(tl.float32)
    scaled = (x * gain).to(dt).to(tl.float32)
    tl.store(out_ptr + offset, (scaled + shift).to(dt), mask=mask)
