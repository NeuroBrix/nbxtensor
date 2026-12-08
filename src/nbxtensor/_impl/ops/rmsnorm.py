# Rewritten by NeuroBrix (Copyright NeuroBrix, Apache-2.0); derived from attorch (MIT), original notice kept
# Change: rewritten as a pure Triton kernel with no PyTorch import, its launch configurations certified through nbxtensor's own autotune.
# Original notice: the provenance statement in the docstring below, unchanged, and THIRD_PARTY_NOTICES.md.
"""RMSNorm — pure @triton.jit kernel. Ported from attorch (MIT)."""

import triton
import nbxtensor._impl.ops._launch_seam  # noqa: F401  this module's launches go through nbxtensor's launcher
import triton.language as tl
from triton import next_power_of_2

from nbxtensor._impl.ops._configs import nbx_autotune, row_program_configs, prune_row_programs
from nbxtensor._impl.ops.fixed_order import row_dot_fixed_order
from nbxtensor._impl.kernel_identity import kernel_identity


# rows per program and warps: the certified configuration of the key (workstream 1), the key the derived census forms
# (`launch_keys.rms_norm_launches`)
@nbx_autotune(configs=row_program_configs(), key=['BATCH_BUCKET', 'FEAT_BUCKET', 'scale_by_weight', 'SATURATE_F16'],
              prune_configs_by={'early_config_prune': prune_row_programs}, cache_results=True)
@triton.heuristics({
    'BLOCK_SIZE_FEAT': lambda args: next_power_of_2(args['feat_dim']),
})
@kernel_identity("rmsnorm.forward")
@triton.jit
def rms_norm_forward_kernel(
    input_ptr, weight_ptr,
    output_ptr,
    batch_dim, feat_dim, BATCH_BUCKET, FEAT_BUCKET,
    input_batch_stride, input_feat_stride,
    output_batch_stride, output_feat_stride,
    eps,
    scale_by_weight: tl.constexpr,
    BLOCK_SIZE_BATCH: tl.constexpr,
    BLOCK_SIZE_FEAT: tl.constexpr,
    SATURATE_F16: tl.constexpr = False,   # the protected fp16 store: finite values clamp to ±65504
    WEIGHT_ROUND: tl.constexpr = 0,       # the weight's DECLARED dtype (`weight_round_code`): 0 none, 1 bf16, 2 fp16
):
    """RMS normalization forward.

    input: [batch_dim, feat_dim]
    weight: [feat_dim] (optional)
    output: [batch_dim, feat_dim]
    """
    batch_pid = tl.program_id(0).to(tl.int64)

    batch_offset = batch_pid * BLOCK_SIZE_BATCH + tl.arange(0, BLOCK_SIZE_BATCH)
    feat_offset = tl.arange(0, BLOCK_SIZE_FEAT)

    batch_mask = batch_offset < batch_dim
    feat_mask = feat_offset < feat_dim

    input_ptr += (input_batch_stride * batch_offset[:, None] +
                  input_feat_stride * feat_offset[None, :])
    output_ptr += (output_batch_stride * batch_offset[:, None] +
                   output_feat_stride * feat_offset[None, :])

    inp = tl.load(input_ptr,
                  mask=batch_mask[:, None] & feat_mask[None, :]).to(tl.float32)
    # the row's sum of squares in one fixed order: the warps a certified or swept setting picks cannot change it
    # (`tl.cast`, not `.to`: a width of 1 reaches the kernel as a plain int, the compiler specializes the value 1)
    # the division correctly rounded (`tl.div_rn`): `/` is a reciprocal and a multiply the compiler may fuse into the add
    inv_rms = tl.rsqrt(tl.div_rn(row_dot_fixed_order(inp, inp, BLOCK_SIZE_BATCH, BLOCK_SIZE_FEAT), tl.cast(feat_dim, tl.float32)) + eps)
    output = inp * inv_rms[:, None]

    if scale_by_weight:
        # the reference's two roundings: the normalised row is rounded to the weight's DECLARED dtype, then multiplied
        # by the weight, and the product rounded again at the store (`x_normed.to(weight.dtype) * weight`, the reference
        # RMSNorm). The declaration, not the pointer: a half weight bound in fp32 once at load still rounds as a half
        # weight. A half weight's product of two half values is exact in fp32, so the store rounds it once, as a half
        # multiply does. Declared fp32 (code 0): no first rounding, the fp32 product bit for bit as before.
        weight = tl.load(weight_ptr + feat_offset, mask=feat_mask).to(tl.float32)
        if WEIGHT_ROUND == 1:
            output = output.to(tl.bfloat16).to(tl.float32)
        elif WEIGHT_ROUND == 2:
            output = output.to(tl.float16).to(tl.float32)
        output *= weight

    if SATURATE_F16:
        # The store narrows to fp16: the same protected conversion the dtype
        # engine's cast copy applied when this kernel stored fp32 and the wrap
        # cast the result (copy_kernel's expression) — an fp16 stream with
        # outliers past 65504 (VibeVoice's Qwen2, 2026-09-08) clamps instead
        # of overflowing to inf.
        is_finite = (output == output) & (output != float("inf")) & (output != float("-inf"))
        clamped = tl.minimum(tl.maximum(output, -65504.0), 65504.0)
        output = tl.where(is_finite, clamped, output)
    tl.store(output_ptr, output.to(output_ptr.dtype.element_ty),
             mask=batch_mask[:, None] & feat_mask[None, :])


# the weight's declared dtype -> the kernel's `WEIGHT_ROUND` code. A dtype at least as wide as the fp32 accumulator
# rounds nothing (code 0); any other declared dtype is refused by name, never computed without its rounding.
_WEIGHT_ROUND_CODES = {"float32": 0, "float64": 0, "bfloat16": 1, "float16": 2}


def weight_round_code(weight_dtype) -> int:
    """The `WEIGHT_ROUND` constexpr for a weight declared in `weight_dtype` (a DType or its name)."""
    name = getattr(weight_dtype, "name", weight_dtype)
    try:
        return _WEIGHT_ROUND_CODES[name]
    except KeyError:
        raise ValueError(f"rms_norm: no rounding of the normalised row to a declared weight dtype {name!r} "
                         f"(known: {sorted(_WEIGHT_ROUND_CODES)})") from None
