"""Mixture-of-experts wrappers: the fused MoE launches (dense and wna16). Cut out of wrappers.py by family (M2, 2026-10-29), unchanged; shared launch layer and run context stay in wrappers.py."""
from __future__ import annotations

import nbxtensor.tensor as _nt
import os
import triton
from nbxtensor.ops.autotune_bucket import bucket_of as _bucket_of
from nbxtensor.ops import launch_keys as _lk
from nbxtensor.tensor import Tensor
from nbxtensor.dtype.nbx_dtype import DType, dtype_size
from nbxtensor.memory.allocator import DeviceAllocator
from nbxtensor.backend.runtime import set_device
from nbxtensor.shape import MAX_NDIM as _NBX_MAX_NDIM, broadcast_shapes, max_linear_offset
from nbxtensor.dtype.itemsize import canonical_name
from nbxtensor.dtype.promotion import binary_result, float_math_input
from nbxtensor.dtype.nbx_dtype import parse_dtype
from nbxtensor.backend.capabilities import fa_min_tile as _fa_min_tile
from nbxtensor.backend.capabilities import reduce_tile_max as _reduce_tile_max
from nbxtensor.backend.faults import device_fault_buffer, device_fault_code_cached, fault_channel
from nbxtensor.tensor import _upload_int64_array as _nbx_upload_int64, _saturating_cast as _nbx_saturating_cast
from nbxtensor._impl.ops._configs import sdpa_block_ceiling as _sdpa_block_ceiling
from nbxtensor._impl.ops._configs import sdpa_launch_meta as _sdpa_launch_meta
from nbxtensor._impl.ops.matrix_units import matrix_unit as _matrix_unit
from nbxtensor._impl.ops._configs import matrix_unit_mm_tile as _matrix_unit_mm_tile
from nbxtensor._impl.ops._configs import largest_tile_within_smem as _largest_tile_within_smem
from nbxtensor.backend import launcher as _nbx_launcher
from nbxtensor.backend.launcher import install as _install_launcher
from nbxtensor._impl.ops.relu import relu_forward_kernel
from nbxtensor._impl.ops.silu import silu_forward_kernel
from nbxtensor._impl.ops.gelu import gelu_forward_kernel
from nbxtensor._impl.ops.sigmoid import sigmoid_forward_kernel
from nbxtensor._impl.ops.tanh import tanh_forward_kernel
from nbxtensor._impl.ops.hardsigmoid import hardsigmoid_forward_kernel
from nbxtensor._impl.ops.hardswish import hardswish_forward_kernel
from nbxtensor._impl.ops.leaky_relu import leaky_relu_forward_kernel
from nbxtensor._impl.ops.elu import elu_forward_kernel
from nbxtensor._impl.ops.mish import mish_forward_kernel
from nbxtensor._impl.ops.selu import selu_forward_kernel
from nbxtensor._impl.ops.neg import neg_forward_kernel
from nbxtensor._impl.ops.exp import exp_forward_kernel
from nbxtensor._impl.ops.sin import sin_forward_kernel
from nbxtensor._impl.ops.cos import cos_forward_kernel
from nbxtensor._impl.ops.rsqrt import rsqrt_forward_kernel
from nbxtensor._impl.ops.sqrt import sqrt_forward_kernel
from nbxtensor._impl.ops.abs import abs_forward_kernel
from nbxtensor._impl.ops.log import log_forward_kernel
from nbxtensor._impl.ops.reciprocal import reciprocal_forward_kernel
from nbxtensor._impl.ops.pow import pow_forward_kernel
from nbxtensor._impl.ops.clamp import clamp_forward_kernel
from nbxtensor._impl.ops.erf import erf_forward_kernel
from nbxtensor._impl.ops.copy import copy_forward_kernel
from nbxtensor._impl.ops.add import (
    add_forward_kernel,
    add_scalar_kernel,
    add_scalar_dev_kernel,
    add_bias_broadcast_kernel,
)
from nbxtensor._impl.ops.binary_strided import (
    add_strided_nd_kernel,
    mul_strided_nd_kernel,
    sub_strided_nd_kernel,
    div_strided_nd_kernel,
    add_scalar_strided_nd_kernel,
    mul_scalar_strided_nd_kernel,
)
from nbxtensor._impl.ops.mul import mul_forward_kernel, mul_scalar_kernel, mul_scalar_dev_kernel
from nbxtensor._impl.ops.div import div_forward_kernel, div_scalar_kernel, div_scalar_dev_kernel, int_div_kernel
from nbxtensor._impl.ops.sub import sub_forward_kernel, rsub_forward_kernel
from nbxtensor._impl.ops.where import where_forward_kernel
from nbxtensor._impl.ops.maximum import maximum_forward_kernel
from nbxtensor._impl.ops.minimum import minimum_forward_kernel
from nbxtensor._impl.ops.masked_fill import masked_fill_forward_kernel
from nbxtensor._impl.ops.gt import gt_forward_kernel, gt_scalar_kernel
from nbxtensor._impl.ops.ge import ge_forward_kernel, ge_scalar_kernel
from nbxtensor._impl.ops.lt import lt_forward_kernel, lt_scalar_kernel
from nbxtensor._impl.ops.eq import eq_forward_kernel, eq_scalar_kernel
from nbxtensor._impl.ops.ne import ne_forward_kernel, ne_scalar_kernel
from nbxtensor._impl.ops.layernorm import layer_norm_forward_kernel
from nbxtensor._impl.ops.rmsnorm import rms_norm_forward_kernel
from nbxtensor._impl.ops.softmax import softmax_forward_kernel, softmax_forward_looped_kernel
from nbxtensor._impl.ops.matmul import matmul_kernel, addmm_kernel
from nbxtensor._impl.ops._autotune_policy import NBX_FORCE_FP32_ACCUM
from nbxtensor._impl.ops.fused_moe import fused_moe_kernel, silu_and_mul_kernel, silu_mul_split_kernel
from nbxtensor._impl.ops.dtype_convert import bf16_to_fp16_kernel
from nbxtensor._impl.ops.embedding import embedding_kernel, EMBEDDING_OOB
from nbxtensor._impl.ops.sum import sum_forward_kernel
from nbxtensor._impl.ops.mean import mean_forward_kernel
from nbxtensor._impl.ops.amax import amax_forward_kernel
from nbxtensor._impl.ops.glu import glu_forward_kernel
from nbxtensor._impl.ops.le import le_forward_kernel, le_scalar_kernel
from nbxtensor._impl.ops.softplus import softplus_forward_kernel
from nbxtensor._impl.ops.dropout import dropout_inference_kernel
from nbxtensor._impl.ops.upsample_nearest2d import upsample_nearest2d_kernel
from nbxtensor._impl.ops.groupnorm import group_norm_forward_kernel
from nbxtensor._impl.ops.index_select import index_select_kernel, INDEX_SELECT_OOB
from nbxtensor._impl.ops.triu import triu_kernel, triu_batch_kernel
from nbxtensor._impl.ops.tril import tril_kernel, tril_batch_kernel
from nbxtensor._impl.ops.argmax import argmax_kernel_1, argmax_kernel_2, argmax_kernel_inner
from nbxtensor._impl.ops.argmin import argmin_kernel_1, argmin_kernel_2, argmin_kernel
from nbxtensor._impl.ops.conv2d import conv2d_forward_kernel
from nbxtensor._impl.ops.depthwise_conv2d import depthwise_conv2d_kernel
from nbxtensor._impl.ops.batch_norm import batch_norm_forward_kernel
from nbxtensor._impl.ops.cumsum import scan_part_sum_kernel, add_base_sum_kernel
from nbxtensor._impl.ops.scatter_op import (
    scatter_kernel,
    scatter_add_kernel,
    scatter_reduce_amax_kernel,
    scatter_reduce_amin_kernel,
)
from nbxtensor._impl.ops.gather_op import gather_kernel
from nbxtensor._impl.ops.avg_pool2d import avg_pool2d_forward_kernel
from nbxtensor._impl.ops.max_pool2d import max_pool2d_forward_kernel
from nbxtensor._impl.ops.max_pool3d import max_pool3d_forward_kernel
from nbxtensor._impl.ops.exp2 import exp2_forward_kernel
from nbxtensor._impl.ops.tan import tan_forward_kernel
from nbxtensor._impl.ops.celu import celu_forward_kernel
from nbxtensor._impl.ops.log_sigmoid import log_sigmoid_forward_kernel
from nbxtensor._impl.ops.isfinite import isfinite_forward_kernel
from nbxtensor._impl.ops.isinf import isinf_forward_kernel
from nbxtensor._impl.ops.isnan import isnan_forward_kernel
from nbxtensor._impl.ops.nan_to_num import nan_to_num_forward_kernel
from nbxtensor._impl.ops.threshold import threshold_forward_kernel
from nbxtensor._impl.ops.floor import (
    floor_forward_kernel,
    ceil_forward_kernel,
    round_forward_kernel,
    trunc_forward_kernel,
)
from nbxtensor._impl.ops.addcdiv import addcdiv_forward_kernel
from nbxtensor._impl.ops.addcmul import addcmul_forward_kernel
from nbxtensor._impl.ops.all_reduce import all_kernel_mid, all_kernel_result, all_kernel_dim
from nbxtensor._impl.ops.any_reduce import any_kernel_mid, any_kernel_result, any_kernel_dim
from nbxtensor._impl.ops.bitwise_and import bitwise_and_forward_kernel
from nbxtensor._impl.ops.bitwise_or import bitwise_or_forward_kernel
from nbxtensor._impl.ops.bitwise_not import bitwise_not_forward_kernel
from nbxtensor._impl.ops.logical_and import logical_and_forward_kernel
from nbxtensor._impl.ops.logical_or import logical_or_forward_kernel
from nbxtensor._impl.ops.logical_not import logical_not_forward_kernel
from nbxtensor._impl.ops.lerp import lerp_tensor_forward_kernel, lerp_scalar_head_kernel, lerp_scalar_tail_kernel
from nbxtensor._impl.ops.dot_op import dot_kernel_small, dot_kernel_partial, dot_kernel_reduce
from nbxtensor._impl.ops.flip_op import flip_1d_kernel, flip_strided_kernel
from nbxtensor._impl.ops.cat_op import cat_copy_kernel_4
from nbxtensor._impl.ops.fill_op import fill_kernel
from nbxtensor._impl.ops.arange_op import arange_kernel
from nbxtensor._impl.ops.prod import prod_kernel_mid, prod_kernel_result, prod_kernel
from nbxtensor._impl.ops.min_reduce import min_kernel_mid, min_kernel_result, min_kernel
from nbxtensor._impl.ops.max_reduce import max_kernel_mid, max_kernel_result, max_kernel
from nbxtensor._impl.ops.baddbmm_op import baddbmm_kernel
from nbxtensor._impl.ops.addmv_op import addmv_kernel
from nbxtensor._impl.ops.mse_loss import mse_loss_partial_kernel, mse_loss_reduce_kernel, mse_loss_none_kernel
from nbxtensor._impl.ops.nllloss import nll_loss_forward_kernel
from nbxtensor._impl.ops.std import std_map_kernel, std_reduce_kernel, std_dim_kernel
from nbxtensor._impl.ops.var import var_kernel_1, var_kernel_2, var_welford_kernel
from nbxtensor._impl.ops.index_add import index_add_gather_kernel
from nbxtensor._impl.ops.index_put_op import index_put_kernel, INDEX_PUT_OOB
from nbxtensor._impl.ops.sort_op import (
    radix_sort_histogram_kernel,
    radix_sort_scatter_kernel,
    radix_sort_tile_counts_kernel,
    radix_sort_tile_prefix_kernel,
)
from nbxtensor._impl.ops.rope import rope_forward_kernel
from nbxtensor._impl.ops.pixel_shuffle import pixel_shuffle_kernel, pixel_shuffle_broadcast_aware_kernel
from nbxtensor._impl.ops.pixel_unshuffle import pixel_unshuffle_kernel
from nbxtensor._impl.ops.upsample_bilinear2d import upsample_bilinear2d_kernel
from nbxtensor._impl.ops.adaptive_avg_pool2d import adaptive_avg_pool2d_kernel
from nbxtensor._impl.ops.conv_depthwise2d import conv_depthwise2d_kernel
from nbxtensor._impl.ops.scaled_softmax import scaled_softmax_kernel
from nbxtensor._impl.ops.vector_norm import (
    l2_norm_kernel,
    l1_norm_kernel,
    linf_norm_kernel,
    l0_norm_kernel,
    lp_norm_kernel,
    l2_norm_pass1_kernel,
    l2_norm_pass2_kernel,
    linf_norm_pass1_kernel,
    linf_norm_pass2_kernel,
)
from nbxtensor._impl.ops.addr import addr_kernel
from nbxtensor._impl.ops.logical_xor import logical_xor_kernel
from nbxtensor._impl.ops.bitwise_left_shift import bitwise_left_shift_kernel
from nbxtensor._impl.ops.bitwise_right_shift import bitwise_right_shift_kernel
from nbxtensor._impl.ops.rand_op import rand_kernel, randn_kernel
from nbxtensor._impl.ops.clamp_min import clamp_min_forward_kernel
from nbxtensor._impl.ops.conv_transpose2d import conv_transpose2d_kernel
from nbxtensor._impl.ops.cummax import scan_part_max_kernel
from nbxtensor._impl.ops.cummin import scan_part_min_kernel
from nbxtensor._impl.ops.count_nonzero import count_nonzero_kernel
from nbxtensor._impl.ops.trace_op import trace_kernel
from nbxtensor._impl.ops.linspace_op import linspace_kernel
from nbxtensor._impl.ops.full_op import full_kernel
from nbxtensor._impl.ops.stack_op import stack_copy_kernel
from nbxtensor._impl.ops.repeat_op import repeat_1d_kernel
from nbxtensor._impl.ops.upsample_nearest3d import upsample_nearest3d_kernel
from nbxtensor._impl.ops.weight_norm import weight_norm_kernel_first, weight_norm_kernel_last
from nbxtensor._impl.ops.repeat_interleave import repeat_interleave_tensor_kernel
from nbxtensor._impl.ops.elementwise_launch import ew_meta as _ew_meta, ew_grid as _ew_grid
from nbxtensor.ops import tiling_sizes as _ts
import math
from nbxtensor.backend.runtime import gpu_backend as _gpu_backend



# ===========================================================================
# FUSED MOE WRAPPER
# ===========================================================================

# Block sizes for fused MoE kernel (tuned for decode batch=1)
_MOE_BM = 16
#: the row block the grouped kernel runs at - the block a caller aligns the routing by (`moe_align_block_size`)
MOE_BLOCK_M = _MOE_BM
_MOE_BN = 64
_MOE_BK = 32
_MOE_GROUP = 8


def invoke_fused_moe(
    hidden_states,            # Tensor [M, K] - activations
    expert_ptrs,              # Tensor [E] int64 - absolute expert weight pointers
    output,                   # Tensor [M * top_k, N] - pre-allocated output
    topk_weights,             # Tensor [M * top_k] - flat routing scores
    sorted_token_ids,         # Tensor [num_tokens_post_padded] - sorted indices
    expert_ids,               # Tensor [num_blocks] - expert per BLOCK_M group
    num_tokens_post_padded,   # Tensor [1] - total sorted entries
    N, K,                     # output dim, reduction dim
    stride_bk, stride_bn,    # weight strides (shared by all experts)
    top_k,                    # int
    mul_routed_weight=False,
    topk_divide=True,
):
    """Launch fused MoE grouped GEMM kernel (absolute pointer table).

    One kernel launch handles ALL experts. Each expert's weight pointer is
    stored as an absolute int64 in the table - no offset arithmetic.
    """
    M = hidden_states.shape[0]
    # num_valid_tokens MUST be the true assignment count (tokens × top_k)
    # - topk_weights is [M_tokens * top_k] on every pass. Deriving it
    # from hidden_states.shape[0] was correct for the gate/up passes
    # (input [M_tokens, K]) but WRONG for the down pass (input
    # `activated` is [padded, N]): the inflated bound turned the
    # sentinel lanes' token_mask TRUE, and the moe_weight load
    # (mul_routed_weight, down pass only) read past the [n] routing
    # buffer - a layout-dependent Warp Illegal Address, named by the
    # CUDA coredump at fused_moe.py:107 on the Qwen3-Omni audio leg
    # (immune to every sync barrier, hidden under CUDA_LAUNCH_BLOCKING
    # because the heap layout - not timing - decided whether the OOB
    # page was mapped).
    grid, args, kwargs = _fused_moe_launch(hidden_states, expert_ptrs, output, topk_weights, sorted_token_ids,
                                           expert_ids, num_tokens_post_padded, N, K, stride_bk, stride_bn, top_k,
                                           mul_routed_weight, topk_divide)
    set_device(hidden_states)
    fused_moe_kernel[grid](*args, **kwargs)


def _fused_moe_launch(hidden_states, expert_ptrs, output, topk_weights, sorted_token_ids, expert_ids,
                      num_tokens_post_padded, N, K, stride_bk, stride_bn, top_k, mul_routed_weight, topk_divide):
    """(grid, args, kwargs) of `fused_moe_kernel` for this launch - one definition for the launch and for the key its
    route reads (`fused_moe_unit_tile`)."""
    M = hidden_states.shape[0]
    num_valid_tokens = topk_weights.shape[0]
    EM = sorted_token_ids.shape[0]
    if M < _MOE_BM:
        EM = min(EM, M * top_k * _MOE_BM)
    # the tile beyond the alignment's row block is the key's certified configuration (`fused_moe._FUSED_MOE_CONFIGS`)
    grid = lambda META: (triton.cdiv(EM, _MOE_BM) * triton.cdiv(N, META['BLOCK_SIZE_N']),)    # noqa: E731
    args = (hidden_states, expert_ptrs, output, topk_weights, sorted_token_ids, expert_ids, num_tokens_post_padded,
            N, K, EM, num_valid_tokens, _lk.bucket_of("M", num_valid_tokens), expert_ptrs.numel(),
            hidden_states.stride(0), hidden_states.stride(1), stride_bk, stride_bn, output.stride(0), output.stride(1))
    kwargs = dict(BLOCK_SIZE_M=_MOE_BM, MUL_ROUTED_WEIGHT=mul_routed_weight, top_k=top_k,
                  compute_type=hidden_states.dtype, TOPK_DIVIDE=topk_divide)
    return grid, args, kwargs


def launch_fused_moe(hidden_states, expert_ptrs, output, topk_weights, aligned_at, N, K, stride_bk, stride_bn, top_k,
                     mul_routed_weight=False, topk_divide=True):
    """One grouped-GEMM pass on the kernel THE RULE gives it (`fused_moe_unit_tile`): the matrix unit at its tile, the
    FMA kernel otherwise. Every caller launches through here, whatever share of the layer it computes (the whole, a
    run of an expert store, one device's experts): two shares on two kernels would not add up to the whole's bytes.

    `aligned_at(block_m)`: the share's routing aligned at that row block, (sorted ids, block experts, padded count) -
    the unit's tile has its own; asked twice for one block, it answers with the same alignment."""
    dims = (N, K, stride_bk, stride_bn, top_k)
    flags = dict(mul_routed_weight=mul_routed_weight, topk_divide=topk_divide)
    aligned = aligned_at(_MOE_BM)
    tile = fused_moe_unit_tile(hidden_states, expert_ptrs, output, topk_weights, *aligned, *dims, **flags)
    if tile is None:
        invoke_fused_moe(hidden_states, expert_ptrs, output, topk_weights, *aligned, *dims, **flags)
        return
    invoke_fused_moe_m8n8k4(hidden_states, expert_ptrs, output, topk_weights, *aligned_at(int(tile["block_m"])), *dims,
                            tile, **flags)


def fused_moe_unit_tile(hidden_states, expert_ptrs, output, topk_weights, sorted_token_ids, expert_ids,
                        num_tokens_post_padded, N, K, stride_bk, stride_bn, top_k, mul_routed_weight=False,
                        topk_divide=True):
    """The matrix unit's tile (a `matrix_unit.mm` row) a fused MoE launch runs at, or None for the FMA kernel. THE RULE
    decides, never a timing: experts of the unit's operand dtype (no split) on a profile that declares a unit run on
    it, with a certificate or without one; the certificate picks only among the unit's own tiles
    (`autotune_certified.ruled_unit_tile`) and an entry naming the FMA kernel is refused by name. A census shadow and the
    certifier's sweep take the FMA kernel (the unit's tiles are measured beside it, `matrix_unit_runs`). The
    arguments are `invoke_fused_moe`'s at the FMA alignment."""
    from nbxtensor.ops import autotune_certified as _cert
    from nbxtensor.ops.launch_observer import launch_observer
    tiles = fused_moe_unit_tiles(hidden_states)
    if not tiles:
        return None
    if launch_observer().active() or _cert.certifying():
        return None
    _grid, args, kwargs = _fused_moe_launch(hidden_states, expert_ptrs, output, topk_weights, sorted_token_ids,
                                            expert_ids, num_tokens_post_padded, N, K, stride_bk, stride_bn, top_k,
                                            mul_routed_weight, topk_divide)
    return _cert.ruled_unit_tile(fused_moe_kernel, args, kwargs, tiles[0], tiles)


def fused_moe_unit_tiles(hidden_states):
    """The matrix-unit tiles a fused MoE launch on these activations can run at (`matrix_unit.mm` of the profile in
    force, the unit's operand dtype only): the candidates its certification measures beside the FMA kernel."""
    from nbxtensor._impl.ops.matrix_units import matrix_unit
    from nbxtensor.ops.autotune_certified import _UNIT_TILE_FIELDS
    if hidden_states.nbx_dtype != DType.float16:
        return []
    return [{f: int(row[f]) for f in _UNIT_TILE_FIELDS} for row in ((matrix_unit() or {}).get("mm") or [])]


def invoke_fused_moe_m8n8k4(hidden_states, expert_ptrs, output, topk_weights, sorted_token_ids, expert_ids,
                            num_tokens_post_padded, N, K, stride_bk, stride_bn, top_k, tile, mul_routed_weight=False,
                            topk_divide=True):
    """`invoke_fused_moe` on the m8n8k4 matrix unit (`fused_moe_m8n8k4_kernel`) at `tile`; the routing aligned at the
    tile's rows (`moe_align_block_size(..., tile["block_m"], ...)`)."""
    from nbxtensor._impl.ops.fused_moe_m8n8k4 import fused_moe_m8n8k4_kernel
    from nbxtensor._impl.ops.matmul_m8n8k4 import mm_layouts
    BM, BN, BK = int(tile["block_m"]), int(tile["block_n"]), int(tile["block_k"])
    WM, WN = int(tile["warps_m"]), int(tile["warps_n"])
    EM = sorted_token_ids.shape[0]
    b_k_contig = stride_bk == 1 and N > 1
    set_device(hidden_states)
    fused_moe_m8n8k4_kernel[(triton.cdiv(EM, BM) * triton.cdiv(N, BN),)](
        hidden_states, expert_ptrs, output, topk_weights, sorted_token_ids, expert_ids, num_tokens_post_padded,
        N, K, EM, topk_weights.shape[0],
        hidden_states.stride(0), hidden_states.stride(1), stride_bk, stride_bn, output.stride(0), output.stride(1),
        MUL_ROUTED_WEIGHT=bool(mul_routed_weight), TOP_K=int(top_k), TOPK_DIVIDE=bool(topk_divide),
        B_K_CONTIG=b_k_contig, MB=BM // 16, NB=BN // 16, BK=BK, GROUP_M=int(tile["group_m"]),
        num_warps=WM * WN, **mm_layouts(BM // 16, BN // 16, WM, WN, BK, b_k_contig))


def invoke_fused_moe_wna16(
    hidden_states,            # Tensor [M, K] - activations
    qw_ptrs, sc_ptrs, mn_ptrs,  # Tensor [E] int64 - triplet tables
    output,
    topk_weights,
    sorted_token_ids,
    expert_ids,
    num_tokens_post_padded,
    N, K,
    stride_qk, stride_qn,     # packed int32 strides
    stride_sg, stride_sn,     # scales/mins strides
    top_k,
    mul_routed_weight=False,
    topk_divide=True,
):
    """Launch the W4 fused MoE grouped GEMM (int4-g128-asym experts,
    in-register dequant - byte-gated vs fused_moe_fp32b_kernel).
    Same launch contract as invoke_fused_moe; _MOE_BK (32) divides the
    quant group (128) so a K-tile never crosses a group boundary."""
    from nbxtensor._impl.ops.fused_moe import fused_moe_wna16_kernel
    M = hidden_states.shape[0]
    num_valid_tokens = topk_weights.shape[0]
    EM = sorted_token_ids.shape[0]
    if M < _MOE_BM:
        EM = min(EM, M * top_k * _MOE_BM)
    grid = (triton.cdiv(EM, _MOE_BM) * triton.cdiv(N, _MOE_BN),)
    set_device(hidden_states)

    fused_moe_wna16_kernel[grid](
        hidden_states, qw_ptrs, sc_ptrs, mn_ptrs, output,
        topk_weights,
        sorted_token_ids, expert_ids, num_tokens_post_padded,
        N, K, EM, num_valid_tokens,
        hidden_states.stride(0), hidden_states.stride(1),
        stride_qk, stride_qn,
        stride_sg, stride_sn,
        output.stride(0), output.stride(1),
        BLOCK_SIZE_M=_MOE_BM, BLOCK_SIZE_N=_MOE_BN, BLOCK_SIZE_K=_MOE_BK,
        GROUP_SIZE_M=_MOE_GROUP,
        MUL_ROUTED_WEIGHT=mul_routed_weight,
        top_k=top_k,
        compute_type=hidden_states.dtype,
        QGROUP=128, QPACK=8,
        TOPK_DIVIDE=topk_divide,
        num_warps=4, num_stages=2,
    )


# ===========================================================================
# The routing's alignment and the one-token half band (launchers)
# ===========================================================================

def moe_align_block_size(topk_ids_flat, block_size, num_experts, device_idx, pairs=None):
    """Sort tokens by expert, pad to block_size alignment - ON DEVICE.

    A stable counting sort in constant-tuple Triton kernels (ops/moe_align.py: count per chunk, scan, sentinel
    fill, scatter) replaces a host path (D2H of topk_ids -> numpy sort -> H2D of tables): the routing tables are
    recomputed from the CURRENT router output at every launch, which removes one D2H sync per MoE layer per step AND
    makes the MoE band replay-eligible (the host D2H was a structural plan-breaker at recording). The deterministic
    rank (the chunk's base plus the earlier pairs of the same expert in the chunk) preserves the host sort's exact
    token order, and its cost grows linearly with the pairs.

    Outputs are sized on the shape-derived worst case min(n*BS, n + E*(BS-1)) rounded up to BS; the TRUE total lives
    only in the device scalar (every fused variant early-exits on it - the launch grids depend on host shapes alone,
    never on routing data).

    Args:
        topk_ids_flat: Tensor [M * top_k] - flat expert indices
        block_size: BLOCK_SIZE_M for the fused kernel
        num_experts: total number of experts
        device_idx: GPU device for output tensors
        pairs: the layer's (token, expert) pairs, the key's length class (`launch_keys.moe_align_launches`) - the ids'
            count unless this is one card's share of a layer split across cards

    Returns:
        sorted_token_ids: Tensor [max_total] - token indices sorted by expert (sentinel n beyond each expert's
            true count)
        expert_ids: Tensor [max_blocks] - expert id per block (-1 pad)
        num_tokens_post_padded: Tensor [1] - total entries after padding
    """
    from nbxtensor._impl.ops import moe_align as _align
    from nbxtensor.ops.launch_keys import moe_align_classes

    n = topk_ids_flat.numel()
    bs = int(block_size)
    bound = min(n * bs, n + num_experts * (bs - 1))
    max_total = ((bound + bs - 1) // bs) * bs
    max_blocks = max_total // bs
    # the tile widths and warps of each kernel are its key's certified configuration (ops/moe_align.py), keyed by
    # the layer's pairs (`launch_keys.moe_align_launches`)
    BE, nb = moe_align_classes(num_experts, n if pairs is None else pairs)
    chunks = triton.cdiv(n, _align.CHUNK)

    DeviceAllocator.set_device(device_idx)
    dev = f"{_gpu_backend()}:{device_idx}"
    sorted_ids = _nt.empty((max_total,), dtype=DType.int64, device=dev)
    expert_ids = _nt.empty((max_blocks,), dtype=DType.int64, device=dev)
    num_post_pad = _nt.empty((1,), dtype=DType.int64, device=dev)
    counts_ws = _nt.empty((chunks * BE,), dtype=DType.int64, device=dev)
    base_ws = _nt.empty((chunks * BE,), dtype=DType.int64, device=dev)
    offsets_ws = _nt.empty((num_experts,), dtype=DType.int64, device=dev)
    padded_ws = _nt.empty((num_experts,), dtype=DType.int64, device=dev)

    ids = topk_ids_flat.contiguous()
    set_device(sorted_ids)
    _align.launch(ids, counts_ws, base_ws, offsets_ws, padded_ws, sorted_ids, expert_ids, num_post_pad, n, max_total,
                  bs, BE, num_experts, nb)

    return sorted_ids, expert_ids, num_post_pad


def moe_decode_vec_half_pass(hidden_states, tables, dev, flat_indices, flat_scores, top_k, K, N_gate, bf16,
                             activation: str = "silu"):
    """The SIMT decode band for half-precision experts (`moe_decode_vec` half kernels): gateup with gated activation
    (`activation` in "silu", "gelu", "gelu_tanh"), the down projection with the expert axis on the grid writing
    router-weighted partials, their fixed-order sum. hidden [1, K] -> [1, K] in hidden's dtype. `tables`: the experts'
    pointer tables and strides per device (`gate_ptrs[dev]`, `up_ptrs[dev]`, `down_ptrs[dev]`,
    `gate_stride_bk/bn[dev]`, `down_stride_bk/bn[dev]`), indexed by what `flat_indices` holds - an expert's number, or
    its slot."""
    from nbxtensor._impl.ops.moe_decode_vec import (
        moe_activation_code,
        moe_gateup_vec_half_kernel,
        moe_down_split_vec_half_kernel,
        moe_part_reduce_kernel,
    )

    act = moe_activation_code(activation)
    dt = hidden_states.nbx_dtype
    x = hidden_states.reshape(K)
    h = _nt.empty((top_k, N_gate), dtype=DType.float32, device=f"{_gpu_backend()}:{dev}")
    part = _nt.empty((top_k, K), dtype=DType.float32, device=f"{_gpu_backend()}:{dev}")
    out32 = _nt.empty((K,), dtype=DType.float32, device=f"{_gpu_backend()}:{dev}")
    set_device(h)
    # the tiles are each key's certified configuration (`moe_decode_vec._HALF_VEC_CONFIGS`, `_PART_REDUCE_CONFIGS`)
    moe_gateup_vec_half_kernel[lambda META: (top_k, triton.cdiv(N_gate, META["BLOCK_N"]))](
        x, flat_indices, tables.gate_ptrs[dev], tables.up_ptrs[dev], h, K, N_gate,
        tables.gate_stride_bk[dev], tables.gate_stride_bn[dev], top_k, W_BF16=bool(bf16), ACTIVATION=act)
    moe_down_split_vec_half_kernel[lambda META: (top_k, triton.cdiv(K, META["BLOCK_N"]))](
        h, flat_indices, flat_scores, tables.down_ptrs[dev], part, N_gate, K,
        tables.down_stride_bk[dev], tables.down_stride_bn[dev], top_k, W_BF16=bool(bf16))
    moe_part_reduce_kernel[lambda META: (triton.cdiv(K, META["BLOCK_N"]),)](part, out32, K, TOP_K=top_k)
    return out32.to(dt).reshape(1, K)


#: the quantization group the int4 one-token band's kernels read (their GROUP): a layer's experts take the band only
#: when their scales say they were quantized in groups of this many
MOE_INT4_GROUP = 128
_INT4_PACK = 8              # int4 values in one int32 word (the kernels' PACK)
# The int4 band's launch, adopted 2026-08-25 on a V100 (locked 1290 MHz, interleaved n=5): BLOCK_N 32 for the gate/up
# tile (71 us a call against 87.5 at 64; 16, BLOCK_K 256, 2 or 8 warps all slower), BLOCK_K 128, 4 warps, one stage; the
# down projection at the gate/up tile and warps. Hand-measured, never certified: these kernels have no census row (an
# open point, 2026-11-12). They were the defaults of six environment overrides in the engine (NBX_MOEV_BN, _BK,
# _WARPS, _BND, _WARPS_D, _STAGES), removed when the band moved here: no environment changes a kernel's launch.
_INT4_BAND_BLOCK_N = 32
_INT4_BAND_BLOCK_K = 128
_INT4_BAND_WARPS = 4
_INT4_BAND_DOWN_BLOCK_N = _INT4_BAND_BLOCK_N
_INT4_BAND_DOWN_WARPS = _INT4_BAND_WARPS
_INT4_BAND_STAGES = 1


def moe_decode_vec_int4_pass(hidden_states, tables, dev, flat_indices, flat_scores, top_k, K, N_gate, split_down,
                             activation: str = "silu"):
    """The SIMT decode band for int4-g128 experts (`moe_decode_vec` int4 kernels): gateup with gated activation
    (`activation` in "silu", "gelu", "gelu_tanh"), then the down projection - `split_down`: the expert axis on the
    grid writing router-weighted partials and their fixed-order sum (adopted 2026-08-25); else the first pass's fused
    down combine. hidden [1, K] -> [1, K] in hidden's dtype; `flat_indices` [top_k] int64, `flat_scores` [top_k];
    `tables` carries the quantized pointer tables per device (`q_tables`). The kernels are imported at each call, so a
    caller counting their launches sees them."""
    from nbxtensor._impl.ops.moe_decode_vec import (
        moe_activation_code,
        moe_gateup_vec_kernel,
        moe_down_combine_vec_kernel,
        moe_down_split_vec_kernel,
        moe_part_reduce_kernel,
    )

    act = moe_activation_code(activation)
    dt = hidden_states.nbx_dtype
    x = hidden_states.reshape(K)
    h = _nt.empty((top_k, N_gate), dtype=DType.float32, device=f"{_gpu_backend()}:{dev}")
    out32 = _nt.empty((K,), dtype=DType.float32, device=f"{_gpu_backend()}:{dev}")
    set_device(h)
    _int4_gateup(moe_gateup_vec_kernel, x, flat_indices, tables, dev, h, (top_k, K, N_gate), activation=act)
    if split_down:
        part = _nt.empty((top_k, K), dtype=DType.float32, device=f"{_gpu_backend()}:{dev}")
        _int4_down(moe_down_split_vec_kernel, (top_k, triton.cdiv(K, _INT4_BAND_DOWN_BLOCK_N)), {},
                   (h, flat_indices, flat_scores), tables, dev, part, (N_gate, K))
        moe_part_reduce_kernel[lambda META: (triton.cdiv(K, META['BLOCK_N']),)](part, out32, K, TOP_K=top_k)
        return out32.to(dt).reshape(1, K)
    _int4_down(moe_down_combine_vec_kernel, (triton.cdiv(K, _INT4_BAND_DOWN_BLOCK_N),), {"TOP_K": top_k},
               (h, flat_indices, flat_scores), tables, dev, out32, (N_gate, K))
    return out32.to(dt).reshape(1, K)


def _int4_gateup(kernel, x, flat_indices, tables, dev, h, dims, activation: int = 0):
    top_k, K, N_gate = dims
    g_sc, g_mn, sg, sn = tables.q_tables["gate"][dev]
    u_sc, u_mn, _, _ = tables.q_tables["up"][dev]
    kernel[(top_k, triton.cdiv(N_gate, _INT4_BAND_BLOCK_N))](
        x, flat_indices,
        tables.gate_ptrs[dev], g_sc, g_mn,
        tables.up_ptrs[dev], u_sc, u_mn,
        h, K, N_gate,
        tables.gate_stride_bk[dev], tables.gate_stride_bn[dev],
        sg, sn,
        BLOCK_N=_INT4_BAND_BLOCK_N, BLOCK_K=_INT4_BAND_BLOCK_K, GROUP=MOE_INT4_GROUP, PACK=_INT4_PACK,
        ACTIVATION=activation,
        num_warps=_INT4_BAND_WARPS, num_stages=_INT4_BAND_STAGES)


def _int4_down(kernel, grid, top_k_arg, inputs, tables, dev, out, dims):
    """The down projection's launch: the split kernel (grid (top_k, cdiv(K, BLOCK_N)), its partials into `out`) or the
    fused combine (grid (cdiv(K, BLOCK_N),), `TOP_K` given, the sum into `out`)."""
    N_gate, K = dims
    h, flat_indices, flat_scores = inputs
    d_sc, d_mn, dsg, dsn = tables.q_tables["down"][dev]
    kernel[grid](
        h, flat_indices, flat_scores,
        tables.down_ptrs[dev], d_sc, d_mn,
        out, N_gate, K,
        tables.down_stride_bk[dev], tables.down_stride_bn[dev],
        dsg, dsn,
        **top_k_arg, BLOCK_N=_INT4_BAND_DOWN_BLOCK_N, BLOCK_K=_INT4_BAND_BLOCK_K, GROUP=MOE_INT4_GROUP,
        PACK=_INT4_PACK, num_warps=_INT4_BAND_DOWN_WARPS, num_stages=_INT4_BAND_STAGES)
