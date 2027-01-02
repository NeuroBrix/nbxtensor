"""Loss wrappers: MSE, NLL, cross-entropy. Cut out of wrappers.py by family (M2, 2026-10-29), unchanged; shared launch layer and run context stay in wrappers.py."""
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
from nbxtensor.dtype.itemsize import canonical_name, kind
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
from nbxtensor._impl.ops import elementwise_wrappers as _ew
from nbxtensor._impl.ops import reduction_wrappers as _red
from nbxtensor._impl.ops import wrappers as _core


# ---------------------------------------------------------------------------
# MSE Loss
# ---------------------------------------------------------------------------

def mse_loss_wrapper(input, target,
                     reduction: int = 1) :
    """MSE Loss of two real floating tensors broadcast to one shape, in `input`'s dtype. reduction: 0=none, 1=mean,
    2=sum. Over no element at all: an empty tensor, NaN (0 / 0) and 0."""
    import math
    for name, t in (("input", input), ("target", target)):
        if kind(canonical_name(t._dtype)) != "float":
            raise TypeError(f"mse_loss: {name} holds {canonical_name(t._dtype)}; a squared error is taken between real "
                            f"floating tensors: cast it first")
    try:
        shape = tuple(broadcast_shapes(tuple(input.shape), tuple(target.shape)))
    except (ValueError, RuntimeError) as refused:
        raise ValueError(f"mse_loss: an input of shape {tuple(input.shape)} and a target of shape "
                         f"{tuple(target.shape)} do not broadcast to one shape") from refused
    _core.refuse_apart("mse_loss", input=input, target=target)
    if math.prod(shape) == 0:
        if reduction == 0:
            return _nt.empty(shape, dtype=input.nbx_dtype, device=input.device)
        from nbxtensor.functional.creation import full
        return full([], float("nan") if reduction == 1 else 0.0, dtype=input.nbx_dtype, device=input.device)
    input, target = (t if tuple(t.shape) == shape else t.expand(*shape) for t in (input, target))
    input, target = input.contiguous(), target.contiguous()
    if reduction == 0:
        output = _nt.empty_like(input)
        set_device(input)
        mse_loss_none_kernel[_ew._1d_grid(input.numel())](
            input, target, output, input.numel(),
            **_ew_meta(input.numel()))
        return output

    M = input.numel()
    BLOCK_SIZE = triton.next_power_of_2(math.ceil(math.sqrt(M)))
    mid_size = triton.cdiv(M, BLOCK_SIZE)
    BLOCK_MID = triton.next_power_of_2(mid_size)
    mid = _nt.empty(mid_size, dtype=DType.float32, device=input.device)
    out = _nt.empty([], dtype=DType.float32, device=input.device)
    set_device(input)
    mse_loss_partial_kernel[(mid_size,)](
        input, target, mid, M, BLOCK_SIZE=BLOCK_SIZE, reduction=reduction)
    set_device(mid)
    mse_loss_reduce_kernel[(1,)](mid, out, mid_size, BLOCK_MID=BLOCK_MID)
    return out.to(input.nbx_dtype)


# ---------------------------------------------------------------------------
# NLL Loss
# ---------------------------------------------------------------------------

def nll_loss_wrapper(input, target,
                     weight=None, reduction: int = 1,
                     ignore_index: int = -100) :
    """aten::nll_loss: the negative log-likelihood of the classes `target` [N, *] under the log-probabilities `input`
    [N, C, *] (or [C] and one class), rows of class `ignore_index` left out. reduction: 0=none, 1=mean, 2=sum. Over no
    row at all: an empty tensor, NaN (0 / 0) and 0."""
    if input.ndim == 0:
        raise ValueError("nll_loss: the input has no axis of classes")
    C = input.shape[0] if input.ndim == 1 else input.shape[1]
    rows = tuple(input.shape[:1] + input.shape[2:]) if input.ndim > 1 else ()
    if tuple(target.shape) != rows and not (input.ndim == 1 and tuple(target.shape) == (1,)):
        raise ValueError(f"nll_loss: an input of shape {tuple(input.shape)} takes a target of shape {rows}, "
                         f"not {tuple(target.shape)}")
    rows = tuple(target.shape)
    if math.prod(rows) == 0:
        if reduction == 0:
            return _nt.empty(rows, dtype=input.nbx_dtype, device=input.device)
        from nbxtensor.functional.creation import full
        return full([], float("nan") if reduction == 1 else 0.0, dtype=input.nbx_dtype, device=input.device)
    input = (input if input.ndim < 3 else input.movedim(1, -1)).contiguous().view(-1, C)
    target = target.contiguous().view(-1)
    N = target.shape[0]

    BLOCK_N = min(triton.next_power_of_2(N), 4096)
    num_blocks = triton.cdiv(N, BLOCK_N)

    if reduction == 0:
        out = _nt.zeros(N, dtype=DType.float32, device=input.device)
    elif reduction == 1:
        # [sum_loss, sum_weight, counter, final_result]
        out = _nt.zeros(4, dtype=DType.float32, device=input.device)
    else:
        out = _nt.zeros(1, dtype=DType.float32, device=input.device)

    wgt_ptr = weight.contiguous() if weight is not None else None

    set_device(input)
    nll_loss_forward_kernel[(num_blocks,)](
        input, target, wgt_ptr, out,
        ignore_index, N, C,
        reduction=reduction, BLOCK_N=BLOCK_N,
    )

    if reduction == 0:
        return out.to(input.nbx_dtype).view(rows)
    elif reduction == 1:
        return out[3].to(input.nbx_dtype)
    else:
        return out[0].to(input.nbx_dtype)


# ---------------------------------------------------------------------------
# Cross Entropy Loss
# ---------------------------------------------------------------------------

def cross_entropy_wrapper(input, target, weight=None, reduction: int = 1, ignore_index: int = -100,
                          label_smoothing: float = 0.0) :
    """aten::cross_entropy_loss of the classes `target` [N, *] under the scores `input` [N, C, *] (or [C] and one
    class): the negative log-likelihood of log_softmax(input), rows of class `ignore_index` left out. `label_smoothing`
    spreads that part of each row over every class. reduction: 0=none, 1=mean, 2=sum. A target of class probabilities
    is refused by name."""
    from nbxtensor._impl.ops.attention_wrappers import log_softmax
    if target.is_floating_point():
        _core.refuse_argument("cross_entropy_loss", "target", target.nbx_dtype.name, "it takes class numbers, not probabilities")
    asked, rows = input.nbx_dtype, list(target.shape)
    classes = input.shape[0] if input.ndim == 1 else input.shape[1]
    scores = input if input.ndim < 3 else input.movedim(1, -1)
    logp = log_softmax(scores.contiguous().view(-1, classes).to(DType.float32), -1)
    target = target.contiguous().view(-1)
    weight = None if weight is None else weight.to(DType.float32)
    each = nll_loss_wrapper(logp, target, weight, 0, ignore_index)
    kept = _ew.ne(target, ignore_index).to(DType.float32)
    if label_smoothing:
        spread = _ew.neg(_red.sum_wrapper(logp if weight is None else _ew.mul(logp, weight), -1))
        each = _ew.add(_ew.mul(each, 1.0 - label_smoothing), _ew.mul(_ew.mul(spread, kept), label_smoothing / classes))
    if reduction == 0:
        return each.to(asked).view(rows)
    total = _red.sum_wrapper(each)
    if reduction == 1:
        if weight is not None:                                   # the mean is over the weights of the rows kept
            kept = _ew.neg(nll_loss_wrapper(_nt.ones_like(logp), target, weight, 0, ignore_index))
        total = _ew.div(total, _red.sum_wrapper(kept))
    return total.to(asked)
