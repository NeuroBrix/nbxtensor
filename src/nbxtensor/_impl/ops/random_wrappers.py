"""Random wrappers: rand, randn, uniform, multinomial, dropout, the seeded draws. Cut out of wrappers.py by family (M2, 2026-10-29), unchanged; shared launch layer and run context stay in wrappers.py."""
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
from nbxtensor._impl.ops import elementwise_wrappers as _ew
from nbxtensor._impl.ops import reduction_wrappers as _red
from nbxtensor._impl.ops import wrappers as _core
from nbxtensor.backend.runtime import gpu_backend as _gpu_backend


def dropout_wrapper(x, p: float = 0.5, train: bool = False) :
    """Each entry zeroed with probability `p` and the others divided by 1 - p when `train`, drawn from the device's
    random state; the entries themselves otherwise."""
    p = float(p)
    if not 0.0 <= p <= 1.0:
        raise ValueError(f"dropout: p is {p}; a probability lies between 0 and 1")
    x = x.contiguous()
    output = _nt.empty_like(x)
    if x.numel() == 0:
        return output
    if not train or p == 0.0:
        set_device(x)
        dropout_inference_kernel[_ew._1d_grid(x.numel())](x, output, x.numel(), **_ew_meta(x.numel()))
        return output
    if p == 1.0:
        return output.zero_()
    from nbxtensor._impl.ops.index_wrappers import masked_fill
    from nbxtensor._impl.ops.rand_op import rand_kernel, rand_state_kernel
    draw = _nt.empty_like(x, dtype=DType.float32)
    _launch_state_rng(rand_state_kernel, draw, draw.numel(), stateless_kernel=rand_kernel)
    return masked_fill(_ew.mul(x, 1.0 / (1.0 - p)), _ew.lt(draw, p), 0.0)


# ===========================================================================
# RNG OPS - Random number generation via Triton kernels
# ===========================================================================

def _launch_state_rng(kernel, output: Tensor, n: int, *, stateless_kernel=None) -> None:
    """Launch a graph-capturable RNG kernel using the device-resident `(seed, offset)` state tensor.

    When the run stream (`rng_stream.active()`) is armed and `stateless_kernel` is supplied,
    draws use `rng_stream.next_seed()` so `--seed` runs remain reproducible.
    """
    from nbxtensor.random import rng_stream
    if stateless_kernel is not None and rng_stream.active():
        seed = rng_stream.next_seed()
        set_device(output)
        stateless_kernel[_ew._1d_grid(n)](output, n, seed, **_ew_meta(n))
        return
    from nbxtensor.random.device_rng import device_rng_state
    from nbxtensor._impl.ops.rand_op import advance_rng_state_kernel
    state = device_rng_state(output.device)
    set_device(output)
    kernel[_ew._1d_grid(n)](output, n, state, **_ew_meta(n))
    advance_rng_state_kernel[(1,)](state, n)


def _resolve_dtype(raw_dt, default_dt: DType) -> DType:
    """Resolve an optional dtype argument without treating ``DType.float16`` (0) as falsy."""
    if raw_dt is None:
        return default_dt
    return raw_dt if isinstance(raw_dt, DType) else parse_dtype(str(raw_dt))


def rand_wrapper(*args, generator=None, **kwargs) :
    """rand(size, ...) → uniform [0, 1) via Triton kernel."""
    _core.refuse_generator("rand", generator)
    from nbxtensor._impl.ops.rand_op import rand_state_kernel
    from nbxtensor.random.rng_pin import pinned_seed, pinned_uniform
    # ATen signature: rand(SymInt[] size, ...)
    raw_size = args[0] if args else kwargs.get('size')
    size = [] if raw_size is None else raw_size
    if isinstance(size, Tensor):
        size = size.tolist()
    dtype = _resolve_dtype(kwargs.get('dtype'), DType.float32)
    raw_dev = kwargs.get('device')
    device = _gpu_backend() if raw_dev is None else raw_dev
    if pinned_seed() is not None:
        _ew._select_draw_device(device)
        out = Tensor.from_numpy(pinned_uniform(size))
        return out if out._dtype == dtype else out.to(dtype)
    drawn = _ew._stream_draw("uniform", size, dtype, device)
    if drawn is not None:
        return drawn
    output = _nt.empty(size, dtype=dtype, device=device)
    n = output.numel()
    if n == 0:
        return output
    _launch_state_rng(rand_state_kernel, output, n)
    return output


def randn_wrapper(*args, generator=None, **kwargs) :
    """randn(size, ...) → standard normal N(0,1) via Triton kernel."""
    _core.refuse_generator("randn", generator)
    from nbxtensor._impl.ops.rand_op import randn_state_kernel
    raw_size = args[0] if args else kwargs.get('size')
    size = [] if raw_size is None else raw_size
    if isinstance(size, Tensor):
        size = size.tolist()
    dtype = _resolve_dtype(kwargs.get('dtype'), DType.float32)
    raw_dev = kwargs.get('device')
    device = _gpu_backend() if raw_dev is None else raw_dev
    drawn = _ew._stream_draw("normal", size, dtype, device)
    if drawn is not None:
        return drawn
    output = _nt.empty(size, dtype=dtype, device=device)
    n = output.numel()
    if n == 0:
        return output
    _launch_state_rng(randn_state_kernel, output, n)
    return output


def rand_like_wrapper(x, *, generator=None, **kwargs) :
    """rand_like(tensor) → uniform [0, 1) same shape/dtype/device."""
    _core.refuse_generator("rand_like", generator)
    from nbxtensor._impl.ops.rand_op import rand_state_kernel
    dtype = _resolve_dtype(kwargs.get('dtype'), x._dtype)
    raw_dev = kwargs.get('device')
    device = x.device if raw_dev is None else raw_dev
    drawn = _ew._stream_draw("uniform", x.shape, dtype, device)
    if drawn is not None:
        return drawn
    output = _nt.empty(x.shape, dtype=dtype, device=device)
    n = output.numel()
    if n == 0:
        return output
    _launch_state_rng(rand_state_kernel, output, n)
    return output


def randn_like_wrapper(x, *, generator=None, **kwargs) :
    """randn_like(tensor) → standard normal N(0,1) same shape/dtype/device."""
    _core.refuse_generator("randn_like", generator)
    from nbxtensor._impl.ops.rand_op import randn_state_kernel
    from nbxtensor.random.rng_pin import pinned_seed, pinned_normal
    dtype = _resolve_dtype(kwargs.get('dtype'), x._dtype)
    raw_dev = kwargs.get('device')
    device = x.device if raw_dev is None else raw_dev
    if pinned_seed() is not None:
        _ew._select_draw_device(device)
        out = Tensor.from_numpy(pinned_normal(x.shape))
        return out if out._dtype == dtype else out.to(dtype)
    drawn = _ew._stream_draw("normal", x.shape, dtype, device)
    if drawn is not None:
        return drawn
    output = _nt.empty(x.shape, dtype=dtype, device=device)
    n = output.numel()
    if n == 0:
        return output
    _launch_state_rng(randn_state_kernel, output, n)
    return output


def uniform_wrapper(x, low: float = 0.0, high: float = 1.0,
                    *, generator=None) :
    """uniform_(tensor, low, high) → fill with uniform [low, high)."""
    _core.refuse_generator("uniform", generator)
    from nbxtensor._impl.ops.rand_op import rand_kernel, rand_state_kernel
    x = _core._ensure_cuda(x).contiguous()
    n = x.numel()
    if n == 0:
        return x
    _launch_state_rng(rand_state_kernel, x, n, stateless_kernel=rand_kernel)
    # Transform [0,1) → [low, high) in place
    if high - low != 1.0:
        x.copy_(_ew.mul(x, high - low))
    if low != 0.0:
        x.copy_(_ew.add(x, low))
    return x


def multinomial_wrapper(x, num_samples: int,
                        replacement: bool = False, *, generator=None) :
    """multinomial(probs, num_samples) → sampled indices.

    Uses Gumbel-max trick: argmax(log(probs) + Gumbel) = categorical sample.
    Gumbel noise = -log(-log(uniform)).
    """
    from nbxtensor._impl.ops.rand_op import rand_kernel, rand_state_kernel
    _core.refuse_generator("multinomial", generator)
    x = _core._ensure_cuda(x)
    # Normalize probabilities
    probs = x.float()
    if probs.ndim == 1:
        probs = probs.unsqueeze(0)
        squeeze_out = True
    else:
        squeeze_out = False

    batch_size, n_categories = probs.shape

    if num_samples == 1 or not replacement:
        # gumbel = -log(-log(uniform(0,1))): the highest score is one sample, the k highest are k without replacement
        gumbel = _nt.empty_like(probs)
        n = gumbel.numel()
        _launch_state_rng(rand_state_kernel, gumbel, n, stateless_kernel=rand_kernel)
        gumbel = _ew.clamp(gumbel, min_val=1e-10)
        gumbel = _ew.neg(_ew.log_wrapper(_ew.neg(_ew.log_wrapper(gumbel))))
        log_probs = _ew.clamp(_ew.log_wrapper(probs), min_val=-1e30)
        scores = _ew.add(log_probs, gumbel)
        indices = _red.argmax_wrapper(scores, dim=-1, keepdim=True) if num_samples == 1 else \
            _ew.topk_wrapper(scores, num_samples, -1)[1]
    else:
        # with replacement: each sample is a draw of its own
        all_indices = []
        for _ in range(num_samples):
            gumbel = _nt.empty_like(probs)
            n = gumbel.numel()
            _launch_state_rng(rand_state_kernel, gumbel, n, stateless_kernel=rand_kernel)
            gumbel = _ew.clamp(gumbel, min_val=1e-10)
            gumbel = _ew.neg(_ew.log_wrapper(_ew.neg(_ew.log_wrapper(gumbel))))
            log_probs = _ew.clamp(_ew.log_wrapper(probs), min_val=-1e30)
            scores = _ew.add(log_probs, gumbel)
            all_indices.append(_red.argmax_wrapper(scores, dim=-1, keepdim=True))
        indices = _nt.cat(all_indices, dim=-1)

    if squeeze_out:
        indices = indices.squeeze(0)
    return indices.to(DType.int64)
