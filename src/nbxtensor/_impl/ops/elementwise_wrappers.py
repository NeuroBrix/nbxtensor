"""Element-wise wrappers: activations, unary and binary arithmetic, comparisons, bitwise and logical ops, interpolation, the device bf16->fp16 conversion. Cut out of wrappers.py by family (M2, 2026-10-29), unchanged; shared launch layer and run context stay in wrappers.py."""
from __future__ import annotations

import nbxtensor.tensor as _nt
import functools
import os
from collections import OrderedDict
import numpy as np
import triton
import nbxtensor._impl.ops._launch_seam  # noqa: F401  this module's launches go through nbxtensor's launcher
from nbxtensor.ops.autotune_bucket import bucket_of as _bucket_of
from nbxtensor.ops import launch_keys as _lk
from nbxtensor.tensor import Tensor
from nbxtensor.dtype.nbx_dtype import DType
from nbxtensor.memory.allocator import DeviceAllocator
from nbxtensor.backend.launch_grid import block_within
from nbxtensor.backend.runtime import set_device
from nbxtensor.shape import MAX_NDIM as _NBX_MAX_NDIM, broadcast_shapes, is_one_run, max_linear_offset
from nbxtensor.dtype.itemsize import canonical_name, kind
from nbxtensor.dtype.promotion import binary_result, float_math_input, zero_dim_result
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
from nbxtensor._impl.ops.lstm import lstm_cell_step_kernel
from nbxtensor._impl.ops.hardsigmoid import hardsigmoid_forward_kernel
from nbxtensor._impl.ops.hardswish import hardswish_forward_kernel
from nbxtensor._impl.ops.leaky_relu import leaky_relu_forward_kernel
from nbxtensor._impl.ops.prelu import prelu_forward_kernel
from nbxtensor._impl.ops.elu import elu_forward_kernel
from nbxtensor._impl.ops.mish import mish_forward_kernel
from nbxtensor._impl.ops.selu import selu_forward_kernel
from nbxtensor._impl.ops.neg import neg_forward_kernel
from nbxtensor._impl.ops.exp import exp_forward_kernel
from nbxtensor._impl.ops.sin import sin_forward_kernel
from nbxtensor._impl.ops.cos import cos_forward_kernel
from nbxtensor._impl.ops.rsqrt import rsqrt_forward_kernel
from nbxtensor._impl.ops.sqrt import sqrt_forward_kernel
from nbxtensor._impl.ops.abs import abs_complex_kernel, abs_forward_kernel
from nbxtensor._impl.ops.log import log_forward_kernel
from nbxtensor._impl.ops.log10 import log10_forward_kernel
from nbxtensor._impl.ops.log2 import log2_forward_kernel
from nbxtensor._impl.ops.reciprocal import reciprocal_forward_kernel
from nbxtensor._impl.ops.pow import pow_elements_kernel, pow_forward_kernel, pow_scalar_base_kernel, pow_whole_kernel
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
    elements_strided_nd_kernel,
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
from nbxtensor._impl.ops import attention_wrappers as _attn
from nbxtensor._impl.ops import index_wrappers as _idx
from nbxtensor._impl.ops import linalg_wrappers as _la
from nbxtensor._impl.ops import random_wrappers as _rnd
from nbxtensor._impl.ops import reduction_wrappers as _red
from nbxtensor._impl.ops import shape_wrappers as _shp
from nbxtensor._impl.ops import wrappers as _core
from nbxtensor.backend.runtime import gpu_backend as _gpu_backend


# A run of a Triton sequence (both engines say so at entry, `begin_run`): the
# caches that live for one run empty here. `_ROPE_TABLES`: the step's rotary
# tables widened ONCE per run - the graph hands every layer its own view of one
# base tensor, and each layer widened it again (2 × the layer count a token).
# Keyed by the base object's identity, held strongly for the run so the id
# cannot be reused; a later view of another base is another entry; nothing
# outlives the run (the arena may reuse the base's slot after its last read,
# and no consumer reads a view of it after that by construction).
_RUN_EPOCH = 0
_ROPE_TABLES: dict = {}


def begin_run() -> None:
    """A Triton sequence's run begins: the per-run caches empty."""
    global _RUN_EPOCH
    _RUN_EPOCH += 1
    _ROPE_TABLES.clear()


def _widened_once_per_run(t, target):
    """`t.to(target)` computed once per run for a base tensor and its view geometry."""
    base = t._base if getattr(t, "_base", None) is not None else t
    key = (id(base), t.data_ptr(), tuple(t.shape), tuple(t._strides), t.nbx_dtype)
    hit = _ROPE_TABLES.get(key)
    if hit is not None and hit[0] is base:
        return hit[1]
    widened = t.to(target)
    _ROPE_TABLES[key] = (base, widened)
    return widened


def _1d_grid(n_elements):
    """Grid for element-wise (memory-bound) kernels, at the certified tile of the count's class (`_ew_meta`)."""
    return _ew_grid(n_elements)                 # a function of the launch's tile (elementwise_launch.ew_grid_of)


def _launch_elements(kernel, op, a, b, output, n, walk, **options):
    """`a` op `b` into `output`: the flat `kernel` when both are contiguous at its shape (no `walk`), else the kernel
    that reads each by its strides, `op` naming the same expression (`_core._walk`)."""
    if walk is None:
        kernel[_1d_grid(n)](a, b, output, n, **options, **_ew_meta(n))
    else:
        shape, (a_strides, b_strides), ndim = walk
        elements_strided_nd_kernel[_1d_grid(n)](a, b, output, n, shape, a_strides, b_strides, OP=op,
                                                **_ew_meta(n), NDIM=ndim)
    return output


def _batch_block(batch_dim, feat_dim):
    """Replicate batch_block_heuristic from _configs.py for grid computation.

    Must match the @triton.heuristics decorator on norm/softmax kernels.
    """
    if feat_dim < 64:
        return min(max(1, triton.next_power_of_2(batch_dim // 1024)), 128)
    return 1
_RED_BM, _RED_BN = 8, 1024                 # reduction kernels (prod, min, max, std, var, norm, all, any)


def _reduction_tile(M):
    """(grid, block_m, block_n) for a full-row reduction gridded on M."""
    bm, bn = _red._clamp_reduce_tile(_RED_BM, _RED_BN)
    return (triton.cdiv(M, bm),), bm, bn


# ===========================================================================
# ACTIVATION WRAPPERS
# ===========================================================================

def _dense_span(x):
    """`x` as the flat run of memory its elements fill in some order of its axes (`shape.is_one_run`), else None."""
    return x.as_strided((x.numel(),), (1,)) if is_one_run(x.shape, x.stride()) else None


def _flat_unary(x, kernel, out=None, *constants, **static):
    """An element-wise kernel over `x`'s elements, its output laid out as `x` is. A dense input in another order of
    its dims (a permute's output) is read where it lies and the result takes its strides, as ATen's element-wise ops
    keep a dense layout; a contiguous copy of it first cost one input-sized buffer the graph never priced
    (mochi-1-preview's VAE: a 3 GB silu input, 2026-10-28). `out` (a caller that proved the input dies here) keeps the
    contiguous path. `constants` and `static`: what the kernel reads after the count, and its own compile-time words."""
    _core._refuse_complex("an operation over the reals", x)
    if out is None and not x.is_contiguous():
        span = _dense_span(x)
        if span is not None:
            n = span.numel()
            res = _nt.empty_like(span)
            set_device(span)
            kernel[_1d_grid(n)](span, res, n, *constants, **static, **_ew_meta(n))
            return res.as_strided(tuple(x.shape), tuple(x.stride()))
    x = x.contiguous()
    output = out if out is not None else _nt.empty_like(x)
    set_device(x)
    kernel[_1d_grid(x.numel())](x, output, x.numel(), *constants, **static, **_ew_meta(x.numel()))
    return output


def _dtype_named(x) -> str:
    """The dtype of an operand by its name; of a Python number, its type's."""
    return canonical_name(x._dtype) if isinstance(x, Tensor) else type(x).__name__


def _refuse_all_but_floats(op: str, x) -> None:
    """A curve over the reals has no answer in the integers or the booleans: `op` takes a real floating tensor."""
    if kind(_dtype_named(x)) != "float":
        raise TypeError(f"{op}: the tensor holds {_dtype_named(x)}; it takes a real floating tensor: cast it first")


def _refuse_all_but_bits(op: str, *operands, booleans: bool = True) -> None:
    """`op` works on the bits of whole numbers, and on booleans where they have an answer: a float, a complex, or a
    boolean where they have none, tensor or Python number, is refused."""
    for x in operands:
        held = kind(_dtype_named(x)) if isinstance(x, Tensor) else (
            "bool" if isinstance(x, (bool, np.bool_)) else "int" if isinstance(x, (int, np.integer)) else None)
        if held not in ("int", "uint") and not (booleans and held == "bool"):
            raise TypeError(f"{op}: an operand holds {_dtype_named(x)}; it takes whole numbers"
                            f"{' or booleans' if booleans else ''}")


def relu(x, out=None) :
    # `out` lets a caller that has PROVED this tensor's input dies here
    # write the result into the input's own buffer. These kernels are
    # strictly element-wise with matched offsets -- one load at
    # `input_ptr + offset`, one store at `output_ptr + offset`, no
    # cross-lane read -- so one pointer passed twice is correct by
    # construction, not by luck. The liveness proof is the caller's:
    # see `OpLevelTilingEngine._detect_inplace_unary_candidates`.
    return _flat_unary(x, relu_forward_kernel, out)


def silu(x, out=None) :
    _refuse_all_but_floats("silu", x)
    # `out` lets a caller that has PROVED this tensor's input dies here
    # write the result into the input's own buffer. These kernels are
    # strictly element-wise with matched offsets -- one load at
    # `input_ptr + offset`, one store at `output_ptr + offset`, no
    # cross-lane read -- so one pointer passed twice is correct by
    # construction, not by luck. The liveness proof is the caller's:
    # see `OpLevelTilingEngine._detect_inplace_unary_candidates`.
    return _flat_unary(x, silu_forward_kernel, out)


def gelu(x, approximate: str = 'none', out=None) :
    _refuse_all_but_floats("gelu", x)
    # `out` lets a caller that has PROVED this tensor's input dies here
    # write the result into the input's own buffer. These kernels are
    # strictly element-wise with matched offsets -- one load at
    # `input_ptr + offset`, one store at `output_ptr + offset`, no
    # cross-lane read -- so one pointer passed twice is correct by
    # construction, not by luck. The liveness proof is the caller's:
    # see `OpLevelTilingEngine._detect_inplace_unary_candidates`.
    return _flat_unary(x, gelu_forward_kernel, out, approximate=(approximate == 'tanh'))


def sigmoid_wrapper(x) :
    return _flat_unary(_promote_int_unary(x), sigmoid_forward_kernel)


def tanh_wrapper(x) :
    return _flat_unary(_promote_int_unary(x), tanh_forward_kernel)


def hardsigmoid(x) :
    _refuse_all_but_floats("hardsigmoid", x)
    return _flat_unary(x, hardsigmoid_forward_kernel)


def hardswish(x, out=None) :
    _refuse_all_but_floats("hardswish", x)
    # `out` lets a caller that has PROVED this tensor's input dies here
    # write the result into the input's own buffer. These kernels are
    # strictly element-wise with matched offsets -- one load at
    # `input_ptr + offset`, one store at `output_ptr + offset`, no
    # cross-lane read -- so one pointer passed twice is correct by
    # construction, not by luck. The liveness proof is the caller's:
    # see `OpLevelTilingEngine._detect_inplace_unary_candidates`.
    return _flat_unary(x, hardswish_forward_kernel, out)


def leaky_relu(x, negative_slope: float = 0.01, out=None) :
    _refuse_all_but_floats("leaky_relu", x)
    # `out` lets a caller that has PROVED this tensor's input dies here
    # write the result into the input's own buffer. These kernels are
    # strictly element-wise with matched offsets -- one load at
    # `input_ptr + offset`, one store at `output_ptr + offset`, no
    # cross-lane read -- so one pointer passed twice is correct by
    # construction, not by luck. The liveness proof is the caller's:
    # see `OpLevelTilingEngine._detect_inplace_unary_candidates`.
    return _flat_unary(x, leaky_relu_forward_kernel, out, negative_slope)


def prelu_wrapper(x, weight) :
    """aten::prelu: x where positive, weight * x elsewhere; `weight` holds one slope, or one for each channel (axis 1)."""
    channels = x.shape[1] if x.dim() > 1 else 1
    if weight.dim() > 1 or weight.numel() not in (1, channels):
        raise ValueError(f"ZERO FALLBACK: aten::prelu's weight is {list(weight.shape)}; it holds one slope, or one for each "
                         f"of the {channels} channels of an input {list(x.shape)}")
    return prelu_kernel_wrapper(x, weight.reshape([1, -1] + [1] * (x.dim() - 2)) if x.dim() > 1 else weight)


def prelu_kernel_wrapper(x, weight) :
    """aten::_prelu_kernel: x where positive, weight * x elsewhere, `weight` spread over x. Its slopes are read where they
    lie when they follow neighbouring axes (one a channel: a run of `inner` elements shares one), spread first otherwise."""
    _core.refuse_apart("prelu", input=x, weight=weight)
    if weight._dtype != x._dtype:
        raise ValueError(f"ZERO FALLBACK: aten::prelu reads an input and slopes of one type; they are {x.nbx_dtype} and "
                         f"{weight.nbx_dtype}")
    shape = list(x.shape)
    slopes = [1] * (len(shape) - weight.dim()) + list(weight.shape)
    held = [axis for axis, extent in enumerate(slopes) if extent != 1]
    inner = x.numel()
    if held:
        first, last = held[0], held[-1]
        if slopes[first:last + 1] != shape[first:last + 1]:
            weight, last = weight.expand(shape), len(shape) - 1
        inner = math.prod(shape[last + 1:])
    x, weight = x.contiguous(), weight.contiguous()
    output = _nt.empty_like(x)
    set_device(x)
    prelu_forward_kernel[_1d_grid(x.numel())](
        x, weight, output, x.numel(), weight.numel(), inner,
        **_ew_meta(x.numel()))
    return output


def elu(x, alpha: float = 1.0, scale: float = 1.0, input_scale: float = 1.0, out=None) :
    """x where positive, alpha * (exp(x) - 1) elsewhere. The kernel computes `scale` and `input_scale` at 1;
    another value is refused by name."""
    for name, given in (("scale", scale), ("input_scale", input_scale)):
        if given != 1:
            raise ValueError(f"ZERO FALLBACK: aten::elu's {name} is {given!r}; its kernel computes it at 1 only")
    _refuse_all_but_floats("elu", x)
    # `out` lets a caller that has PROVED this tensor's input dies here
    # write the result into the input's own buffer. These kernels are
    # strictly element-wise with matched offsets -- one load at
    # `input_ptr + offset`, one store at `output_ptr + offset`, no
    # cross-lane read -- so one pointer passed twice is correct by
    # construction, not by luck. The liveness proof is the caller's:
    # see `OpLevelTilingEngine._detect_inplace_unary_candidates`.
    return _flat_unary(x, elu_forward_kernel, out, alpha)


def mish(x, out=None) :
    _refuse_all_but_floats("mish", x)
    # `out` lets a caller that has PROVED this tensor's input dies here
    # write the result into the input's own buffer. These kernels are
    # strictly element-wise with matched offsets -- one load at
    # `input_ptr + offset`, one store at `output_ptr + offset`, no
    # cross-lane read -- so one pointer passed twice is correct by
    # construction, not by luck. The liveness proof is the caller's:
    # see `OpLevelTilingEngine._detect_inplace_unary_candidates`.
    return _flat_unary(x, mish_forward_kernel, out)


def selu_wrapper(x) :
    _refuse_all_but_floats("selu", x)
    return _flat_unary(x, selu_forward_kernel)


# ===========================================================================
# UNARY ELEMENT-WISE WRAPPERS
# ===========================================================================

def neg(x) :
    if x.is_complex():
        return neg(x.view_as_real()).view_as_complex()
    return _flat_unary(x, neg_forward_kernel)


def exp(x) :
    if isinstance(x, Tensor) and x.is_complex():
        # exp(a + bi) = e^a (cos b + i sin b)
        a = x.real.contiguous()
        b = x.imag.contiguous()
        ea = exp(a)
        return complex_wrapper(mul(ea, cos(b)), mul(ea, sin(b)))
    return _flat_unary(_promote_int_unary(x), exp_forward_kernel)


def sin(x) :
    return _flat_unary(_promote_int_unary(x), sin_forward_kernel)


def cos(x) :
    return _flat_unary(_promote_int_unary(x), cos_forward_kernel)


def _promote_int_unary(x):
    """Float-math unary ops (exp/log/sin/cos/tan/sigmoid/tanh/sqrt/rsqrt/erf/
    reciprocal/exp2) read integer or bool input at the default float
    (`float_math_input`), matching PyTorch type promotion. Without it the
    kernel computes in the integer dtype AND Tensor.empty_like keeps the int
    output - e.g. rsqrt(int64 2) truncates 0.7071 to 0, which silently collapsed
    the Kokoro AdainResBlk1d residual `(h + sc) * rsqrt(2)` to all-zeros (the
    rsqrt(2) constant was built as an int64 scalar; torch auto-promotes it).
    No-op for tensors already in a floating dtype."""
    if isinstance(x, Tensor) and x.is_complex():
        raise TypeError(f"a tensor of real numbers is due, got {_dtype_named(x)}: this operation has no complex kernel, "
                        "and would read the two parts as two elements")
    want = float_math_input(canonical_name(x.nbx_dtype)) if hasattr(x, "nbx_dtype") else None
    if want is not None and want != canonical_name(x.nbx_dtype):
        return x.to(parse_dtype(want))
    return x


def rsqrt(x) :
    return _flat_unary(_promote_int_unary(x), rsqrt_forward_kernel)


def sqrt_wrapper(x) :
    return _flat_unary(_promote_int_unary(x), sqrt_forward_kernel)


def abs_wrapper(x) :
    if x.is_complex():
        # abs of a complex tensor is the REAL magnitude sqrt(re^2 + im^2). The
        # element-wise float path below is doubly wrong for complex64: empty_like
        # keeps the complex dtype AND the kernel runs over x.numel() interleaved
        # [re,im] floats (|interleaved float|, not the magnitude) - half the
        # storage, mis-typed output, heap corruption. Exposed by the Kokoro iSTFT
        # source STFT (abs of _fft_r2c) feeding generator.noise_convs. One kernel
        # over the two parts: the sum of their squares alone overflows past 1.8e19.
        re, im = x.real.contiguous(), x.imag.contiguous()
        output, n = _nt.empty(tuple(re.shape), dtype=re._dtype, device=re.device), re.numel()
        set_device(re)
        abs_complex_kernel[_1d_grid(n)](re, im, output, n, **_ew_meta(n))
        return output
    return _flat_unary(x, abs_forward_kernel)


def log_wrapper(x) :
    return _flat_unary(_promote_int_unary(x), log_forward_kernel)


def log2_wrapper(x) :
    return _flat_unary(_promote_int_unary(x), log2_forward_kernel)


def log10_wrapper(x) :
    return _flat_unary(_promote_int_unary(x), log10_forward_kernel)


def reciprocal(x) :
    return _flat_unary(_promote_int_unary(x), reciprocal_forward_kernel)


def _complex_pow(x, exponent):
    """Complex power x ** exponent when either operand is complex (complex64 or complex128).

    Computed in the result's component width (float32 for complex64, float64 for complex128):
      z ** w = exp(c * ln|z| - d * arg(z)) * (cos(d * ln|z| + c * arg(z)) + i * sin(d * ln|z| + c * arg(z)))
    Special cases match IEEE / NumPy complex128:
      - z ** 0 = 1 + 0j for any z
      - 0 ** w = 0 + 0j when Re(w) > 0, and nan + nanj when Re(w) <= 0 and w != 0.
    """
    from nbxtensor.shape import broadcast_shapes

    x_is_t = isinstance(x, Tensor)
    e_is_t = isinstance(exponent, Tensor)
    if not x_is_t and not e_is_t:
        return complex(x) ** complex(exponent)
    if x_is_t and e_is_t:
        if exponent.ndim == 0 and exponent._device == "cpu" and x._device != "cpu":
            return _complex_pow(x, exponent.item())
        if x.ndim == 0 and x._device == "cpu" and exponent._device != "cpu":
            return _complex_pow(x.item(), exponent)
        _core.refuse_apart("pow", input=x, exponent=exponent)
        dev = x.device
    elif x_is_t:
        set_device(x)
        dev = x.device
    else:
        set_device(exponent)
        dev = exponent.device

    wide = any(isinstance(t, Tensor) and t._dtype in (DType.float64, DType.complex128) for t in (x, exponent))
    out_dtype = DType.complex128 if wide else DType.complex64
    part_dtype = DType.float64 if out_dtype == DType.complex128 else DType.float32

    if x_is_t and e_is_t:
        out_shape = broadcast_shapes(tuple(x.shape), tuple(exponent.shape))
    elif x_is_t:
        out_shape = tuple(x.shape)
    else:
        out_shape = tuple(exponent.shape)

    if 0 in out_shape:
        return _nt.empty(out_shape, device=dev, dtype=out_dtype)

    if x_is_t:
        x_c = x.to(out_dtype) if x.is_complex() else None
        ar = x_c.real if x_c is not None else x.to(part_dtype)
        ai = x_c.imag if x_c is not None else _nt.zeros_like(ar)
        r = abs_wrapper(x_c) if x_c is not None else abs_wrapper(ar)
        theta = angle_wrapper(x_c) if x_c is not None else angle_wrapper(ar)
        z_zero = logical_and_wrapper(eq(ar, 0), eq(ai, 0))
    else:
        zc = complex(x)
        r_val = abs(zc)
        z_is_zero_scalar = (r_val == 0.0)
        theta_val = math.atan2(zc.imag, zc.real)
        log_r_val = math.log(r_val) if not z_is_zero_scalar else 0.0

    if e_is_t:
        e_c = exponent.to(out_dtype) if exponent.is_complex() else None
        br = e_c.real if e_c is not None else exponent.to(part_dtype)
        bi = e_c.imag if e_c is not None else _nt.zeros_like(br)
        w_zero = logical_and_wrapper(eq(br, 0), eq(bi, 0))
    else:
        wc = complex(exponent)
        br, bi = wc.real, wc.imag
        if br == 0.0 and bi == 0.0:
            return complex_wrapper(
                _nt.ones(out_shape, device=dev, dtype=part_dtype),
                _nt.zeros(out_shape, device=dev, dtype=part_dtype),
            )

    if x_is_t:
        log_r = log_wrapper(r)
        if e_is_t:
            re_exp = sub(mul(br, log_r), mul(bi, theta))
            im_exp = add(mul(bi, log_r), mul(br, theta))
        else:
            re_exp = sub(mul(log_r, br), mul(theta, bi)) if bi != 0.0 else mul(log_r, br)
            im_exp = add(mul(log_r, bi), mul(theta, br)) if bi != 0.0 else mul(theta, br)
        mag = exp(re_exp)
        out_r = mul(mag, cos(im_exp))
        out_i = mul(mag, sin(im_exp))
        if e_is_t:
            z_zero_b = z_zero.expand(out_shape) if tuple(z_zero.shape) != out_shape else z_zero
            br_b = br.expand(out_shape) if tuple(br.shape) != out_shape else br
            w_zero_b = w_zero.expand(out_shape) if tuple(w_zero.shape) != out_shape else w_zero
            pos_re = gt(br_b, 0)
            nan_v = _nt.empty(out_shape, device=dev, dtype=part_dtype).fill_(float("nan"))
            zero_v = _nt.zeros(out_shape, device=dev, dtype=part_dtype)
            one_v = _nt.ones(out_shape, device=dev, dtype=part_dtype)
            out_r = _idx.where_wrapper(z_zero_b, _idx.where_wrapper(pos_re, zero_v, nan_v), out_r)
            out_i = _idx.where_wrapper(z_zero_b, _idx.where_wrapper(pos_re, zero_v, nan_v), out_i)
            out_r = _idx.where_wrapper(w_zero_b, one_v, out_r)
            out_i = _idx.where_wrapper(w_zero_b, zero_v, out_i)
        else:
            fill_val = 0.0 if br > 0.0 else float("nan")
            fill_t = _nt.empty(out_shape, device=dev, dtype=part_dtype).fill_(fill_val)
            out_r = _idx.where_wrapper(z_zero, fill_t, out_r)
            out_i = _idx.where_wrapper(z_zero, fill_t, out_i)
        return complex_wrapper(out_r, out_i)

    zero_v = _nt.zeros(out_shape, device=dev, dtype=part_dtype)
    one_v = _nt.ones(out_shape, device=dev, dtype=part_dtype)
    if z_is_zero_scalar:
        pos_re = gt(br, 0)
        nan_v = _nt.empty(out_shape, device=dev, dtype=part_dtype).fill_(float("nan"))
        out_r = _idx.where_wrapper(w_zero, one_v, _idx.where_wrapper(pos_re, zero_v, nan_v))
        out_i = _idx.where_wrapper(w_zero, zero_v, _idx.where_wrapper(pos_re, zero_v, nan_v))
        return complex_wrapper(out_r, out_i)
    re_exp = sub(mul(br, log_r_val), mul(bi, theta_val))
    im_exp = add(mul(bi, log_r_val), mul(br, theta_val))
    mag = exp(re_exp)
    out_r = _idx.where_wrapper(w_zero, one_v, mul(mag, cos(im_exp)))
    out_i = _idx.where_wrapper(w_zero, zero_v, mul(mag, sin(im_exp)))
    return complex_wrapper(out_r, out_i)


def pow_wrapper(x, exponent) :
    # pow has four forms - the base and/or exponent may be a scalar:
    #   tensor ** scalar  -> fused kernel (fast path)
    #   scalar ** tensor  -> e.g. 10000.0 ** (arange/dim), the sinusoidal/RoPE
    #                        frequency base
    #   tensor ** tensor  -> both read element by element
    #   scalar ** scalar  -> constant
    # A whole result is computed in the integers, whichever operand is the scalar.
    # Complex operands route through _complex_pow (complex64 / complex128).
    if _core._is_complex(x, exponent):
        return _complex_pow(x, exponent)
    x_is_t = isinstance(x, Tensor)
    e_is_t = isinstance(exponent, Tensor)
    if x_is_t and e_is_t:
        if exponent.ndim == 0 and exponent._device == "cpu" and x._device != "cpu":
            return pow_wrapper(x, exponent.item())
        if x.ndim == 0 and x._device == "cpu" and exponent._device != "cpu":
            return pow_wrapper(x.item(), exponent)
        _core.refuse_apart("pow", input=x, exponent=exponent)
    elif x_is_t:
        set_device(x)
    elif e_is_t:
        set_device(exponent)
    if e_is_t:
        dtype = _core._result_dtype(x, exponent)
        if dtype == DType.bool_:
            raise NotImplementedError("pow: a boolean to a boolean power has no kernel; convert one operand first")
        if kind(canonical_name(dtype)) in ("int", "uint"):
            return _int_elements(x, exponent, dtype, pow_whole_kernel, "int_pow")
    if x_is_t and not e_is_t:
        x = x.to(_core._result_dtype(x, exponent)).contiguous()
        output = _nt.empty_like(x)
        set_device(x)
        _e = float(exponent)
        if _core._is_whole(x):
            if _e < 0:
                raise RuntimeError(f"pow: a whole number to the negative power {exponent!r} is not a whole number; "
                                   "convert the tensor to a floating dtype first")
            return _whole_power(x, _nt._number_for(x._dtype, exponent))
        # Past these the kernel's own `pow` is the more exact; the square's inverse rounds twice, in fp64 as ATen's own.
        _exact = _e in ((1, 2, 3, -1, -2) if x._dtype == DType.float64 else (1, 2, 3, -1))
        _int_exp = int(_e) if _exact else 0
        pow_forward_kernel[_1d_grid(x.numel())](
            x, output, x.numel(), _e,
            **_ew_meta(x.numel()), INT_EXP=_int_exp)
        return output
    if (not x_is_t) and e_is_t:
        y = exponent.to(_core._result_dtype(x, exponent)).contiguous()
        output = _nt.empty_like(y)
        set_device(y)
        pow_scalar_base_kernel[_1d_grid(y.numel())](y, output, y.numel(), float(x), **_ew_meta(y.numel()))
        return output
    if x_is_t and e_is_t:
        both_0d = x.ndim == exponent.ndim == 0
        x, y, output, n, walk, _sc = _core._prepare_binary(
            *(t.expand(1) if t.ndim == 0 else t for t in (x, exponent)))
        powers = _launch_elements(pow_elements_kernel, "pow", x, y, output, n, walk)
        return powers.reshape(()) if both_0d else powers
    return float(x) ** float(exponent)


def _whole_power(x, exponent: int):
    """Whole numbers to a whole power, by squarings and products of whole numbers (exact, wrapping as the dtype does)."""
    if exponent == 0:
        return _nt.ones_like(x)
    out, square = None, x
    while True:
        if exponent & 1:
            out = square if out is None else mul(out, square)
        exponent >>= 1
        if not exponent:
            return out.clone() if out is x else out
        square = mul(square, square)


def clamp(x, min_val=None, max_val=None) :
    # aten::clamp.Tensor: a min/max BOUND may itself be a Tensor (e.g. Flex
    # DiT). The fused scalar kernel can't take a tensor bound, so route tensor
    # bounds through elementwise maximum/minimum (R33-pure); scalar bounds keep
    # the fused kernel. Mixed (one tensor, one scalar) handled per side.
    _core._refuse_complex("clamp", x, min_val, max_val)
    if isinstance(min_val, Tensor) or isinstance(max_val, Tensor):
        _m_min = min_val if isinstance(min_val, Tensor) and not (min_val.ndim == 0 and min_val._device == "cpu" and x._device != "cpu") else None
        _m_max = max_val if isinstance(max_val, Tensor) and not (max_val.ndim == 0 and max_val._device == "cpu" and x._device != "cpu") else None
        _core.refuse_apart("clamp", input=x, min=_m_min, max=_m_max)
        out = x
        if min_val is not None:
            out = (maximum_wrapper(out, min_val) if isinstance(min_val, Tensor)
                   else clamp(out, min_val=min_val, max_val=None))
        if max_val is not None:
            out = (minimum_wrapper(out, max_val) if isinstance(max_val, Tensor)
                   else clamp(out, min_val=None, max_val=max_val))
        return out
    if _core._is_whole(x) and any(type(_core._number(x, bound)) is float for bound in (min_val, max_val) if bound is not None):
        x = x.to(DType.float32)                              # a whole number held to a fraction: the answer is a float
    low, high = (_core._number(x, bound if bound is not None else 0) for bound in (min_val, max_val))
    return _flat_unary(x, clamp_forward_kernel, None, low, high, has_min=(min_val is not None), has_max=(max_val is not None))


def erf(x) :
    return _flat_unary(_promote_int_unary(x), erf_forward_kernel)


def floor_wrapper(x):
    if _core._is_whole(x):
        return x.clone()
    return _flat_unary(x, floor_forward_kernel)


def ceil_wrapper(x):
    if _core._is_whole(x):
        return x.clone()
    return _flat_unary(x, ceil_forward_kernel)


def floor_divide_wrapper(a, b):
    """aten::floor_divide - floor(a / b), in the operands' result dtype (`_core._result_dtype`)."""
    return _rounded_divide(a, b, floor=True)


def _rounded_divide(a, b, floor):
    """a / b rounded down (`floor`) or toward zero, in the operands' result dtype: an integer result divides in the
    integers (`int_div_kernel`), exact at every magnitude; a floating one is, toward zero, the true division (`div`)
    truncated, and, rounded down, the quotient the exact remainder leaves (`remainder.py`): the true division of a tiny
    negative by one has already lost the -1."""
    _core._refuse_complex("a rounded division", a, b)
    dtype = _core._result_dtype(a, b)
    if kind(canonical_name(dtype)) in ("int", "uint"):
        return _int_elements(a, b, dtype, int_div_kernel, "int_floor_div" if floor else "int_div", FLOOR=floor)
    from nbxtensor._impl.ops.remainder import (
        floor_divide_forward_kernel, floor_divide_scalar_kernel, trunc_divide_scalar_kernel)
    if not floor and isinstance(a, Tensor) and isinstance(b, (int, float)) and b and kind(canonical_name(dtype)) != "bool":
        a = a.to(dtype).contiguous()
        number = _core._operand(a, b) or b
        inverse = 1.0 / number
        if dtype != DType.float64 and 0 < abs(inverse) < 2.0 ** -126:        # a fp32 subnormal: zero on an Apple GPU
            return trunc_wrapper(div(a.to(DType.float32), number)).to(dtype)
        set_device(a)
        output, n = _nt.empty_like(a), a.numel()
        if n:
            trunc_divide_scalar_kernel[_1d_grid(n)](a, output, n, _core._operand(a, inverse), **_ew_meta(n))
        return output
    if not floor:                                            # a half's quotient rounded in its own type is whole too soon
        if dtype in (DType.float16, DType.bfloat16):
            a, b = (x.to(DType.float32) if isinstance(x, Tensor) else x for x in (a, b))
            return trunc_wrapper(div(a, b)).to(dtype)
        return trunc_wrapper(div(a, b))
    if dtype == DType.bool_:
        a, b = (x.to(DType.float32) if isinstance(x, Tensor) else x for x in (a, b))
    a, b, output, n, walk, scalar = _core._prepare_binary(a, b, commutative=False)
    if scalar == "dev":                                      # read on the card, element by element: no host sync
        (a, b), walk = _core._walk((a, b.to(a._dtype)), a.shape)
    elif scalar:
        floor_divide_scalar_kernel[_1d_grid(n)](a, output, n, _core._operand(a, b), **_ew_meta(n))
        return output
    return _launch_elements(floor_divide_forward_kernel, "floor_divide", a, b, output, n, walk)


def _int_operands(a, b, dtype):
    """Two operands of an integer kernel that reads both element by element, in their order: each a tensor at the
    result `dtype` (a number placed at it, its low bits kept as torch keeps them), on one device, read at the common
    shape by `_core._walk`; the output and the walk."""
    import numpy as np
    if isinstance(a, Tensor) and isinstance(b, Tensor):
        if a.ndim == 0 and a._device == "cpu" and b._device != "cpu":
            a = a.item()
        elif b.ndim == 0 and b._device == "cpu" and a._device != "cpu":
            b = b.item()
        else:
            _core.refuse_apart("integer_op", input=a, other=b)
    home = a if isinstance(a, Tensor) else b
    set_device(home)
    a, b = (x if isinstance(x, Tensor) else Tensor.from_numpy(
        np.array(_nt._number_for(dtype, x, "operand"), dtype=np.dtype(dtype.name)), device=home.device)
            for x in (a, b))
    a, b = (x.to(dtype) for x in (a, b))
    shape = tuple(broadcast_shapes(a.shape, b.shape))
    (a, b), walk = _core._walk((a, b), shape)
    set_device(a)
    return a, b, _nt.empty(shape, dtype, a.device), walk


def _int_elements(a, b, dtype, kernel, op, **options):
    """`kernel` (`op` by strides) over two operands read element by element in the integers, at the result `dtype`."""
    a, b, output, walk = _int_operands(a, b, dtype)
    n = output.numel()
    return _launch_elements(kernel, op, a, b, output, n, walk, **options) if n else output


def round_wrapper(x, *, decimals: int = 0):
    """aten::round, half to even. `decimals` other than 0 is refused by name."""
    if decimals:
        _core.refuse_argument("round", "decimals", decimals, "the kernel rounds to whole numbers only")
    if _core._is_whole(x):
        return x.clone()
    return _flat_unary(x, round_forward_kernel)


def trunc_wrapper(x):
    if _core._is_whole(x):
        return x.clone()
    return _flat_unary(x, trunc_forward_kernel)


# ===========================================================================
# BINARY ELEMENT-WISE WRAPPERS - use universal launch layer
# ===========================================================================

def _parts(x):
    """The real and the imaginary part of an operand: two tensors, zeros for the second of a real one; of a Python
    number, two numbers."""
    if isinstance(x, Tensor):
        return x.real, (x.imag if x.is_complex() else _nt.zeros_like(x))
    return complex(x).real, complex(x).imag


def _complex_div(a, b):
    """a / b, one of the two complex: a * conj(b) / |b|^2, b first divided by its larger part so that no square
    overflows or vanishes."""
    ar, ai = _parts(a)
    if not _core._is_complex(b):
        return complex_wrapper(div(ar, b), div(ai, b))
    br, bi = _parts(b)
    if isinstance(b, Tensor):
        size = maximum_wrapper(abs_wrapper(br), abs_wrapper(bi))
        br, bi = div(br, size), div(bi, size)
        square = add(mul(br, br), mul(bi, bi))
    else:
        size = max(abs(br), abs(bi)) or 1.0
        br, bi = br / size, bi / size
        square = br * br + bi * bi
    return complex_wrapper(div(div(add(mul(ar, br), mul(ai, bi)), square), size),
                           div(div(sub(mul(ai, br), mul(ar, bi)), square), size))


def _complex_addsub(a, b, alpha: float, is_sub: bool):
    """Complex elementwise add/sub with correct broadcasting.

    The plain float add/sub kernels broadcast the interleaved [re,im] storage of
    a complex tensor on the wrong stride (they treat it as flat floats, so re/im
    misalign across operands when shapes differ - e.g. the Wan rotary-embedding
    freqs grid, built by broadcasting complex per-axis freqs [T,1,1,d]+[T,H,W,1]).
    Routing through view_as_real appends the [.,2] real/imag axis (broadcasts as
    2==2), keeping re aligned with re and im with im. R33-pure.
    """
    if isinstance(a, complex) or isinstance(b, complex):
        (ar, ai), (br, bi) = _parts(a), _parts(b)
        fn = sub if is_sub else add
        return complex_wrapper(fn(ar, br, alpha), fn(ai, bi, alpha))
    ac = isinstance(a, Tensor) and a.is_complex()
    bc = isinstance(b, Tensor) and b.is_complex()
    if ac and bc:
        ar, br = a.view_as_real(), b.view_as_real()
        out = sub(ar, br, alpha) if is_sub else add(ar, br, alpha)
        return out.view_as_complex()
    # Mixed complex + real: the real operand affects only the real part. Rare in
    # current models; route via the real-view interior and leave imag untouched.
    cplx, real = (a, b) if ac else (b, a)
    vr = cplx.view_as_real().contiguous()
    re = vr.select(vr.ndim - 1, 0)
    im = vr.select(vr.ndim - 1, 1)
    if not ac:                   # real +- alpha * complex
        re2 = sub(real, re, alpha) if is_sub else add(real, re, alpha)
        im2 = mul(im, -alpha if is_sub else alpha)
    elif is_sub:                 # complex - real
        re2 = sub(re, real, alpha); im2 = im
    else:                        # complex + real
        re2 = add(re, real, alpha); im2 = im
    return complex_wrapper(re2.contiguous(), im2.contiguous())


def add(a, b, alpha: float = 1.0) :
    if _core._is_complex(a, b):
        return _complex_addsub(a, b, alpha, is_sub=False)
    if isinstance(a, Tensor) and isinstance(b, Tensor) and a._dtype == b._dtype == DType.bool_:
        return logical_or_wrapper(a, b if alpha else _nt.zeros_like(b))    # true and true is true, not a byte of 2
    # Bias-broadcast fast path: when `b` is a 1D tensor matching `a`'s
    # last dim and `a` is already contiguous, route to the broadcast-aware
    # kernel that reads `bias[offset % feat_dim]` instead of materializing
    # an 8 GiB contiguous expand of the bias. Sana 4Kpx VAE add::88
    # (`mul::58::out_0 (1, 4096, 4096, 128) + bias (128)`) is the
    # canonical case - saves an 8 GiB transient that otherwise crowds
    # out the rms_norm output during the post-pixel_shuffle chain.
    if (not _core._is_scalar(b)
            and hasattr(a, '_dtype') and hasattr(b, '_dtype')
            and a.ndim >= 1 and b.ndim == 1
            and a.shape[-1] == b.shape[0]
            and a.is_contiguous()):
        _core.refuse_apart("add", input=a, other=b)
        # Dtype align (mirror _prepare_binary).
        common_dtype = _core._wider_dtype(a._dtype, b._dtype)
        if a._dtype != common_dtype:
            a = a.to(common_dtype)
        if b._dtype != common_dtype:
            b = b.to(common_dtype)
        n = a.numel()
        feat_dim = b.shape[0]
        output = _nt.empty_like(a)
        set_device(a)
        add_bias_broadcast_kernel[_1d_grid(n)](
            a, b, output, n, feat_dim, _core._factor(a, alpha),
            **_ew_meta(n))
        return output

    sc = _core._prepare_scalar_strided(a, b)
    if sc is not None:
        x, scalar, output, n, shp, x_st, ndim = sc
        add_scalar_strided_nd_kernel[_1d_grid(n)](x, output, n, _core._operand(x, _core._operand(x, scalar) * _core._factor(x, alpha)), shp, x_st,
                                                  **_ew_meta(n), NDIM=ndim)
        return output
    strided = _core._prepare_binary_strided(a, b)
    if strided[0] is not None:
        a, b, output, n, shp, a_st, b_st, ndim = strided
        add_strided_nd_kernel[_1d_grid(n)](a, b, output, n, _core._factor(a, alpha), shp, a_st, b_st,
                                           **_ew_meta(n), NDIM=ndim)
        return output
    _, a, b = strided
    a, b, output, n, _, scalar = _core._prepare_binary(a, b)
    if scalar == "dev":
        add_scalar_dev_kernel[_1d_grid(n)](a, b, output, n, _core._number(a, alpha), **_ew_meta(n))
    elif scalar:
        add_scalar_kernel[_1d_grid(n)](a, output, n, _core._operand(a, _core._operand(a, b) * _core._factor(a, alpha)), **_ew_meta(n))
    else:
        add_forward_kernel[_1d_grid(n)](a, b, output, n, _core._factor(a, alpha), **_ew_meta(n))
    return output


def add_inplace_nbx(target, other, alpha: float = 1.0):
    """In-place element-wise add: target += alpha * other.

    Used by op-level tiling for residual adds where Prism's liveness
    analysis proved that one input has its last use at this op (so its
    buffer can be safely reused as output, avoiding a 3rd allocation).
    Saves up to N bytes per call where N = output tensor size - on
    Sana 4Kpx VAE residual adds at (1, 128, 4096, 4096) fp32 this is
    8 GiB per call.

    CONTRACT (caller-enforced by Prism liveness analysis):
      - target.shape == other.shape (no broadcast, by construction since
        residual adds always operate on identical shapes)
      - target.dtype == other.dtype
      - target.device == other.device
      - target is contiguous (produced by upstream kernels which write
        contiguous tensors by default)
      - target has no other consumer in the graph (last use here)

    Returns target (same object, mutated in place).
    """
    assert target.shape == other.shape, (
        f"add_inplace_nbx requires identical shapes; got "
        f"target={target.shape} other={other.shape}")
    # POINT 6 H2 FIX: kernel uses flat 1D indexing
    # `tl.load/store(target_ptr + offset, ...)` which assumes target
    # is contiguous in memory. If target is a non-contiguous view
    # (permute, transpose, slice with stride), flat indexing reads/
    # writes wrong addresses - silent corruption. The caller's "last-
    # use" liveness analysis from Prism does not check contiguity.
    # Pre-fix on Sana 4Kpx VAE: residual adds at op 649+ (add::69
    # onward) showed +1.3% rel divergence introducing horizontal-
    # band garbage that then amplified through downstream tiled
    # kernels. Fall back to the standard non-in-place `add` when
    # target is not contiguous (handles strided views correctly via
    # `_prepare_binary` + `expand+contiguous`).
    _core.refuse_apart("add_", input=target, other=other)
    if not target.is_contiguous():
        return add(target, other, alpha=alpha)
    # Dtype alignment. In-place semantics require writing into target's
    # buffer, so target's dtype is the result dtype. If `other` is at a
    # different precision, cast it (the cast allocates a transient sized
    # like other - same VRAM cost as a non-in-place add only when other
    # < target dtype). If target is NARROWER than other, in-place would
    # lose precision: fall back to the standard non-in-place `add` so the
    # standard `_wider_dtype` upcast path kicks in.
    if target._dtype != other._dtype:
        if _core._wider_dtype(target._dtype, other._dtype) == target._dtype:
            other = other.to(target._dtype)
        else:
            return add(target, other, alpha=alpha)
    other = other.contiguous()
    n = target.numel()
    set_device(target)
    add_forward_kernel[_1d_grid(n)](
        target, other, target, n, _core._factor(target, alpha),
        **_ew_meta(n))
    return target


def _as_complex_scalar(v):
    """Parse a complex literal ('1j', '(1+2j)', a Python complex) → complex, else None.
    The builder serializes complex constants like the imaginary unit as an
    'unknown'-typed string ('1j')."""
    if isinstance(v, complex):
        return v
    if isinstance(v, str):
        try:
            return complex(v.strip())
        except (ValueError, TypeError):
            return None
    return None


def _cmul_scalar(x, c):
    """x (real or complex Tensor) * complex scalar c → complex64."""
    cr, ci = c.real, c.imag
    if isinstance(x, Tensor) and x.is_complex():
        xr, xi = x.real, x.imag
        return complex_wrapper(sub(mul(xr, cr), mul(xi, ci)),
                               add(mul(xr, ci), mul(xi, cr)))
    real = mul(x, cr) if cr != 0.0 else _nt.zeros_like(x)
    imag = mul(x, ci) if ci != 0.0 else _nt.zeros_like(x)
    return complex_wrapper(real, imag)


def _complex_mul(a, b):
    """Handle a mul involving a complex scalar/tensor. Returns the complex result,
    or None to fall through to the real elementwise mul (the common case)."""
    ca = _as_complex_scalar(a)
    cb = _as_complex_scalar(b)
    a_t = isinstance(a, Tensor) and a.is_complex()
    b_t = isinstance(b, Tensor) and b.is_complex()
    if ca is None and cb is None and not a_t and not b_t:
        return None  # purely real → real mul
    if cb is not None and isinstance(a, Tensor):
        return _cmul_scalar(a, cb)
    if ca is not None and isinstance(b, Tensor):
        return _cmul_scalar(b, ca)
    # complex tensor * (real or complex) tensor
    if a_t or b_t:
        if a_t and not b_t:
            return complex_wrapper(mul(a.real, b), mul(a.imag, b))
        if b_t and not a_t:
            return complex_wrapper(mul(b.real, a), mul(b.imag, a))
        ar, ai, br, bi = a.real, a.imag, b.real, b.imag
        return complex_wrapper(sub(mul(ar, br), mul(ai, bi)),
                               add(mul(ar, bi), mul(ai, br)))
    return None


def mul(a, b) :
    cr = _complex_mul(a, b)
    if cr is not None:
        return cr
    sc = _core._prepare_scalar_strided(a, b)
    if sc is not None:
        x, scalar, output, n, shp, x_st, ndim = sc
        mul_scalar_strided_nd_kernel[_1d_grid(n)](x, output, n, _core._operand(x, scalar), shp, x_st,
                                                  **_ew_meta(n), NDIM=ndim)
        return output
    strided = _core._prepare_binary_strided(a, b)
    if strided[0] is not None:
        a, b, output, n, shp, a_st, b_st, ndim = strided
        mul_strided_nd_kernel[_1d_grid(n)](a, b, output, n, shp, a_st, b_st,
                                           **_ew_meta(n), NDIM=ndim)
        return output
    _, a, b = strided
    a, b, output, n, _, scalar = _core._prepare_binary(a, b)
    if scalar == "dev":
        mul_scalar_dev_kernel[_1d_grid(n)](a, b, output, n, **_ew_meta(n))
    elif scalar:
        # Contract: tensor is always `a`, scalar is always `b`
        mul_scalar_kernel[_1d_grid(n)](a, output, n, _core._operand(a, b), **_ew_meta(n))
    else:
        mul_forward_kernel[_1d_grid(n)](a, b, output, n, **_ew_meta(n))
    return output


def div(a, b, rounding_mode=None) :
    # aten::div carries an optional rounding_mode kwarg ("floor"/"trunc",
    # e.g. the SD3-class pos_embed crop offset (max-h)//2 builds as
    # div(rounding_mode=floor) on a 0-dim int64). Both modes are
    # `_rounded_divide`: in the integers for an integer result, the
    # true division rounded otherwise.
    if rounding_mode in ("floor", "trunc"):
        return _rounded_divide(a, b, floor=rounding_mode == "floor")
    if rounding_mode is not None:
        raise RuntimeError(
            f"ZERO FALLBACK: aten::div rounding_mode '{rounding_mode}' "
            "is not a known ATen mode (floor/trunc/None).")
    if _core._is_complex(a, b):
        return _complex_div(a, b)
    # A true division is floating math: integer or bool operands are read at the default float (`float_math_input`)
    result = _core._result_dtype(a, b)
    quotient = parse_dtype(float_math_input(canonical_name(result)))
    if quotient != result:
        a, b = (x.to(quotient) if isinstance(x, Tensor) else x for x in (a, b))
    a = _core._keep_first_operand(a, b)
    strided = _core._prepare_binary_strided(a, b)
    if strided[0] is not None:
        a, b, output, n, shp, a_st, b_st, ndim = strided
        div_strided_nd_kernel[_1d_grid(n)](a, b, output, n, shp, a_st, b_st,
                                           **_ew_meta(n), NDIM=ndim)
        return output
    _, a, b = strided
    a, b, output, n, _, scalar = _core._prepare_binary(a, b, commutative=False)
    if scalar == "dev":
        div_scalar_dev_kernel[_1d_grid(n)](a, b, output, n, **_ew_meta(n))
    elif scalar:
        div_scalar_kernel[_1d_grid(n)](a, output, n, _core._operand(a, float(b)), **_ew_meta(n))
    else:
        div_forward_kernel[_1d_grid(n)](a, b, output, n, **_ew_meta(n))
    return output


def sub(a, b, alpha: float = 1.0) :
    if _core._is_complex(a, b):
        return _complex_addsub(a, b, alpha, is_sub=True)
    a = _core._keep_first_operand(a, b)
    strided = _core._prepare_binary_strided(a, b)
    if strided[0] is not None:
        a, b, output, n, shp, a_st, b_st, ndim = strided
        sub_strided_nd_kernel[_1d_grid(n)](a, b, output, n, _core._factor(a, alpha), shp, a_st, b_st,
                                           **_ew_meta(n), NDIM=ndim)
        return output
    _, a, b = strided
    a, b, output, n, _, scalar = _core._prepare_binary(a, b, commutative=False)
    if scalar == "dev":
        add_scalar_dev_kernel[_1d_grid(n)](a, b, output, n, -_core._number(a, alpha), **_ew_meta(n))
    elif scalar:
        add_scalar_kernel[_1d_grid(n)](a, output, n, -_core._operand(a, _core._operand(a, b) * _core._factor(a, alpha)), **_ew_meta(n))
    else:
        sub_forward_kernel[_1d_grid(n)](a, b, output, n, _core._factor(a, alpha), **_ew_meta(n))
    return output


def rsub(a, b, alpha=1) :
    """aten::rsub, reverse subtraction: b - alpha * a."""
    if _core._is_complex(a, b):
        return sub(b, a, alpha)
    if alpha != 1:
        a = mul(a, alpha)
    if isinstance(b, Tensor):
        return sub(b, a)
    a = a.to(_core._result_dtype(a, b)).contiguous()
    set_device(a)
    output, n = _nt.empty_like(a), a.numel()
    rsub_forward_kernel[_1d_grid(n)](a, output, n, _core._operand(a, _core._to_scalar(b)), **_ew_meta(n))
    return output


def maximum_wrapper(a, b) :
    a, b, output, n, walk, scalar = _core._prepare_binary(a, b)
    if scalar == "dev":  # keep 0-d device tensor on-device without .item() host sync
        (a, b), walk = _core._walk((a, b.to(a._dtype)), a.shape)
    elif scalar:
        # scalar maximum: clamp(min=b)
        clamp_forward_kernel[_1d_grid(n)](a, output, n, _core._operand(a, b), _core._number(a, 0), has_min=True, has_max=False, **_ew_meta(n))
        return output
    return _launch_elements(maximum_forward_kernel, "maximum", a, b, output, n, walk)


def minimum_wrapper(a, b) :
    a, b, output, n, walk, scalar = _core._prepare_binary(a, b)
    if scalar == "dev":  # keep 0-d device tensor on-device without .item() host sync
        (a, b), walk = _core._walk((a, b.to(a._dtype)), a.shape)
    elif scalar:
        # scalar minimum: clamp(max=b)
        clamp_forward_kernel[_1d_grid(n)](a, output, n, _core._number(a, 0), _core._operand(a, b), has_min=False, has_max=True, **_ew_meta(n))
        return output
    return _launch_elements(minimum_forward_kernel, "minimum", a, b, output, n, walk)


# ===========================================================================
# COMPARISON WRAPPERS
# ===========================================================================

def _mirror_ordered_comparison(a, b) -> bool:
    """True when `a` is a Python or host 0-d scalar and `b` is a tensor on a device: flipping `s <op> t` to `t <rev> s`
    keeps operand order without recursing when both sides are host 0-d."""
    return (
        _core._is_scalar(a)
        and (not isinstance(a, Tensor) or a._device == "cpu")
        and isinstance(b, Tensor)
        and b._device != "cpu"
    )


def gt(a, b) :
    if _mirror_ordered_comparison(a, b):
        return lt(b, a)   # a Python or host 0-d scalar first keeps its side: `s > t` is `t < s`
    a, b, output, n, walk, scalar = _core._prepare_comparison(a, b)
    if scalar:
        gt_scalar_kernel[_1d_grid(n)](a, output, n, _core._operand(a, b), **_ew_meta(n))
        return output
    return _launch_elements(gt_forward_kernel, "gt", a, b, output, n, walk)


def ge(a, b) :
    if _mirror_ordered_comparison(a, b):
        return le(b, a)   # a Python or host 0-d scalar first keeps its side: `s >= t` is `t <= s`
    a, b, output, n, walk, scalar = _core._prepare_comparison(a, b)
    if scalar:
        ge_scalar_kernel[_1d_grid(n)](a, output, n, _core._operand(a, b), **_ew_meta(n))
        return output
    return _launch_elements(ge_forward_kernel, "ge", a, b, output, n, walk)


def lt(a, b) :
    if _mirror_ordered_comparison(a, b):
        return gt(b, a)   # a Python or host 0-d scalar first keeps its side: `s < t` is `t > s`
    a, b, output, n, walk, scalar = _core._prepare_comparison(a, b)
    if scalar:
        lt_scalar_kernel[_1d_grid(n)](a, output, n, _core._operand(a, b), **_ew_meta(n))
        return output
    return _launch_elements(lt_forward_kernel, "lt", a, b, output, n, walk)


def eq(a, b) :
    if _core._is_complex(a, b):
        return logical_and_wrapper(*(eq(p, q) for p, q in zip(_parts(a), _parts(b))))
    a, b, output, n, walk, scalar = _core._prepare_comparison(a, b)
    if scalar:
        eq_scalar_kernel[_1d_grid(n)](a, output, n, _core._operand(a, b), **_ew_meta(n))
        return output
    return _launch_elements(eq_forward_kernel, "eq", a, b, output, n, walk)


def ne(a, b) :
    if _core._is_complex(a, b):
        return logical_or_wrapper(*(ne(p, q) for p, q in zip(_parts(a), _parts(b))))
    a, b, output, n, walk, scalar = _core._prepare_comparison(a, b)
    if scalar:
        ne_scalar_kernel[_1d_grid(n)](a, output, n, _core._operand(a, b), **_ew_meta(n))
        return output
    return _launch_elements(ne_forward_kernel, "ne", a, b, output, n, walk)


# The 2-D reduction tile (min / max / prod / std / var / norm / all / any over
# a dim). The adopted 8 x 1024 with 4 warps; `block_sizes.reduction_2d` in the
# hardware profile overrides it.
_REDUCTION_2D_TILE = (8, 1024, 4)


def _reduction_2d_tile() -> tuple:
    """`(BLOCK_M, BLOCK_N, num_warps)` for the row-wise reductions, from
    `block_sizes.reduction_2d` in config/vendors/<vendor>/<arch>.yml.

    `min` and `max` over a dim return a value AND its index, so their reduce
    carries a pair. A backend may need the whole tile to fit its threadgroup
    to aggregate one - the same property that governs `argmax` - and the
    threadgroup is `num_warps * 32`, which is why the warp count belongs to
    the tile. Absent key / no profile -> the adopted values.
    """
    bm, bn, warps = _REDUCTION_2D_TILE
    try:
        from nbxtensor._impl.ops._configs import active_vendor_profile
        cfg = (active_vendor_profile().get("block_sizes", {}) or {}).get("reduction_2d")
        if isinstance(cfg, dict):
            bm = int(cfg.get("block_m") or bm)
            bn = int(cfg.get("block_n") or bn)
            warps = int(cfg.get("num_warps") or warps)
    except Exception:
        pass
    return bm, bn, warps


def isin_wrapper(elements, test_elements, *, invert: bool = False,
                 assume_unique: bool = False):
    """aten::isin - elementwise membership test.

    elements      : Tensor (any int dtype), shape (...)
    test_elements : Tensor (same dtype), shape (K,) typically small
    returns       : Tensor bool, same shape as `elements`

    Small-op fast path: D2H both, numpy.isin on host, H2D the bool mask.
    Typical sizes in audio models are elements=(1, S<=2048), test_elements<=4K
    - a handful of microseconds on CPU. No torch imports.
    """
    import numpy as np
    for name, val in (("elements", elements), ("test_elements", test_elements)):
        if not isinstance(val, Tensor):
            raise TypeError(f"isin: {name} must be a Tensor, got {type(val).__name__}")
    if elements._device != test_elements._device or elements._device_idx != test_elements._device_idx:
        _core.refuse_apart("isin", elements=elements, test_elements=test_elements)
    if elements._device != "cpu":
        set_device(elements)
    elements_np, test_np = ((t.to(DType.float32) if t._dtype == DType.bfloat16 else t).contiguous().numpy()
                            for t in (elements, test_elements))          # each in its own type: an int64 loses nothing
    out_np = np.isin(elements_np, test_np,
                     assume_unique=bool(assume_unique),
                     invert=bool(invert))
    return Tensor.from_numpy(out_np.astype(np.bool_), device=elements.device)


def invoke_silu_and_mul(input_tensor, M, N):
    """Launch fused SwiGLU kernel: silu(input[:, :N]) * input[:, N:2*N].

    Args:
        input_tensor: Tensor [M, 2*N]
        M: number of rows
        N: output columns (half of input columns)

    Returns:
        Tensor [M, N]
    """
    output = _nt.empty((M, N), dtype=input_tensor._dtype,
                             device=f"{_gpu_backend()}:{input_tensor._device_idx}")
    BLOCK_M = 16
    BLOCK_N = min(triton.next_power_of_2(N), 1024)

    grid = (triton.cdiv(M, BLOCK_M), triton.cdiv(N, BLOCK_N))
    set_device(input_tensor)

    silu_and_mul_kernel[grid](
        input_tensor, output,
        M, N,
        input_tensor.stride(0), input_tensor.stride(1),
        output.stride(0), output.stride(1),
        BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N,
        num_warps=4, enable_fp_fusion=False,      # the chain rounds silu, then the product: no fma
    )
    return output


def _row_matrix(t):
    """`t` as an (M, N) matrix over its last dim, WITHOUT a copy when its rows are evenly strided - the last dim
    unit-stride and every leading dim mergeable into one row axis, as a split of a fused projection's last dim is (the
    gate and up halves of a SwiGLU: (B, S, N) views of a (B, S, 2N) buffer, row stride 2N). A copy otherwise. The
    kernels reading it take its row stride. Copied unconditionally, the two halves of mochi-1-preview's (2, 7 950,
    16 384) fp32 projection cost 2 x 497 MB the graph never priced, and its transformer overran the 8 GB rung by
    them (2026-10-28)."""
    shape, stride = tuple(t.shape), tuple(t.stride())
    n = shape[-1] if shape else 1
    m = 1
    for d in shape[:-1]:
        m *= d
    if len(shape) >= 2 and (stride[-1] == 1 or n == 1):
        dims = [i for i in range(len(shape) - 1) if shape[i] != 1]
        if all(stride[a] == stride[b] * shape[b] for a, b in zip(dims, dims[1:])):
            row = stride[dims[-1]] if dims else n
            return t.as_strided((m, n), (row, 1))
    return t.contiguous().view(m, n)


def swiglu_fused_wrapper(gate, up):
    """Fused SwiGLU with split gate/up tensors: silu(gate) * up.

    Used by the _fuse_swiglu_ops pass in TritonSequence to replace
    aten::silu + aten::mul with a single kernel launch. Gate and up may
    be N-D (typically [B, S, N]); we flatten everything but the last dim
    for the 2-D kernel.

    Args:
        gate: Tensor [..., N]
        up:   Tensor [..., N] (same shape as gate)

    Returns:
        Tensor same shape as gate.
    """
    # Align dtypes (matches the semantics of the pre-fusion aten::mul,
    # which relied on PyTorch dtype promotion).
    if gate.nbx_dtype != up.nbx_dtype:
        _order = (DType.float32, DType.bfloat16, DType.float16)
        widest = next(d for d in _order if d in (gate.nbx_dtype, up.nbx_dtype))
        if gate.nbx_dtype != widest:
            gate = gate.to(widest)
        if up.nbx_dtype != widest:
            up = up.to(widest)

    orig_shape = gate.shape
    gate2d = _row_matrix(gate)
    up2d = _row_matrix(up)
    M, N = gate2d.shape
    output = _nt.empty((M, N), dtype=gate2d._dtype,
                             device=f"{_gpu_backend()}:{gate2d._device_idx}")

    # One element-wise launch over the M x N elements, at the certified tile of their class (`_ew_meta`): the former
    # fixed 16 x 1024 tile (128 elements a thread) spilled on an M4 Pro, 84 us at a decode step's (1, 5632)
    # (2026-11-13). Each element is computed alone: the tile moves no value.
    n = M * N
    set_device(gate2d)
    silu_mul_split_kernel[_1d_grid(n)](
        gate2d, up2d, output,
        M, N,
        gate2d.stride(0), gate2d.stride(1),
        up2d.stride(0), up2d.stride(1),
        output.stride(0), output.stride(1),
        **_ew_meta(n), enable_fp_fusion=False,      # the chain rounds silu, then the product: no fma
    )
    return output.view(*orig_shape)



def rope_fused_wrapper(q_raw, k_raw, cos, sin):
    """Fused RoPE (Liger-style rotate_half) - applies to Q and K in one launch.

    Replaces the graph chain slice×4 + neg×2 + cat×2 + mul×4 + add×2 (plus
    the per-side _to_copy done downstream) with a single call to
    rope_forward_kernel (see kernels/ops/rope.py).

    Accepted layouts (HF-Llama post-transpose):
        q_raw : [B, H_q,  S, D]  (4D; logical view, physical memory [B,S,H_q,D])
        k_raw : [B, H_kv, S, D]  (4D; same B, S, D as q_raw; H_kv may differ for GQA)
        cos   : [1|B, S, D] or [1|B, 1, S, D]  (same S, D as q_raw)
        sin   : identical shape to cos

    Limitation: this wrapper never guesses the tensor layout and does not support
    [B, S, H, D] inputs, because when S == 1 the shapes alone cannot distinguish
    [B, H, S, D] from [B, S, H, D]. Any other shape raises ValueError before any copy.

    The kernel expects physical (B, S, H, D) layout with q/k row-stride =
    H*D. Since transpose is a zero-copy stride permutation, we do the
    inverse transpose+contiguous to materialise a fresh (B, S, H, D) buffer,
    apply the kernel in-place on the fresh buffer, then view it back as
    (B, H, S, D). The contiguous copy doubles as the arena-safety clone.
    """
    q_shape = tuple(q_raw.shape)
    k_shape = tuple(k_raw.shape)
    cos_shape = tuple(cos.shape)
    sin_shape = tuple(sin.shape)
    valid = (
        len(q_shape) == 4
        and len(k_shape) == 4
        and q_shape[0] == k_shape[0]
        and q_shape[2] == k_shape[2]
        and q_shape[3] == k_shape[3]
        and cos_shape == sin_shape
        and (
            (len(cos_shape) == 3 and cos_shape[0] in (1, q_shape[0])
             and cos_shape[1] == q_shape[2] and cos_shape[2] == q_shape[3])
            or (len(cos_shape) == 4 and cos_shape[0] in (1, q_shape[0])
                and cos_shape[1] == 1 and cos_shape[2] == q_shape[2] and cos_shape[3] == q_shape[3])
        )
    )
    if not valid:
        raise ValueError(
            "rope_fused_wrapper expects q [B, H_q, S, D] and k [B, H_kv, S, D] "
            "(4D with matching B, S, D) and cos/sin of identical shape "
            "[1|B, S, D] or [1|B, 1, S, D]; "
            f"got q={q_shape}, k={k_shape}, cos={cos_shape}, sin={sin_shape}"
        )

    # Squeeze cos/sin broadcast dims: [1|B, 1, S, D] -> [1|B, S, D].
    if cos.ndim == 4 and cos.shape[1] == 1:
        cos = cos.view(cos.shape[0], cos.shape[2], cos.shape[3])
    if sin.ndim == 4 and sin.shape[1] == 1:
        sin = sin.view(sin.shape[0], sin.shape[2], sin.shape[3])

    # The kernel computes in Q's dtype. A table WIDER than Q (fp32 tables, fp16 Q:
    # the decode case) is rounded to it on load - round-to-nearest, the stored
    # cast's conversion; the tables lie in [-1, 1], so the protected fp16 clamp
    # never applied - and the per-layer cast copy this replaces (TinyLlama: 44 a
    # token) is gone. A table NARROWER than Q (fp16 tables, fp32 Q: Sana's Gemma-2
    # encoder) is widened here, once per run (`_widened_once_per_run`). JUSTIFIED
    # COPY, 2 per run, no longer 2 per layer:
    # widened on load, the fp32 rotation's fused multiply-add moved with the
    # convert before it (1 ulp on a sixth of the elements, 2026-09-07), and an
    # explicit fma matched the fp32 path but not the fp16 one - the arithmetic
    # stays the plain expression, and the values arrive as they did. K is rotated
    # in place, so a K of another dtype than Q needs a buffer of Q's dtype.
    target_dt = q_raw.nbx_dtype
    if _core._wider_dtype(cos.nbx_dtype, q_raw.nbx_dtype) == q_raw.nbx_dtype and cos.nbx_dtype != q_raw.nbx_dtype:
        cos = _widened_once_per_run(cos, target_dt)      # once per run, not once per layer
    if _core._wider_dtype(sin.nbx_dtype, q_raw.nbx_dtype) == q_raw.nbx_dtype and sin.nbx_dtype != q_raw.nbx_dtype:
        sin = _widened_once_per_run(sin, target_dt)
    if k_raw.nbx_dtype != target_dt:
        k_raw = k_raw.to(target_dt)

    cos = cos.contiguous()
    sin = sin.contiguous()

    # Transpose back to (B, S, H, D) physical layout, then contiguous copy:
    # the kernel writes in-place, and this copy is our arena-safe clone.
    q_bshd = q_raw.transpose(1, 2).contiguous()
    k_bshd = k_raw.transpose(1, 2).contiguous()

    bs, sl, n_qh, hd = q_bshd.shape
    _, _, n_kh, _ = k_bshd.shape
    cos_bs = cos.shape[0]  # 1 (broadcast over batch) or bs

    # Row stride = H*D for (B, S, H, D) contiguous layout.
    q_row_stride = n_qh * hd
    k_row_stride = n_kh * hd

    pad_n_qh = triton.next_power_of_2(n_qh)
    pad_n_kh = triton.next_power_of_2(n_kh)
    pad_hd = triton.next_power_of_2(hd)
    BLOCK_SIZE = max(pad_n_qh, pad_n_kh)

    grid = (bs * sl,)
    set_device(q_bshd)

    rope_forward_kernel[grid](
        q_bshd, q_row_stride,
        k_bshd, k_row_stride,
        cos, cos.stride(-2),
        sin, sin.stride(-2),
        sl,
        bs=bs, cos_bs=cos_bs,
        n_qh=n_qh, n_kh=n_kh, hd=hd,
        pad_n_qh=pad_n_qh, pad_n_kh=pad_n_kh, pad_hd=pad_hd,
        BLOCK_SIZE=BLOCK_SIZE,
        BACKWARD_PASS=False,
        num_warps=4,
        enable_fp_fusion=False,        # the chain rounds each product: no fma (rope.py `_chain`)
    )

    # View back as (B, H, S, D) to match the pre-fusion output layout.
    q_out = q_bshd.transpose(1, 2)
    k_out = k_bshd.transpose(1, 2)
    return q_out, k_out


# ===========================================================================
# DTYPE CONVERSION WRAPPER
# ===========================================================================

def bf16_to_fp16_gpu(src: Tensor, out: "Tensor | None" = None, saturate: bool = False) -> Tensor:
    """bfloat16 patterns (a 2-byte integer tensor holding the raw bits) to float16 on the device: the one device
    conversion of the pair, through float32 (`ops/dtype_convert.bf16_to_fp16_kernel`).

    `out`: a float16 tensor of the same number of elements to write into - the SAME buffer as `src` converts in
    place (both are two bytes an element, and each element is read before it is written); none: a new tensor.
    `saturate`: past the fp16 range held at +-65504, the host rule's (`dtype.convert.bf16_bits_to_f16`)."""
    N = src.numel()
    dst = out if out is not None else _nt.empty(src._shape, DType.float16,
                                                     device=f"{_gpu_backend()}:{src._device_idx}")
    if dst.nbx_dtype != DType.float16 or dst.numel() != N:
        raise ValueError(f"bf16_to_fp16_gpu: out must be float16 with {N} elements, got {dst.nbx_dtype.name} "
                         f"with {dst.numel()}")
    set_device(src)
    _m = _ew_meta(N)
    bf16_to_fp16_kernel[_ew_grid(N, _m)](src, dst, N, BLOCK=_m['BLOCK_SIZE'], SATURATE=bool(saturate),
                                         num_warps=_m['num_warps'])
    return dst


# ===========================================================================
# GLU WRAPPER
# ===========================================================================

def glu_wrapper(x, dim: int = -1, act_func: str = 'sigmoid') :
    """Gated Linear Unit: out = x1 * act(x2) where x is split on dim."""
    _refuse_all_but_floats("glu", x)
    if not -x.ndim <= dim < x.ndim:
        raise IndexError(f"glu: dim {dim} is not an axis of a tensor of shape {tuple(x.shape)}")
    dim = dim % x.ndim
    if x.shape[dim] % 2:
        raise ValueError(f"glu: axis {dim} holds {x.shape[dim]} entries; its two halves take an even number")
    half_size = x.shape[dim] // 2
    x1, x2 = x.narrow(dim, 0, half_size), x.narrow(dim, half_size, half_size)
    x1, x2 = x1.contiguous(), x2.contiguous()
    output = _nt.empty_like(x1)
    if x1.numel() == 0:
        return output
    set_device(x1)
    glu_forward_kernel[_1d_grid(x1.numel())](
        x1, x2, output, x1.numel(), act_func,
        **_ew_meta(x1.numel()))
    return output


# ===========================================================================
# PHASE 2 WRAPPERS - Extracted from FlagGems reference
# ===========================================================================

def le(a, b) :
    if _mirror_ordered_comparison(a, b):
        return ge(b, a)   # a Python or host 0-d scalar first keeps its side: `s <= t` is `t >= s`
    a, b, output, n, walk, scalar = _core._prepare_comparison(a, b)
    if scalar:
        le_scalar_kernel[_1d_grid(n)](a, output, n, _core._operand(a, b), **_ew_meta(n))
        return output
    return _launch_elements(le_forward_kernel, "le", a, b, output, n, walk)


def softplus_wrapper(x, beta: float = 1.0, threshold: float = 20.0) :
    _refuse_all_but_floats("softplus", x)
    return _flat_unary(x, softplus_forward_kernel, None, beta, threshold)


def remainder_wrapper(a, b) :
    """Remainder (modulo): a % b."""
    from nbxtensor._impl.ops.remainder import remainder_forward_kernel, remainder_scalar_kernel
    a, b, output, n, walk, scalar = _core._prepare_binary(a, b, commutative=False)
    if scalar == "dev":  # off the timestep hot path: host extract, exact old behavior
        b, scalar = _core._to_scalar(b), True
    if scalar:
        remainder_scalar_kernel[_1d_grid(n)](a, output, n, _core._operand(a, b), **_ew_meta(n))
        return output
    return _launch_elements(remainder_forward_kernel, "remainder", a, b, output, n, walk)


# ===========================================================================
# PHASE 3 - Simple element-wise wrappers
# ===========================================================================

def exp2_wrapper(x) :
    return _flat_unary(_promote_int_unary(x), exp2_forward_kernel)


def tan_wrapper(x) :
    return _flat_unary(_promote_int_unary(x), tan_forward_kernel)


def celu_wrapper(x, alpha: float = 1.0) :
    _refuse_all_but_floats("celu", x)
    return _flat_unary(x, celu_forward_kernel, None, alpha)


def log_sigmoid_wrapper(x) :
    _refuse_all_but_floats("log_sigmoid", x)
    return _flat_unary(x, log_sigmoid_forward_kernel)


def isfinite_wrapper(x) :
    if x.is_complex():
        return logical_and_wrapper(isfinite_wrapper(x.real), isfinite_wrapper(x.imag))
    x = x.contiguous()
    output = _nt.empty(x.shape, dtype=DType.bool_, device=x.device)
    set_device(x)
    isfinite_forward_kernel[_1d_grid(x.numel())](x, output, x.numel(), **_ew_meta(x.numel()))
    return output


def isinf_wrapper(x) :
    if x.is_complex():
        return logical_or_wrapper(isinf_wrapper(x.real), isinf_wrapper(x.imag))
    x = x.contiguous()
    output = _nt.empty(x.shape, dtype=DType.bool_, device=x.device)
    set_device(x)
    isinf_forward_kernel[_1d_grid(x.numel())](x, output, x.numel(), **_ew_meta(x.numel()))
    return output


def isnan_wrapper(x) :
    if x.is_complex():
        return logical_or_wrapper(isnan_wrapper(x.real), isnan_wrapper(x.imag))
    x = x.contiguous()
    output = _nt.empty(x.shape, dtype=DType.bool_, device=x.device)
    set_device(x)
    isnan_forward_kernel[_1d_grid(x.numel())](x, output, x.numel(), **_ew_meta(x.numel()))
    return output


def nan_to_num_wrapper(x, nan: float = 0.0,
                       posinf: float = 3.4028235e+38,
                       neginf: float = -3.4028235e+38, inplace: bool = False) :
    """`inplace`: write over a contiguous `x` (an element-wise map: each element read once, then written) - the math
    attention's probabilities, whose copy was one more [B*H, Tq, Tk] buffer at its peak."""
    if x.is_complex():
        return nan_to_num_wrapper(x.view_as_real(), nan, posinf, neginf, inplace).view_as_complex()
    if not x.is_floating_point():
        return x if inplace else x.clone()          # a whole number is never nan nor infinite
    x = x.contiguous()
    output = x if inplace else _nt.empty_like(x)
    set_device(x)
    nan_to_num_forward_kernel[_1d_grid(x.numel())](
        x, output, x.numel(), nan, posinf, neginf,
        **_ew_meta(x.numel()))
    return output


def threshold_wrapper(x, threshold: float, value: float) :
    return _flat_unary(x, threshold_forward_kernel, None, _core._number(x, threshold), _core._number(x, value))


# ===========================================================================
# PHASE 4 - Full coverage wrappers
# ===========================================================================

# ---------------------------------------------------------------------------
# Addcdiv / Addcmul (3-tensor + scalar)
# ---------------------------------------------------------------------------

def _laid_out(t, shape):
    """`t` spread to `shape`, contiguous."""
    return (t if tuple(t.shape) == shape else t.expand(*shape)).contiguous()


def _at_one_shape(*operands, floating=False):
    """The operands of a kernel that reads each element by element, contiguous at their common shape and in their common
    dtype (a 0-d one counts as it does in a binary operation); when `floating`, whole numbers and booleans are read at
    the default float."""
    names = [[canonical_name(t._dtype) for t in operands if (t.ndim == 0) == flat] for flat in (False, True)]
    dtype = functools.reduce(binary_result, names[0] or names[1])
    if names[0]:
        dtype = functools.reduce(zero_dim_result, names[1], dtype)
    dtype = parse_dtype(float_math_input(dtype) if floating else dtype)
    shape = functools.reduce(lambda a, b: tuple(broadcast_shapes(a, b)), (tuple(t.shape) for t in operands))
    return [_laid_out(t.to(dtype), shape) for t in operands]


def addcdiv_wrapper(input, tensor1,
                    tensor2, value: float = 1.0) :
    """result = input + value * (tensor1 / tensor2), the three read at their common shape and dtype; whole numbers are
    divided in float32."""
    _core.refuse_apart("addcdiv", input=input, tensor1=tensor1, tensor2=tensor2)
    if _core._is_complex(input, tensor1, tensor2, value):
        return add(input, mul(div(tensor1, tensor2), value))
    input, tensor1, tensor2 = _at_one_shape(input, tensor1, tensor2, floating=True)
    output = _nt.empty_like(input)
    set_device(input)
    addcdiv_forward_kernel[_1d_grid(input.numel())](
        input, tensor1, tensor2, output, input.numel(), value,
        **_ew_meta(input.numel()))
    return output


def addcmul_wrapper(input, tensor1,
                    tensor2, value: float = 1.0) :
    """result = input + value * tensor1 * tensor2, the three read at their common shape and dtype; whole numbers are
    computed in the integers, and in float32 when `value` is a fraction."""
    _core.refuse_apart("addcmul", input=input, tensor1=tensor1, tensor2=tensor2)
    if _core._is_complex(input, tensor1, tensor2, value):
        return add(input, mul(mul(tensor1, tensor2), value))
    input, tensor1, tensor2 = _at_one_shape(input, tensor1, tensor2, floating=value != value or value % 1 != 0)
    output = _nt.empty_like(input)
    set_device(input)
    addcmul_forward_kernel[_1d_grid(input.numel())](
        input, tensor1, tensor2, output, input.numel(), _core._factor(input, value),
        **_ew_meta(input.numel()))
    return output


# ---------------------------------------------------------------------------
# Bitwise ops (binary: AND/OR, unary: NOT)
# ---------------------------------------------------------------------------

def _spread_second_operand(a, b):
    """The number or 0-d device tensor `b` read beside each element of the contiguous `a`, in its dtype:
    ((a, b), walk)."""
    return _core._walk((a, b.to(a._dtype) if isinstance(b, _nt.Tensor) else _core._one_entry(b, a, a._dtype)), a.shape)


def bitwise_and_wrapper(a, b) :
    _refuse_all_but_bits("bitwise_and", a, b)
    # _prepare_binary = the universal binary contract (dtype align, device
    # align, BROADCAST). The former `a.contiguous(); empty_like(a)`
    # form silently ignored broadcasting: bitwise_and([1,1,S,1], [1,1,1,S])
    # (the T5 extended-attention-mask outer product q_valid & k_valid, Allegro
    # text_encoder) returned the elementwise diagonal [1,1,S,1] instead of
    # [1,1,S,S] - same numel, so no OOB crash - and the downstream expand
    # stretched the q-valid column over the key axis: NO key masking, every
    # real token attended all pad tokens in every T5 layer (triton cond-branch
    # 35.8% drift vs compiled at native, uncond clean because the empty-prompt
    # mask is all-ones = inert).
    a, b, output, n, walk, scalar = _core._prepare_binary(a, b)
    if scalar:
        # 0-dim / python-scalar operand (e.g. the built `mask.all() & qside`
        # opening the T5 extended-mask chain): one element of a's dtype, read
        # at stride 0 without host .item() sync.
        (a, b), walk = _spread_second_operand(a, b)
    return _launch_elements(bitwise_and_forward_kernel, "bitwise_and", a, b, output, n, walk)


def bitwise_or_wrapper(a, b) :
    _refuse_all_but_bits("bitwise_or", a, b)
    # Same universal binary contract as bitwise_and_wrapper (broadcast fix).
    a, b, output, n, walk, scalar = _core._prepare_binary(a, b)
    if scalar:
        # Scalar operand: read at stride 0 (see bitwise_and_wrapper).
        (a, b), walk = _spread_second_operand(a, b)
    return _launch_elements(bitwise_or_forward_kernel, "bitwise_or", a, b, output, n, walk)


def bitwise_not_wrapper(x) :
    _refuse_all_but_bits("bitwise_not", x)
    # torch.bitwise_not on a BOOL tensor is the LOGICAL NOT (0<->1), NOT the
    # bitwise complement: ~True(1)=254, ~False(0)=255 are both non-zero, so the
    # bitwise kernel yields an all-True bool tensor. Route bool through
    # logical_not. Surfaced by the parakeet conformer attention padding mask
    # (`~(arange<len)`): an all-True mask made masked_fill overwrite every score
    # with -1e4 -> uniform softmax -> dead self-attention -> garbage transcription.
    if getattr(x, "nbx_dtype", None) == DType.bool_:
        return logical_not_wrapper(x)
    return _flat_unary(x, bitwise_not_forward_kernel)


# ---------------------------------------------------------------------------
# Logical ops (binary: AND/OR → bool, unary: NOT → bool)
# ---------------------------------------------------------------------------

def _truth(x):
    """A complex operand as the boolean a logical operation reads: true where either part is not zero."""
    return ne(x, 0) if isinstance(x, Tensor) and x.is_complex() else bool(x) if isinstance(x, complex) else x


def logical_and_wrapper(a, b) :
    a, b = _truth(a), _truth(b)
    # _prepare_comparison = the universal binary contract with a bool output
    # (dtype align, device align, BROADCAST). Same broadcast fix
    # as bitwise_and_wrapper - the former form silently ignored broadcasting.
    a, b, output, n, walk, scalar = _core._prepare_comparison(a, b)
    if scalar:
        # Scalar operand: read at stride 0 (see bitwise_and_wrapper).
        (a, b), walk = _spread_second_operand(a, b != 0)
    return _launch_elements(logical_and_forward_kernel, "logical_and", a, b, output, n, walk)


def logical_or_wrapper(a, b) :
    a, b = _truth(a), _truth(b)
    # Same universal binary contract as logical_and_wrapper (broadcast fix).
    a, b, output, n, walk, scalar = _core._prepare_comparison(a, b)
    if scalar:
        # Scalar operand: read at stride 0 (see bitwise_and_wrapper).
        (a, b), walk = _spread_second_operand(a, b != 0)
    return _launch_elements(logical_or_forward_kernel, "logical_or", a, b, output, n, walk)


def logical_not_wrapper(x) :
    if x.is_complex():
        return eq(x, 0)
    x = x.contiguous()
    output = _nt.empty(x.shape, dtype=DType.bool_, device=x.device)
    set_device(x)
    logical_not_forward_kernel[_1d_grid(x.numel())](x, output, x.numel(), **_ew_meta(x.numel()))
    return output


# ---------------------------------------------------------------------------
# Lerp (linear interpolation)
# ---------------------------------------------------------------------------

def lerp_wrapper(input, end, weight) :
    """Linear interpolation: numerically stable two-branch formula. The operands are read at their common shape and dtype,
    whole numbers at the default float."""
    if isinstance(weight, Tensor) and weight.ndim == 0 and weight._device == "cpu" and input._device != "cpu":
        _core.refuse_apart("lerp", input=input, end=end)
        weight = float(weight.item())
    else:
        _core.refuse_apart("lerp", input=input, end=end, weight=weight if isinstance(weight, Tensor) else None)
    if _core._is_complex(input, end, weight):
        return add(input, mul(sub(end, input), weight))
    input, end, *spread = _at_one_shape(input, end, *([weight] if isinstance(weight, Tensor) else []), floating=True)
    output = _nt.empty_like(input)
    if spread:
        weight = spread[0]
        set_device(input)
        lerp_tensor_forward_kernel[_1d_grid(input.numel())](
            input, end, weight, output, input.numel(),
            **_ew_meta(input.numel()))
    elif abs(weight) < 0.5:
        set_device(input)
        lerp_scalar_head_kernel[_1d_grid(input.numel())](
            input, end, output, input.numel(), float(weight),
            **_ew_meta(input.numel()))
    else:
        set_device(input)
        lerp_scalar_tail_kernel[_1d_grid(input.numel())](
            input, end, output, input.numel(), float(weight),
            **_ew_meta(input.numel()))
    return output


# ---------------------------------------------------------------------------
# Min / Max (value reductions, two-pass global)
# ---------------------------------------------------------------------------

def min_wrapper(x, dim=None, keepdim=False):
    """Min reduction. Two-pass global. Returns scalar for dim=None. A tensor in second place is `aten::min.other`:
    the element-wise minimum of the two."""
    import math
    if isinstance(dim, Tensor):
        return minimum_wrapper(x, dim)
    if x.numel() == 0:
        values = _red.reduction_of_nothing("min", x, dim, keepdim, x.nbx_dtype)       # refused when `dim` is None
        return values, _red.reduction_of_nothing("min", x, dim, keepdim, DType.int64)
    x = x.contiguous()
    if dim is None:
        M = x.numel()
        BLOCK_SIZE = triton.next_power_of_2(math.ceil(math.sqrt(M)))
        mid_size = triton.cdiv(M, BLOCK_SIZE)
        BLOCK_MID = triton.next_power_of_2(mid_size)
        mid = _nt.empty(mid_size, dtype=x.nbx_dtype, device=x.device)
        out = _nt.empty([], dtype=x.nbx_dtype, device=x.device)
        set_device(x.view(-1))
        min_kernel_mid[(mid_size,)](x.view(-1), mid, M, BLOCK_SIZE=BLOCK_SIZE)
        set_device(mid)
        min_kernel_result[(1,)](mid, out, mid_size, BLOCK_MID=BLOCK_MID)
        return out
    else:
        dim = dim % x.ndim
        shape = list(x.shape)
        N = shape[dim]
        M = x.numel() // N
        x_perm = x.movedim(dim, -1).contiguous().reshape(M, N)
        out = _nt.empty(M, dtype=x.nbx_dtype, device=x.device)
        out_index = _nt.empty(M, dtype=DType.int64, device=x.device)
        _red_bm, _red_bn, _red_warps = _reduction_2d_tile()
        grid = (triton.cdiv(M, _red_bm),)
        set_device(x_perm)
        # The kernel writes the value AND its index (ATen's min.dim returns
        # both); the wrapper passed four arguments to a five-argument kernel
        # - a latent defect on a path no model of the zoo exercised, found by
        # the kernel reference bank (2026-09-05).
        min_kernel[grid](x_perm, out, out_index, M, N,
                         BLOCK_M=_red_bm, BLOCK_N=_red_bn,
                         num_warps=_red_warps)
        shape[dim] = 1
        values = out.view(shape)
        indices = out_index.view(shape)
        if not keepdim:
            values = values.squeeze(dim)
            indices = indices.squeeze(dim)
        return values, indices


def max_wrapper(x, dim=None, keepdim=False):
    """Max reduction. Two-pass global. Returns scalar for dim=None. A tensor in second place is `aten::max.other`:
    the element-wise maximum of the two."""
    import math
    if isinstance(dim, Tensor):
        return maximum_wrapper(x, dim)
    if x.numel() == 0:
        values = _red.reduction_of_nothing("max", x, dim, keepdim, x.nbx_dtype)       # refused when `dim` is None
        return values, _red.reduction_of_nothing("max", x, dim, keepdim, DType.int64)
    x = x.contiguous()
    if dim is None:
        M = x.numel()
        BLOCK_SIZE = triton.next_power_of_2(math.ceil(math.sqrt(M)))
        mid_size = triton.cdiv(M, BLOCK_SIZE)
        BLOCK_MID = triton.next_power_of_2(mid_size)
        mid = _nt.empty(mid_size, dtype=x.nbx_dtype, device=x.device)
        out = _nt.empty([], dtype=x.nbx_dtype, device=x.device)
        set_device(x.view(-1))
        max_kernel_mid[(mid_size,)](x.view(-1), mid, M, BLOCK_SIZE=BLOCK_SIZE)
        set_device(mid)
        max_kernel_result[(1,)](mid, out, mid_size, BLOCK_MID=BLOCK_MID)
        return out
    else:
        dim = dim % x.ndim
        shape = list(x.shape)
        N = shape[dim]
        M = x.numel() // N
        x_perm = x.movedim(dim, -1).contiguous().reshape(M, N)
        out = _nt.empty(M, dtype=x.nbx_dtype, device=x.device)
        out_index = _nt.empty(M, dtype=DType.int64, device=x.device)
        _red_bm, _red_bn, _red_warps = _reduction_2d_tile()
        grid = (triton.cdiv(M, _red_bm),)
        set_device(x_perm)
        # The kernel writes the value AND its index (ATen's max.dim returns
        # both); the wrapper passed four arguments to a five-argument kernel
        # - a latent defect on a path no model of the zoo exercised, found by
        # the kernel reference bank (2026-09-05).
        max_kernel[grid](x_perm, out, out_index, M, N,
                         BLOCK_M=_red_bm, BLOCK_N=_red_bn,
                         num_warps=_red_warps)
        shape[dim] = 1
        values = out.view(shape)
        indices = out_index.view(shape)
        if not keepdim:
            values = values.squeeze(dim)
            indices = indices.squeeze(dim)
        return values, indices


# ---------------------------------------------------------------------------
# Bincount - small histogram for MoE routing
# ---------------------------------------------------------------------------

def bincount_wrapper(x, weights=None, minlength: int = 0):
    """aten::bincount on the host (the input is a small 1-D integer tensor). Counts are int64; with `weights`, the sum
    of each bin's weights, in float32 for float32 weights and float64 for any other, as ATen's."""
    import numpy as np
    if x.ndim != 1:
        raise RuntimeError("bincount only supports 1-d non-negative integral inputs.")
    if x.is_floating_point() or x.is_complex() or x.nbx_dtype == DType.bool_:
        raise NotImplementedError(f"bincount: not implemented for {x.nbx_dtype.name}")
    if weights is not None and (x._device != weights._device or x._device_idx != weights._device_idx):
        _core.refuse_apart("bincount", input=x, weights=weights)
    arr = np.asarray(x.contiguous().numpy()).astype(np.int64)
    if weights is None:
        counts = np.bincount(arr, minlength=int(minlength)).astype(np.int64)
    else:
        w = np.asarray(weights.contiguous().numpy())
        counts = np.bincount(arr, weights=w, minlength=int(minlength)).astype(
            np.float32 if weights.nbx_dtype == DType.float32 else np.float64)
    if x._device == "cpu":
        return Tensor.from_numpy(counts, device="cpu")
    DeviceAllocator.set_device(x._device_idx)
    return Tensor.from_numpy(counts)


def histc_wrapper(x, bins: int = 100, min=0, max=0):
    """aten::histc: how many elements of `x`, any shape, fall in each of `bins` equal bins over [min, max], in `x`'s
    dtype. min == max asks for the range of `x` itself, one wider on each side when every element is the same."""
    from nbxtensor._impl.ops.histc_op import histc_kernel
    bins, low, high = int(bins), float(min), float(max)
    if not x.is_floating_point():
        _core.refuse_argument("histc", "self", x.nbx_dtype.name, "ATen counts floating point elements")
    if bins <= 0:
        _core.refuse_argument("histc", "bins", bins, "at least one bin is needed")
    x = _core._ensure_cuda(x).contiguous()
    n = x.numel()
    if low == high and n > 0:
        held = x.float().numpy() if x.nbx_dtype == DType.bfloat16 else x.numpy()
        low, high = float(held.min()), float(held.max())
    if low == high:
        low, high = low - 1.0, high + 1.0
    if not (low < high and high - low < float("inf")):
        _core.refuse_argument("histc", "range", (low, high), "it is a finite one, its lower end first")
    if n == 0:
        return _nt.zeros((bins,), dtype=x.nbx_dtype, device=x.device)
    out = _nt.empty((bins,), dtype=x.nbx_dtype, device=x.device)
    BLOCK, BINS_BLOCK = 256, 16
    _core.set_device(x)
    histc_kernel[(triton.cdiv(bins, BINS_BLOCK),)](x, out, low, high, n, bins, BINS_BLOCK=BINS_BLOCK, BLOCK_SIZE=BLOCK)
    return out


# ---------------------------------------------------------------------------
# Sort (radix sort - complex, uses Triton radix sort kernels)
# ---------------------------------------------------------------------------

def sort_wrapper(x, dim: int = -1,
                 descending: bool = False, stable: bool = False):
    """Sort via Triton radix sort. Uses histogram + cumsum + sweep pipeline.
    All compute via Triton kernels, allocation via Tensor.

    For the exclusive prefix sum step, we use our Triton cumsum kernel
    uses Triton radix sort kernels.
    """
    from nbxtensor._impl.ops.sort_op import (
        convert_to_uint_preserve_order,
        radix_sort_histogram_kernel,
        radix_sort_tile_counts_kernel,
        radix_sort_tile_prefix_kernel,
        radix_sort_scatter_kernel,
    )
    import math as _math

    if dim < 0:
        dim = dim + x.ndim
    if x.numel() == 0:
        return x.clone(), _nt.empty(x.shape, device=x.device, dtype=DType.int64)
    if dim != x.ndim - 1:
        vals, idxs = sort_wrapper(x.movedim(dim, -1).contiguous(), -1, descending=descending, stable=stable)
        return vals.movedim(-1, dim).contiguous(), idxs.movedim(-1, dim).contiguous()

    n = x.shape[dim]
    m = x.numel() // n
    num_bits = x.element_size() * 8
    k_bits = 8
    n_passes = triton.cdiv(num_bits, k_bits)
    num_bins = 2 ** k_bits

    TILE_N = 1024
    tiles_per_cta = 8
    CTA_TILE = tiles_per_cta * TILE_N
    grid_n = triton.cdiv(n, CTA_TILE)

    # Allocate all buffers
    global_hist = _nt.zeros((m, n_passes, num_bins), device=x.device, dtype=DType.int32)

    TILE_R = 8

    # Stage 1: compute global histogram
    set_device(x.contiguous())
    radix_sort_histogram_kernel[(m * grid_n,)](
        x.contiguous(), global_hist,
        n_passes, m, n, tiles_per_cta,
        TILE_N, TILE_R, k_bits, descending)

    # Exclusive prefix sum on histogram (use our cumsum kernel)
    # cumsum along last dim, then subtract self → exclusive prefix sum
    hist_cumsum = _nt.empty_like(global_hist)
    for b in range(m):
        for p in range(n_passes):
            row = global_hist[b, p]
            cs = _red.cumsum_wrapper(row, dim=0, dtype=DType.int32)          # the count of one row's elements
            hist_cumsum[b, p] = cs - row
    ex_cumsum = hist_cumsum.to(DType.int32)

    # Double buffers. The sweep kernel CARRIES the associate array (the
    # argsort indices) through the radix passes - it never synthesizes
    # initial positions, so the buffer must start as arange(n) PER ROW
    # (R33-pure via the triton arange kernel). First live firing (the
    # Ming windowed-ViT argsort) exposed the old init: an empty (0, n)
    # zeros buffer from an invalid zeros(0, n, dtype=...) call.
    arr_in = x.contiguous().clone()
    indices_in = _nt.empty((m, n), dtype=DType.int64,
                                 device=x.device)
    set_device(indices_in)
    for b in range(m):
        arange_kernel[_1d_grid(n)](
            indices_in[b], 0, 1, n, **_ew_meta(n))
    arr_out = _nt.empty_like(arr_in)
    indices_out = _nt.empty_like(indices_in)

    grid_r = triton.cdiv(num_bins, TILE_R)
    SWEEP_TILE = 2048
    sweep_grid_n = triton.cdiv(n, SWEEP_TILE)
    # `status` holds each tile's per-bin COUNT; `tile_prefix` the exclusive scan
    # of those counts along the tile axis. Two buffers of the same shape, and
    # the second is what the scatter reads instead of spinning on the first.
    status = _nt.empty((m, num_bins, sweep_grid_n), device=x.device, dtype=DType.int32)
    tile_prefix = _nt.empty((m, num_bins, sweep_grid_n), device=x.device, dtype=DType.int32)

    # Stage 2: sweep per radix pass. OUT_N is the STATUS row stride the
    # kernel indexes with pid_n ∈ [0, sweep_grid_n) - it must be the CTA
    # count along n, never n itself (the old call passed n: every status
    # write past bin 0 landed out of the (m, bins, sweep_grid_n) buffer).
    for i in range(n_passes):
        status.fill_(0)
        set_device(arr_in)
        # THREE launches, not one. The single-kernel form carried a decoupled
        # lookback - a cross-CTA spin - which Triton does not order and Metal
        # does not make co-resident: measured wrong from n=2049 (the first size
        # past one 2048 tile), losing elements. `cumsum_wrapper` in this file
        # already does its cross-tile scan as separate launches and is correct
        # at eight tiles; this follows it.
        radix_sort_tile_counts_kernel[(m * sweep_grid_n, grid_r)](
            arr_in, status, m, n, sweep_grid_n,
            SWEEP_TILE, TILE_R, k_bits, i * k_bits, descending)
        radix_sort_tile_prefix_kernel[(m * num_bins,)](
            status, tile_prefix, sweep_grid_n, sweep_grid_n,
            TILES_POW2=triton.next_power_of_2(sweep_grid_n))
        radix_sort_scatter_kernel[(m * sweep_grid_n, grid_r)](
            arr_in, indices_in, arr_out, indices_out,
            ex_cumsum, tile_prefix,
            n_passes, i, i * k_bits, m, n, sweep_grid_n,
            SWEEP_TILE, TILE_R, k_bits, descending)
        arr_in, arr_out = arr_out, arr_in
        indices_in, indices_out = indices_out, indices_in

    # Values keep x's shape (clone lineage); indices were built (m, n) -
    # fold them back to the input shape for the aten::sort contract.
    return arr_in, indices_in.view(x.shape)


def logical_xor_wrapper(a, b) :
    a, b = _truth(a), _truth(b)
    # The universal binary contract (dtype align, device align,
    # BROADCAST) like logical_and / logical_or: the former form read a
    # broadcast operand flat past its end - 34 % of the bank's broadcast
    # case was wrong (found by the reference bank, 2026-09-05).
    a, b, output, n, walk, scalar = _core._prepare_comparison(a, b)
    if scalar:
        (a, b), walk = _spread_second_operand(a, b != 0)
    return _launch_elements(logical_xor_kernel, "logical_xor", a, b, output, n, walk)


def _shift(a, b, kernel, scalar_kernel, op):
    """a shifted by b, in the operands' result dtype (`_core._result_dtype`): a Python int amount by the scalar
    kernel, a tensor amount element by element once both are broadcast (`_int_operands`)."""
    dtype = _core._result_dtype(a, b)
    if isinstance(a, Tensor) and not isinstance(b, Tensor):
        a = a.to(dtype).contiguous()
        output = _nt.empty_like(a)
        set_device(a)
        scalar_kernel[_1d_grid(a.numel())](a, output, a.numel(), int(b), **_ew_meta(a.numel()))
        return output
    return _int_elements(a, b, dtype, kernel, op)


def bitwise_left_shift_wrapper(a, b) :
    _refuse_all_but_bits("bitwise_left_shift", a, b, booleans=False)
    from nbxtensor._impl.ops.bitwise_left_shift import bitwise_left_shift_scalar_kernel
    return _shift(a, b, bitwise_left_shift_kernel, bitwise_left_shift_scalar_kernel, "left_shift")


def bitwise_right_shift_wrapper(a, b) :
    _refuse_all_but_bits("bitwise_right_shift", a, b, booleans=False)
    from nbxtensor._impl.ops.bitwise_right_shift import bitwise_right_shift_scalar_kernel
    return _shift(a, b, bitwise_right_shift_kernel, bitwise_right_shift_scalar_kernel, "right_shift")


def addr_wrapper(input, vec1, vec2,
                 beta: float = 1.0, alpha: float = 1.0) :
    """Outer product add: out = beta*input + alpha*(vec1 outer vec2), of vectors of M and N and a bias ATen spreads over
    [M, N]. Any other shape is refused by name before anything is copied. A boolean says whether that is not zero."""
    if vec1.ndim != 1 or vec2.ndim != 1:
        raise ValueError(f"addr: {tuple(vec1.shape)} by {tuple(vec2.shape)}: the outer product takes two vectors")
    M, N = vec1.shape[0], vec2.shape[0]
    _la._refuse_another_bias("addr", input.shape, (M, N))
    _core.refuse_apart("addr", input=input, vec1=vec1, vec2=vec2)
    if input._dtype == DType.bool_:
        return addr_wrapper(*(t.to(DType.int64) for t in (input, vec1, vec2)), beta, alpha).to(DType.bool_)
    input, vec1, vec2 = input.contiguous(), vec1.contiguous(), vec2.contiguous()
    output = _nt.empty((M, N), device=input.device, dtype=input.nbx_dtype)
    if output.numel() == 0:
        return output
    # the kernel walks the bias by its strides: 0 along an axis it is spread over
    bias_strides = (0,) * (2 - input.ndim) + tuple(
        input.stride(d) if input.shape[d] > 1 else 0 for d in range(input.ndim))
    BLOCK_M = min(32, triton.next_power_of_2(M))
    cols = min(32, triton.next_power_of_2(N))
    BLOCK_N = block_within(N, cols)
    BLOCK_M = max(1, BLOCK_M // (BLOCK_N // cols))       # a wider tile keeps its area
    grid = (triton.cdiv(M, BLOCK_M), triton.cdiv(N, BLOCK_N))
    set_device(input)
    addr_kernel[grid](
        input, vec1, vec2, output,
        beta, alpha, M, N,
        *bias_strides,
        vec1.stride(0), vec2.stride(0),
        output.stride(0), output.stride(1),
        BLOCK_M, BLOCK_N)
    return output


def clamp_min_wrapper(x, min_val) :
    """Clamp minimum: out = max(x, min_val)."""
    if isinstance(min_val, Tensor):
        return maximum_wrapper(x, min_val)
    return _flat_unary(x, clamp_forward_kernel, None, _core._number(x, min_val), _core._number(x, 0),
                       has_min=True, has_max=False)


# Maximum per-chunk width for iterative top-k selection (stage 1 and hierarchical stage 2).
# Stage 2 merges candidates with the same iterative selection kernel in levels of at most
# _TOPK_CHUNK_MAX, so compile time stays flat regardless of k or vocabulary width.
_TOPK_CHUNK_MAX = 8192


def topk_wrapper(x, k: int, dim: int = -1,
                 largest: bool = True, sorted: bool = True):
    """Top-k via iterative-selection Triton kernels (stage 1 per-chunk + hierarchical stage 2 merge)."""
    from nbxtensor._impl.ops.topk import topk_stage1_kernel, topk_stage2_kernel

    if dim < 0:
        dim = dim + x.ndim
    if dim != x.ndim - 1:
        vals, idxs = topk_wrapper(x.movedim(dim, -1).contiguous(), k, -1, largest=largest, sorted=sorted)
        return vals.movedim(-1, dim).contiguous(), idxs.movedim(-1, dim).contiguous()

    topk_n = x.shape[dim]
    if k < 0 or k > topk_n:
        raise RuntimeError(f"topk: selected index k={k} out of range for dimension of size {topk_n}")

    out_shape = x.shape[:-1] + (k,)
    if k == 0 or x.numel() == 0:
        return (_nt.empty(out_shape, device=x.device, dtype=x.nbx_dtype),
                _nt.empty(out_shape, device=x.device, dtype=DType.int64))

    if _core._is_whole(x) or k > _TOPK_CHUNK_MAX // 2:
        # Whole numbers go through radix sort (bitwise exact; topk kernels compare in fp32).
        # Very large k (> _TOPK_CHUNK_MAX // 2) cannot be shrunk by hierarchical merge chunks
        # of width _TOPK_CHUNK_MAX (2 * k > _TOPK_CHUNK_MAX) and is faster via O(N) radix sort.
        values, indices = sort_wrapper(x, dim, descending=largest)
        return values.narrow(dim, 0, k).contiguous(), indices.narrow(dim, 0, k).contiguous()

    descending = largest
    batch_size = x.numel() // topk_n

    # Heuristic chunk size for stage 1: keep chunks small for SM parallelism and ensure
    # chunk_size >= 2 * k when multiple chunks are needed so stage 1 strictly shrinks candidates.
    chunk_size = 256 if topk_n < 1024 else 1024
    if chunk_size < k:
        chunk_size = triton.next_power_of_2(k)
    if topk_n > chunk_size and chunk_size < 2 * k:
        chunk_size = min(_TOPK_CHUNK_MAX, triton.next_power_of_2(2 * k))

    chunk_num = triton.cdiv(topk_n, chunk_size)

    # Stage 1: per-chunk top-k (iterative selection -> already sorted in requested order).
    s1_vals = _nt.empty(batch_size * chunk_num * k, device=x.device, dtype=x.nbx_dtype)
    s1_idxs = _nt.empty(batch_size * chunk_num * k, device=x.device, dtype=DType.int64)
    set_device(s1_vals)
    topk_stage1_kernel[batch_size, chunk_num](
        s1_vals, s1_idxs, x.contiguous(),
        k, topk_n, chunk_size, descending)

    if chunk_num == 1:
        return s1_vals.reshape(out_shape), s1_idxs.reshape(out_shape)

    # Stage 2: hierarchical iterative-selection merge carrying true int64 indices.
    cur_vals, cur_idxs, cur_n = s1_vals, s1_idxs, chunk_num * k
    merge_chunk = min(_TOPK_CHUNK_MAX, max(2048, triton.next_power_of_2(2 * k)))
    while True:
        if cur_n <= merge_chunk:
            block_size = triton.next_power_of_2(cur_n)
            out_vals = _nt.empty(out_shape, device=x.device, dtype=x.nbx_dtype)
            out_idxs = _nt.empty(out_shape, device=x.device, dtype=DType.int64)
            set_device(out_vals)
            topk_stage2_kernel[batch_size, 1](
                out_vals, out_idxs, cur_vals, cur_idxs,
                k, cur_n, block_size, descending)
            return out_vals, out_idxs

        merge_chunks = triton.cdiv(cur_n, merge_chunk)
        next_n = merge_chunks * k
        next_vals = _nt.empty(batch_size * next_n, device=x.device, dtype=x.nbx_dtype)
        next_idxs = _nt.empty(batch_size * next_n, device=x.device, dtype=DType.int64)
        set_device(next_vals)
        topk_stage2_kernel[batch_size, merge_chunks](
            next_vals, next_idxs, cur_vals, cur_idxs,
            k, cur_n, merge_chunk, descending)
        cur_vals, cur_idxs, cur_n = next_vals, next_idxs, next_n


def trace_wrapper(x) :
    """Sum of diagonal elements."""
    assert x.ndim >= 2
    n = min(x.shape[-2], x.shape[-1])
    carried = _core._sum_accumulator(x)
    if n == 0:
        return _nt.zeros((), dtype=x.nbx_dtype if x.is_floating_point() else carried, device=x.device)
    out = _nt.empty(1, dtype=carried, device=x.device)
    set_device(x.contiguous())
    trace_kernel[(1,)](
        x.contiguous(), out, n,
        x.stride(-2), x.stride(-1),
        BLOCK_SIZE=triton.next_power_of_2(n))
    return out.squeeze().to(x.nbx_dtype if x.is_floating_point() else carried)


def _select_draw_device(device) -> None:
    """Select the target card for host-backed RNG draws without altering CPU/default calls."""
    from nbxtensor.device import Device
    if isinstance(device, Tensor):
        DeviceAllocator.set_device(int(device._device_idx))
    elif isinstance(device, Device):
        if device.kind != "cpu":
            DeviceAllocator.set_device(int(device.index))
    elif isinstance(device, int) and not isinstance(device, bool):
        DeviceAllocator.set_device(int(device))
    elif device is not None and ":" in str(device):
        DeviceAllocator.set_device(int(str(device).split(":")[1]))


def _stream_draw(kind, shape, dtype, device):
    """A seeded run's draw (nbxtensor/random/rng_stream: the vendor's CPU stream, continued in consumption order - the same
    values the compiled branch draws), as a Tensor of `dtype` on `device`; None when the run has no seed."""
    from nbxtensor.random import rng_stream
    if not rng_stream.active():
        return None
    arr = rng_stream.next_normal(shape) if kind == "normal" else rng_stream.next_uniform(shape)
    _select_draw_device(device)
    out = Tensor.from_numpy(arr)
    return out if out._dtype == dtype else out.to(dtype)


def bernoulli_wrapper(x, p=None, *, generator=None) :
    """aten::bernoulli: 0/1 draws. Alone, `x` holds each entry's probability; with `p` (a number or a tensor), `x` gives
    the shape and dtype only."""
    from nbxtensor._impl.ops.rand_op import rand_kernel
    _core.refuse_generator("bernoulli", generator)
    x = _core._ensure_cuda(x)
    output = _nt.empty_like(x)
    # Generate uniform random values
    temp = _nt.empty_like(x, dtype=DType.float32)
    n = temp.numel()
    if n == 0:
        return output
    from nbxtensor._impl.ops.rand_op import rand_state_kernel
    _rnd._launch_state_rng(rand_state_kernel, temp, n, stateless_kernel=rand_kernel)
    # rand < p gives 1, else 0
    chance = x if p is None else p
    output.copy_(lt(temp, float(chance) if isinstance(chance, (int, float)) else chance.float()).to(output.nbx_dtype))
    return output


# ===========================================================================
# ANGLE - atan2(imag, real) for complex tensors
# ===========================================================================

# ===========================================================================
# SCALED DOT-PRODUCT ATTENTION - Dao-AILab Flash Attention v2 Triton kernel
#
# Reference: Dao-AILab/flash-attention flash_attn_triton.py
# Kernel: ops/flash_attention.py (extracted from same source)
# ===========================================================================

# Cache of zero-bias buffers for the no-mask flash attention path. The
# kernel always reads bias from memory (BIAS_TYPE="vector"|"matrix" only)
# to guarantee bit-equivalent MMA selection across configurations - a
# tl.zeros in-register was empirically shown to produce a different MMA
# than a tl.load on Volta SIMT (and likely on AMD CDNA), so every call
# without an explicit mask is routed through tl.load via this shared
# zero buffer. Cache key = (device_idx, seqlen_q, seqlen_k, dtype). One
# allocation per distinct shape per device: a handful of keys for a fixed
# shape, one per step for a sequence that grows (a voice generated frame by
# frame), so each cache keeps the _BIAS_CACHE_MAX_ENTRIES most recently used.
_BIAS_CACHE_MAX_ENTRIES = 32
_zero_bias_cache: OrderedDict = OrderedDict()
_causal_bias_cache: OrderedDict = OrderedDict()


def _bias_cache_get(cache, key):
    """The bias of `key`, now the most recently used, or None."""
    bias = cache.get(key)
    if bias is not None:
        cache.move_to_end(key)
    return bias


def _bias_cache_put(cache, key, bias) -> None:
    """Keep `bias`; the least recently used leave past `_BIAS_CACHE_MAX_ENTRIES`. While a plan records its launches
    none leaves: it stores addresses, and takes hold of the biases behind them when the recording ends (the next bias
    kept after it brings the cache back to its bound)."""
    cache[key] = bias
    while len(cache) > _BIAS_CACHE_MAX_ENTRIES and _nbx_launcher._RECORDER is None:
        cache.popitem(last=False)


def _get_zero_bias(device_idx, seqlen_q, seqlen_k, dtype):
    """Zero additive bias for the no-mask flash path, as a STRIDE-0
    BROADCAST view over the query axis: physical storage is a single
    [1, seqlen_k] zero row, expanded to [seqlen_q, seqlen_k] with
    stride_q = 0. The kernel reads the bias through its strides and only
    requires unit stride on the KEY axis (offs_n is indexed with implicit
    stride 1), so the query axis can broadcast freely - exactly the same
    trick the wrapper already uses for key-padding masks. A materialized
    [Sq, Sk] zero matrix is fatal at video-native scale: Allegro 720p×88f
    self-attention is 79200×79200 fp32 = 25 GB for a tensor of ZEROS
    (first real trigger of this path at native scale, 2026-07-04)."""
    key = (device_idx, seqlen_q, seqlen_k, dtype)
    cached = _bias_cache_get(_zero_bias_cache, key)
    if cached is not None:
        return cached
    DeviceAllocator.set_device(device_idx)
    row = _nt.zeros((1, seqlen_k), dtype=dtype,
                          device=f"{_gpu_backend()}:{device_idx}")
    bias = row.expand(seqlen_q, seqlen_k)
    _bias_cache_put(_zero_bias_cache, key, bias)
    return bias


def _get_causal_bias(device_idx, seqlen_q, seqlen_k, dtype):
    """Return a cached causal additive mask [seqlen_q, seqlen_k]:
    0.0 for positions k <= q + (seqlen_k - seqlen_q), -inf otherwise.

    Materialized via memory so the flash kernel reads it through
    tl.load - same physical path as user-provided explicit masks.
    Required for numerical parity: Triton compiles tl.where(constexpr,
    0, -inf) and tl.load(memory) with different IR optimization
    passes, propagating to different MMA selections downstream.
    Empirical: fp32 hd=256 IS_CAUSAL via constexpr produced cosine
    0.937; via memory produces 0.999997.
    """
    key = (device_idx, seqlen_q, seqlen_k, dtype)
    cached = _bias_cache_get(_causal_bias_cache, key)
    if cached is not None:
        return cached
    DeviceAllocator.set_device(device_idx)
    # Build via tril + masked_fill: ones[Q,K] -> tril(diagonal=offset)
    # gives 1 in valid positions, 0 in masked positions. masked_fill
    # those zero positions with -inf, the rest stays as 0 baseline.
    offset = seqlen_k - seqlen_q
    base = _nt.zeros((seqlen_q, seqlen_k), dtype=dtype,
                            device=f"{_gpu_backend()}:{device_idx}")
    ones = add(base, 1.0)
    tril_mask = _shp.tril_wrapper(ones, diagonal=offset)
    inverted = eq(tril_mask, 0.0)
    bias = _idx.masked_fill(base, inverted, float('-inf'))
    _bias_cache_put(_causal_bias_cache, key, bias)
    return bias


def cached_biases() -> list:
    """The attention biases alive in the caches: a kernel reads them, no caller passes them."""
    return [*_zero_bias_cache.values(), *_causal_bias_cache.values()]


def clear_bias_caches(device_idx=None) -> None:
    """Evict the module-global attention bias caches: every entry, or those of the one device `device_idx` (its
    context was given back to the driver, `DeviceAllocator.retire_device`).

    `_causal_bias_cache` stores MATERIALIZED [Sq, Sk] additive masks keyed
    by (device, Sq, Sk, dtype); `_zero_bias_cache` stores stride-0 broadcast
    rows. Each keeps its `_BIAS_CACHE_MAX_ENTRIES` most recently used for the
    process lifetime otherwise: a warm serve that sweeps many sequence lengths
    still holds that many materialized [Sq, Sk] tensors (audit #2 F7). This
    hook is called from the single memory-cleanup
    surface (`MemoryManager.unload_weights`), so eviction rides the same
    phase boundaries as weight unload (encoder→loop→VAE, request teardown).
    The caches rebuild lazily on next use. A recorded launch reads a bias by
    its address: whoever keeps one holds the bias itself (a frozen plan's
    `kept`, an op plan's `_OP_PLAN_KEEPALIVE`), and that bias is freed with
    its last holder, not here. Within a diffusion loop `unload_weights` is not
    called per step, so the hot reuse of a single bias table is untouched.

    R33-pure: clears two Python dicts of Tensors - no torch, no compute.
    A bias no plan holds is freed by its finalizer (cudaFree) once the
    caller's per-device sync in `unload_weights` has completed.
    """
    for cache in (_zero_bias_cache, _causal_bias_cache):
        for key in [k for k in cache if device_idx is None or k[0] == int(device_idx)]:
            del cache[key]


def _drop_rope_tables(device_idx=None) -> None:
    """Forget the widened rotary tables of the one device `device_idx`, or all of them: each entry holds the caller's
    table and its wide copy, found by an address that a next context may hand to another tensor."""
    for key in [k for k, pair in _ROPE_TABLES.items()
                if device_idx is None or any(t._device_idx == int(device_idx) for t in pair)]:
        del _ROPE_TABLES[key]


def _is_power_of_2(n: int) -> bool:
    return n > 0 and (n & (n - 1)) == 0


def _try_decode_vec(q, k, v, attn_mask, softmax_scale,
                    batch, nheads, nheads_k, seqlen_k, headdim, q_round=None):
    """Route guard for the vector decode kernel: returns the output or
    None when the shape/mask is outside the kernel's contract."""
    if not _lk.decode_vec_takes(headdim, v.shape[3],
                                None if attn_mask is None else attn_mask.numel(), seqlen_k):
        return None
    bias = attn_mask.reshape(seqlen_k) if attn_mask is not None else None
    return _attn._decode_attn_vec(q, k, v, bias, softmax_scale,
                            batch, nheads, nheads_k, seqlen_k, headdim, q_round=q_round)


def angle_wrapper(x) :
    """angle(complex_tensor) → atan2(imag, real).

    For real inputs: 0 where x >= 0, pi where x < 0.
    Uses Triton atan2 via libdevice.
    """
    x = _core._ensure_cuda(x)

    if x.is_complex():
        # Complex: atan2(imag, real) element-wise, in the parts' own width.
        from nbxtensor._impl.ops.atan2 import atan2_kernel
        real = x.real.contiguous()
        imag = x.imag.contiguous()
        out = _nt.empty(tuple(real.shape), dtype=real._dtype,
                              device=real.device)
        set_device(real)
        n = real.numel()
        atan2_kernel[_1d_grid(n)](imag, real, out, n, **_ew_meta(n))
        return out
    else:
        # Real input: pi where x < 0, 0 where x >= 0, NaN where x is NaN (torch's answer), in x's float dtype.
        x = x if x.is_floating_point() else x.float()
        half_turn = mul(lt(x, 0).to(x.nbx_dtype), math.pi)
        return _idx.where_wrapper(isnan_wrapper(x), x, half_turn)


# ===========================================================================
# FFT - Pure Triton Cooley-Tukey radix-2 implementation
# ===========================================================================

def _next_power_of_2(n: int) -> int:
    """Round up to next power of 2."""
    if n <= 0:
        return 1
    return 1 << (n - 1).bit_length()


# ===========================================================================
# COMPLEX - tensor creation from real/imag parts
# ===========================================================================

def complex_wrapper(real, imag) :
    """complex(real, imag) → complex64 tensor (interleaved [real, imag] pairs); complex128 when a part is float64.

    Builds the NBX complex64 representation: stack real/imag on a new last dim
    → [..,N,2] → reinterpret as complex64 [..,N] (Tensor.view_as_complex).
    R33-pure (cat + view; no torch)."""
    _core.refuse_apart("complex", real=real, imag=imag)
    real = _core._ensure_cuda(real)
    imag = _core._ensure_cuda(imag)
    part = DType.float64 if DType.float64 in (real.nbx_dtype, imag.nbx_dtype) else DType.float32
    shape = tuple(broadcast_shapes(real.shape, imag.shape))
    real, imag = (_laid_out(t.to(part), shape) for t in (real, imag))
    stacked = _nt.cat([real.unsqueeze(-1), imag.unsqueeze(-1)], dim=-1).contiguous()
    return stacked.view_as_complex()


# ============================================================================
# LSTM - triton-pure aten::lstm (mirror of F.lstm / cuDNN, the compiled ref).
# Level-1 R33-pure: Tensor + Triton wrappers only (zero torch, zero NumPy
# compute). Per-step recurrence assembled from mm/sigmoid/tanh/add/mul; a fused
# @triton.jit LSTM is the deferred level-2 optimisation. Replaces the parakeet
# NumPy LSTM (triton/flow/rnnt.py) once that flow is wired to it.
# ============================================================================
def _lstm_run_direction(x, w_ih_t, w_hh_t, b_ih, b_hh, h, c, hidden, reverse):
    """One LSTM direction over the time axis.

    x         : [B, T, I]   w_ih_t : [I, 4H]   w_hh_t : [H, 4H]
    b_ih/b_hh : [4H] or None        h, c   : [B, H]
    returns (out [B,T,H], h_last [B,H], c_last [B,H]).

    Gate order i/f/g/o (PyTorch), mirrors triton/flow/rnnt.py:_lstm_cell_np:
        gates = x@W_ih.T + b_ih + h@W_hh.T + b_hh
        i=sigmoid(g[:H]); f=sigmoid(g[H:2H]); g_=tanh(g[2H:3H]); o=sigmoid(g[3H:])
        c = f*c + i*g_;  h = o*tanh(c)
    mm/bmm accumulate in fp32 (Triton tl.dot) → matches cuDNN's fp16 math.

    The fp16 store never reaches the recurrence: the calibration that measures a graph op's output observed the
    graph's ops, and an LSTM is ONE graph op whose internal products it never saw - their state is carried through T
    steps, and fp16 stores there drift the recurrence (Kokoro-82M's predictor, 2026-10-26: the speech became gibberish
    with fp16 stores, correct with them off inside this function only). Its products are called without
    `contract_half`: the conservative store (fused gate+state step, pre-allocated output), which the repeated product
    (`prepare_recurrent_mm`) has no argument to lift.
    """
    B = x.shape[0]
    T = x.shape[1]
    H = hidden
    Wx = _la.matmul_wrapper(x, w_ih_t)                       # [B, T, 4H]
    if b_ih is not None and b_hh is not None:
        Wx = add(Wx, add(b_ih, b_hh))                        # fold both biases once outside the loop
    elif b_ih is not None:
        Wx = add(Wx, b_ih)
    elif b_hh is not None:
        Wx = add(Wx, b_hh)
    out = _nt.empty((B, T, H), device=Wx.device, dtype=Wx.nbx_dtype)
    _core.refuse_apart("lstm", w_hh=w_hh_t, h=h)
    if tuple(h.shape) != (B, H):
        raise ValueError(f"lstm: the initial state h is {tuple(h.shape)}, the input asks for ({B}, {H})")
    # Two ping-pong buffer pairs keep the caller's h0/c0 untouched at step 0
    # and prevent input/output aliasing between consecutive timesteps.
    h_bufs = (_nt.empty((B, H), device=Wx.device, dtype=Wx.nbx_dtype),
              _nt.empty((B, H), device=Wx.device, dtype=Wx.nbx_dtype))
    c_bufs = (_nt.empty((B, H), device=Wx.device, dtype=Wx.nbx_dtype),
              _nt.empty((B, H), device=Wx.device, dtype=Wx.nbx_dtype))
    h_curr, c_curr = h, c
    BLOCK_H = 256
    grid = (B, triton.cdiv(H, BLOCK_H))
    step_range = range(T - 1, -1, -1) if reverse else range(T)
    # the caller's h may be narrower than the state the steps store: the first product is then one of its own dtype
    step_mm = first_mm = _la.prepare_recurrent_mm(w_hh_t, B, h.nbx_dtype, Wx.device)
    if T > 1 and h.nbx_dtype != Wx.nbx_dtype:
        step_mm = _la.prepare_recurrent_mm(w_hh_t, B, Wx.nbx_dtype, Wx.device)
    for idx, t in enumerate(step_range):
        hh = step_mm(h_curr) if idx else first_mm(h_curr)
        wx_t = Wx.select(1, t)
        out_t = out.select(1, t)
        h_next = h_bufs[idx & 1]
        c_next = c_bufs[idx & 1]
        lstm_cell_step_kernel[grid](
            wx_t, hh, c_curr, h_next, c_next, out_t,
            H,
            wx_t.stride(0), hh.stride(0), c_curr.stride(0), c_next.stride(0),
            h_next.stride(0), out_t.stride(0),
            BLOCK_H=BLOCK_H,
        )
        h_curr, c_curr = h_next, c_next
    return out, h_curr, c_curr                              # [B, T, H]


def lstm_wrapper(input_, hx, params, has_biases=True, num_layers=1,
                 dropout=0.0, train=False, bidirectional=False,
                 batch_first=False):
    """Triton-pure aten::lstm. See _lstm_run_direction for the cell math.

    input_ : [B,T,I] (batch_first) or [T,B,I] or [T,I]
    hx     : [h0, c0], each [num_layers*num_dir, B, H]
    params : flat list per layer per direction: [W_ih, W_hh, b_ih, b_hh] (biases)
             or [W_ih, W_hh] (no biases); reverse direction follows forward.
    returns (output [B,T,num_dir*H], h_n, c_n).
    A packed sequence (`aten::lstm.data`: data, batch_sizes, hx, ...) is refused by name.
    """
    if isinstance(hx, Tensor):
        _core.refuse_argument("lstm", "batch_sizes", tuple(hx.shape), "the wrapper runs padded sequences, not packed ones")
    if train and dropout and num_layers > 1:
        _core.refuse_argument("lstm", "dropout", dropout, "the wrapper drops nothing between its layers")
    num_dir = 2 if bidirectional else 1
    ppl = 4 if has_biases else 2
    stride = ppl * num_dir

    x = input_
    if not batch_first and x.ndim == 3:
        x = x.transpose(0, 1).contiguous()                # [T,B,I] -> [B,T,I]
    if x.ndim == 2:
        x = x.unsqueeze(0)                                # [T,I] -> [1,T,I]
    cdt = x.nbx_dtype
    if x.shape[1] == 0:
        raise ValueError("lstm: a sequence of length 0 has no last output")

    h0_all, c0_all = hx[0], hx[1]                          # [layers*dir, B, H]
    if x.shape[0] == 0:
        H = params[1].shape[1]
        out = _nt.empty((0, x.shape[1], num_dir * H), device=x.device, dtype=cdt)
        return out, h0_all.to(cdt).clone(), c0_all.to(cdt).clone()
    h_parts, c_parts = [], []
    layer_in = x
    for layer in range(int(num_layers)):
        dir_outs = []
        for d in range(num_dir):
            base = layer * stride + d * ppl
            w_ih = params[base].to(cdt)
            w_hh = params[base + 1].to(cdt)
            H = w_hh.shape[1]                              # w_hh: [4H, H]
            b_ih = params[base + 2].to(cdt) if has_biases else None
            b_hh = params[base + 3].to(cdt) if has_biases else None
            si = layer * num_dir + d
            h = h0_all.select(0, si).to(cdt)               # [B, H]
            c = c0_all.select(0, si).to(cdt)
            out_d, h_last, c_last = _lstm_run_direction(
                layer_in,
                w_ih.transpose(0, 1).contiguous(),
                w_hh.transpose(0, 1).contiguous(),
                b_ih, b_hh, h, c, H, reverse=(d == 1))
            dir_outs.append(out_d)
            h_parts.append(h_last.unsqueeze(0))
            c_parts.append(c_last.unsqueeze(0))
        layer_in = (_nt.cat(dir_outs, dim=-1).contiguous()
                    if num_dir == 2 else dir_outs[0])
    h_n = _nt.cat(h_parts, dim=0)                    # [layers*dir, B, H]
    c_n = _nt.cat(c_parts, dim=0)
    return layer_in.to(cdt), h_n.to(cdt), c_n.to(cdt)       # the recurrence ran wide: the results are the input's


lstm_wrapper.self_manages_dtype = True
