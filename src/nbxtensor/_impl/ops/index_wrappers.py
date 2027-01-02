"""Indexing wrappers: gather, scatter, index_select/add/put, embedding, masked fill, where, nonzero, bucketize. Cut out of wrappers.py by family (M2, 2026-10-29), unchanged; shared launch layer and run context stay in wrappers.py."""
from __future__ import annotations

import nbxtensor.tensor as _nt
import os
import triton
from nbxtensor.ops.autotune_bucket import bucket_of as _bucket_of
from nbxtensor.ops import launch_keys as _lk
from nbxtensor.tensor import Tensor
from nbxtensor.dtype.nbx_dtype import DType, dtype_size
from nbxtensor.memory.allocator import DeviceAllocator
from nbxtensor.backend.launch_grid import block_within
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
from nbxtensor._impl.ops.scatter_op import collapsed_strides, reached_region, SCATTER_OOB, SCATTER_ADD_OOB
from nbxtensor._impl.ops.gather_op import GATHER_OOB
from nbxtensor._impl.ops.index_add import INDEX_ADD_OOB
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
from nbxtensor._impl.ops import elementwise_wrappers as _ew
from nbxtensor._impl.ops import reduction_wrappers as _red
from nbxtensor._impl.ops import wrappers as _core
from nbxtensor._impl.ops.binary_strided import masked_fill_strided_nd_kernel, where_strided_nd_kernel
import logging
from nbxtensor.backend.runtime import gpu_backend as _gpu_backend
_log = logging.getLogger(__name__)


def _beside(number, tensor):
    """`number` as a one-entry tensor beside `tensor`, and `tensor`, both in the dtype aten gives the pair."""
    if isinstance(number, float) and not tensor.is_floating_point():
        tensor = tensor.to(DType.float32)
    elif tensor.nbx_dtype == DType.bool_ and isinstance(number, int) and not isinstance(number, bool):
        tensor = tensor.to(DType.int64)
    beside = _nt.empty((1,) * max(tensor.ndim, 1), dtype=tensor.nbx_dtype, device=tensor.device)
    return _nt._fill_number(beside, number, "element"), tensor


def where_wrapper(cond, x=None, y=None) :
    """aten::where: x's entries where `cond` holds, else y's. One of the two may be a number: it takes the other's dtype
    (float32 for a fraction beside integers, int64 for a whole number beside booleans). The one-argument form (the
    indices where `cond` holds) is refused."""
    if x is None or y is None:
        _core.refuse_argument("where", "self", x, "the one-argument form is nonzero(as_tuple=True), which it does not compute")
    if not isinstance(x, Tensor) and not isinstance(y, Tensor):
        _core.refuse_argument("where", "self", x, "one of its two values must be a tensor")
    _core.refuse_apart("where", condition=cond, input=x if isinstance(x, Tensor) else None,
                       other=y if isinstance(y, Tensor) else None)
    if _core._is_complex(x, y):
        (xr, xi), (yr, yi) = _ew._parts(x), _ew._parts(y)
        return _ew.complex_wrapper(where_wrapper(cond, xr, yr), where_wrapper(cond, xi, yi))
    if not isinstance(x, Tensor):
        x, y = _beside(x, y)
    elif not isinstance(y, Tensor):
        y, x = _beside(y, x)
    out_shape = tuple(broadcast_shapes(cond.shape, x.shape, y.shape))
    (cond, x, y), walk = _core._walk((cond, x, y), out_shape)
    output = _nt.empty(out_shape, x.nbx_dtype, x.device)
    n = output.numel()
    set_device(cond)
    if walk is None:
        where_forward_kernel[_ew._1d_grid(n)](cond, x, y, output, n, **_ew_meta(n))
    else:
        shape, strides, ndim = walk
        where_strided_nd_kernel[_ew._1d_grid(n)](cond, x, y, output, n, shape, *strides, **_ew_meta(n), NDIM=ndim)
    return output


def masked_fill(x, mask, value: float) :
    if isinstance(value, Tensor) and value.ndim == 0 and value._device == "cpu" and x._device != "cpu":
        _core.refuse_apart("masked_fill", input=x, mask=mask)
        value = value.item()
    else:
        _core.refuse_apart("masked_fill", input=x, mask=mask, value=value if isinstance(value, Tensor) else None)
    if x.is_complex():
        re, im = _ew._parts(value)
        return _ew.complex_wrapper(masked_fill(x.real, mask, re), masked_fill(x.imag, mask, im))
    _core._refuse_complex("masked_fill: a real tensor", value)
    out_shape = tuple(broadcast_shapes(x.shape, mask.shape))
    if isinstance(value, Tensor):
        return where_wrapper(mask, value.to(x.nbx_dtype).expand(out_shape), x)
    (x, mask), walk = _core._walk((x, mask), out_shape)
    output = _nt.empty(out_shape, x.nbx_dtype, x.device)
    n = output.numel()
    set_device(x)
    if walk is None:
        masked_fill_forward_kernel[_ew._1d_grid(n)](x, mask, output, n, _core._number(x, value), **_ew_meta(n))
    else:
        shape, strides, ndim = walk
        masked_fill_strided_nd_kernel[_ew._1d_grid(n)](x, mask, output, n, _core._number(x, value), shape, *strides,
                                                       **_ew_meta(n), NDIM=ndim)
    return output


def is_nonzero_wrapper(x):
    """aten::is_nonzero - returns the scalar truthiness of a 1-element tensor.

    PyTorch's native impl returns a Python bool, but built graphs feed
    the output back through tensor ops, so we return a 0-d Tensor
    (uint8) to match the graph's expected dtype surface.
    """
    return _ew.ne(x.reshape(()), 0).to(DType.uint8)


# ===========================================================================
# EMBEDDING WRAPPER
# ===========================================================================

def embedding(weight, indices, padding_idx=-1, scale_grad_by_freq=False, sparse=False) :
    """aten::embedding: output[i] = weight[indices[i]]. `padding_idx`, `scale_grad_by_freq` and `sparse` shape a
    gradient, never the rows read.

    Indices reach the kernel in int64, whatever they arrive in: a diffusion
    timestep arrives as fp32, and `weight_ptr + row_idx * N` in a narrower
    integer would wrap on a large table.
    """
    _core.refuse_apart("embedding", weight=weight, indices=indices)
    if indices._dtype != DType.int64:
        indices = indices.to(DType.int64)
    indices = indices.contiguous()
    weight = weight.contiguous()
    M = indices.numel()
    N = weight.shape[-1]
    BLOCK_SIZE = triton.next_power_of_2(N)

    # Allocate output on same device as weight (all args must be same device)
    dev = f"{_gpu_backend()}:{weight._device_idx}" if hasattr(weight, '_device_idx') else _gpu_backend()
    # Move indices to weight's device if needed
    if hasattr(indices, '_device_idx') and hasattr(weight, '_device_idx') and indices._device_idx != weight._device_idx:
        # Cross-device: copy indices to weight's device
        new_indices = _nt.empty(indices._shape, indices._dtype, dev)
        DeviceAllocator.memcpy(new_indices.data_ptr(), indices.data_ptr(), indices._nbytes)
        indices = new_indices
    output = _nt.empty((*indices.shape, N), dtype=weight.nbx_dtype, device=dev)
    set_device(weight)
    # weight.shape[0] = the id bound the kernel traps on (OOB parity with torch).
    embedding_kernel[M,](
        output, indices, weight, weight.shape[0],
        *fault_channel(EMBEDDING_OOB, output),
        N, BLOCK_SIZE)
    return output


def index_select_wrapper(x, dim: int, index) :
    """Index select along dimension. Wrapper from FlagGems."""
    # aten::index / aten::index_select REQUIRE integer indices. The triton path
    # can present an integer-VALUED index tagged float32 (e.g. the whisper
    # decoder position_ids reaching aten::index via _meta_index). The kernel
    # computes a pointer offset `inp + (rows*N + indices)`; a float `indices`
    # makes that pointer arithmetic illegal (Triton compile error
    # "pointer<fp16> and float32"). Enforce the integer contract at this single
    # choke point both modes funnel through - symmetric across triton /
    # triton_sequential (R30), and matches torch (index_select needs a Long).
    _core.refuse_apart("index_select", input=x, index=index)
    if hasattr(index, "is_floating_point") and index.is_floating_point():
        index = index.to(DType.int64)
    # Complex tensors: the kernel copies one real value per element, so it
    # mishandles the interleaved real/imag storage of complex64/128 (reads half
    # the bytes / wrong stride -> garbage, e.g. the Wan rotary-embedding freqs
    # constant indexed per grid axis). Route through the real view: view_as_real
    # appends the [.,2] real/imag axis AFTER all original dims, so the select
    # `dim` (resolved on the complex rank) indexes the same axis untouched.
    if x.is_complex():
        ndc = x.ndim
        dd = dim % ndc
        outr = index_select_wrapper(x.view_as_real(), dd, index)
        return outr.view_as_complex()
    assert dim >= -x.ndim and dim < x.ndim
    if index.ndim == 0:
        index = index.unsqueeze(0)
    index = index.contiguous()
    dim = dim % x.ndim
    inp_shape = list(x.shape)
    index_len = index.numel()

    # A gather along a middle axis of a contiguous input reads it as (outer, N, inner) and
    # writes the output in its final layout: no movedim copy, no permute copy (the copy lever,
    # 2026-09-07). A non-contiguous input is materialised once first - the line that justifies
    # it: the kernels index a flat buffer.
    if dim != x.ndim - 1:
        x = x.contiguous()
        N = inp_shape[dim]
        outer = 1
        for d_ in inp_shape[:dim]:
            outer *= d_
        inner = 1
        for d_ in inp_shape[dim + 1:]:
            inner *= d_
        out_shape = list(inp_shape); out_shape[dim] = index_len
        out = _nt.empty(out_shape, dtype=x.nbx_dtype, device=x.device)
        total = outer * index_len * inner
        if total > 0:
            from nbxtensor._impl.ops.index_select import index_select_mid_kernel
            set_device(x)
            _m = _ew_meta(total)
            index_select_mid_kernel[_ew_grid(total, _m)](
                x, out, outer, N, inner, index, index_len,
                *fault_channel(INDEX_SELECT_OOB, out),
                BLOCK=_m['BLOCK_SIZE'], num_warps=_m['num_warps'])
        return out
    x = x.contiguous()
    N = inp_shape[dim]
    M = x.numel() // N
    out_shape = list(x.shape)
    out_shape[-1] = index_len
    out = _nt.empty(out_shape, dtype=x.nbx_dtype, device=x.device)
    # Diagnostic (NBX_INDEX_SELECT_SENTINEL=1, §8): pre-fill the output with a
    # sentinel and count what the kernel leaves unwritten - the kernel stores
    # under `index_valid_mask`, so an out-of-range index leaves its output
    # element as whatever the allocation held (pool gate 2026-09-02).
    _sentinel = os.environ.get("NBX_INDEX_SELECT_SENTINEL") == "1"
    _mark = -7777 if x.element_size() > 1 else 119
    if _sentinel and x.element_size() == 1:              # as bytes: a boolean is filled with 0 or 1, no mark at all
        _nt._fill_bytes(out, _mark)
    elif _sentinel:
        out.fill_(float("nan") if x.is_floating_point() else _mark)

    BLOCK_M = min(64, triton.next_power_of_2(M))
    cols = min(64, triton.next_power_of_2(index_len))
    BLOCK_N = block_within(index_len, cols)
    BLOCK_M = max(1, BLOCK_M // (BLOCK_N // cols))       # a wider tile keeps its area
    grid = (triton.cdiv(M, BLOCK_M), triton.cdiv(index_len, BLOCK_N))
    set_device(x)
    index_select_kernel[grid](
        x, out, M, N, index, index_len,
        *fault_channel(INDEX_SELECT_OOB, out),
        BLOCK_M, BLOCK_N)
    if _sentinel:
        import numpy as _np
        _o = out.numpy()
        _o = _o.view(_np.uint8) if x.element_size() == 1 else _o
        _unwritten = int(_np.isnan(_o).sum()) if _o.dtype.kind == "f" else int((_o == _mark).sum())
        if _unwritten:
            _ix = index.numpy()
            _log.debug(f"[INDEX_SELECT_SENTINEL] {_unwritten}/{_o.size} output elements UNWRITTEN "
                       f"(index dtype {index.dtype} len {index_len} min {int(_ix.min())} max {int(_ix.max())} N={N} M={M})")

    return out


def gather_wrapper(input, dim: int, index, sparse_grad: bool = False) :
    """Gather along dimension: out[i0..][index[...]][..in] = input at the index's coordinates, `dim`'s replaced by
    the index value. The INDEX's own extents define the walk (outer, dim, inner flattened over them); the input is
    reached through its own strides at the index's coordinates (`scatter_op.collapsed_strides`), so an index smaller
    than the input on a dim other than `dim` (aten's contract) reads exactly its positions. `sparse_grad` shapes a
    gradient, never the values gathered."""
    _core.refuse_apart("gather", input=input, index=index)
    input = input.contiguous()
    index = index.contiguous()
    dim = dim % input.ndim

    out = _nt.empty_like(index, dtype=input.nbx_dtype)
    N = index.numel()
    if N == 0:
        return out
    _red.refuse_an_empty_dimension(input, dim, index, GATHER_OOB)
    region = reached_region(input, dim, index)
    if region is not None:
        input = region.contiguous()

    inp_outer, inp_dim, inp_inner = collapsed_strides(input, dim, index, "gather")
    outer_size = 1
    for i in range(dim):
        outer_size *= index.shape[i]
    inner_size = 1
    for i in range(dim + 1, index.ndim):
        inner_size *= index.shape[i]
    dim_size = index.shape[dim]
    set_device(input)
    gather_kernel[_ew._1d_grid(N)](
        input, index, out,
        N,
        inp_dim,
        *collapsed_strides(index, dim, index, "gather"),
        inp_outer, inp_inner,
        *collapsed_strides(out, dim, index, "gather"),
        outer_size, dim_size, inner_size,
        input.shape[dim], *fault_channel(GATHER_OOB, out),
        **_ew_meta(N),
    )
    return out


def masked_scatter_wrapper(x, mask, source) :
    """aten::masked_scatter - fill mask-True elements of `x` from the
    flat `source` buffer in row-major order (torch semantics).

    R33-pure composition over existing Triton bricks (no dedicated scan
    kernel): the running index of each True element is the inclusive
    cumsum of the flat mask minus one; False lanes gather a clamped
    dummy and are discarded by the final `where`.

        idx      = cumsum(mask) - 1              (exclusive True count, int64)
        gathered = source_flat[clamp(idx, 0, n_src-1)]
        out      = where(mask, gathered, x)

    The flat single-row cumsum walks its partial-sum chain host-side,
    numel/4096 launches: a dedicated scan kernel is the optimisation path
    if this op ever lands on a hot loop.

    First consumer: the MiniCPM-o llm.model graph (in-graph bool-mask
    modality splice - expanded [B, S, H] mask, flattened [n, H] source).
    v1 contract: `mask` must match `x`'s shape exactly (the built form);
    broadcasting masks raise a named error.
    """
    if tuple(mask.shape) != tuple(x.shape):
        raise RuntimeError(
            "ZERO FALLBACK: masked_scatter v1 requires mask.shape == "
            f"self.shape (got mask {tuple(mask.shape)} vs self "
            f"{tuple(x.shape)}); broadcast-mask support lands with its "
            "first consumer graph.")
    n = x.numel()
    n_src = source.numel()
    x_flat = x.contiguous().reshape(n)
    if n_src == 0:
        # torch semantics: valid only when the mask has no True element;
        # the splice flows feed a 1-row stub instead, so an empty source
        # here means an all-False mask - the input passes through.
        return x_flat.reshape(*x.shape)
    mask_flat = mask.contiguous().reshape(n)
    src_flat = source.contiguous().reshape(n_src)
    if src_flat.nbx_dtype != x_flat.nbx_dtype:
        src_flat = src_flat.to(x_flat.nbx_dtype)
    idx = _ew.clamp(_ew.sub(_red.cumsum_wrapper(mask_flat, dim=0), 1), min_val=0, max_val=n_src - 1)
    gathered = gather_wrapper(src_flat, 0, idx)
    out = where_wrapper(mask_flat, gathered, x_flat)
    return out.reshape(*x.shape)


# ---------------------------------------------------------------------------
# Scatter / Scatter Add
# ---------------------------------------------------------------------------

def scatter_wrapper(input, dim: int, index,
                    src, *, reduce=None) :
    """Scatter: out[outer][index_val][inner] = src[outer][dim][inner] (supports tensor or scalar src). `reduce` ("add",
    "multiply") is refused by name: `scatter_add` and `scatter_reduce` are the operations that accumulate."""
    if reduce is not None:
        _core.refuse_argument("scatter", "reduce", reduce, "it writes; scatter_add and scatter_reduce accumulate")
    _core.refuse_apart("scatter", input=input, index=index, src=src if isinstance(src, Tensor) else None)
    input = input.contiguous()
    if not isinstance(src, Tensor):
        import nbxtensor as _nbx_top
        src = _nbx_top.full(index.shape, src, dtype=input.nbx_dtype, device=input.device)
    src = src.contiguous()
    index = index.contiguous()
    dim = dim % input.ndim

    out = input.clone()
    N = index.numel()
    if N == 0:
        return out
    _red.refuse_an_empty_dimension(out, dim, index, SCATTER_OOB)
    region = reached_region(out, dim, index)
    if region is not None:
        region.copy_(scatter_wrapper(region, dim, index, src))
        return out
    src = _red.walked_source(src, dim, index)

    out_outer, out_dim, out_inner = collapsed_strides(out, dim, index)
    outer_size = 1
    for i in range(dim):
        outer_size *= index.shape[i]
    inner_size = 1
    for i in range(dim + 1, index.ndim):
        inner_size *= index.shape[i]
    dim_size = index.shape[dim]
    set_device(src)
    scatter_kernel[_ew._1d_grid(N)](
        src, index, out,
        N,
        out_dim,
        *collapsed_strides(src, dim, index, bounded_on_dim=True),
        *collapsed_strides(index, dim, index),
        out_outer, out_inner,
        outer_size, dim_size, inner_size,
        out.shape[dim], *fault_channel(SCATTER_OOB, out),
        **_ew_meta(N),
    )
    return out


def scatter_add_wrapper(input, dim: int, index,
                        src) :
    """Scatter add: out[outer][index_val][inner] += src[outer][dim][inner]. A boolean says whether any is true."""
    _core.refuse_apart("scatter_add", input=input, index=index, src=src)
    if input._dtype in (DType.bool_, DType.uint8, DType.int8, DType.int16):   # no atomic under 32 bits
        return scatter_add_wrapper(input.to(DType.int64), dim, index, src.to(DType.int64)).to(input._dtype)
    input = input.contiguous()
    src = src.contiguous()
    index = index.contiguous()
    dim = dim % input.ndim

    out = input.clone()
    N = index.numel()
    if N == 0:
        return out
    _red.refuse_an_empty_dimension(out, dim, index, SCATTER_ADD_OOB)
    region = reached_region(out, dim, index)
    if region is not None:
        region.copy_(scatter_add_wrapper(region, dim, index, src))
        return out
    src = _red.walked_source(src, dim, index)

    out_outer, out_dim, out_inner = collapsed_strides(out, dim, index, "scatter_add")
    outer_size = 1
    for i in range(dim):
        outer_size *= index.shape[i]
    inner_size = 1
    for i in range(dim + 1, index.ndim):
        inner_size *= index.shape[i]
    dim_size = index.shape[dim]

    if _red.reduced_by_owner("sum", out.nbx_dtype.name):     # no atomic for them on every device: one owner per cell
        return _red.scatter_by_owner(out, dim, index, src, "sum", SCATTER_ADD_OOB)
    set_device(src)
    scatter_add_kernel[_ew._1d_grid(N)](
        src, index, out,
        N,
        out_dim,
        *collapsed_strides(src, dim, index, "scatter_add", bounded_on_dim=True),
        *collapsed_strides(index, dim, index, "scatter_add"),
        out_outer, out_inner,
        outer_size, dim_size, inner_size,
        out.shape[dim], *fault_channel(SCATTER_ADD_OOB, out),
        **_ew_meta(N),
    )
    return out


# ---------------------------------------------------------------------------
# Index Add
# ---------------------------------------------------------------------------

def index_add_wrapper(x, dim: int, index,
                      source, alpha: float = 1.0) :
    """Index add: out[..., index[i], ...] += alpha * source[..., i, ...]. Whole numbers are summed as whole numbers, so
    they take a whole `alpha`, as `aten::index_add`; a boolean says whether any is true. `index` holds one position per
    slice of `source` along `dim`, and `source` has x's extents on every other dim: anything else is refused, and so is
    an index of at least one element into a dimension that holds nothing (torch drops it unsaid past one dimension)."""
    if x.ndim == 0:
        if dim not in (-1, 0):
            raise IndexError(f"index_add: dim {dim} of a tensor of 0 dimensions")
        if index.ndim > 1:
            raise IndexError(f"index_add: the index is a vector, got the shape {tuple(index.shape)}")
        if source.ndim != 0:
            raise RuntimeError(f"index_add along dim 0 of a tensor of shape (): {index.numel()} indices "
                               f"take a source of shape (), got {tuple(source.shape)}")
        if index.numel() != 1:
            raise IndexError(f"index_add: dim 0 of a tensor of 0 dimensions takes 1 index, got {index.numel()}")
        return index_add_wrapper(x.unsqueeze(0), 0, index.reshape(1), source.unsqueeze(0), alpha).squeeze(0)
    if not -x.ndim <= dim < x.ndim:
        raise IndexError(f"index_add: dim {dim} of a tensor of {x.ndim} dimensions")
    dim = dim % x.ndim
    if index.ndim > 1:
        raise IndexError(f"index_add: the index is a vector, got the shape {tuple(index.shape)}")
    expected = tuple(index.numel() if d == dim else s for d, s in enumerate(x.shape))
    if tuple(source.shape) != expected:
        raise RuntimeError(f"index_add along dim {dim} of a tensor of shape {tuple(x.shape)}: {index.numel()} indices "
                           f"take a source of shape {expected}, got {tuple(source.shape)}")
    if x.shape[dim] == 0 and index.numel():
        raise IndexError(f"{INDEX_ADD_OOB}: {index.numel()} indices into dimension {dim}, which holds nothing")
    _core.refuse_apart("index_add", input=x, index=index, source=source)
    if x._dtype == DType.bool_:
        return index_add_wrapper(x.to(DType.int64), dim, index, source.to(DType.int64), alpha).to(DType.bool_)
    if not x.is_floating_point():
        if alpha != int(alpha):
            raise TypeError(f"index_add: alpha {alpha} is not a whole number and the tensor holds {x.nbx_dtype}")
        alpha = int(alpha)
    x = x.contiguous()
    source = source.contiguous()
    index = index.contiguous()

    outer_size = 1
    for i in range(dim):
        outer_size *= source.shape[i]
    inner_size = 1
    for i in range(dim + 1, source.ndim):
        inner_size *= source.shape[i]
    dim_size = source.shape[dim]
    inp_shape_dim = x.shape[dim]

    if x.numel() == 0 or dim_size == 0:     # nothing to add -> out = x
        return x.clone()

    out = _nt.empty_like(x)

    src_stride_outer = source.stride(dim - 1) if dim > 0 else 0     # the innermost outer dim's: stride(0) is right only at dim 1
    src_stride_dim = source.stride(dim)
    src_stride_inner = source.stride(-1) if dim < source.ndim - 1 else 0

    # Deterministic output-owner gather: one program per
    # (outer, dest, inner-tile) output cell, ascending-j sequential
    # fp32 fold, zero atomics, no sort dependency. See
    # ops/index_add.py for the rationale and state-of-the-art notes.
    _inner = _ew_meta(inner_size)
    from nbxtensor._impl.ops.elementwise_launch import ew_grid_of, per_tile
    grid = ew_grid_of(per_tile(inner_size, times=outer_size * inp_shape_dim))     # a function of the tile
    set_device(x)
    index_add_gather_kernel[grid](
        x, source, index, out,
        dim_size, inp_shape_dim, inner_size, alpha,
        src_stride_outer, src_stride_dim, src_stride_inner,
        *fault_channel(INDEX_ADD_OOB, out),
        INNER_BLOCK=_inner['BLOCK_SIZE'], num_warps=_inner['num_warps'],
    )
    return out


# ---------------------------------------------------------------------------
# Index Put
# ---------------------------------------------------------------------------

def nonzero_1d_wrapper(mask, expected=None) -> "Tensor":
    """Ascending int64 indices of the True elements of a 1-D mask.

    Deterministic single-program compaction (kernels/ops/nonzero.py) -
    no atomics, indices come out in order, bit-reproducible. The output
    length is data-dependent: worst-case buffer + one count readback
    (the host-boundary sync every data-dependent-shape op requires),
    narrowed to [n] (a leading-dim narrow of a contiguous buffer stays
    contiguous - no guard needed).

    `expected`: the count the caller's own contract states (a masked scatter's values have exactly one row per True
    element). A census shadow launches nothing and reads no value, so it takes that count as the extent - the read it
    replaced returned a count the shadow never computed (Qwen3-VL's DeepStack write, `values` [196, 2048], formed one
    row: every Qwen3-VL coverage cell rc 1 since the shadow existed). A real run reads the count and refuses by name a
    mask that disagrees with the caller's contract."""
    from nbxtensor._impl.ops.nonzero import nonzero_1d_kernel
    assert mask.ndim == 1, f"nonzero_1d expects 1-D, got {mask.ndim}-D"
    m = mask.contiguous()
    n = int(m.shape[0])
    if expected is not None:
        from nbxtensor.ops.launch_observer import launch_observer
        if launch_observer().active():
            return _nt.empty([int(expected)], dtype=DType.int64, device=m.device)
    out = _nt.empty([max(n, 1)], dtype=DType.int64, device=m.device)
    count = _nt.zeros([1], dtype=DType.int32, device=m.device)
    if n > 0:
        BLOCK = min(1024, triton.next_power_of_2(n))
        set_device(m)
        nonzero_1d_kernel[(1,)](m, out, count, n, BLOCK)
        k = int(count.numpy()[0])
    else:
        k = 0
    if expected is not None and k != int(expected):
        raise RuntimeError(f"nonzero: the mask holds {k} True elements and the caller's contract states {int(expected)} "
                           f"(a masked scatter's values have one row per True element)")
    return out[:k]


def nonzero_wrapper(x) -> "Tensor":
    """aten::nonzero: int64 [count, x.ndim], the coordinates of every non-zero element (a NaN is one), row-major."""
    step = x.numel()
    at = nonzero_1d_wrapper(x.reshape([step]))
    if x.ndim == 1:
        return at.unsqueeze(1)
    out = _nt.empty([int(at.shape[0]), x.ndim], dtype=DType.int64, device=at.device)
    if out.numel() == 0:
        return out
    for axis, size in enumerate(int(n) for n in x.shape):
        step //= size
        out.select(1, axis).copy_(_ew.remainder_wrapper(_ew.floor_divide_wrapper(at, step), size))
    return out


def bucketize_wrapper(x, boundaries, out_int32: bool = False,
                      right: bool = False) -> "Tensor":
    """aten::bucketize.Tensor - per-element boundary index (linear scan
    kernel, kernels/ops/bucketize.py). Boundary vectors on this path
    are decode-control scale (one per temporal frame / packed segment),
    so the O(n_boundaries) scan is exact, branch-free and
    bit-reproducible."""
    from nbxtensor._impl.ops.bucketize import bucketize_kernel
    if boundaries.ndim != 1:
        raise ValueError(f"bucketize: the boundaries must be one sorted vector (1-D); got shape "
                         f"{list(boundaries.shape)}")
    _core.refuse_apart("bucketize", input=x, boundaries=boundaries)
    _core._refuse_complex("bucketize", x, boundaries)
    common = _core._wider_dtype(x._dtype, boundaries._dtype)            # the kernel reads both in one dtype
    xc = x.to(common).contiguous()
    bc = boundaries.to(common).contiguous()
    n = 1
    for d in xc.shape:
        n *= int(d)
    nb = int(bc.shape[0])
    if nb == 0:
        # No boundary is below any element: every index is 0, and the empty
        # boundary vector has no buffer to bind (a one-image Qwen3-VL request
        # buckets over cu_seqlens[1:-1], which is empty).
        out = _nt.zeros(list(xc.shape), dtype=DType.int64,
                              device=xc.device)
        return out.to(DType.int32) if out_int32 else out
    out = _nt.empty(list(xc.shape), dtype=DType.int64,
                          device=xc.device)
    if n > 0:
        BLOCK = min(1024, triton.next_power_of_2(n))
        grid = ((n + BLOCK - 1) // BLOCK,)
        set_device(xc)
        bucketize_kernel[grid](xc, bc, out, n, nb,
                               RIGHT=bool(right), BLOCK_SIZE=BLOCK)
    if out_int32:
        out = out.to(DType.int32)
    return out


def _is_broadcastable_to(src_shape, dst_shape) -> bool:
    """Return True iff `src_shape` is broadcastable to `dst_shape` under
    PyTorch unidirectional broadcasting (len(src) <= len(dst) and each
    right-aligned dim is either 1 or equal to the target dim)."""
    if len(src_shape) > len(dst_shape):
        return False
    pad = len(dst_shape) - len(src_shape)
    for s, d in zip(src_shape, dst_shape[pad:]):
        if s != d and s != 1:
            return False
    return True


def index_put_wrapper(x, indices, values, accumulate: bool = False):
    """aten::index_put / index_put_ - scatter-write `values` into `x`.

    Functional: returns a fresh tensor (the executor reassigns the op's
    output slot, exactly like `index_add_wrapper`; the `_` in-place
    variant is realised by the graph, not by mutating the input here).

    Scope = the decomposed-ATen norm: exactly ONE non-None *integer*
    index tensor on the leading dim (covers MoE-v2 expert aggregation,
    KV-cache indexed writes, post-`aten::nonzero` masked scatter).
    `values` is broadcast to `(*idx.shape, *x.shape[1:])` following PyTorch
    broadcasting rules (via stride-0 `expand` + `contiguous`, zero host
    fallback).  k>=2 advanced indices and non-leading-dim indexing raise
    NotImplementedError with a named follow-up; genuinely incompatible
    `values` shapes raise RuntimeError. A boolean that accumulates says whether any is true.
    An integer accumulates as int64, one owner per output cell (`reduction_wrappers.scatter_by_owner`), when no
    atomic serves its dtype on every device; the answer is the same, an integer sum being exact in any order.
    """
    if accumulate and x._dtype in (DType.bool_, DType.uint8, DType.int8, DType.int16):   # no atomic under 32 bits
        return index_put_wrapper(x.to(DType.int64), indices, values.to(DType.int64), accumulate).to(x._dtype)

    if not isinstance(indices, (list, tuple)):
        indices = [indices]
    non_none = [(d, ix) for d, ix in enumerate(indices) if ix is not None]
    if len(non_none) != 1 or non_none[0][0] != 0:
        raise NotImplementedError(
            "aten::index_put supports exactly one leading-dim index "
            f"tensor; got non-None at positions "
            f"{[d for d, _ in non_none]} of {len(indices)} - k>=2 / "
            "non-leading advanced indexing is unwired (follow-up "
            "P-INDEX-PUT-ADVANCED-GENERAL).")
    idx = non_none[0][1]
    # Boolean-mask index_put = masked_fill semantics: out[mask] = scalar, the
    # mask broadcasting over x's TRAILING dims. The attention masked_fill
    # (scores.masked_fill(~mask, value)) functionalises to exactly this form -
    # a 1-byte mask whose shape is a leading-dim PREFIX of x, with a scalar value.
    # Route it to the masked_fill kernel instead of the 1-D integer-index path
    # (which read the mask as garbage indices and wrote far out of bounds → the
    # OpenAudio DualAR-decode triton CUDA-700). Match the mask dtype by NAME,
    # robust to whether the index was typed DType.{bool_,uint8} or left as a
    # raw triton dtype (tl.uint8) by an upstream bitwise_not/isin. The shape-prefix
    # + scalar-value test keeps genuine 1-D integer indices on the integer path.
    _idx_dtn = str(idx.dtype).lower()
    # An accumulate adds to what the cell holds: it takes the row route below.
    if (not accumulate and ("uint8" in _idx_dtn or "bool" in _idx_dtn)
            and idx.ndim < x.ndim
            and list(idx.shape) == list(x.shape[:idx.ndim])
            and values.numel() == 1):
        mask_b = idx.reshape([*list(idx.shape),
                              *([1] * (x.ndim - idx.ndim))])
        fill_val = values if isinstance(values, Tensor) else float(values)
        return masked_fill(x, mask_b, fill_val)
    if (("bool" in _idx_dtn or "uint8" in _idx_dtn)
            and list(idx.shape) == list(x.shape[:idx.ndim])):
        # General boolean-mask scatter with tensor values: x[mask] = vals
        # where mask is a leading-dim PREFIX of x and vals is [n, ...]
        # (n = mask True-count) - the DeepStack injection write
        # (hidden[visual_pos_masks, :] = local_this). NBX stores bool
        # masks as uint8 (bool-repr doctrine), hence the same name+
        # shape-prefix conjunction as the masked_fill route above.
        # Lower to the integer path: flatten the masked leading dims,
        # compact the mask to ascending row indices (deterministic
        # nonzero), scatter through the proven single-index route,
        # restore the shape.
        xc = x.contiguous()
        flat_rows = 1
        for _s in idx.shape:
            flat_rows *= int(_s)
        tail = list(x.shape[idx.ndim:])
        x_flat = xc.reshape([flat_rows] + tail)
        # x[mask] = vals: vals holds one row per True element (its leading dim) unless it broadcasts a single row
        expected = (int(values.shape[0]) if isinstance(values, Tensor) and values.ndim == 1 + len(tail)
                    and int(values.shape[0]) != 1 else None)
        rows = nonzero_1d_wrapper(idx.reshape([flat_rows]), expected=expected)
        if int(rows.shape[0]) == 0:
            # All-False mask (text-mode empty-visual stubs): zero writes -
            # a fresh copy per the functional contract, same as the
            # integer path's clone-then-scatter with an empty scatter.
            return x.clone()
        out_flat = index_put_wrapper(x_flat, [rows], values, accumulate)
        return out_flat.reshape(list(x.shape))
    if idx.is_floating_point():
        raise NotImplementedError(
            f"aten::index_put index tensor must be integer, got "
            f"{idx.dtype} - follow-up P-INDEX-PUT-ADVANCED-GENERAL.")

    x = x.contiguous()
    idx = idx.contiguous()
    out = x.clone()

    T = 1
    for i in range(1, x.ndim):
        T *= x.shape[i]
    Sn = idx.numel()
    N = Sn * T
    if N == 0:
        return out

    target_shape = tuple(int(s) for s in idx.shape) + tuple(int(s) for s in x.shape[1:])
    val_shape = tuple(int(s) for s in values.shape)
    vnumel = values.numel()
    if vnumel == 1:
        val_scalar = True
        vbuf = values.contiguous()
    elif val_shape == target_shape:
        val_scalar = False
        vbuf = values.contiguous()
    elif _is_broadcastable_to(val_shape, target_shape):
        val_scalar = False
        vbuf = values.expand(target_shape).contiguous()
    else:
        raise RuntimeError(
            f"aten::index_put shape mismatch: value tensor of shape "
            f"{list(val_shape)} cannot be broadcast to indexing result "
            f"of shape {list(target_shape)}.")

    if x.shape[0] == 0:                     # no row to reach: every index is out of range, and there is no memory
        raise IndexError(f"{INDEX_PUT_OOB}: {Sn} indices into a tensor of no row")
    if accumulate and _red.reduced_by_owner("sum", out.nbx_dtype.name):     # no atomic for them on every device
        rows = idx.reshape([Sn]).to(DType.int64)
        # a negative row counts from the end; one still negative is refused by name
        rows = where_wrapper(_ew.lt(rows, 0), rows + x.shape[0], rows)
        rows = rows.reshape([Sn, 1]).expand((Sn, T)).contiguous()
        added = (vbuf.reshape([1, 1]).expand((Sn, T)).contiguous() if val_scalar else vbuf.reshape([Sn, T]))
        _red.scatter_by_owner(out.reshape([x.shape[0], T]), 0, rows, added, "sum", INDEX_PUT_OOB)
        return out
    set_device(out)
    index_put_kernel[_ew._1d_grid(N)](
        out, idx, vbuf,
        T, N, out.shape[0],  # R: the row bound the kernel traps on (OOB parity with torch)
        *fault_channel(INDEX_PUT_OOB, out),
        VAL_SCALAR=val_scalar,
        ACCUMULATE=bool(accumulate),
        **_ew_meta(N),
    )
    return out
