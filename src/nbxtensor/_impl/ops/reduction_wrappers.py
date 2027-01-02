"""Reduction wrappers: sum, mean, prod, min/max, argmin/argmax, all/any, std/var, cumulative scans. Cut out of wrappers.py by family (M2, 2026-10-29), unchanged; shared launch layer and run context stay in wrappers.py."""
from __future__ import annotations

import nbxtensor.tensor as _nt
import os
import triton
from nbxtensor.ops.autotune_bucket import bucket_of as _bucket_of
from nbxtensor.ops import launch_keys as _lk
from nbxtensor.tensor import Tensor
from nbxtensor.dtype.nbx_dtype import DType, dtype_size, _FLOATING_DTYPES, _NUMPY_DTYPE_MAP
from nbxtensor.memory.allocator import DeviceAllocator
from nbxtensor.backend.launch_grid import AXIS_LIMIT, axis_spans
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
from nbxtensor._impl.ops.scatter_op import SCATTER_REDUCE_OOB
from nbxtensor._impl.ops.scatter_op import collapsed_strides, reached_region
from nbxtensor._impl.ops.scatter_op import OWNER_MODES, reduced_by_owner, scatter_owner_kernel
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
from nbxtensor._impl.ops import wrappers as _core


def _clamp_reduce_tile(bm, bn):
    """(block_m, block_n) clamped so a 2-D reduce tile fits the backend's cap.

    A 2-D axis reduce stages BLOCK_M*BLOCK_N one element per thread; above the
    cap (Metal 1024, cuda/hip far higher, so inert there) the lowering refuses
    -- l2_norm on swin2SR at 8192, weight_norm on Kokoro at 16384. Shrinking
    BLOCK_N adds loop iterations and changes no result; BLOCK_M is kept because
    a caller may use it for its grid. THE clamp, one place: std/var/norm and
    weight_norm all call it, a twin copy being a fix that lands in only one.
    """
    cap = _reduce_tile_max()
    if bm * bn > cap:
        bn = max(1, cap // bm)
    return bm, bn


# The argmax row tile: a power-of-two cap on the vocabulary row a single
# program scans, and the warp count that scans it. 4096 with Triton's default
# 4 warps is what every architecture used before this became readable.
_ARGMAX_TILE = (4096, 4)


# The argmin-over-a-dim tile. Its kernel takes BLOCK_M rows and a BLOCK_N
# column cap; the adopted 4 x 4096 with 4 warps.
_ARGMIN_TILE = (4, 4096, 4)


def _argmin_tile() -> tuple:
    """`(BLOCK_M, BLOCK_N cap, num_warps)` from `block_sizes.argmin`.

    Companion to `_argmax_tile`; argmin's kernel carries a row block as well
    as a column cap, so it has its own entry rather than sharing one.
    """
    bm, bn, warps = _ARGMIN_TILE
    try:
        from nbxtensor._impl.ops._configs import active_vendor_profile
        cfg = (active_vendor_profile().get("block_sizes", {}) or {}).get("argmin")
        if isinstance(cfg, dict):
            bm = int(cfg.get("block_m") or bm)
            bn = int(cfg.get("tile_n") or bn)
            warps = int(cfg.get("num_warps") or warps)
    except Exception:
        pass
    return bm, bn, warps


def _argmax_tile() -> tuple:
    """`(TILE_N cap, num_warps)` for the row-wise argmax, from
    `block_sizes.argmax` in config/vendors/<vendor>/<arch>.yml.

    argmax is a MULTI-VALUE reduce - it carries a value and its index - and a
    backend may need the whole tile to fit its threadgroup to aggregate the
    pair. That is a property of the hardware and its compiler, so it is
    written where such properties are written. Absent key / no profile -> the
    values every architecture used before, so nothing measured moves.
    """
    cap, warps = _ARGMAX_TILE
    try:
        from nbxtensor._impl.ops._configs import active_vendor_profile
        cfg = (active_vendor_profile().get("block_sizes", {}) or {}).get("argmax")
        if isinstance(cfg, dict):
            cap = int(cfg.get("tile_n") or cap)
            warps = int(cfg.get("num_warps") or warps)
    except Exception:
        pass
    return cap, warps


# ===========================================================================
# REDUCTION WRAPPERS
# ===========================================================================

def reduced_axes(op, x, dim, empty_list_is_every_axis=True):
    """The axes `dim` names (None, an int or a sequence of ints) as distinct positions in [0, x.ndim), in the order
    given. An empty sequence is every axis, as `aten` reads it, except for `all` and `any`: no axis there. A tensor of
    no axis takes 0 and -1, as `aten` does, and has none to reduce."""
    if dim is None or (isinstance(dim, (list, tuple)) and not dim and empty_list_is_every_axis):
        return list(range(x.ndim))
    axes, span = [], max(x.ndim, 1)
    for d in dim if isinstance(dim, (list, tuple)) else (dim,):
        if not -span <= d < span:
            raise IndexError(f"{op}(): Dimension out of range (expected to be in range of [{-span}, {span - 1}], "
                             f"but got {d})")
        if d % span in axes:
            raise RuntimeError(f"{op}(): dim {d % span} appears multiple times in the list of dims")
        axes.append(d % span)
    return axes if x.ndim else []


def reduction_of_nothing(op, x, dim, keepdim, dtype, identity=None, *, empty_list_is_every_axis=True):
    """The answer in `dtype` of the reduction `op` over a tensor `x` that holds no entry, on `x`'s device or the host.

    No entry is read, so no reduction kernel is launched and no row length is divided by. Where an axis of size zero is
    reduced each answer is the reduction of nothing: `identity`, or a refusal by name when `op` has none (`identity`
    None: a largest entry, its index). Where only axes that hold something are reduced, the answer is itself empty."""
    axes = reduced_axes(op, x, dim, empty_list_is_every_axis)
    of_nothing = [d for d in axes if x.shape[d] == 0]
    if identity is None and of_nothing:
        if dim is None or isinstance(dim, (list, tuple)) and not dim:
            raise (IndexError if op.startswith("arg") else RuntimeError)(
                f"{op}(): Expected reduction dim to be specified for input.numel() == 0, a tensor of shape "
                f"{tuple(x.shape)}: nothing has no {op}")
        raise IndexError(f"{op}(): Expected reduction dim {of_nothing[0]} to have non-zero size.")
    shape = [1 if d in axes else size for d, size in enumerate(x.shape) if keepdim or d not in axes]
    out = _nt.empty(shape, dtype=dtype, device=x.device)
    if out.numel() == 0:
        return out
    if identity != identity and not (out.is_floating_point() or out.is_complex()):
        raise RuntimeError(f"{op}(): the {op} of nothing is not a number, which {dtype.name} does not hold; cast the "
                           f"tensor to a floating dtype first")
    return out.fill_(complex(identity, identity) if identity != identity and out.is_complex() else identity)


def real_dtype_of(x):
    """The dtype of a magnitude of `x`'s entries: `x`'s own, or the real half of a complex one."""
    return {DType.complex64: DType.float32, DType.complex128: DType.float64}.get(x.nbx_dtype, x.nbx_dtype)


def _reduce_over_dims(single_fn, x, dims, keepdim, **kw):
    """Reduce ``x`` over MULTIPLE dims via one single-dim reduction.

    The per-reduction wrappers below each handle a single ``dim`` (or a 1-elem
    list) by movedim+flatten to 2D; a list of dims used to collapse to its
    first element (``dim = dim[0]``), silently reducing only one axis. This
    helper makes the multi-dim case correct: permute the reduced dims to the
    end, flatten them into ONE axis, reduce that axis with ``single_fn`` (the
    same wrapper, called with an int dim). Correct for separable reductions
    (sum/mean/amax) AND non-separable ones (std/var - the correction divides
    by the TOTAL reduced count, which the single flattened axis preserves).
    R33-pure: permute/contiguous/reshape + the wrapper's own kernel.
    """
    nd = x.ndim
    dims = sorted(int(d) % nd for d in dims)
    kept = [d for d in range(nd) if d not in dims]
    red = 1
    for d in dims:
        red *= x.shape[d]
    xp = x.permute(*(kept + dims)).contiguous()
    flat_shape = [x.shape[d] for d in kept] + [red]
    xf = xp.reshape(*flat_shape)                     # [...kept..., prod(reduced)]
    out = single_fn(xf, dim=len(kept), keepdim=False, **kw)
    if keepdim:
        full = list(x.shape)
        for d in dims:
            full[d] = 1
        out = out.reshape(*full)                     # kept dims keep original order
    return out


def mean_wrapper(x, dim=None, keepdim=False, dtype=None) :
    """Mean reduction. Reduces over one dim, a 1-elem list, or (via
    _reduce_over_dims) an arbitrary list of dims. `dtype`: aten::mean's keyword, the input cast to it first."""
    dtype = _core._reduction_dtype("mean", dtype)
    if dtype is not None and x._dtype != dtype:
        x = x.to(dtype)
    _core._refuse_whole_numbers("mean", x)
    if x.numel() == 0:
        return reduction_of_nothing("mean", x, dim, keepdim, x.nbx_dtype, float("nan"))
    if isinstance(dim, (list, tuple)) and len(dim) > 1:
        return _reduce_over_dims(mean_wrapper, x, dim, keepdim)
    if dim is None:
        # Full reduction - flatten and reduce
        x_flat = x.contiguous().view(-1)
        batch_dim = 1
        feat_dim = x_flat.numel()
        x_2d = x_flat.unsqueeze(0)
    else:
        if isinstance(dim, (list, tuple)):
            dim = dim[0]
        dim = dim % x.ndim
        feat_dim = x.shape[dim]
        batch_dim = x.numel() // feat_dim
        x_perm = x.movedim(dim, -1).contiguous()
        x_2d = x_perm.reshape(batch_dim, feat_dim)

    output = _nt.empty(batch_dim, dtype=_core._accumulator(x), device=x.device)
    # rows per program, the feature tile and the warps: the certified configuration of this key (chantier 1), the
    # key the derived census forms (`launch_keys.row_reduce_launches`)
    grid = lambda META: (triton.cdiv(batch_dim, META['BLOCK_SIZE_BATCH']),)
    set_device(x_2d)
    mean_forward_kernel[grid](
        x_2d, output,
        batch_dim, feat_dim, _lk.bucket_of(_lk.REDUCE_ROWS, batch_dim), _lk.softmax_feat_bucket(feat_dim),
        x_2d.stride(0), x_2d.stride(1),
    )

    if dim is None:
        return output.squeeze(0).to(x.nbx_dtype)

    shape = list(x.shape)
    if keepdim:
        shape[dim] = 1
    else:
        shape.pop(dim)
    return output.to(x.nbx_dtype).view(shape)


def _accumulated_dtype(x, asked=None):
    """The dtype a sum or a product of `x` answers in: the one `asked`, else `x`'s own, whole numbers and booleans in
    int64."""
    if asked is not None:
        return asked
    return x.nbx_dtype if x.is_floating_point() or x.is_complex() else DType.int64


def sum_wrapper(x, dim=None, keepdim=False, dtype=None) :
    """Sum reduction.

    Output dtype: floating inputs keep
    their dtype; bool/integer inputs promote to int64. Casting the
    result back to a narrow input dtype silently overflows - e.g.
    summing a bool mask of 354 True elements and casting to uint8 wraps to
    354 % 256 = 98 (the chatterbox s3gen mel-length mask bug). They accumulate
    in int64 too: a float32 sum of whole numbers is wrong past 2^24.

    A multi-dim reduction (``dim`` a list with >1 entry, e.g. the Wan RoPE
    grid-size sum over [0,1,2,4]) is reduced atomically via _reduce_over_dims;
    a single dim / 1-elem list keeps the fast path below unchanged.
    """
    dtype = _core._reduction_dtype("sum", dtype)
    if x.numel() == 0:
        return reduction_of_nothing("sum", x, dim, keepdim, _accumulated_dtype(x, dtype), 0)
    if dtype is not None and x._dtype != dtype:
        x = x.to(dtype)
    if isinstance(dim, (list, tuple)) and len(dim) > 1:
        return _reduce_over_dims(sum_wrapper, x, dim, keepdim)
    # Complex sum = (sum real, sum imag), summed over the same dim. The flat
    # kernel would reduce the interleaved re/im storage on the wrong stride.
    # Route via the real view: the appended [.,2] axis is NOT reduced (dim is
    # resolved on the complex rank), so re/im are summed independently.
    if isinstance(x, Tensor) and x.is_complex():
        d = (dim[0] if isinstance(dim, (list, tuple)) else dim)
        d = d % x.ndim
        outr = sum_wrapper(x.view_as_real(), d, keepdim)
        return outr.view_as_complex()
    # x.dtype is a triton dtype handle (not DType) - gate on the tensor's
    # own is_floating_point() rather than dtype membership.
    out_dtype = x.nbx_dtype if x.is_floating_point() else DType.int64

    if dim is None:
        x_flat = x.contiguous().view(-1)
        batch_dim = 1
        feat_dim = x_flat.numel()
        x_2d = x_flat.unsqueeze(0)
    else:
        if isinstance(dim, (list, tuple)):
            dim = dim[0]
        dim = dim % x.ndim
        feat_dim = x.shape[dim]
        batch_dim = x.numel() // feat_dim
        x_perm = x.movedim(dim, -1).contiguous()
        x_2d = x_perm.reshape(batch_dim, feat_dim)

    output = _nt.empty(batch_dim, dtype=_core._sum_accumulator(x), device=x.device)
    # rows per program, the feature tile and the warps: the certified configuration of this key (chantier 1), the
    # key the derived census forms (`launch_keys.row_reduce_launches`)
    grid = lambda META: (triton.cdiv(batch_dim, META['BLOCK_SIZE_BATCH']),)
    set_device(x_2d)
    sum_forward_kernel[grid](
        x_2d, output,
        batch_dim, feat_dim, _lk.bucket_of(_lk.REDUCE_ROWS, batch_dim), _lk.softmax_feat_bucket(feat_dim),
        x_2d.stride(0), x_2d.stride(1),
    )

    if dim is None:
        return output.squeeze(0).to(out_dtype)

    shape = list(x.shape)
    if keepdim:
        shape[dim] = 1
    else:
        shape.pop(dim)
    return output.to(out_dtype).view(shape)


def amax_wrapper(x, dim=None, keepdim=False) :
    """Max reduction (one dim, a 1-elem list, or an arbitrary list of dims)."""
    if x.numel() == 0:
        return reduction_of_nothing("amax", x, dim, keepdim, x.nbx_dtype)
    if isinstance(dim, (list, tuple)) and len(dim) > 1:
        return _reduce_over_dims(amax_wrapper, x, dim, keepdim)
    if dim is None:
        x_flat = x.contiguous().view(-1)
        batch_dim = 1
        feat_dim = x_flat.numel()
        x_2d = x_flat.unsqueeze(0)
    else:
        if isinstance(dim, (list, tuple)):
            dim = dim[0]
        dim = dim % x.ndim
        feat_dim = x.shape[dim]
        batch_dim = x.numel() // feat_dim
        x_perm = x.movedim(dim, -1).contiguous()
        x_2d = x_perm.reshape(batch_dim, feat_dim)

    output = _nt.empty(batch_dim, dtype=x.nbx_dtype, device=x.device)
    # rows per program, the feature tile and the warps: the certified configuration of this key (chantier 1), the
    # key the derived census forms (`launch_keys.row_reduce_launches`)
    grid = lambda META: (triton.cdiv(batch_dim, META['BLOCK_SIZE_BATCH']),)
    set_device(x_2d)
    amax_forward_kernel[grid](
        x_2d, output,
        batch_dim, feat_dim, _lk.bucket_of(_lk.REDUCE_ROWS, batch_dim), _lk.softmax_feat_bucket(feat_dim),
        x_2d.stride(0), x_2d.stride(1),
    )

    if dim is None:
        return output.squeeze(0)

    shape = list(x.shape)
    if keepdim:
        shape[dim] = 1
    else:
        shape.pop(dim)
    return output.view(shape)


def argmax_wrapper(x, dim=None, keepdim=False) :
    """Argmax reduction. Wrapper from FlagGems."""
    if x.numel() == 0:
        return reduction_of_nothing("argmax", x, dim, keepdim, DType.int64)
    import math
    if dim is None:
        M = x.numel()
        block_size = triton.next_power_of_2(math.ceil(math.sqrt(M)))
        mid_size = triton.cdiv(M, block_size)
        block_mid = triton.next_power_of_2(mid_size)

        mid_value = _nt.empty((mid_size,), dtype=x.nbx_dtype, device=x.device)
        mid_index = _nt.empty((mid_size,), dtype=DType.int64, device=x.device)
        out = _nt.empty([], dtype=DType.int64, device=x.device)

        set_device(x.contiguous())
        argmax_kernel_1[(mid_size, 1, 1)](x.contiguous(), mid_value, mid_index, M, block_size)
        set_device(mid_value)
        argmax_kernel_2[(1, 1, 1)](mid_value, mid_index, out, mid_size, block_mid)
        return out
    else:
        dim = dim % x.ndim
        N = x.shape[dim]
        M = x.numel() // N
        shape_list = list(x.shape)
        shape_list[dim] = 1
        x = x.movedim(dim, -1).contiguous()          # the kernel reads the reduced axis last
        out_index = _nt.empty(shape_list, dtype=DType.int64, device=x.device)
        if not keepdim:
            out_index = out_index.squeeze(dim)

        cap, warps = _argmax_tile()
        TILE_N = min(triton.next_power_of_2(N), cap)
        grid = (M, 1, 1)
        set_device(x)
        argmax_kernel_inner[grid](x, out_index, M, N, TILE_N=TILE_N,
                                  ONE_TILE_PER_CTA=(TILE_N >= N),
                                  num_warps=warps)
        return out_index


def argmin_wrapper(x, dim=None, keepdim=False) :
    """Argmin reduction. Wrapper from FlagGems (adapted from argmax)."""
    if x.numel() == 0:
        return reduction_of_nothing("argmin", x, dim, keepdim, DType.int64)
    import math
    if dim is None:
        M = x.numel()
        block_size = triton.next_power_of_2(math.ceil(math.sqrt(M)))
        mid_size = triton.cdiv(M, block_size)
        block_mid = triton.next_power_of_2(mid_size)

        mid_value = _nt.empty((mid_size,), dtype=x.nbx_dtype, device=x.device)
        mid_index = _nt.empty((mid_size,), dtype=DType.int64, device=x.device)
        out = _nt.empty([], dtype=DType.int64, device=x.device)

        set_device(x.contiguous())
        argmin_kernel_1[(mid_size, 1, 1)](x.contiguous(), mid_value, mid_index, M, block_size)
        set_device(mid_value)
        argmin_kernel_2[(1, 1, 1)](mid_value, mid_index, out, mid_size, block_mid)
        return out
    else:
        dim = dim % x.ndim
        N = x.shape[dim]
        M = x.numel() // N
        x = x.contiguous()
        shape = x.shape
        N = shape[dim]
        M = 1
        for i in range(dim):
            M *= shape[i]
        K = x.numel() // M // N

        shape_list = list(shape)
        shape_list[dim] = 1
        out_index = _nt.empty(shape_list, dtype=DType.int64, device=x.device)
        if not keepdim:
            out_index = out_index.squeeze(dim)

        _amin_bm, _amin_cap, _amin_warps = _argmin_tile()
        BLOCK_N = min(_amin_cap, triton.next_power_of_2(N))
        BLOCK_M = _amin_bm
        set_device(x)
        for k0, span in axis_spans(K):
            # the kernel walks [M, N, K] from its two addresses: moved by k0 with K unchanged, program k reads k0 + k
            x_k, out_k = (x, out_index) if span == K else (t.reshape(-1).narrow(0, k0, t.numel() - k0)
                                                           for t in (x, out_index))
            argmin_kernel[(triton.cdiv(M, BLOCK_M), span)](x_k, out_k, M, N, K, BLOCK_M, BLOCK_N,
                                                           num_warps=_amin_warps)
        return out_index


# ===========================================================================
# CUMSUM WRAPPER - Extracted from FlagGems (1D scan-then-fan)
# ===========================================================================

def cumsum_wrapper(x, dim: int = 0, dtype=None) :
    """Cumulative sum along dimension. Wrapper from FlagGems.

    `dtype` mirrors aten::cumsum's dtype kwarg (vendor cu_seqlens passes
    int32): per ATen semantics the INPUT is cast to `dtype` BEFORE
    accumulation. Accepted as string or DType; unknown strings raise
    (ZERO FALLBACK). Without it, whole numbers and booleans give int64."""
    _out_dtype = dtype
    if isinstance(_out_dtype, str):
        _name = _out_dtype.rpartition(".")[2]   # the last name of a dotted dtype
        _out_dtype = getattr(DType, _name, None)
        if _out_dtype is None:
            raise RuntimeError(
                f"ZERO FALLBACK: cumsum dtype '{dtype}' is not a known "
                f"DType.")
    if _out_dtype is None and _core._is_whole_or_bool(x):
        _out_dtype = DType.int64
    if _out_dtype is not None and x.nbx_dtype != _out_dtype:
        x = x.to(_out_dtype)
    dim = dim % x.ndim
    if x.numel() == 0:
        return _nt.empty_like(x)          # nothing to sum, the same empty shape (no row to scan)

    # Reshape to [batch, scan_dim] where scan_dim is the cumsum axis
    scan_size = x.shape[dim]
    batch_size = x.numel() // scan_size

    # Move cumsum dim to last, flatten batch dims
    x_perm = x.movedim(dim, -1).contiguous()
    x_2d = x_perm.reshape(batch_size, scan_size)

    BLOCK_SIZE = min(triton.next_power_of_2(scan_size), 4096)

    # Process each row independently
    output_2d = _nt.empty_like(x_2d)
    for row in range(batch_size):
        row_in = x_2d[row]
        row_out = output_2d[row]
        part_num = triton.cdiv(scan_size, BLOCK_SIZE)
        partial_sum = _nt.empty(part_num, dtype=_core._sum_accumulator(x), device=x.device)

        set_device(row_in)
        scan_part_sum_kernel[(part_num,)](
            row_in, row_out, partial_sum, scan_size, part_num, BLOCK_SIZE=BLOCK_SIZE)

        if part_num > 1:
            for i in range(1, part_num):
                partial_sum[i] += partial_sum[i - 1]
            set_device(row_out)
            add_base_sum_kernel[(part_num,)](
                row_out, partial_sum, scan_size, part_num, BLOCK_SIZE=BLOCK_SIZE)

    result = output_2d.view_as(x_perm).movedim(-1, dim)
    if _out_dtype is not None and result.nbx_dtype != _out_dtype:
        result = result.to(_out_dtype)
    return result


# ---------------------------------------------------------------------------
# All / Any (boolean reductions)
# ---------------------------------------------------------------------------

def all_wrapper(x, dim=None, keepdim=False) :
    """Test if all elements are non-zero. Two-pass global reduction."""
    if x._dtype == DType.uint8:                      # aten's one exception: over uint8 the answer is uint8
        return all_wrapper(x.to(DType.bool_), dim, keepdim).to(DType.uint8)
    if x.numel() == 0:
        return reduction_of_nothing("all", x, dim, keepdim, DType.bool_, True, empty_list_is_every_axis=False)
    import math
    if dim is None:
        x = x.contiguous()
        M = x.numel()
        BLOCK_SIZE = triton.next_power_of_2(math.ceil(math.sqrt(M)))
        mid_size = triton.cdiv(M, BLOCK_SIZE)
        BLOCK_MID = triton.next_power_of_2(mid_size)
        mid = _nt.empty(mid_size, dtype=DType.bool_, device=x.device)
        out = _nt.empty([], dtype=DType.bool_, device=x.device)
        set_device(x)
        all_kernel_mid[(mid_size,)](x, mid, M, mid_size, BLOCK_SIZE=BLOCK_SIZE)
        set_device(mid)
        all_kernel_result[(1,)](mid, out, mid_size, BLOCK_MID=BLOCK_MID)
        return out
    else:
        dim = dim % x.ndim
        shape = list(x.shape)
        N = shape[dim]
        M = x.numel() // N
        x_perm = x.movedim(dim, -1).contiguous().reshape(M, N)
        out = _nt.empty(M, dtype=DType.bool_, device=x.device)
        BLOCK_N = min(4096, triton.next_power_of_2(N))
        _red_bm, _red_bn, _red_warps = _ew._reduction_2d_tile()
        grid = (triton.cdiv(M, _red_bm),)
        set_device(x_perm)
        all_kernel_dim[grid](x_perm, out, M, N, BLOCK_M=_red_bm, BLOCK_N=BLOCK_N,
                             num_warps=_red_warps)
        shape[dim] = 1
        result = out.view(shape)
        if not keepdim:
            result = result.squeeze(dim)
        return result


def any_wrapper(x, dim=None, keepdim=False) :
    """Test if any element is non-zero. Two-pass global reduction."""
    if x._dtype == DType.uint8:                      # aten's one exception: over uint8 the answer is uint8
        return any_wrapper(x.to(DType.bool_), dim, keepdim).to(DType.uint8)
    if x.numel() == 0:
        return reduction_of_nothing("any", x, dim, keepdim, DType.bool_, False, empty_list_is_every_axis=False)
    import math
    if dim is None:
        x = x.contiguous()
        M = x.numel()
        BLOCK_SIZE = triton.next_power_of_2(math.ceil(math.sqrt(M)))
        mid_size = triton.cdiv(M, BLOCK_SIZE)
        BLOCK_MID = triton.next_power_of_2(mid_size)
        mid = _nt.empty(mid_size, dtype=DType.bool_, device=x.device)
        out = _nt.empty([], dtype=DType.bool_, device=x.device)
        set_device(x)
        any_kernel_mid[(mid_size,)](x, mid, M, mid_size, BLOCK_SIZE=BLOCK_SIZE)
        set_device(mid)
        any_kernel_result[(1,)](mid, out, mid_size, BLOCK_MID=BLOCK_MID)
        return out
    else:
        dim = dim % x.ndim
        shape = list(x.shape)
        N = shape[dim]
        M = x.numel() // N
        x_perm = x.movedim(dim, -1).contiguous().reshape(M, N)
        out = _nt.empty(M, dtype=DType.bool_, device=x.device)
        BLOCK_N = min(4096, triton.next_power_of_2(N))
        _red_bm, _red_bn, _red_warps = _ew._reduction_2d_tile()
        grid = (triton.cdiv(M, _red_bm),)
        set_device(x_perm)
        any_kernel_dim[grid](x_perm, out, M, N, BLOCK_M=_red_bm, BLOCK_N=BLOCK_N,
                             num_warps=_red_warps)
        shape[dim] = 1
        result = out.view(shape)
        if not keepdim:
            result = result.squeeze(dim)
        return result


# ---------------------------------------------------------------------------
# Prod (product reduction)
# ---------------------------------------------------------------------------

def prod_wrapper(x, dim=None, keepdim=False, dtype=None) :
    """Product reduction. Two-pass global or dim-specific. The input is cast to `dtype` first when one is asked, and
    whole numbers multiply in int64, as `aten::sum`'s."""
    import math
    dtype = _core._reduction_dtype("prod", dtype)
    if x.numel() == 0:
        return reduction_of_nothing("prod", x, dim, keepdim, _accumulated_dtype(x, dtype), 1)
    if dtype is None and not x.is_floating_point():
        dtype = DType.int64
    x = x if dtype is None or x.nbx_dtype == dtype else x.to(dtype)
    if dim is None:
        x = x.contiguous()
        M = x.numel()
        BLOCK_SIZE = triton.next_power_of_2(math.ceil(math.sqrt(M)))
        mid_size = triton.cdiv(M, BLOCK_SIZE)
        BLOCK_MID = triton.next_power_of_2(mid_size)
        mid = _nt.empty(mid_size, dtype=x.nbx_dtype, device=x.device)
        out = _nt.empty([], dtype=x.nbx_dtype, device=x.device)
        set_device(x.view(-1))
        prod_kernel_mid[(mid_size,)](x.view(-1), mid, M, BLOCK_SIZE=BLOCK_SIZE)
        set_device(mid)
        prod_kernel_result[(1,)](mid, out, mid_size, BLOCK_MID=BLOCK_MID)
        return out
    else:
        dim = dim % x.ndim
        shape = list(x.shape)
        N = shape[dim]
        M = x.numel() // N
        x_perm = x.movedim(dim, -1).contiguous().reshape(M, N)
        out = _nt.empty(M, dtype=x.nbx_dtype, device=x.device)
        _red_bm, _red_bn, _red_warps = _ew._reduction_2d_tile()
        grid = (triton.cdiv(M, _red_bm),)
        set_device(x_perm)
        prod_kernel[grid](x_perm, out, M, N,
                          BLOCK_M=_red_bm, BLOCK_N=_red_bn,
                          num_warps=_red_warps)
        shape[dim] = 1
        result = out.view(shape)
        if not keepdim:
            result = result.squeeze(dim)
        return result


# ---------------------------------------------------------------------------
# Std / Var
# ---------------------------------------------------------------------------

def _spread_over(dim, correction):
    """(dim, correction) of a `std` / `var` call, whichever of `aten`'s lists it was written in: `unbiased` (a bool) may
    stand in the second place, `correction` may be None (1), and no dim or an empty list is every dim."""
    if isinstance(dim, bool):
        dim, correction = None, dim
    if isinstance(dim, (list, tuple)) and not dim:
        dim = None
    return dim, 1 if correction is None else correction


def std_wrapper(x, dim=None, correction=1, keepdim=False) :
    """Standard deviation. Global (map-reduce), single-dim, or multi-dim (the
    reduced dims are flattened to one axis so the correction divides by the
    total reduced count)."""
    import math
    _core._refuse_whole_numbers("std", x)
    dim, correction = _spread_over(dim, correction)
    if x.numel() == 0:
        return reduction_of_nothing("std", x, dim, keepdim, real_dtype_of(x), float("nan"))
    if dim is None:
        x = x.contiguous()
    if isinstance(dim, (list, tuple)) and len(dim) > 1:
        return _reduce_over_dims(std_wrapper, x, dim, keepdim, correction=correction)
    if dim is None and keepdim:
        return std_wrapper(x, None, correction).view([1] * x.ndim)
    if dim is None and x._dtype == DType.float64:      # the mean first, then the squared distances to it: E[x^2] - mean^2 cancels
        return std_wrapper(x.view(-1), 0, correction)
    if dim is None:
        N = x.numel()
        BLOCK_N = min(triton.next_power_of_2(math.ceil(math.sqrt(N))), 4096)
        num_blocks = triton.cdiv(N, BLOCK_N)
        tmp_sum = _nt.empty(num_blocks, dtype=DType.float32, device=x.device)
        tmp_sum_sq = _nt.empty(num_blocks, dtype=DType.float32, device=x.device)
        out = _nt.empty([], dtype=DType.float32, device=x.device)
        set_device(x.view(-1))
        std_map_kernel[(num_blocks,)](x.view(-1), tmp_sum, tmp_sum_sq, N, BLOCK_N=BLOCK_N)
        BLOCK_SIZE = triton.next_power_of_2(num_blocks)
        set_device(tmp_sum)
        std_reduce_kernel[(1,)](
            tmp_sum, tmp_sum_sq, out, N, float(correction), num_blocks,
            BLOCK_SIZE=BLOCK_SIZE)
        return out.to(x.nbx_dtype)
    else:
        if isinstance(dim, (list, tuple)):
            dim = dim[0]
        dim = dim % x.ndim
        N = x.shape[dim]
        M = x.numel() // N
        x_perm = x.movedim(dim, -1).contiguous()
        x_2d = x_perm.reshape(M, N)
        out_flat = _nt.empty(M, dtype=_core._accumulator(x), device=x.device)
        grid, _bm, _bn = _ew._reduction_tile(M)
        set_device(x_2d)
        std_dim_kernel[grid](
            x_2d, out_flat,
            x_2d.stride(0), x_2d.stride(1),
            M, N, float(correction),
            BLOCK_M=_bm, BLOCK_N=_bn,
            num_warps=4,
        )
        shape = list(x.shape)
        if keepdim:
            shape[dim] = 1
        else:
            shape.pop(dim)
        return out_flat.to(x.nbx_dtype).view(shape)


def var_wrapper(x, dim=None, correction=1, keepdim=False) :
    """Variance. Global (Welford), single-dim, or multi-dim (reduced dims
    flattened to one axis → correction over the total reduced count)."""
    import math
    _core._refuse_whole_numbers("var", x)
    dim, correction = _spread_over(dim, correction)
    if x.numel() == 0:
        return reduction_of_nothing("var", x, dim, keepdim, real_dtype_of(x), float("nan"))
    if dim is None:
        x = x.contiguous()
    if isinstance(dim, (list, tuple)) and len(dim) > 1:
        return _reduce_over_dims(var_wrapper, x, dim, keepdim, correction=correction)
    if dim is None and keepdim:
        return var_wrapper(x, None, correction).view([1] * x.ndim)
    if dim is None:
        N = x.numel()
        BLOCK_N = min(triton.next_power_of_2(math.ceil(math.sqrt(N))), 4096)
        num_blocks = triton.cdiv(N, BLOCK_N)
        acc = _nt.empty(num_blocks, dtype=DType.float32, device=x.device)
        average = _nt.empty(num_blocks, dtype=DType.float32, device=x.device)
        count = _nt.empty(num_blocks, dtype=DType.float32, device=x.device)
        out = _nt.empty([], dtype=DType.float32, device=x.device)
        set_device(x.view(-1))
        var_kernel_1[(num_blocks,)](x.view(-1), acc, average, count, N, BLOCK_N=BLOCK_N)
        BLOCK_NUM = triton.next_power_of_2(num_blocks)
        set_device(acc)
        var_kernel_2[(1,)](
            acc, average, count, out, N, float(correction), num_blocks,
            BLOCK_N=BLOCK_NUM)
        return out.to(x.nbx_dtype)
    else:
        if isinstance(dim, (list, tuple)):
            dim = dim[0]
        dim = dim % x.ndim
        N = x.shape[dim]
        M = x.numel() // N
        x_perm = x.movedim(dim, -1).contiguous()
        x_2d = x_perm.reshape(M, N)
        out_flat = _nt.empty(M, dtype=DType.float32, device=x.device)
        grid, _bm, _bn = _ew._reduction_tile(M)
        set_device(x_2d)
        var_welford_kernel[grid](x_2d, out_flat, M, N, float(correction),
                                 BLOCK_M=_bm, BLOCK_N=_bn,
                                 num_warps=4)
        shape = list(x.shape)
        if keepdim:
            shape[dim] = 1
        else:
            shape.pop(dim)
        return out_flat.to(x.nbx_dtype).view(shape)


#: the reduction modes `scatter_reduce_wrapper` runs, each with its kernel; any other (aten also names prod and mean)
#: is refused by name before anything is launched
_SCATTER_REDUCE_KERNELS = {"sum": scatter_add_kernel, "add": scatter_add_kernel,
                           "amax": scatter_reduce_amax_kernel, "amin": scatter_reduce_amin_kernel}


def _scatter_reduce_identity(reduce: str, dtype):
    """The identity of `reduce` in `dtype`, what a reached position starts from when include_self is False: 0 for a
    sum, 1 for prod, -inf / +inf for amax / amin on a floating dtype, the integer's lowest / highest value otherwise."""
    if reduce in ("sum", "add"):
        return 0
    if reduce == "prod":
        return 1
    if dtype in _FLOATING_DTYPES:
        return float("-inf") if reduce == "amax" else float("inf")
    import numpy as np
    numpy_name = next(n for n, d in _NUMPY_DTYPE_MAP.items() if d == dtype)     # the table maps numpy name -> dtype
    info = np.iinfo(numpy_name)
    return int(info.min) if reduce == "amax" else int(info.max)


def refuse_an_empty_dimension(out, dim: int, index, oob: str):
    """Refuse, by the message `oob`, an `index` of at least one element into the dimension `dim` of `out` when it holds
    nothing. Called before the first launch: a kernel that wrote into the empty output would leave its fault to be
    raised by a later, unrelated operation, or be handed no memory at all."""
    if out.shape[dim] == 0:
        raise RuntimeError(f"{oob}: {index.numel()} indices into dimension {dim}, which holds nothing")


def walked_source(src, dim: int, index):
    """The contiguous `src` of a scatter, or the copy of the part `index` reads when no single stride does."""
    region = reached_region(src, dim, index, bounded_on_dim=True)
    return src if region is None else region.contiguous()


def scatter_by_owner(out, dim: int, index, src, mode: str, oob: str):
    """Reduce `src` into `out` (in place) along `dim` at `index`, by `mode` (sum, amax, amin), one program per output
    cell and no atomics (`scatter_op.scatter_owner_kernel`): the path `scatter_op.reduced_by_owner` names.
    `out`, `index` and `src` contiguous; `oob` the message an out-of-range index is refused with. The caller refuses an
    index into a dimension that holds nothing (`refuse_an_empty_dimension`): no owner would run to. Returns `out`."""
    from nbxtensor._impl.ops.elementwise_launch import ew_grid_of, per_tile
    outer_size = 1
    for i in range(dim):
        outer_size *= index.shape[i]
    inner_size = 1
    for i in range(dim + 1, index.ndim):
        inner_size *= index.shape[i]
    bound = out.shape[dim]
    out_outer, out_dim, out_inner = collapsed_strides(out, dim, index, oob.split(":")[0])
    meta = _ew_meta(inner_size)
    set_device(out)
    scatter_owner_kernel[ew_grid_of(per_tile(inner_size, times=outer_size * bound))](
        src, index, out, outer_size, index.shape[dim], inner_size, bound,
        *collapsed_strides(src, dim, index, oob.split(":")[0], bounded_on_dim=True),
        *collapsed_strides(index, dim, index, oob.split(":")[0]),
        out_outer, out_dim, out_inner,
        *fault_channel(oob, out),
        MODE=OWNER_MODES[mode], INNER_BLOCK=meta["BLOCK_SIZE"], num_warps=meta["num_warps"])
    return out


def scatter_reduce_wrapper(input, dim: int, index,
                           src, reduce: str,
                           include_self: bool = True) :
    """scatter_reduce: accumulate src into input along dim using reduce mode.
    Supported modes: sum, prod, mean, amax, amin (Triton atomics for 32-bit sum/amax/amin; prod, every integer but
    32-bit, and 16-bit float amax/amin by one owner per output cell, `scatter_by_owner`; mean divides sum by count in
    the accumulation dtype: float64 for float64, float32 for float32/float16/bfloat16, int64 floor division for
    integers and bool).

    include_self=False (aten): a position some index reaches is the reduction of the values scattered there alone;
    a position no index reaches keeps `input`'s value. The output starts as a copy of `input`; one scatter writes the
    mode's identity at the REACHED positions only (duplicates write the same value), then the reduction runs.
    A boolean is reduced as the whole numbers 0 and 1."""
    if reduce == "mean":
        _core.refuse_apart("scatter_reduce", input=input, index=index, src=src)
        if index.numel() == 0:
            return input.clone()
        orig_dt = input.nbx_dtype
        is_float = input.is_floating_point()
        if is_float:
            acc_dt = DType.float32 if orig_dt in (DType.float16, DType.bfloat16) else orig_dt
        else:
            acc_dt = DType.int64
        inp_acc = input if orig_dt == acc_dt else input.to(acc_dt)
        src_acc = src if src.nbx_dtype == acc_dt else src.to(acc_dt)
        sum_out = scatter_reduce_wrapper(inp_acc, dim, index, src_acc, "sum", include_self=include_self)
        ones_src = _nt.ones(tuple(index.shape), dtype=acc_dt, device=input.device)
        init_cnt = (_nt.ones(tuple(input.shape), dtype=acc_dt, device=input.device) if include_self
                    else _nt.zeros(tuple(input.shape), dtype=acc_dt, device=input.device))
        cnt = scatter_reduce_wrapper(init_cnt, dim, index, ones_src, "sum", include_self=True)
        from nbxtensor._impl.ops.index_wrappers import where_wrapper as _where
        has_cnt = _ew.gt(cnt, 0.0 if is_float else 0)
        safe_cnt = _where(has_cnt, cnt, _nt.ones(tuple(input.shape), dtype=acc_dt, device=input.device))
        if is_float:
            mean_acc = _ew.div(sum_out, safe_cnt)
        else:
            mean_acc = _ew.div(sum_out, safe_cnt, rounding_mode="floor")
        mean_out = mean_acc if orig_dt == acc_dt else mean_acc.to(orig_dt)
        return mean_out if include_self else _where(has_cnt, mean_out, input)
    if reduce not in _SCATTER_REDUCE_KERNELS and reduce != "prod":
        raise RuntimeError(f"[--triton] scatter_reduce mode '{reduce}' not implemented (sum, prod, mean, amax, amin are)")
    _core.refuse_apart("scatter_reduce", input=input, index=index, src=src)
    if input._dtype in (DType.bool_, DType.uint8, DType.int8, DType.int16):   # no atomic under 32 bits
        wide = scatter_reduce_wrapper(input.to(DType.int64), dim, index, src.to(DType.int64), reduce, include_self)
        return wide.to(input._dtype)
    input = input.contiguous()
    src = src.contiguous()
    index = index.contiguous()
    dim = dim % input.ndim

    out = input.clone()
    N = index.numel()
    if N == 0:
        return out
    refuse_an_empty_dimension(out, dim, index, SCATTER_REDUCE_OOB)
    region = reached_region(out, dim, index)
    if region is not None:
        region.copy_(scatter_reduce_wrapper(region, dim, index, src, reduce, include_self))
        return out
    src = walked_source(src, dim, index)

    out_outer, out_dim, out_inner = collapsed_strides(out, dim, index, "scatter_reduce")
    outer_size = 1
    for i in range(dim):
        outer_size *= index.shape[i]
    inner_size = 1
    for i in range(dim + 1, index.ndim):
        inner_size *= index.shape[i]
    dim_size = index.shape[dim]
    index_strides = collapsed_strides(index, dim, index, "scatter_reduce")
    tail = (out_outer, out_inner, outer_size, dim_size, inner_size,
            out.shape[dim], *fault_channel(SCATTER_REDUCE_OOB, out))

    set_device(out)
    if not include_self:
        identity = _nt.empty_like(index, dtype=out.nbx_dtype).fill_(_scatter_reduce_identity(reduce, out.nbx_dtype))
        scatter_kernel[_ew._1d_grid(N)](
            identity, index, out, N, out_dim,
            *collapsed_strides(identity, dim, index, "scatter_reduce", bounded_on_dim=True),
            *index_strides, *tail, **_ew_meta(N))
    if reduced_by_owner(reduce, out.nbx_dtype.name):    # no atomic for them on every device: one owner per cell
        return scatter_by_owner(out, dim, index, src, reduce, SCATTER_REDUCE_OOB)
    _SCATTER_REDUCE_KERNELS[reduce][_ew._1d_grid(N)](
        src, index, out, N, out_dim,
        *collapsed_strides(src, dim, index, "scatter_reduce", bounded_on_dim=True),
        *index_strides, *tail, **_ew_meta(N))
    return out
