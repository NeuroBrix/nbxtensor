"""Attention wrappers: softmax, scaled dot-product attention (math, chunked, flash, the matrix-unit flash), paged and split-KV decode. Cut out of wrappers.py by family (M2, 2026-10-29), unchanged; shared launch layer and run context stay in wrappers.py."""
from __future__ import annotations

import nbxtensor.tensor as _nt
import os
import triton
import nbxtensor._impl.ops._launch_seam  # noqa: F401  this module's launches go through nbxtensor's launcher
from nbxtensor.ops import launch_keys as _lk
from nbxtensor.tensor import Tensor
from nbxtensor.dtype.nbx_dtype import DType, dtype_size
from nbxtensor.memory.allocator import DeviceAllocator
from nbxtensor.backend.launch_grid import axis_slices
from nbxtensor.backend.runtime import set_device
from nbxtensor.shape import MAX_NDIM as _NBX_MAX_NDIM, broadcast_shapes, max_linear_offset
from nbxtensor.dtype.itemsize import canonical_name
from nbxtensor.dtype.promotion import binary_result, float_math_input
from nbxtensor.dtype.nbx_dtype import parse_dtype
from nbxtensor.errors import OutOfDeviceMemory
from nbxtensor.backend.capabilities import fa_min_tile as _fa_min_tile
from nbxtensor.backend.capabilities import reduce_tile_max as _reduce_tile_max
from nbxtensor.backend.faults import device_fault_buffer, device_fault_code_cached, fault_channel
from nbxtensor.tensor import _upload_int64_array as _nbx_upload_int64, _saturating_cast as _nbx_saturating_cast
from nbxtensor._impl.ops._configs import sdpa_block_ceiling as _sdpa_block_ceiling
from nbxtensor._impl.ops._configs import sdpa_launch_meta as _sdpa_launch_meta
from nbxtensor._impl.ops.matrix_units import matrix_unit as _matrix_unit
from nbxtensor._impl.ops._configs import matrix_unit_mm_tile as _matrix_unit_mm_tile
from nbxtensor._impl.ops._configs import flash_tile_within_bound as _flash_tile_within_bound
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
from nbxtensor._impl.ops import index_wrappers as _idx
from nbxtensor._impl.ops import linalg_wrappers as _la
from nbxtensor._impl.ops import wrappers as _core
import logging
from nbxtensor.backend.runtime import gpu_backend as _gpu_backend
_log = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Helper
# ---------------------------------------------------------------------------

_TL_DTYPE = {DType.float16: triton.language.float16, DType.bfloat16: triton.language.bfloat16,
             DType.float32: triton.language.float32, DType.float64: triton.language.float64}


# ===========================================================================
# SOFTMAX WRAPPER
# ===========================================================================

# Above this feat size the single-tile kernel's next_power_of_2(feat) tile
# spills to CUDA local memory, whose pool the driver allocates DEVICE-WIDE
# at launch (frame × max resident threads - ~2 GiB measured at vocab
# 151936 on V100, D9 2026-07-27). Rows larger than the cap route to the
# bounded-tile looped kernel; rows at or under it keep the proven
# single-tile kernel byte-for-byte. Same capped-tile idiom as
# argmax_wrapper's TILE_N = min(next_power_of_2(N), 4096) (FlagGems).
_SOFTMAX_MAX_FUSED_FEAT = _lk.SOFTMAX_FUSED_MAX_FEAT     # one value with the census (launch_keys)
def _launch_looped_softmax(x_2d, output_2d, batch_dim, feat_dim, log: bool, safe: bool = False):
    """Launch the bounded-tile online softmax - one program per row; its tile and warps the certified configuration
    of this key (chantier 1), the key the derived census forms (`launch_keys.softmax_launches`)."""
    softmax_forward_looped_kernel[(batch_dim,)](
        x_2d, output_2d,
        feat_dim, _lk.bucket_of(_lk.SOFTMAX_ROWS, batch_dim), _lk.softmax_feat_bucket(feat_dim),
        x_2d.stride(0), x_2d.stride(1),
        output_2d.stride(0), output_2d.stride(1),
        log=log, safe=safe,
    )


def aten_softmax_wrapper(x, dim: int = -1, dtype=None):
    """aten::softmax: the input is cast to `dtype` first when one is asked. The third argument
    of `aten::_softmax` (`softmax`) is another: each operation's list is read at its own positions."""
    dtype = _core._reduction_dtype("softmax", dtype)
    return softmax(x if dtype is None or x.nbx_dtype == dtype else x.to(dtype), dim)


def aten_safe_softmax_wrapper(x, dim: int = -1, dtype=None):
    """aten::_safe_softmax: `aten::softmax`, but a row whose entries are all -inf gives 0 where softmax gives NaN."""
    dtype = _core._reduction_dtype("softmax", dtype)
    return softmax(x if dtype is None or x.nbx_dtype == dtype else x.to(dtype), dim, safe=True)


def softmax(x, dim: int = -1, half_to_float: bool = False, *, safe: bool = False) :
    """aten::_softmax over the given dimension; `half_to_float` casts a half input to float32 first. `safe`: a row
    whose entries are all -inf gives 0, not NaN (`aten::_safe_softmax`)."""
    if x.ndim == 0:
        if dim not in (-1, 0):
            raise IndexError(f"softmax: dim {dim} of a tensor of 0 dimensions")
        if not x.is_floating_point():
            raise NotImplementedError(f"softmax: not implemented for {x.nbx_dtype.name}")
        set_device(x)
        if half_to_float:
            x = x.to(DType.float32)
        one = _ew.add(_ew.sub(x, x), 1.0)
        return _idx.masked_fill(one, _ew.eq(x, -float("inf")), 0.0) if safe else one
    if not -x.ndim <= dim < x.ndim:
        raise IndexError(f"softmax: dim {dim} of a tensor of {x.ndim} dimensions")
    if not x.is_floating_point():
        raise NotImplementedError(f"softmax: not implemented for {x.nbx_dtype.name}")
    set_device(x)
    if half_to_float:
        x = x.to(DType.float32)
    dim = dim % x.ndim
    if x.numel() == 0:
        return _nt.empty_like(x)
    # Reshape to [batch, feat] where feat = softmax dim
    feat_dim = x.shape[dim]
    batch_dim = x.numel() // feat_dim

    # Move softmax dim to last, flatten (fast-path 2D last-dim contiguous)
    fast_2d = x.ndim == 2 and dim == 1 and x.is_contiguous()
    if fast_2d:
        x_2d = x
    else:
        x_perm = x.movedim(dim, -1).contiguous()
        x_2d = x_perm.view(batch_dim, feat_dim)
    output_2d = _nt.empty_like(x_2d)

    set_device(x_2d)
    if feat_dim > _SOFTMAX_MAX_FUSED_FEAT:
        _launch_looped_softmax(x_2d, output_2d, batch_dim, feat_dim, log=False, safe=safe)
    else:
        # rows per program and warps: the certified configuration of this key (workstream 1), the row's bucket from
        # the launcher's own `bucket_of` - the key the derived census forms (`launch_keys.softmax_launches`)
        grid = lambda META: (triton.cdiv(batch_dim, META['BLOCK_SIZE_BATCH']),)
        softmax_forward_kernel.run(
            x_2d, output_2d,
            batch_dim, feat_dim, _lk.bucket_of(_lk.SOFTMAX_ROWS, batch_dim), _lk.softmax_feat_bucket(feat_dim),
            x_2d.stride(0), x_2d.stride(1),
            output_2d.stride(0), output_2d.stride(1),
            grid=grid,
            log=False, safe=safe,
        )
    return output_2d if fast_2d else output_2d.view_as(x_perm).movedim(-1, dim)


def aten_log_softmax_wrapper(x, dim: int = -1, dtype=None):
    """aten::log_softmax: the input is cast to `dtype` first when one is asked."""
    dtype = _core._reduction_dtype("log_softmax", dtype)
    return log_softmax(x if dtype is None or x.nbx_dtype == dtype else x.to(dtype), dim)


def log_softmax(x, dim: int = -1, half_to_float: bool = False) :
    """aten::_log_softmax over the given dimension; `half_to_float` casts a half input to float32 first."""
    if x.ndim == 0:
        if dim not in (-1, 0):
            raise IndexError(f"log_softmax: dim {dim} of a tensor of 0 dimensions")
        if not x.is_floating_point():
            raise NotImplementedError(f"log_softmax: not implemented for {x.nbx_dtype.name}")
        set_device(x)
        if half_to_float:
            x = x.to(DType.float32)
        return _ew.sub(x, x)
    if not -x.ndim <= dim < x.ndim:
        raise IndexError(f"log_softmax: dim {dim} of a tensor of {x.ndim} dimensions")
    if not x.is_floating_point():
        raise NotImplementedError(f"log_softmax: not implemented for {x.nbx_dtype.name}")
    set_device(x)
    if half_to_float:
        x = x.to(DType.float32)
    dim = dim % x.ndim
    if x.numel() == 0:
        return _nt.empty_like(x)
    feat_dim = x.shape[dim]
    batch_dim = x.numel() // feat_dim

    fast_2d = x.ndim == 2 and dim == 1 and x.is_contiguous()
    if fast_2d:
        x_2d = x
    else:
        x_perm = x.movedim(dim, -1).contiguous()
        x_2d = x_perm.view(batch_dim, feat_dim)
    output_2d = _nt.empty_like(x_2d)

    set_device(x_2d)
    if feat_dim > _SOFTMAX_MAX_FUSED_FEAT:
        _launch_looped_softmax(x_2d, output_2d, batch_dim, feat_dim, log=True)
    else:
        # rows per program and warps: the certified configuration of this key (workstream 1), the row's bucket from
        # the launcher's own `bucket_of` - the key the derived census forms (`launch_keys.softmax_launches`)
        grid = lambda META: (triton.cdiv(batch_dim, META['BLOCK_SIZE_BATCH']),)
        softmax_forward_kernel[grid](
            x_2d, output_2d,
            batch_dim, feat_dim, _lk.bucket_of(_lk.SOFTMAX_ROWS, batch_dim), _lk.softmax_feat_bucket(feat_dim),
            x_2d.stride(0), x_2d.stride(1),
            output_2d.stride(0), output_2d.stride(1),
            log=True,
        )
    return output_2d if fast_2d else output_2d.view_as(x_perm).movedim(-1, dim)


def _sdpa_math_scores_budget_bytes() -> int:
    """Pre-Ampere scores-tensor budget for routing SDPA to the
    deterministic `_math_attention` path (P-TRITON-MOE-DETERMINISM-
    RESIDUAL, option B). Data-driven from
    config/vendors/<vendor>/<arch>.yml `memory.sdpa_math_max_scores_bytes`
    (R10/R23 - no hardcoded hardware param, no driver query in the hot
    path; the value is read from the YAML keyed by the detected
    profile). Returns 0 (→ pow2 head_dim never routes on size, i.e.
    flash unchanged) when the profile or the key is unavailable, so an
    unconfigured arch never silently changes the attention path."""
    prof = _core.get_hardware_profile()
    devices = getattr(prof, "devices", None) if prof is not None else None
    if not devices:
        return 0
    try:
        from nbxtensor.backend.device_files import describe as get_vendor_config   # the device, both halves
        # the DEVICE brand - NOT PrismProfile.vendor (that is the
        # machine maker, e.g. "dell", and would mis-resolve the path
        # config/vendors/<vendor>/<arch>.yml).
        _brand = devices[0].brand
        _vendor = getattr(_brand, "value", _brand)
        cfg = get_vendor_config(_vendor, devices[0].architecture)
        return int(cfg.get("memory", {}).get(
            "sdpa_math_max_scores_bytes", 0))
    except Exception:
        return 0


def _sdpa_math_scores_device_fraction() -> float:
    """Optional per-DEVICE cap on the math-route scores budget, as a
    fraction of the EXECUTING device's memory. Data-driven from
    config/vendors/<vendor>/<arch>.yml
    `memory.sdpa_math_scores_device_fraction` (R23 - the 2026-08-31
    xlong-prefill OOM proved the per-arch byte budget alone is wrong on
    heterogeneous rigs: 2 GiB of scores fit a 32 GB card's headroom but
    not a 16 GB card's). 0.0 (absent key) = no device cap, prior
    behaviour byte-unchanged."""
    prof = _core.get_hardware_profile()
    devices = getattr(prof, "devices", None) if prof is not None else None
    if not devices:
        return 0.0
    try:
        from nbxtensor.backend.device_files import describe as get_vendor_config   # the device, both halves
        _brand = devices[0].brand
        _vendor = getattr(_brand, "value", _brand)
        cfg = get_vendor_config(_vendor, devices[0].architecture)
        return float(cfg.get("memory", {}).get(
            "sdpa_math_scores_device_fraction", 0.0))
    except Exception:
        return 0.0


def _sdpa_math_scores_budget_bytes_for(device_idx) -> int:
    """Scores budget for the device that will execute this SDPA:
    min(per-arch yml byte budget, device_fraction x THIS device's
    memory_mb from the Prism profile - a static profile read, never a
    driver query in the hot path). Absence (no fraction key, no
    profile, unknown index) is handled by EXPLICIT conditions and
    returns the plain per-arch budget; there is no broad except - a
    real profile-read failure must surface, not silently restore the
    16G OOM this cap exists to prevent."""
    base = _sdpa_math_scores_budget_bytes()
    if not base:
        return 0
    frac = _sdpa_math_scores_device_fraction()
    if not frac or device_idx is None:
        return base
    prof = _core.get_hardware_profile()
    devices = getattr(prof, "devices", None) if prof is not None else None
    if not devices:
        return base
    dev = next((d for d in devices
                if getattr(d, "index", None) == int(device_idx)), None)
    if dev is None:
        return base
    return _ts.sdpa_math_scores_budget(base, frac, dev.memory_mb)


def _sdpa_math_min_chunk_rows() -> int:
    """Row alignment AND floor of the chunked deterministic math prefill,
    from config/vendors/<vendor>/<arch>.yml `memory.sdpa_math_min_chunk_rows`
    (the kernel's row block); 0 (absent key / no profile) = the chunked
    route never fires, like `sdpa_math_max_chunks` (R23)."""
    try:
        return int(_core._arch_memory_param("sdpa_math_min_chunk_rows", 0))
    except Exception:
        return 0


def _sdpa_math_max_chunks() -> int:
    """Chunk-count ceiling for the CHUNKED deterministic math prefill
    (P-NONDET-LONG-ROW fix). Data-driven from
    config/vendors/<vendor>/<arch>.yml `memory.sdpa_math_max_chunks`;
    0 (absent key / no profile) = the chunked route never fires, so an
    unconfigured arch keeps its attention path byte-unchanged (R23).
    The ceiling is the determinism tax bound: LLM-class prefills chunk
    a handful of times under the 2 GiB scores budget (4k ctx → 2,
    16k → 16); video-scale prefills would chunk 30-500+ times at a
    prohibitive cost and stay on their existing path, REGISTERED as
    the residual non-deterministic class on this hardware."""
    try:
        return int(_core._arch_memory_param("sdpa_math_max_chunks", 0))
    except Exception:
        return 0


def flash_route_heads(tq: int, tk: int, hd: int, q: str, k: str, v: str) -> int:
    """The fewest heads (a power of two, at batch 1) with which the attention wrapper's own route
    (`launch_keys.sdpa_route` at this device's scores budget) takes the flash for these lengths, head dim and dtype
    names: below the budget the attention takes the math route and never reaches the flash, so a flash autotune key
    (which holds the lengths and the head dim, not the heads) is formed only from this many heads up."""
    nbx = {"fp16": DType.float16, "bf16": DType.bfloat16, "fp32": DType.float32}
    budget = _sdpa_math_scores_budget_bytes_for(None)
    rows, chunks = _sdpa_math_min_chunk_rows(), _sdpa_math_max_chunks()
    unit = _lk.unit_flash_takes(hd, nbx[q], nbx[k], nbx[v])
    h = 1
    while _lk.sdpa_route(1, h, tq, tk, hd, hd, budget, rows, chunks, unit_flash=unit)[0] != "flash":
        h *= 2
        if h > (1 << 16):
            raise ValueError(f"no head count takes the flash route at ({tq}, {tk}, {hd}) - a census defect")
    return h


def _validate_attn_mask_dtype(dt: DType) -> None:
    """Refuse any attention mask dtype that is neither bool nor floating-point, matching torch."""
    if dt != DType.bool_ and dt not in (DType.float16, DType.bfloat16, DType.float32, DType.float64):
        raise ValueError(
            f"scaled_dot_product_attention: attn_mask must be bool or floating-point, got {dt}"
        )


def _entries_held(shape, strides) -> int:
    """The entries a view holds: a broadcast (stride-0) axis holds one."""
    held = 1
    for size, stride in zip(shape, strides):
        if not (int(size) > 1 and int(stride) == 0):
            held *= int(size)
    return held


def _compact_mask(attn_mask):
    """`attn_mask` with every broadcast (stride-0) axis narrowed to its one entry: the entries it really holds."""
    for axis, (size, stride) in enumerate(zip(tuple(attn_mask.shape), attn_mask.stride())):
        if size > 1 and stride == 0:
            attn_mask = attn_mask.narrow(axis, 0, 1)
    return attn_mask


def _mask_has_rows(attn_mask) -> bool:
    """The mask holds an entry per query row (its axis -2 is neither one entry nor broadcast)."""
    return attn_mask.ndim > 1 and int(attn_mask.shape[-2]) > 1 and attn_mask.stride(-2) != 0


def _prepare_attn_mask(attn_mask, bias_dtype: DType):
    """Validate and convert an attention mask to an additive bias, on its compact unexpanded shape: one buffer, the
    bias itself.

    - None -> None.
    - Floating-point tensor -> returned unchanged (zero copy, bit-identical).
    - Boolean tensor (True = attend, False = hide, matching torch) -> additive 0.0 / -inf bias in `bias_dtype`;
      every stride-0 broadcast axis stays stride-0 so a video key-padding mask is never materialized full-size.
    - Any other dtype (integers, complex) -> refused by its dtype (ValueError).
    """
    if attn_mask is None:
        return None
    if attn_mask.is_floating_point():
        return attn_mask
    _validate_attn_mask_dtype(attn_mask.nbx_dtype)
    orig_shape = tuple(attn_mask.shape)
    compact = _compact_mask(attn_mask)
    if compact.numel() == 0:
        bias = _nt.zeros(tuple(compact.shape), dtype=bias_dtype, device=compact.device)
    else:
        bias = _idx.where_wrapper(compact, _core._one_entry(0.0, compact, bias_dtype),
                                  _core._one_entry(float("-inf"), compact, bias_dtype))
    return bias if tuple(compact.shape) == orig_shape else bias.expand(*orig_shape)


_FLASH_TILE_ROWS = 128      # the tallest query tile of the flash kernels: a slice of whole tiles keeps each row's tile


def _bias_slice_rows(shape, strides, bias_dtype: DType, budget_bytes: int) -> int:
    """Query rows a flash launch takes when its boolean [B, H, Tq, Tk] mask is converted by slices, 0 when it is
    converted whole. Sliced where the mask has a row per query and its bias passes the bytes the math route may hold in
    scores (`tiling_sizes.sdpa_scores_bound` of the device's budget); two slices' biases live at once (the next is made
    while the last one is still bound), so each takes half of them. The wrapper cuts with it, `flash_attention_cost`
    prices with it."""
    Tq = int(shape[2])
    if Tq <= 1 or int(strides[2]) == 0:
        return 0
    row_bytes = _entries_held(shape, strides) // Tq * dtype_size(bias_dtype)
    bound = _ts.sdpa_scores_bound(budget_bytes, False)
    if Tq * row_bytes <= bound:
        return 0
    return max(bound // 2 // row_bytes // _FLASH_TILE_ROWS, 1) * _FLASH_TILE_ROWS


def _flash_bias_rows(attn_mask, bias_dtype: DType, device_idx) -> int:
    """`_bias_slice_rows` of a mask on the device that runs it."""
    return _bias_slice_rows(tuple(attn_mask.shape), attn_mask.stride(), bias_dtype,
                            _sdpa_math_scores_budget_bytes_for(device_idx))


def _flash_slices(rows: int, q, bias, *outputs):
    """(query rows, q, bias, *outputs) of each flash launch over the query axis: the tensors themselves when `rows` is
    0, else slices of `rows` queries, the boolean `bias` converted for the slice alone. Every slice launches under the
    whole call's key (its setting) and holds whole tiles, so each row is computed as in one launch."""
    Tq = int(q.shape[2])
    if not rows:
        yield (Tq, q, bias, *outputs)
        return
    for start in range(0, Tq, rows):
        n = min(rows, Tq - start)
        part = _prepare_attn_mask(bias.narrow(2, start, n), q.nbx_dtype)
        yield (n, q.narrow(2, start, n), part if part.stride(-1) == 1 else part.contiguous(),
               *(t.narrow(2, start, n) for t in outputs))


def _math_attention(q, k, v, attn_mask=None, is_causal=False, scale=None, return_lse=False, contract_half=False):
    """Math-decomposed attention - deterministic for any head_dim.

    Used for non-power-of-2 head_dim (PixArt 72, Sana 112) where the
    flash kernel's masked-load path is non-deterministic on Volta SIMT,
    and for asymmetric head_dim attention (MLA class - DeepSeek-V2
    qk_head_dim 192 / v_head_dim 128), which the flash kernel cannot
    express (single BLOCK_HEADDIM constexpr, q-shaped output).

    Shapes: q [B, H, T_q, D], k [B, H_k, T_k, D], v [B, H_k, T_k, D_v]
    (D_v may differ from D). Returns [B, H, T_q, D_v].

    `contract_half`: the store width the caller decided for the attention's output, given to the p.v product (the
    product that IS the output); the raw scores are an intermediate no graph op names, never stored fp16.

    Algorithm:
        scores = Q @ K^T * scale       (bmm)
        scores = scores + mask         (additive bias when needed)
        p = softmax(scores, dim=-1)    (per-row softmax)
        out = p @ V                    (bmm)

    GQA: when nheads != nheads_k, K and V are repeated to match Q heads
    via expand+reshape (zero-copy view). Same pattern flash uses
    internally via GQA_GROUPS, but materialized here since math path
    has no constexpr GQA hook.
    """
    import math as _math
    B, H, T_q, D = q.shape
    H_k = k.shape[1]
    T_k = k.shape[2]
    # Value head_dim is carried INDEPENDENTLY of q/k head_dim. MLA-class
    # attention (DeepSeek-V2: qk_head_dim 192 = 128 nope + 64 rope,
    # v_head_dim 128) is asymmetric - reusing q's D for the v reshape
    # built a numel-mismatched view (Tensor.view re-strides without
    # numel validation → silent out-of-bounds read) and returned a
    # q-shaped [B, H, T_q, 192] output that the baked downstream views
    # re-inferred into heads*192 = 3072 columns → aten.mm
    # "Incompatible dimensions: 3072 vs 2048"
    # (DeepSeek-Coder-V2-Lite aten.mm::3, P-TRITON-MLA).
    D_v = v.shape[3]
    # q @ k^T requires matching q/k head dims. Since Tensor.view /
    # reshape never validate numel, a mismatch here would be a SILENT
    # out-of-bounds read - fail loudly instead.
    assert k.shape[3] == D, (
        f"math attention: q head_dim {D} != k head_dim {k.shape[3]}")

    if attn_mask is not None:
        attn_mask = _prepare_attn_mask(attn_mask, q.nbx_dtype)

    if scale is None:
        scale = 1.0 / _math.sqrt(D)

    # GQA WITHOUT BROADCASTING K/V.
    #
    # The old form expanded K and V up to Q's head count and
    # materialised the result - the whole KV cache, per layer, per
    # token. Measured at a 4,164-token context that was 34 MB per call,
    # 4.9 GB per decode step for K and the same again for V, and it is
    # the dominant term in our context scaling: `strided_copy` fitted at
    # 11.9 us per context token against `baddbmm`'s 3.8.
    #
    # The algebra never needed it. Q's heads can be grouped INSIDE each
    # KV head instead: with H = H_k * groups the flat order of
    # [B, H, T_q, D] is already b, h_k, g, t, d, so viewing it as
    # [B*H_k, groups*T_q, D] is a pure view, and batched against
    # [B*H_k, T_k, D] it computes exactly the same dot products.
    #
    # For plain MHA groups == 1, BH == B*H and M == T_q, so every
    # expression below is literally the previous one - MHA is unchanged
    # by construction, not by luck.
    groups = H // H_k
    assert H_k * groups == H, f"GQA: H={H} not a multiple of H_k={H_k}"
    BH = B * H_k
    M = groups * T_q

    def _mask_to_grouped(m2d):
        """[T_q, T_k] -> [BH, M, T_k], row (g, t) taking mask row t."""
        if groups == 1:
            return m2d.unsqueeze(0).expand(BH, M, T_k)
        return (m2d.unsqueeze(0).expand(groups, T_q, T_k)
                .reshape(M, T_k).unsqueeze(0).expand(BH, M, T_k))

    # Reshape to 3D for bmm
    q_3d = q.reshape(BH, M, D)
    # Q @ K^T without materialising K^T.
    #
    # This used to be `k.transpose(-2,-1).contiguous().reshape(...)`,
    # which copied the whole K tile on every layer of every decode step
    # to serve a single-token query - on the canonical 30B row, 48 x
    # [32, 256, 128] per token. `baddbmm_kernel` takes B's strides and
    # can walk the transposed view directly. Measured on that exact
    # shape: BIT-IDENTICAL result, 0.519 ms -> 0.122 ms (x4.26), which
    # over 48 layers is ~19 ms per token.
    #
    # Order matters: reshape FIRST on the contiguous k (merging B and H,
    # a pure view), THEN transpose. Transposing first and reshaping
    # after would send `reshape` through its own materialisation and put
    # the copy straight back.
    # merge_dims keeps the (B, H) merge a PURE VIEW even when K/V are
    # the bucketed cache's prefix-slice views (non-contiguous in the T
    # dim - a plain reshape materialised them here, copying the whole
    # padded K and V per layer per decode step; copies-at-source census
    # 2026-08-23). Both bmms below walk B's strides.
    k_3d_t = k.merge_dims(0, 1).transpose(-2, -1)
    v_3d = v.merge_dims(0, 1)

    # scores = q @ k^T, unscaled, never stored fp16 (`keep_range`: fp32 from fp16 operands, bf16 kept):
    # the scores are an intermediate of this composite that no graph op names, so the engine's census never
    # measured them and the fp16 precision contract does not speak for them (the reference computes them inside
    # its fused attention, never stored half). Under the contract they were stored fp16 before the scale: a model
    # with a small attention scale (larger raw dot products) lost its prompt (Granite 3.1, Volta, 2026-12-21). On
    # hardware with native bf16 they were stored fp16 whatever the contract: q and k near 32 over 72 columns give
    # 73 700, past fp16's 65504, so infinity, a NaN softmax scrubbed to 0 below, and a null output without an error.
    scores = _la.bmm(q_3d, k_3d_t, allow_strided_b=True, contract_half=False, keep_range=True)  # [BH, M, T_k]
    scores = _ew.mul(scores, float(scale))

    # Causal/explicit mask handling - additive bias on scores.
    # Built via existing tril-based path; skipped for non-causal no-mask.
    if is_causal and attn_mask is None:
        device_idx = q._device_idx if hasattr(q, '_device_idx') else 0
        bias = _ew._get_causal_bias(device_idx, T_q, T_k, scores.nbx_dtype)
        # bias [T_q, T_k] -> [BH, M, T_k], grouped like the scores
        scores = _ew.add(scores, _mask_to_grouped(bias))
    elif attn_mask is not None:
        # attn_mask may be [T_q, T_k], [B, T_q, T_k], or [B, H, T_q, T_k].
        if attn_mask.ndim == 2:
            mask_3d = _mask_to_grouped(attn_mask)
        elif attn_mask.ndim == 3:
            if attn_mask.shape[0] == 1 and B > 1:
                attn_mask = attn_mask.expand(B, T_q, T_k)
            mask_3d = (attn_mask.unsqueeze(1).unsqueeze(1)
                       .expand(B, H_k, groups, T_q, T_k).reshape(BH, M, T_k))
        elif attn_mask.ndim == 4:
            mask_3d = (attn_mask.expand(B, H, T_q, T_k)
                       .reshape(B, H_k, groups, T_q, T_k).reshape(BH, M, T_k))
        else:
            raise RuntimeError(f"unsupported attn_mask.ndim={attn_mask.ndim}")
        if mask_3d.nbx_dtype != scores.nbx_dtype:
            mask_3d = mask_3d.to(scores.nbx_dtype)
        scores = _ew.add(scores, mask_3d.contiguous())
        del mask_3d, attn_mask           # a bias converted here dies with the sum

    # softmax along K dim - kernel handles fp16/fp32 internally,
    # returns same dtype as input (the scores' width above).
    lse = _scores_lse(scores) if return_lse else None   # [BH, M] = [B, H, T_q] in q's head order, before they die
    p = softmax(scores, dim=-1)
    # Fully-masked-row guard - parity with PyTorch's fused SDPA backends
    # (memory-efficient / flash), which NeuroBrix compiled mode uses as the
    # numerical oracle. A query row whose every key is masked (additive bias
    # = -inf on ALL keys - e.g. the Open-Sora HunyuanVAE mid-block attention
    # passes an all-(-inf) bias) makes softmax(all -inf) = NaN in this
    # plain-softmax math path, whereas the efficient backend emits 0 for such
    # a row. Scrub NaN -> 0 so triton math attention matches compiled and the
    # NaN does not blacken the whole VAE. The scores have fp32's range on
    # every hardware (fp32, or bf16 from bf16 operands) and the softmax of any
    # finite row is finite, so from finite operands a NaN can
    # ONLY originate from a fully-masked row, so this is inert - bit-identical
    # - for every attention that has no fully-masked row. Mirror of the flash
    # kernel's fully-masked-row guard in kernels/ops/flash_attention.py (the
    # two SDPA paths, math and flash, stay symmetric under R30).
    # The scores die at the softmax and the probabilities are cleaned in place: at most two [B*H, Tq, Tk] buffers
    # live where four did (the scaled scores, the probabilities and their cleaned copy, all held to the function's
    # end) - Wan2.2-I2V-A14B's cross-attention asked a third 731 MB block beside 1.3 GB of them on a V100-16GB
    # (2026-10-28). Same kernels, same values.
    del scores
    p = _ew.nan_to_num_wrapper(p, nan=0.0, inplace=True)
    # The weights meet V at `attention_weights_dtype`: V's own dtype, or fp32 where the device declares it (the kernel
    # widens V, so the output is rounded once).
    p_dtype = _lk.attention_weights_dtype(p.nbx_dtype, v_3d.nbx_dtype)
    if p.nbx_dtype != p_dtype:
        p = p.to(p_dtype)

    # out = p @ v: this product IS the attention's output, the value the
    # census observed, so it takes the caller's store width. Strided B: v_3d
    # may be the merged bucketed-cache view (row pitch = buffer capacity).
    out_3d = _la.bmm(p, v_3d, allow_strided_b=True, contract_half=contract_half,
                     wide_a=p_dtype != v_3d.nbx_dtype)  # [BH, M, D_v]
    del p
    if out_3d.nbx_dtype != q.nbx_dtype:
        out_3d = out_3d.to(q.nbx_dtype)

    out = out_3d.reshape(B, H, T_q, D_v)
    return (out, lse.reshape(B, H, T_q)) if return_lse else out


def _lse_rows(lse):
    """A flash kernel's stored log-sum-exp rows [B, H, T_q] made contiguous, a fully masked row's NaN read as -inf."""
    return _ew.nan_to_num_wrapper(lse.contiguous(), nan=float("-inf"), posinf=float("inf"), neginf=float("-inf"))


def _scores_lse(scores):
    """The natural-log log-sum-exp of each row of the scores [N, M, T_k] (scaled, masked) -> [N, M] float32: m + log sum
    exp(s - m), a fully masked row (every key -inf) giving -inf (neutral in a log-sum-exp merge). Read in float32
    whatever the scores' dtype (bf16 from bf16 operands on a device whose bmm keeps it)."""
    from nbxtensor._impl.ops import reduction_wrappers as _rw
    if scores.nbx_dtype != DType.float32:
        scores = scores.to(DType.float32)
    m = _rw.amax_wrapper(scores, dim=-1, keepdim=True)
    m0 = _ew.nan_to_num_wrapper(m, nan=0.0, posinf=0.0, neginf=0.0)       # a fully masked row: its max -inf -> 0
    z = _rw.sum_wrapper(_ew.exp(_ew.sub(scores, m0)), dim=-1)              # 0 for that row: log 0 = -inf
    return _ew.add(_ew.log_wrapper(z), m0.reshape(tuple(m0.shape[:-1])))


def _math_attention_chunked(q, k, v, attn_mask, is_causal, scale,
                            chunk_rows, return_lse=False, contract_half=False):
    """Deterministic math attention for scores tensors OVER the budget -
    the P-NONDET-LONG-ROW fix (2026-08-23).

    The long-context prefill routed to the flash kernel (its full fp32
    scores exceed `sdpa_math_max_scores_bytes`), and on Volta the flash
    kernel's masked-load specialisation - which the exact D>=128 pad-
    by-one detour lands in - is NON-DETERMINISTIC (kernel-level: 3
    distinct outputs in 5 identical calls at the 4,164-token prefill
    shape; end-to-end: the first replayed-step logits differed across
    every pair of runs, and greedy near-ties downstream made the row's
    output bimodal). Forcing math made 4/4 runs byte-identical at
    every step.

    This runs the SAME `_math_attention` (deterministic by
    construction) over query-row chunks, so no chunk's scores tensor
    exceeds the budget. Causality is preserved exactly: the full
    causal bias is built once and each chunk receives its row slice as
    an explicit additive mask - the same values `_math_attention`
    would have added row-by-row unchunked.
    """
    B, H, T_q, _D = q.shape
    T_k = k.shape[2]
    D_v = v.shape[3]
    device_idx = q._device_idx if hasattr(q, '_device_idx') else 0
    out = _nt.empty((B, H, T_q, D_v), dtype=q.nbx_dtype,
                          device=f"{_gpu_backend()}:{device_idx}")
    lse = _nt.empty((B, H, T_q), dtype=DType.float32, device=f"{_gpu_backend()}:{device_idx}") if return_lse else None
    if attn_mask is not None and not _mask_has_rows(attn_mask):
        attn_mask = _prepare_attn_mask(attn_mask, q.nbx_dtype)      # one conversion serves every chunk
    bias_full = None
    if is_causal and attn_mask is None:
        bias_full = _ew._get_causal_bias(device_idx, T_q, T_k,
                                     DType.float32)
    # ZERO FALLBACK: `chunk_rows` is the TilingEngine's size
    # (`tiling_sizes.sdpa_chunk_rows`), fixed BEFORE the launch. An allocation
    # the driver refuses is an error naming the key (op, shape, rows, bytes
    # asked) and is re-raised - never a smaller retry, which would run a chunk
    # count the plan and the launch key never saw.
    q0 = 0
    while q0 < T_q:
        c = min(chunk_rows, T_q - q0)
        q_c = q[:, :, q0:q0 + c, :].contiguous()
        if bias_full is not None:
            mask_c = bias_full[q0:q0 + c, :]
        elif attn_mask is None:
            mask_c = None
        elif attn_mask.ndim == 2:
            mask_c = attn_mask[q0:q0 + c, :]
        elif attn_mask.ndim == 3:
            mask_c = (attn_mask if attn_mask.shape[1] == 1
                      else attn_mask[:, q0:q0 + c, :])
        else:
            mask_c = (attn_mask if attn_mask.shape[2] == 1
                      else attn_mask[:, :, q0:q0 + c, :])
        try:
            o = _math_attention(q_c, k, v, attn_mask=mask_c,
                                is_causal=False, scale=scale, return_lse=return_lse, contract_half=contract_half)
        except OutOfDeviceMemory as _oom:
            _asked = _ts.sdpa_scores_bytes(B, H, c, T_k)
            raise OutOfDeviceMemory(
                f"chunked SDPA: q [{B}, {H}, {T_q}, {_D}] k/v [{B}, {k.shape[1]}, {T_k}, {D_v}], "
                f"{chunk_rows} rows a chunk (tiling_sizes.sdpa_chunk_rows), chunk at row {q0}: "
                f"{_asked} bytes of fp32 scores asked on cuda:{device_idx}, refused by the "
                f"allocator ({_oom}). The row count is the plan's; it is not retried smaller.",
                requested=_oom.requested, device_idx=_oom.device_idx, live=_oom.live,
                pool_cached=_oom.pool_cached, pool_blocks=_oom.pool_blocks,
                driver_free=_oom.driver_free, driver_total=_oom.driver_total) from _oom
        if return_lse:                   # the chunk's rows over EVERY key: its log-sum-exp is the rows' own
            o, lse_c = o
            lse[:, :, q0:q0 + c] = lse_c
        out[:, :, q0:q0 + c, :] = o
        q0 += c
    return (out, lse) if return_lse else out


def paged_kv_append(new, pool, slot_mapping):
    """Write new positions into a layer's paged pool (state engine step 2, ops/paged_decode_attn.py).

    new [N_tok, H_kv, D] (any float dtype, last dim contiguous) · pool [num_pages, H_kv, page_tokens, D] · slot_mapping
    [N_tok] int32 (core/state/pages.PageTable.slots: page * page_tokens + position in page). Cast to the pool's dtype on
    store. Returns the pool."""
    from nbxtensor._impl.ops.paged_decode_attn import paged_kv_append_kernel
    n_tok, h_kv, d = (int(x) for x in new.shape)
    if tuple(pool.shape[1:2]) != (h_kv,) or int(pool.shape[3]) != d:
        raise ValueError(f"paged_kv_append: new {list(new.shape)} does not fit the pool {list(pool.shape)}")
    if slot_mapping.nbx_dtype != DType.int32 or int(slot_mapping.numel()) != n_tok:
        raise ValueError(f"paged_kv_append: slot_mapping must be int32 [{n_tok}], got {slot_mapping.nbx_dtype} "
                         f"{list(slot_mapping.shape)}")
    if new.stride(2) != 1 or pool.stride(3) != 1:
        raise ValueError("paged_kv_append: the head dim must be contiguous in the new positions and in the pool")
    if n_tok == 0:
        return pool
    set_device(pool)
    paged_kv_append_kernel[(n_tok, h_kv)](
        new, pool, slot_mapping, int(pool.shape[2]),
        new.stride(0), new.stride(1),
        pool.stride(0), pool.stride(1), pool.stride(2),
        BLOCK_D=max(triton.next_power_of_2(d), _fa_min_tile()), D=d,
        num_warps=1)
    return pool


def paged_kv_append_step(k_new, v_new, k_pool, v_pool, block_table, lens, advance_lens: bool = False):
    """Append one decode position per sequence into paged K/V pools using device lengths.

    k_new [B, H_kv, D_k], v_new [B, H_kv, D_v], pools [num_pages, H_kv, page_tokens, D],
    block_table [B, max_pages] int32, lens [B] int32.
    When `advance_lens=True`, writes all KV heads per sequence in a single program (`grid=(B, 1)`)
    and advances `lens[b] += 1` race-free without launching `paged_lens_advance_kernel`."""
    from nbxtensor._impl.ops.paged_decode_attn import paged_kv_append_step_kernel
    batch, h_kv, d_k = (int(x) for x in k_new.shape)
    d_v = int(v_new.shape[2])
    page_tokens = int(k_pool.shape[2])
    if (int(v_new.shape[0]), int(v_new.shape[1])) != (batch, h_kv):
        raise ValueError(f"paged_kv_append_step: k_new {list(k_new.shape)} vs v_new {list(v_new.shape)}")
    if k_new.stride(2) != 1 or v_new.stride(2) != 1 or k_pool.stride(3) != 1 or v_pool.stride(3) != 1:
        raise ValueError("paged_kv_append_step: head dim must be contiguous")
    set_device(k_pool)
    grid = (batch, 1) if advance_lens else (batch, h_kv)
    paged_kv_append_step_kernel[grid](
        k_new, v_new, k_pool, v_pool, block_table, lens, page_tokens,
        k_new.stride(0), k_new.stride(1), v_new.stride(0), v_new.stride(1),
        k_pool.stride(0), k_pool.stride(1), k_pool.stride(2),
        v_pool.stride(0), v_pool.stride(1), v_pool.stride(2),
        block_table.stride(0),
        BLOCK_D=max(triton.next_power_of_2(max(d_k, d_v)), _fa_min_tile()),
        D_K=d_k, D_V=d_v,
        ADVANCE_LENS=bool(advance_lens),
        NUM_KV_HEADS=h_kv,
        num_warps=1)
    return k_pool, v_pool


def paged_kv_gather(pool, block_table, positions, heads, dtype):
    """A layer's K (or V) of every sequence as WHOLE PAGES, contiguous (docs/design/prism_kv.md §5bis: a prefill chunk
    over a session's cache attends over keys gathered page by page, its key length a whole number of pages).

    pool [num_pages, H_kv, page_tokens, D] · block_table [B, max_pages] int32 (the cache's own device table; its first
    positions / page_tokens entries must name granted pages) · positions: a whole number of pages · heads: H_kv, or the
    query heads (a multiple of H_kv: each KV head repeated for its group, as the graph expanded it) · dtype: the
    output's (the pool's, or a wider one: the copy is exact). Returns [B, heads, positions, D]."""
    from nbxtensor._impl.ops.paged_decode_attn import paged_kv_gather_kernel
    num_pages, h_kv, page_tokens, d = (int(x) for x in pool.shape)
    positions, heads = int(positions), int(heads)
    if positions <= 0 or positions % page_tokens:
        raise ValueError(f"paged_kv_gather: {positions} positions are not a whole number of {page_tokens}-position "
                         f"pages")
    if heads % h_kv:
        raise ValueError(f"paged_kv_gather: {heads} heads are not a multiple of the pool's {h_kv} KV heads")
    if block_table.nbx_dtype != DType.int32 or int(block_table.shape[1]) * page_tokens < positions:
        raise ValueError(f"paged_kv_gather: block_table {block_table.nbx_dtype} {list(block_table.shape)} does not "
                         f"name the {positions // page_tokens} pages of {positions} positions")
    if pool.stride(3) != 1:
        raise ValueError("paged_kv_gather: the pool's head dim must be contiguous")
    batch = int(block_table.shape[0])
    out = _nt.empty((batch, heads, positions, d), dtype=dtype, device=f"{_gpu_backend()}:{pool._device_idx}")
    set_device(pool)
    paged_kv_gather_kernel[(batch * positions, heads)](
        pool, block_table, out, page_tokens, positions, heads // h_kv,
        pool.stride(0), pool.stride(1), pool.stride(2),
        block_table.stride(0),
        out.stride(0), out.stride(1), out.stride(2),
        BLOCK_D=max(triton.next_power_of_2(d), _fa_min_tile()), D=d,
        num_warps=1)
    return out


def paged_keys_turn(keys, cos, sin, interleaved: bool):
    """Turn cached keys in place by one shift of their position (`PagedKVCache.evict`).

    keys [..., D] float32, contiguous · cos / sin [n] float32, 2 * n <= D: the shift's angle for each frequency ·
    interleaved: pair i is (2i, 2i + 1), else (i, n + i). Returns the keys."""
    from nbxtensor._impl.ops.paged_decode_attn import paged_keys_turn_kernel
    d, n = int(keys.shape[-1]), int(cos.numel())
    if any(t.nbx_dtype != DType.float32 for t in (keys, cos, sin)) or not keys.is_contiguous():
        raise ValueError("paged_keys_turn: the keys and both angle tables must be float32, the keys contiguous")
    if n <= 0 or int(sin.numel()) != n or 2 * n > d:
        raise ValueError(f"paged_keys_turn: {n} cosines and {int(sin.numel())} sines for keys of {d} values")
    set_device(keys)
    paged_keys_turn_kernel[(int(keys.numel()) // d,)](
        keys, cos, sin, d, BLOCK_P=max(triton.next_power_of_2(n), _fa_min_tile()), PAIRS=n,
        INTERLEAVED=bool(interleaved), num_warps=1)
    return keys


def paged_decode_attention(q, k_pool, v_pool, block_table, seq_lens, softmax_scale, max_seq_len, q_round=None,
                           host_partial=None, q_scale=None, k_scale=None, window=None):
    """Decode attention (one query position) read through the page table - the vector split-KV kernel of
    ops/decode_attn_vec.py on paged K / V, merged by the fixed-order `flash_decode_reduce_kernel`.

    q [B, H, 1, D] contiguous · k_pool / v_pool [num_pages, H_kv, page_tokens, D] · block_table [B, max_pages] int32
    (-1 past each sequence) · seq_lens [B] int32 · max_seq_len: the longest of seq_lens (sizes the splits; read by the
    caller from its page tables, never from the device) - the position tile is the key's certified configuration among
    PAGED_DECODE_TILE_CANDIDATES dividing page_tokens · q_round: the dtype Q is read in (the cache's), rounded on load
    as `_decode_attn_vec` does; the output is written in it. Output [B, H, 1, D_v] in q_round, else q's dtype.
    host_partial: the partial over the pages a sequence spilled to host memory (ops/host_decode_partial.py: acc
    [B*H, D_v], m [B*H], l [B*H], numpy fp32; a row without spilled pages m = -inf, l = 0), joined as one more split
    in the same fixed-order reduce - block_table and seq_lens then describe the card's pages only (the caller gives the
    host partial of the same window).
    window: the row at position p reads the keys p - window < k <= p (a sliding window); None: every key."""
    from nbxtensor.memory.pages import key_window
    from nbxtensor._impl.ops.paged_decode_attn import (
        paged_decode_attn_split_kernel,
        PAGED_DECODE_TILE_CANDIDATES,
        paged_decode_splits,
        PAGED_DECODE_SPLIT_ALIGN,
    )
    batch, nheads, tq, headdim = (int(x) for x in q.shape)
    num_pages, nheads_k, page_tokens, d_k = (int(x) for x in k_pool.shape)
    d_v = int(v_pool.shape[3])
    if tq < 1 or d_k != headdim or nheads % nheads_k:
        raise ValueError(f"paged_decode_attention: q {list(q.shape)} against the pool {list(k_pool.shape)}")
    if tq > 1 and (batch != 1 or host_partial is not None):
        raise ValueError(f"paged_decode_attention: {tq} rows need one sequence and no host partial (batch {batch})")
    if page_tokens % PAGED_DECODE_SPLIT_ALIGN:
        raise ValueError(f"ZERO FALLBACK: the page of {page_tokens} positions is not a whole number of the largest tile "
                         f"{PAGED_DECODE_SPLIT_ALIGN} ({PAGED_DECODE_TILE_CANDIDATES}) - a tile would straddle two pages")
    for name, t in (("block_table", block_table), ("seq_lens", seq_lens)):
        if t.nbx_dtype != DType.int32:
            raise ValueError(f"paged_decode_attention: {name} must be int32, got {t.nbx_dtype}")
    if int(block_table.shape[0]) != batch or int(seq_lens.numel()) != batch:
        raise ValueError(f"paged_decode_attention: block_table {list(block_table.shape)} / seq_lens "
                         f"{list(seq_lens.shape)} for a batch of {batch}")
    groups = nheads // nheads_k
    bhq = batch * nheads
    BLOCK_D = max(triton.next_power_of_2(max(headdim, d_v)), _fa_min_tile())
    # The vector decode kernel's split shape (ops/paged_decode_attn.py), each split a whole number of tiles so a split
    # never starts inside a tile.
    longest = max(int(max_seq_len), 1)
    split = paged_decode_splits(longest)

    rows = tq                                          # the query rows: [B*H, rows] programs' partials and outputs
    q2 = q.reshape(bhq * rows, headdim)
    dev = f"{_gpu_backend()}:{q._device_idx}"
    cols = split + (host_partial is not None)          # the host's partial, when there is one, is the last split
    opart = _nt.empty((bhq * rows, cols, d_v), dtype=DType.float32, device=dev)
    mpart = _nt.empty((bhq * rows, cols), dtype=DType.float32, device=dev)
    lpart = _nt.empty((bhq * rows, cols), dtype=DType.float32, device=dev)
    out_dtype = q_round if q_round is not None else q.nbx_dtype
    q_to = _TL_DTYPE[q_round] if q_round is not None else None
    q_saturate = (q_round == DType.float16
                  and q.nbx_dtype in (DType.float32, DType.float64, DType.bfloat16))
    eff_scale = float(softmax_scale) * (float(k_scale) if k_scale is not None else 1.0)
    has_q_scale = q_scale is not None
    out = _nt.empty((bhq * rows, 1, d_v), dtype=out_dtype, device=dev)
    set_device(q)
    paged_decode_attn_split_kernel[(bhq, split, rows) if rows > 1 else (bhq, split)](
        q2, k_pool, v_pool, block_table, seq_lens,
        opart, mpart, lpart,
        batch, page_tokens, _lk.bucket_of(_lk.SPLITS, split), eff_scale, nheads,
        q2.stride(0),
        k_pool.stride(0), k_pool.stride(1), k_pool.stride(2),
        v_pool.stride(0), v_pool.stride(1), v_pool.stride(2),
        block_table.stride(0),
        opart.stride(0), opart.stride(1),
        mpart.stride(0),
        GQA_GROUPS=groups, BLOCK_D=BLOCK_D, D=headdim, D_V=d_v, SPLIT_ALIGN=PAGED_DECODE_SPLIT_ALIGN,
        ROWS=rows, Q_TO=q_to, Q_SATURATE=q_saturate,
        q_scale=float(q_scale) if has_q_scale else 1.0,
        HAS_Q_SCALE=has_q_scale, WINDOW=key_window(window))
    if host_partial is not None:
        import numpy as np
        acc, m, l = (np.ascontiguousarray(x, dtype=np.float32) for x in host_partial)
        if acc.shape != (bhq, d_v) or m.shape != (bhq,) or l.shape != (bhq,):
            raise ValueError(f"paged_decode_attention: host partial {acc.shape} / {m.shape} / {l.shape} for {bhq} rows "
                             f"of {d_v}")
        for part, host in ((opart, acc.reshape(bhq, 1, d_v)), (mpart, m.reshape(bhq, 1)), (lpart, l.reshape(bhq, 1))):
            part.narrow(1, split, 1).copy_(Tensor.from_numpy(host, device=dev))
    decode_reduce(opart, mpart, lpart, out)
    return out.reshape(batch, nheads, rows, d_v)


def decode_reduce(opart, mpart, lpart, out):
    """The fixed-order combine of a split decode (`flash_decode_reduce_kernel`), one program per query row viewed at
    GROUPS=1: partials opart [rows, split, D_v] / mpart, lpart [rows, split] fp32 into out [rows, 1, D_v]; the warps
    are the key's certified configuration (`launch_keys.decode_reduce_launch`)."""
    from nbxtensor._impl.ops.flash_decode import flash_decode_reduce_kernel
    rows, split, d_v = (int(x) for x in opart.shape)
    flash_decode_reduce_kernel[(rows,)](
        opart, mpart, lpart, out,
        opart.stride(0), opart.stride(1), d_v,
        mpart.stride(0), mpart.stride(1),
        out.stride(0), out.stride(1),
        SPLIT=split, GROUPS=1, BLOCK_G=max(16, _fa_min_tile()),
        BLOCK_D=max(triton.next_power_of_2(d_v), _fa_min_tile()), D=d_v)


def _decode_attn_vec(q, k, v, bias, softmax_scale,
                     batch, nheads, nheads_k, seqlen_k, headdim, q_round=None):
    """Vector (SIMT) decode attention launch pair - see
    ops/decode_attn_vec.py for the sourced structure (R16 2026-08-23:
    FasterTransformer mmha / vLLM paged v2 / llama.cpp fattn-vec /
    lightllm - no tl.dot on sm_70, one query row per program, split-KV
    with the existing fixed-order reduce).

    q [B, H, 1, D] fp16 CONTIGUOUS (wrapper entry) · k/v in native
    cache layout, consumed BY THEIR OWN STRIDES (the bucketed cache's
    prefix-slice views flow in unmaterialised - the strided-KV lot's
    contract) · bias flat [T_k] or None.
    """
    from nbxtensor._impl.ops.decode_attn_vec import decode_attn_vec_split_kernel, decode_vec_splits
    groups = nheads // nheads_k
    BHq = batch * nheads
    D_v = v.shape[3]
    # The floor is the backend capability, not 16: a dot tile dimension the
    # attention lowering refuses is not a tile this path can use. Inert on
    # cuda and hip, where it reads 16.
    BLOCK_D = max(triton.next_power_of_2(max(headdim, D_v)), _fa_min_tile())
    # The split (`decode_vec_splits`) is the algorithm's; the key block and the warps are each key's certified
    # configuration.
    split = decode_vec_splits(seqlen_k)
    seg_len = int(triton.cdiv(seqlen_k, split))

    q2 = q.reshape(BHq, headdim)   # contiguous -> pure view
    # `q_round`: the dtype the caller asked Q to be read in (the KV cache's);
    # the kernel rounds Q to it on load and the output is written in it - the
    # bytes of a cast copy of Q, without the copy.
    out_dtype = q_round if q_round is not None else q.nbx_dtype
    q_to = _TL_DTYPE[q_round] if q_round is not None else None
    q_saturate = (q_round == DType.float16
                  and q.nbx_dtype in (DType.float32, DType.float64, DType.bfloat16))

    dev = f"{_gpu_backend()}:{q._device_idx}"
    opart = _nt.empty((BHq, split, D_v), dtype=DType.float32,
                            device=dev)
    mpart = _nt.empty((BHq, split), dtype=DType.float32,
                            device=dev)
    lpart = _nt.empty((BHq, split), dtype=DType.float32,
                            device=dev)
    out = _nt.empty((BHq, 1, D_v), dtype=out_dtype, device=dev)

    set_device(q)
    decode_attn_vec_split_kernel[(BHq, split)](
        q2, k, v,
        bias if bias is not None else q2,   # dead pointer when HAS_BIAS=0
        opart, mpart, lpart,
        seqlen_k, seg_len, _lk.bucket_of("N", seqlen_k), float(softmax_scale),
        q2.stride(0),
        k.stride(1), k.stride(2),
        v.stride(1), v.stride(2),
        opart.stride(0), opart.stride(1),
        mpart.stride(0),
        GQA_GROUPS=groups, BLOCK_D=BLOCK_D,
        D=headdim, D_V=D_v,
        HAS_BIAS=bias is not None,
        Q_TO=q_to, Q_SATURATE=q_saturate)
    # Fixed-order deterministic combine - the EXISTING flash_decode
    # reduce kernel viewed at GROUPS=1 (partials [BHq, split, 1, D_v]).
    decode_reduce(opart, mpart, lpart, out)
    return out.reshape(batch, nheads, 1, D_v)


def _flash_m8n8k4(q, k, v, bias, softmax_scale, gqa_groups, tile, has_bias, split=False, return_lse=False,
                  bias_rows=0):
    """Flash forward on the m8n8k4 matrix unit (ops/flash_attention_m8n8k4.py); `bias` is the wrapper's
    memory-resident [B, H, Sq, Sk] bias view (unit stride on the key axis), not read when `has_bias` is False (the
    zero bias of a call with neither mask nor causality). `split`: the operands carried as hi + lo (the DtypeEngine's
    "split" representation, `launch_keys.unit_flash`), `tile` then a `matrix_unit.fp32_split.flash` row whose
    `block_k` head-dim columns the unit sums before each round-to-nearest add. `bias_rows`: the query rows a launch
    takes of a boolean `bias` (`_flash_slices`), 0 for all of an additive one."""
    from nbxtensor._impl.ops.flash_attention_m8n8k4 import flash_attention_m8n8k4_kernel, head_parts
    from nbxtensor._impl.ops.mma_m8n8k4 import UNIT
    from nbxtensor.dtype.operands import matrix_unit_split_scale   # the library's operand rules
    batch, nheads, seqlen_q, headdim = q.shape
    seqlen_k = k.shape[2]
    DA, DB = head_parts(headdim)
    hi_exp, lo_shift = matrix_unit_split_scale(_matrix_unit())
    ksa = min(tile["block_k"], DA) // UNIT["k"] if split else 1       # instructions per round-to-nearest add
    ksb = min(tile["block_k"], DB) // UNIT["k"] if split and DB else 1
    o = _nt.empty_like(q)
    # the LSE rows rounded to the largest query tile a candidate takes (the tile is the certified one of this key)
    seqlen_q_rounded = math.ceil(seqlen_q / 128) * 128
    lse = _nt.empty((batch, nheads, seqlen_q_rounded), dtype=DType.float32,
                          device=f"{_gpu_backend()}:{q._device_idx}" if hasattr(q, '_device_idx') else _gpu_backend())
    set_device(q)
    for rows, q_r, bias_r, o_r, lse_r in _flash_slices(bias_rows, q, bias, o, lse):
        for n, q_n, k_n, v_n, bias_n, o_n, lse_n in axis_slices(batch, q_r, k, v, bias_r, o_r, lse_r, per=nheads):
            grid = lambda META, _n=n, _rows=rows: (triton.cdiv(_rows, 16 * META["MB"]), _n * nheads)
            flash_attention_m8n8k4_kernel[grid](
                q_n, k_n, v_n, bias_n, o_n, lse_n, softmax_scale,
                q.stride(0), q.stride(1), q.stride(2),
                k.stride(0), k.stride(1), k.stride(2),
                v.stride(0), v.stride(1), v.stride(2),
                bias_r.stride(0), bias_r.stride(1), bias_r.stride(-2),
                o.stride(0), o.stride(1), o.stride(2),
                nheads, rows, seqlen_k, seqlen_q_rounded, headdim,
                _lk.bucket_of(_lk.ATTENTION_ROWS, seqlen_q), _lk.bucket_of(_lk.ATTENTION_KEYS, seqlen_k), DA=DA, DB=DB,
                GQA_GROUPS=gqa_groups, HAS_BIAS=bool(has_bias), SPLIT=bool(split), HI_EXP=hi_exp, LO_SHIFT=lo_shift, KSA=ksa, KSB=ksb)
    return (o, lse.narrow(2, 0, int(q.shape[2]))) if return_lse else o


def scaled_dot_product_attention_wrapper(q, k, v, attn_mask=None,
                                          dropout_p=0.0, is_causal=False,
                                          scale=None, k_pre_transposed=None,
                                          return_lse=False, contract_half: bool = False, enable_gqa: bool = False,
                                          **kwargs):
    """aten::scaled_dot_product_attention via Triton Flash Attention.

    Args:
        q: (batch, nheads, seqlen_q, headdim)
        k: (batch, nheads_k, seqlen_k, headdim)
        v: (batch, nheads_k, seqlen_k, headdim)
        attn_mask: optional attention mask (bias)
        dropout_p: dropout probability (ignored at inference)
        is_causal: causal masking
        scale: softmax scale (default: 1/sqrt(headdim))
        return_lse: also return each query row's natural-log log-sum-exp over its keys [B, H, T_q] fp32 (scaled
            and masked scores; -inf for a fully masked row), from the route that computes the attention - what a
            caller merging this attention with another over other keys needs (the KV spill's prefill chunk). The
            vector decode route, which keeps no per-row statistic past its splits' reduce, is not taken then.
        contract_half: the store width the caller decided for the attention's output product (True: its output was
            measured fp16-safe); False, the default, the conservative store. The math routes give it to their p.v
            product (the raw scores stay conservative); the flash and vector routes accumulate in fp32 and store
            q's dtype, which the argument does not change.

    Reference: Dao-AILab _flash_attn_forward signature and grid computation.
    """
    import math
    from nbxtensor._impl.ops.flash_attention import flash_attention_forward_kernel

    if enable_gqa:
        raise ValueError("ZERO FALLBACK: aten::scaled_dot_product_attention's enable_gqa is True; the attention takes as "
                         "many key and value heads as query heads: repeat them first")
    # Validate attn_mask dtype before dropping it under is_causal=True (matching torch).
    if attn_mask is not None and not attn_mask.is_floating_point():
        _validate_attn_mask_dtype(attn_mask.nbx_dtype)

    # When is_causal=True with an explicit attn_mask, drop the mask -
    # the causal bias materializer below covers the causal semantics
    # uniformly through memory.
    if is_causal and attn_mask is not None:
        attn_mask = None
    _core.refuse_apart("scaled_dot_product_attention", query=q, key=k, value=v, attn_mask=attn_mask)
    set_device(q)
    # A scale is a number: a numpy scalar (np.float64) carries a `.dtype`, and the autotuner - Triton's key and
    # `autotune_cache.key_of` alike - appends the dtype of every argument that has one, so the kernel's key grew a
    # 'float64' no certified entry can hold and the certified lookup refused it (the decode / flash cells, 2026-10-29)
    if scale is not None:
        scale = float(scale)

    # Fix pre-transposed K from graph math decomposition path.
    #
    # PyTorch's SDPA math path does bmm(Q, K.transpose(-2,-1)). When the
    # builder captures this, the graph stores K already transposed to
    # (batch, heads, headdim, seq). Our Flash Attention kernel expects K
    # in standard (batch, heads, seq, headdim) format - same as Q and V.
    #
    # `k_pre_transposed` is the graph's answer, recorded at load by
    # GraphExecutor._mark_sdpa_k_layout and passed down by the dispatcher.
    # It exists because the shape test below cannot decide the square case:
    # when the sequence length equals the head dimension both layouts have
    # the same shape, and the test then declined to transpose and attention
    # ran with K's axes crossed. Measured 2026-09-07 on Apple - TinyLlama,
    # head_dim 64, a 64-token prompt: argmax 29892 at logit 6.41 where the
    # float64 oracle says 3864 at 22.36, |delta| 23.27 across the vocabulary,
    # with 63 and 65 tokens exact to 0.02. The correction is inert wherever
    # the graph is unambiguous, which is every other length.
    if k.ndim == 4 and q.ndim == 4:
        if k_pre_transposed is not None:
            if k_pre_transposed:
                k = k.transpose(2, 3).contiguous()
        elif (k.shape[2] == q.shape[3] and k.shape[3] == q.shape[2]
                and k.shape[2] == q.shape[2]):
            raise RuntimeError(
                f"scaled_dot_product_attention: K is square "
                f"{tuple(k.shape)} with seq_len == head_dim, so its layout "
                f"cannot be read from its shape, and no k_pre_transposed was "
                f"passed. Refusing to guess.")
        elif (k.shape[2] == q.shape[3]      # K's "seq" dim == Q's headdim
                and k.shape[3] == q.shape[2]):  # K's "dim" dim == Q's seqlen
            k = k.transpose(2, 3).contiguous()

    # Input shapes - ATen convention: (batch, heads, seq, dim)
    batch = q.shape[0]
    nheads = q.shape[1]
    seqlen_q = q.shape[2]
    headdim = q.shape[3]
    seqlen_k = k.shape[2]
    nheads_k = k.shape[1]

    # Handle is_causal as tensor or bool
    if hasattr(is_causal, 'item'):
        is_causal = bool(is_causal.item()) if hasattr(is_causal, 'numel') and is_causal.numel() == 1 else bool(is_causal)
    if hasattr(dropout_p, 'item'):
        dropout_p = float(dropout_p.item()) if hasattr(dropout_p, 'numel') and dropout_p.numel() == 1 else float(dropout_p)

    # The former heuristic "2D square mask with seqlen_q == seqlen_k →
    # assume causal tril" has been removed. The kernel is now strictly
    # bias-driven (no IS_CAUSAL constexpr path), and any causal pattern
    # arrives via memory through the cache below.

    # Default scale
    if scale is None:
        softmax_scale = 1.0 / math.sqrt(headdim)
    else:
        softmax_scale = float(scale) if not isinstance(scale, float) else scale

    # GQA is handled inside the kernel via GQA_GROUPS - no materialization.
    # off_h_kv = off_h // GQA_GROUPS picks the right K/V head for each Q head,
    # so K/V keep their native (b, nheads_k, s, d) layout. For plain MHA
    # (nheads == nheads_k), gqa_groups=1 and off_h_kv == off_h (zero cost).
    # Avoids the per-call expand+reshape+contiguous that copied K and V in
    # full every decode step (~7 MB/step on TinyLlama, >>100 MB at 2k ctx).
    gqa_groups = nheads // nheads_k
    assert nheads_k * gqa_groups == nheads, (
        f"nheads ({nheads}) must be a multiple of nheads_k ({nheads_k})")

    # Q is materialised unconditionally (tiny at decode; graph-contiguous
    # at prefill, so free). K and V are NOT: the bucketed KV cache hands
    # out prefix-slice views `buffer[:, :, :padded, :]` that are
    # non-contiguous in the T dim, and the unconditional `.contiguous()`
    # here copied the ENTIRE padded K and V per layer per decode step -
    # 24 MB/token at bucket 256, scaling with context (copies-at-source
    # census, 2026-08-23). The math path (decode's route) now consumes
    # the views directly (`merge_dims` + strided-B bmm); the flash paths
    # materialise at their own entry below, exactly as before.
    q = q.contiguous()

    # ---- FLASH-DECODING (T_q == 1) ------------------------------------
    #
    # Decode used to fall through to the math budget below, which at
    # T_q=1 always chose `_math_attention` - bmm/softmax/bmm with
    # materialised scores, the largest single kernel of the captured
    # step at a working context (9.3 ms/token at 4,164, linear in T_k).
    #
    # This routes single-query attention to the split-KV flash-decoding
    # pair instead: the KV sequence is split across programs so the SMs
    # fill even at batch 1, each split combines under online softmax,
    # and a fixed-order second pass merges the splits - deterministic by
    # construction (replay verifies plans byte-equal, so run-to-run
    # variance would be disqualifying).
    #
    # Routing is correctness-preserving: any shape or mask this path
    # does not model falls through to the existing paths unchanged. The
    # decode mask from the bucketed KV cache is additive [1,1,1,T_k];
    # anything not flattenable to [T_k] falls through.
    # DEFAULT OFF, by measurement (2026-08-22): correct and deterministic
    # (oracle green at D=127/128/129), but SLOWER than the math path on
    # this card at real bucket sizes - paired, machine exclusive:
    #   256-bucket   9.074 -> 8.167 tok/s  (-10.0%)
    #   4,352-bucket 7.568 -> 6.512        (-14.0%)  best tuning 7.419
    #   8,448-bucket 2.747 -> 2.841        (+3.4%, n=1)
    # VERDICT CORRECTED (2026-08-23, maintainer): the math path is not
    # "full", it is SLOW - at a 4,164 context it reads ~409 MB of KV in
    # 9.3 ms = 44 GB/s = 5% of the 900 GB/s HBM. The split pair lost to
    # it anyway (its own overheads are larger still at these buckets).
    # RE-JUDGED under the pinned protocol (2026-08-23, bench_row.py,
    # interleaved arms, n=5, published ffn-only artifact, at the 93%-GPU
    # step where a GPU-side change is no longer masked by host time -
    # HEAD 5cc7362):
    #   default cfg (BN=128): 4,164 ctx x0.560 (-44.0%) · short x0.754
    #     - BLOCK_N=128 is the pathology (the 128x128 double-buffered
    #     fp16 tile chokes Volta smem/occupancy: 2-6 ms/call isolated).
    #   best cfg (BN=64, SEG=512, from a 10-config isolated sweep):
    #     4,164 ctx x0.857 (-14.3%) · short x0.968 (-3.2%), no overlap.
    # The kernel REPLAYS and graph-captures fine (plan frozen, verified
    # byte-equal), and its ROW OUTPUTS were byte-equal to the math
    # path's (every armed rep reproduced the math arm's majority sha
    # over 60 greedy tokens) - the loss is its own GPU time: ~0.47
    # ms/call = ~22.7 ms/token vs the in-engine autotuned math band's
    # ~14 ms. The
    # isolated math figure (1.47 ms/call) was 5x SLOWER than in-engine
    # - eager wrapper overhead + cold autotune; the FD isolated figures
    # transferred. Third refusal, first two protocol-grade.
    # THE BAR STANDS: ~0.5 ms per token at 4k context (the KV bytes at
    # ~900 GB/s). This split-KV shape cannot reach it on sm_70 (fp32
    # partials + reduce pass + 16-row G-tile carrying 4 real rows, no
    # cp.async pipeline) - reaching the bar needs a different kernel,
    # a named follow-up, not a tuning of this one.
    import os as _os_fd
    # NBX_DECODE_VEC three-state contract: "1" = ARMED here regardless
    # of the math routing below (diagnostics + the oracle, which runs
    # in profile-less processes where the budget is 0); unset = the
    # kernel is the DEFAULT Tq=1 refinement INSIDE the math route
    # below; "0" = kill switch everywhere.
    # The KV cache asks for Q in the cache's dtype (`q_dtype_of_kv`): the vector
    # decode kernel rounds Q to it on load (the stored cast's protected
    # conversion, then the same fp32 math), so the per-layer cast copy of Q
    # (TinyLlama: 22 a token) is gone on the decode route; every other route
    # casts once, here below, where it diverges from the vec kernel.
    q_round = None                       # a DType (`.dtype` is the Triton element type)
    if kwargs.get("q_dtype_of_kv") and q._dtype != k._dtype:
        q_round = k._dtype

    def _q_cast(t):
        return t.to(q_round) if (q_round is not None and t._dtype != q_round) else t

    # The aligned operand dtypes, read once: a boolean mask becomes an additive bias in the dtype the kernels expect
    # (Q as the kernel receives it) - here for a single query, whose decode routes read a bias; otherwise in the route,
    # which converts the rows it computes.
    _qd, _kd, _vd, _q_round_eff = _lk.sdpa_operand_dtypes(q._dtype, k._dtype, v._dtype, q_round)
    if attn_mask is not None and seqlen_q == 1:
        attn_mask = _prepare_attn_mask(attn_mask, _q_round_eff if _q_round_eff is not None else _qd)

    if (seqlen_q == 1 and not return_lse
            and _os_fd.environ.get("NBX_DECODE_VEC", "") == "1"):
        _dv_out = _ew._try_decode_vec(q, k, v, attn_mask, softmax_scale,
                                  batch, nheads, nheads_k, seqlen_k,
                                  headdim, q_round=q_round)
        if _dv_out is not None:
            return _dv_out

    # The kernels require matching operand dtypes; the fp32-stored GEMMs (Volta's store policy,
    # M<=4 decode) can leave q/k/v mixed (Sana: fp32 Q vs fp16 K; Allegro: fp32 V). If they
    # disagree, all three take the narrowest - the compiled engine's alignment (R30). For the
    # common case where all three match, this is a no-op - zero overhead.
    q_round = _q_round_eff
    if _qd != q._dtype or _kd != k._dtype or _vd != v._dtype:
        q, k, v = q.to(_qd), k.to(_kd), v.to(_vd)

    # Deterministic-attention routing (P-TRITON-MOE-DETERMINISM-RESIDUAL,
    # decided on hardware and memory budget alone (option B), ZERO
    # model/family knowledge - R34 strict; the SDPA wrapper is a
    # universal runtime primitive).
    #
    # The Dao-AILab flash Triton kernel is non-deterministic on
    # pre-Ampere SIMT (Volta sm_70 / Turing sm_75):
    #   - documented for the masked-load path (EVEN_HEADDIM=False,
    #     head_dim < BLOCK_HEADDIM, e.g. PixArt 72 / Sana 112): "race
    #     conditions on non-64/128 head dimensions"; 5 consecutive
    #     calls yield 5 different outputs (DiT h=126,127 banding).
    #   - EMPIRICALLY confirmed for power-of-2 head_dim=128 too
    #     (Qwen3-30B-A3B GQA/fp32: §5.8 op-by-op full-hash differential
    #     - pos 0..74 byte-identical across 3 runs, first divergence
    #     SDPA::0 with bit-identical inputs; 3 runs → 3 distinct
    #     outputs). So `_is_power_of_2(headdim)` was an INCOMPLETE
    #     guard - pow2 hd=128 is not safe on Volta.
    #
    # `_math_attention` (Q@K^T→softmax→@V; plain bmm+softmax, no
    # online-softmax accumulation, no MMA reorder across K-tiles) is
    # deterministic by construction. Counterfactual proof:
    # NBX_FORCE_MATH_ATTENTION=1 → Qwen3-30B::triton 3 runs
    # BYTE-IDENTICAL. Cost: a [B*H,Tq,Tk] scores tensor - negligible
    # for LLM small-T, ~1 GiB+ for image-diffusion large-T.
    #
    # Routing (universal technical signals only):
    #   - Ampere+ (sm_80+, has_native_bf16): flash unchanged - flash is
    #     deterministic there (R23: zero non-Volta regression).
    #   - non-pow2 head_dim: _math_attention, UNCONDITIONAL on ALL
    #     hardware - EXACT prior behaviour preserved (the old guard was
    #     `if not _is_power_of_2(headdim): return _math_attention`,
    #     hardware-independent). R23 strict: zero non-Volta regression,
    #     PixArt hd=72 / Sana hd=112 path byte-unchanged everywhere.
    #   - pow2 head_dim + scores_bytes ≤ vendor-yml budget:
    #     _math_attention - NEW (Qwen3 LLM fix), the ONLY added
    #     routing. The hardware gate IS the data-driven per-arch
    #     budget: only config/vendors/nvidia/volta.yml defines
    #     `memory.sdpa_math_max_scores_bytes`; ampere.yml / hopper.yml
    #     / cdna.yml have no such key → budget 0 → scores_bytes ≤ 0 is
    #     False → flash unchanged (R23: flash is deterministic on
    #     Ampere+; zero non-Volta regression, no ambiguous capability
    #     proxy). Budget-gated so a pow2 + large-T tensor never OOMs:
    #     it stays on flash, residual non-determinism documented +
    #     trackable via NBX_OP_FINGERPRINT.
    # NBX_FORCE_MATH_ATTENTION=1 - retained diagnostic (same class as
    # NBX_DISABLE_AUTOTUNE / NBX_DUMP_TIDS): force the deterministic
    # path regardless of hardware/headdim.
    import os as _os_fma
    _use_math_forced = _os_fma.environ.get("NBX_FORCE_MATH_ATTENTION") == "1"
    headdim_v = v.shape[3]
    # The route is `launch_keys.sdpa_route` - the function the derived census keys with: math
    # when forced or when the value head dim differs; else by the fp32 scores' size against this
    # device's budget (a non-power-of-two head dim routes on `sdpa.non_pow2_head_scores_bytes`
    # when the arch declares no budget); over it, chunked when the rows fit the arch's ceiling; otherwise flash.
    _q_dev_idx = getattr(q, "_device_idx", None)
    _route, _chunk_rows = _lk.sdpa_route(
        batch, nheads, seqlen_q, seqlen_k, headdim, headdim_v,
        _sdpa_math_scores_budget_bytes_for(_q_dev_idx), _sdpa_math_min_chunk_rows(),
        _sdpa_math_max_chunks(), force_math=_use_math_forced,
        unit_flash=_lk.unit_flash_takes(headdim, q._dtype if q_round is None else q_round, k._dtype, v._dtype))
    _use_math = {"math": True, "chunked": "chunked", "flash": False}[_route]
    if _os_fma.environ.get("NBX_SDPA_ROUTE_DIAG") == "1":
        # Print once PER DISTINCT EXECUTING DEVICE, not once per process:
        # on heterogeneous rigs the budget is per-device, so a single line
        # (which lands on whichever device runs the first SDPA) cannot
        # show the routing on the other memory class. dev_idx is the
        # activation instrument - None here means the call site failed to
        # extract the device index and the per-device cap silently fell
        # back to the per-arch base budget.
        _diag_idx = getattr(q, "_device_idx", None)
        _seen = getattr(scaled_dot_product_attention_wrapper,
                        "_route_diag_seen", None)
        if _seen is None:
            _seen = set()
            scaled_dot_product_attention_wrapper._route_diag_seen = _seen
        if _diag_idx not in _seen:
            _seen.add(_diag_idx)
            _pr = _core.get_hardware_profile()
            _dv = getattr(_pr, "devices", None) if _pr is not None else None
            _log.debug(f"[NBX_SDPA_ROUTE_DIAG] hd={headdim} hdv={headdim_v} pow2={_ew._is_power_of_2(headdim)} "
                       f"B={batch} H={nheads} Tq={seqlen_q} Tk={seqlen_k} "
                       f"scores_bytes={batch*nheads*seqlen_q*seqlen_k*4} "
                       f"dev_idx={_diag_idx} qtype={type(q).__name__} "
                       f"budget={_sdpa_math_scores_budget_bytes_for(_diag_idx)} "
                       f"profile={'None' if _pr is None else getattr(_pr,'vendor','?')+'/'+(getattr(_dv[0],'architecture','?') if _dv else '?')} "
                       f"use_math={_use_math}")
    if _use_math == "chunked":
        return _math_attention_chunked(_q_cast(q), k, v, attn_mask, is_causal,
                                       softmax_scale, _chunk_rows, return_lse=return_lse, contract_half=contract_half)
    if _use_math:
        # ---- VECTOR (SIMT) DECODE ATTENTION - DEFAULT on the math
        # route at Tq == 1 (ADOPTED 2026-08-23, three-outcome verdict
        # under the locked pinned protocol, interleaved arms, n=5, no
        # overlap, outputs byte-identical to the math chain at all
        # three contexts):
        #   short (256 bucket)   21.538 -> 22.759 tok/s  (+5.7%)
        #   4,164-token context  17.033 -> 19.868        (+16.6%)
        #   ~8,200-token context 13.043 -> 16.972        (+30.1%)
        # The gain grows with T, as the KV-streaming structure predicts
        # (see ops/decode_attn_vec.py for the sourced design). Scoped
        # INSIDE the math route: archs whose vendor yml defines no math
        # budget never reach here at pow2 dims (R23 - non-Volta
        # attention unchanged). NBX_FORCE_MATH_ATTENTION=1 keeps its
        # exact meaning (the pure bmm+softmax chain) and bypasses this.
        # NBX_DECODE_VEC=0 is the kill switch.
        if (seqlen_q == 1 and not _use_math_forced and not return_lse
                and _os_fd.environ.get("NBX_DECODE_VEC", "") != "0"):
            _dv_out = _ew._try_decode_vec(q, k, v, attn_mask, softmax_scale,
                                      batch, nheads, nheads_k,
                                      seqlen_k, headdim, q_round=q_round)
            if _dv_out is not None:
                return _dv_out
        return _math_attention(_q_cast(q), k, v, attn_mask=attn_mask,
                                is_causal=is_causal, scale=softmax_scale, return_lse=return_lse,
                                contract_half=contract_half)

    # Flash path from here on: flat-indexed kernel - materialise the K/V
    # views that the math path above consumes strided (see the entry
    # comment). Contiguous tensors short-circuit at zero cost.
    q = _q_cast(q)
    k = k.contiguous()
    v = v.contiguous()

    # ---- P-FLASH-D128-CORRECTNESS: exact detour around a wrong kernel ----
    #
    # The Triton flash kernel returns WRONG answers when headdim is a
    # power of two >= 128 - measured against a float64 reference:
    #
    #     headdim 127 -> 5.0e-04     headdim 128 -> 4.2e-01  (208x bound)
    #     headdim 129 -> 3.1e-04     headdim 256 -> 4.1e-01
    #
    # 127 and 128 compile the SAME kernel source with the SAME tile and
    # the SAME block sizes; the divergence is in Triton's codegen for
    # that specialisation, and it is a known upstream class (Dao-AILab's
    # own flash_attn_triton.py: "Triton bug ... we get the wrong
    # output!", tested only on A100 - we run sm_70). Root cause needs a
    # version bisect / PTX diff and is tracked separately; it must not
    # keep a wrong kernel in production in the meantime.
    #
    # The detour is ZERO-PADDING the head dimension by one. Padded
    # components contribute exactly nothing to a dot product, so
    # Q·K is unchanged, the softmax is unchanged, and the extra output
    # columns are zero and discarded: the algebra is EXACT, not
    # approximate. Measured 3.35e-01 -> 5.95e-04, i.e. inside the bound
    # and equal to the math path's own accuracy.
    #
    # NOTE ON THE SCALE, which is the trap here: `softmax_scale` is
    # computed from the TRUE headdim above and is passed through
    # unchanged. Letting the kernel derive 1/sqrt(headdim) from the
    # padded value would silently rescale every score.
    #
    # A half-and-half split of the head dimension was evaluated first and
    # is NOT viable: the softmax needs the COMPLETE score, so two
    # 64-wide flash calls produce softmaxes of half dot products at the
    # wrong scale, which no later operation can recombine. Splitting only
    # works if the scores are materialised first, which is the math path.
    # The condition is `launch_keys.flash_headdim_detour` - the function the derived census
    # re-routes the padded call with, so the keys it derives are this detour's.
    # an arch that MEASURED the flash kernel correct at these dims states it (`flash.pow2_head_dim_correct`)
    _hd_broken = _lk.flash_headdim_detour(headdim) != headdim
    if _hd_broken:
        _pad = _lk.flash_headdim_detour(headdim) - headdim
        def _pad_hd(t):
            z = _nt.zeros(tuple(t.shape[:-1]) + (_pad,),
                                dtype=t._dtype, device=f"{_gpu_backend()}:{t._device_idx}")
            return _nt.cat([t, z], dim=-1).contiguous()
        _dv = v.shape[-1]
        _kw = {k_: v_ for k_, v_ in kwargs.items() if k_ != "k_pre_transposed"}
        out = scaled_dot_product_attention_wrapper(
            _pad_hd(q), _pad_hd(k), _pad_hd(v), attn_mask=attn_mask,
            dropout_p=dropout_p, is_causal=is_causal,
            scale=softmax_scale,
            # K was normalised above; saying so keeps the inner call from
            # re-reading a layout off a shape it can no longer interpret.
            k_pre_transposed=False, return_lse=return_lse, contract_half=contract_half, **_kw)
        if return_lse:                   # the zero-padded dims add nothing to a score: the inner LSE is this one
            out, lse = out
            return out.narrow(-1, 0, _dv).contiguous(), lse
        return out.narrow(-1, 0, _dv).contiguous()

    # Adaptive BLOCK_M (Phase 1): decode-path seqlen_q is typically 1–4. Using
    # BLOCK_M=128 wastes >99% of the Q tile. 16 is the floor enforced by
    # tl.dot (TensorCore tile minimum) - below that the kernel crashes.
    # Block sizes - adapted from Dao-AILab defaults.
    # Reduce BLOCK_M for large headdim to stay within shared memory limits.
    # V100 has 96KB shared memory. With headdim=256: 128×256×2×3 = 192KB > 96KB.
    BLOCK_HEADDIM = max(triton.next_power_of_2(headdim), 16)
    # The floor is a BACKEND CAPABILITY, not 16. A backend whose generic
    # attention lowering mis-computes below 32 refuses the kernel, and a
    # refusal wastes the whole model where a padded tile only wastes half a Q
    # tile at seqlen_q=1. On cuda and hip this reads 16 and nothing moves.
    _fa_floor = _fa_min_tile()
    if seqlen_q <= 16:
        BLOCK_M = max(16, _fa_floor)
        BLOCK_N = 64 if BLOCK_HEADDIM < 128 else (64 if BLOCK_HEADDIM < 256 else 32)
    elif BLOCK_HEADDIM >= 512:
        # PixArt VAE on V100. (32,32) for h=512 needs 131KB SMEM > 96KB
        # opt-in. (16,16) measured 49KB → fits with margin. Inlined for
        # zero Python overhead vs Layer 6's data-driven approach.
        BLOCK_M = 16
        BLOCK_N = 16
    elif BLOCK_HEADDIM >= 256:
        BLOCK_M = 32
        BLOCK_N = 32
    elif BLOCK_HEADDIM >= 128:
        BLOCK_M = 64
        BLOCK_N = 64
    else:
        # head_dim < 128 (the common case: hd=64 LLMs, hd=64 video DiTs).
        # BLOCK_M=128 is the Dao A100 default; on pre-Ampere (Volta sm_70 /
        # Turing sm_75: 96 KB SMEM, fewer registers) a 128-row Q tile spills
        # registers and serialises - arch-gate to a smaller tile. Data-driven
        # via the hardware capability flag (same single source of truth as
        # the dtype-protection path); Ampere+ keeps 128.
        if not _core._compute().native_bf16:
            # Measured on V100 (sm_70), seq=8192 hd=64: BLOCK_M 128 -> 9.2 s,
            # 64 -> 6.1 s, 32 -> 0.42 s. The 128-row Q tile spills registers to
            # local memory (DRAM); 64 cuts that ~1.5x and stays NUMERICALLY
            # CORRECT (CogVideoX-2b/5b triton produce a coherent fox). 32 is
            # ~14x faster but WRONG - it diverges (max|diff| 0.035 vs torch
            # SDPA, vs 0.0002 at 64/128) and the error compounds across the
            # diffusion loop into pure noise. So 64 is the floor of
            # correctness on Volta.
            BLOCK_M = 64
        else:
            BLOCK_M = 128
        BLOCK_N = 64

    # Clamp to what the HARDWARE PROFILE allows for this shape.
    #
    # The cascade above proposes; the profile is the ceiling. It stays a
    # clamp and never an instruction because the cascade carries measurements
    # the profiles do not - BLOCK_M=64 is the floor of CORRECTNESS on Volta
    # at head_dim<128, where volta.yml declares 128 - and a ceiling cannot
    # undo that.
    #
    # Why it is needed at all: every branch above decides on
    # `Compute.native_bf16`, which separates Volta from Ampere and means
    # nothing off CUDA. On an Apple GPU the cascade therefore took the
    # Ampere branch and asked for a 128-row Q tile - four times the 32 that
    # apple_silicon.yml has declared since it was written, over the 32 KB
    # threadgroup budget in the same file, and past what the Metal backend
    # will lower at all. The profile had the answer; nothing read it.
    #
    # MEASURED 2026-09-06: no NVIDIA tile changes (min(64,128)=64 on Volta,
    # min(128,128)=128 on Hopper), so the CUDA rows are untouched.
    _ceil_m, _ceil_n = _sdpa_block_ceiling(seqlen_q, headdim)
    if _ceil_m:
        BLOCK_M = min(BLOCK_M, int(_ceil_m))
    if _ceil_n:
        BLOCK_N = min(BLOCK_N, int(_ceil_n))
    # The ceiling clamps, the floor holds - and the floor is applied LAST.
    #
    # The ceiling is a RESOURCE bound read from the profile; the floor is a
    # CORRECTNESS bound read from the backend, below which the attention
    # lowering refuses (or, worse, would mis-compute). min(32, 16) = 16 is
    # exactly what happened on whisper's decode probe: the wrapper's floor
    # raised BLOCK_M to 32 and the Apple profile's `block_m: 16` decode row
    # clamped it straight back down into the refusal. Below the floor there
    # is nothing to run, so a profile row under it is a CONFLICT - obeyed
    # nowhere, and said once, because a profile that promises a tile the
    # backend refuses should be heard about and fixed, not silently outrun.
    if BLOCK_M < _fa_floor or BLOCK_N < _fa_floor:
        _clamped = (BLOCK_M, BLOCK_N)
        BLOCK_M = max(BLOCK_M, _fa_floor)
        BLOCK_N = max(BLOCK_N, _fa_floor)
        _core._announce_floor_over_ceiling(_clamped, (BLOCK_M, BLOCK_N), _fa_floor)

    # Bias handling - always memory-resident.
    # The kernel only accepts BIAS_TYPE in {"vector", "matrix"} and the
    # IS_CAUSAL constexpr is gone. Every tensor reaching tl.dot must
    # arrive via tl.load to guarantee Triton compiles a single MMA path.
    # Three sub-cases below all converge to BIAS_TYPE="matrix" with a
    # memory-resident bias.
    device_idx = q._device_idx if hasattr(q, '_device_idx') else 0
    _bias_read = attn_mask is not None or bool(is_causal)     # else the zero base below: nothing to add
    _bias_rows = 0                                            # query rows a launch, 0 for all (`_flash_bias_rows`)
    if attn_mask is not None:
        if attn_mask.ndim == 2:
            attn_mask = attn_mask.unsqueeze(0).unsqueeze(0).expand(
                batch, nheads, seqlen_q, seqlen_k
            )
        elif attn_mask.ndim == 3:
            if attn_mask.shape[0] == 1 and batch > 1:
                attn_mask = attn_mask.expand(batch, seqlen_q, seqlen_k)
            attn_mask = attn_mask.unsqueeze(1).expand(
                batch, nheads, seqlen_q, seqlen_k
            )
        elif attn_mask.ndim == 4:
            attn_mask = attn_mask.expand(batch, nheads, seqlen_q, seqlen_k)
        # Pass the bias as a BROADCAST view: keep stride-0 on every axis the
        # mask is constant over (H and/or the query axis for a key-padding
        # mask). The kernel reads the bias through its strides, so a key-pad
        # mask stays a few-MB [.., Sk] buffer (stride_bm=0) instead of a
        # materialized [B,H,Sq,Sk] matrix - for video self-attention that
        # matrix is tens of GB (Mochi [2,24,~16k,~16k] ≈ 25 GB). The previous
        # .contiguous() on a [B,1,1,Sk] mask kept unit-size H/Sq dims with
        # NON-ZERO contiguous strides (=Sk), which the kernel then indexed
        # PAST at off_h<nheads / offs_m<seqlen_q → out-of-bounds illegal
        # access (Mochi triton "error 700"). The bias is still memory-resident
        # (a real tl.load, bit-equivalent - only the strides change). Only
        # materialize if the key axis is not unit-stride (kernel reads offs_n
        # with implicit stride 1).
        if not attn_mask.is_floating_point():
            _bias_rows = _flash_bias_rows(attn_mask, q.nbx_dtype, device_idx)
            if not _bias_rows:
                attn_mask = _prepare_attn_mask(attn_mask, q.nbx_dtype)
        bias = attn_mask if _bias_rows or attn_mask.stride(-1) == 1 else attn_mask.contiguous()
    elif is_causal:
        causal_base = _ew._get_causal_bias(device_idx, seqlen_q, seqlen_k, q.dtype)
        bias = causal_base.unsqueeze(0).unsqueeze(0).expand(
            batch, nheads, seqlen_q, seqlen_k
        )
    else:
        zero_base = _ew._get_zero_bias(device_idx, seqlen_q, seqlen_k, q.dtype)
        bias = zero_base.unsqueeze(0).unsqueeze(0).expand(
            batch, nheads, seqlen_q, seqlen_k
        )
    bias_type = "matrix"
    # Causal semantics now live entirely in the materialized bias above -
    # the kernel's IS_CAUSAL path has been removed. Force False here so
    # any caller-provided is_causal flag does not reach the kernel
    # signature (it no longer accepts one anyway, but we keep the local
    # variable for clarity).
    is_causal = False

    # The arch's matrix unit, where the profile declares one Triton does not lower `tl.dot` onto
    # (`matrix_unit`, volta.yml): the flash kernel built on that unit, for the operands the DtypeEngine carries
    # on it (its operand dtype natively, an `fp32_split` operand as hi + lo) and the head dims its measured rows
    # cover. Same contract as the kernel below (bias, GQA, LSE, tails).
    # Taken before the tl.dot kernel's own output, LSE and tile buffers are allocated.
    _mu_flash = _lk.unit_flash(headdim, q._dtype, k._dtype, v._dtype)
    if _mu_flash is not None:
        o = _flash_m8n8k4(q, k, v, bias, softmax_scale, gqa_groups, _mu_flash[1], _bias_read,
                          split=_mu_flash[0] == "split", return_lse=return_lse, bias_rows=_bias_rows)
        o, lse = o if return_lse else (o, None)
        if attn_mask is not None:
            o = _ew.nan_to_num_wrapper(o, nan=0.0, posinf=0.0, neginf=0.0, inplace=True)
        return (o, _lse_rows(lse)) if return_lse else o

    # A half attention on a device that declares its weights "single" keeps the kernel's own fp32 values (the scaled Q,
    # the weights) unrounded; `launch_keys.attention_weights_dtype` decides, as on the math route.
    wide_weights = _lk.attention_weights_dtype(DType.float32, v.nbx_dtype) != v.nbx_dtype

    # The tl.dot flash with its tile CERTIFIED per key (workstream 1, roadmap C3) where the profile declares no hand
    # table of tiles (`launch_keys.flash_tiles_certified`): the autotuned handle of the same kernel, keyed on the
    # buckets of the query rows and the keys and on the head dim (`launch_keys.flash_launches`, the census's key);
    # the log-sum-exp and its scratch are sized for the tallest candidate tile, so every candidate's rows fit.
    if _lk.flash_tiles_certified():
        from nbxtensor._impl.ops.flash_attention import flash_attention_certified_kernel, flash_configs
        o = _nt.empty_like(q)
        _rows_top = max(c.kwargs["BLOCK_M"] for c in flash_configs())
        seqlen_q_rounded = math.ceil(seqlen_q / _rows_top) * _rows_top
        _dev = f"{_gpu_backend()}:{q._device_idx}" if hasattr(q, "_device_idx") else _gpu_backend()
        lse = _nt.empty((batch, nheads, seqlen_q_rounded), dtype=DType.float32, device=_dev)
        tmp = _nt.empty((batch, nheads, seqlen_q_rounded), dtype=DType.float32, device=_dev)
        set_device(q)
        for rows, q_r, bias_r, o_r, lse_r, tmp_r in _flash_slices(_bias_rows, q, bias, o, lse, tmp):
            for n, q_n, k_n, v_n, bias_n, o_n, lse_n, tmp_n in axis_slices(batch, q_r, k, v, bias_r, o_r, lse_r, tmp_r,
                                                                              per=nheads):
                flash_attention_certified_kernel[
                    lambda META, _n=n, _rows=rows: (triton.cdiv(_rows, META["BLOCK_M"]), _n * nheads)](
                    q_n, k_n, v_n, bias_n,
                    o_n, lse_n, tmp_n,
                    softmax_scale,
                    q.stride(0), q.stride(1), q.stride(2),
                    k.stride(0), k.stride(1), k.stride(2),
                    v.stride(0), v.stride(1), v.stride(2),
                    bias_r.stride(0), bias_r.stride(1), bias_r.stride(-2),
                    o.stride(0), o.stride(1), o.stride(2),
                    nheads, rows, seqlen_k, seqlen_q_rounded, headdim,
                    _lk.bucket_of(_lk.ATTENTION_ROWS, seqlen_q), _lk.bucket_of(_lk.ATTENTION_KEYS, seqlen_k),
                    BIAS_TYPE=bias_type,
                    BLOCK_HEADDIM=BLOCK_HEADDIM,
                    GQA_GROUPS=gqa_groups,
                    WIDE_WEIGHTS=wide_weights,
                )
        if attn_mask is not None:
            o = _ew.nan_to_num_wrapper(o, nan=0.0, posinf=0.0, neginf=0.0, inplace=True)
        return (o, _lse_rows(lse.narrow(2, 0, seqlen_q))) if return_lse else o

    # Output allocation. seqlen_q_rounded must align with actual BLOCK_M.
    o = _nt.empty_like(q)
    seqlen_q_rounded = math.ceil(seqlen_q / BLOCK_M) * BLOCK_M
    lse = _nt.empty((batch, nheads, seqlen_q_rounded), dtype=DType.float32,
                          device=f"{_gpu_backend()}:{q._device_idx}" if hasattr(q, '_device_idx') else _gpu_backend())
    tmp = _nt.empty((batch, nheads, seqlen_q_rounded), dtype=DType.float32,
                          device=f"{_gpu_backend()}:{q._device_idx}" if hasattr(q, '_device_idx') else _gpu_backend())

    # Launch meta (num_warps / num_stages). Triton auto-selects when not
    # given; on Volta the auto-pick for a small Q tile under-parallelises the
    # softmax reduction (the BLOCK_M=32 wrongness probe): the device file's flash row states them.
    _flash_launch_meta = {}
    # The arch profile's row for this shape: its stated warps (a row without them is an error), and on an FMA-path row (Volta/Turing
    # under Triton >= 3.3) the head-dim chunk the QK^T contraction is done in. No chunk: held Q.
    _fa_meta = _sdpa_launch_meta(seqlen_q, headdim)
    QK_CHUNK = min(_fa_meta["qk_chunk"], BLOCK_HEADDIM) if "qk_chunk" in _fa_meta else 0
    if _fa_meta:
        _flash_launch_meta["num_warps"] = _fa_meta["num_warps"]

    # Ensure CUDA runtime is on the correct device before kernel launch
    set_device(q)

    # The tile is offered only if the DEVICE says it can hold it.
    #
    # Everything above proposes on `Compute.native_bf16`, which separates Volta
    # from Ampere and says nothing else - so sm_86 takes the branch written for
    # sm_80 and asks a 128-row Q tile of a card declaring 99 KB where sm_80
    # declares 163. That is what stopped every language model on an A40: 164 352
    # bytes requested against 101 376 available, the same number in both Triton
    # modes and unmoved by sequence length. The clamp above could not catch it
    # either: `sdpa_thresholds` exists only in the seven profiles we ship, so for
    # any card whose profile we do not ship it returns (None, None) and clamps
    # nothing.
    #
    # The cost is READ FROM THE COMPILER, never estimated: `prepare()` returns
    # the shared memory Triton computed for this exact specialisation. An
    # analytic formula is a guess - one written while diagnosing this said
    # 112 KB for a Volta tile that runs in 96, and pruning on that would have
    # deleted a configuration that works. One compile per candidate, which the
    # autotuner already pays, and a dict lookup on every launch after.
    _smem_budget = _nbx_launcher.max_shared_memory_per_block()
    if _smem_budget is not None:
        _probe_args = (
            q, k, v, _core._one_entry(0.0, bias, q.nbx_dtype) if _bias_rows else bias, o, lse, tmp, softmax_scale,
            q.stride(0), q.stride(1), q.stride(2),
            k.stride(0), k.stride(1), k.stride(2),
            v.stride(0), v.stride(1), v.stride(2),
            bias.stride(0), bias.stride(1), bias.stride(-2),
            o.stride(0), o.stride(1), o.stride(2),
            nheads, seqlen_q, seqlen_k, seqlen_q_rounded, headdim,
            seqlen_q // 32, seqlen_k // 32,
        )
        _probe_kw = dict(BIAS_TYPE=bias_type, BLOCK_HEADDIM=BLOCK_HEADDIM,
                         GQA_GROUPS=gqa_groups, QK_CHUNK=QK_CHUNK, WIDE_WEIGHTS=wide_weights,
                         **_flash_launch_meta)

        # `prepare` binds a JITFunction; the kernel is wrapped in
        # @triton.heuristics, whose only job is to add constexprs. Unwrap to
        # the function and apply those heuristics exactly as Heuristics.run
        # does, so the probe compiles the SAME specialisation the launch will.
        _inner, _heur = flash_attention_forward_kernel, {}
        while hasattr(_inner, "values") and hasattr(_inner, "fn"):
            _heur.update(_inner.values)
            _inner = _inner.fn

        def _compiled_shared(_t):   # a candidate tile's first compile, under the bound (every `prepare` miss is)
            _kw = dict(_probe_kw, BLOCK_M=_t[0], BLOCK_N=_t[1])
            if _heur:
                _named = dict(zip(_inner.arg_names, _probe_args))
                for _v, _h in _heur.items():
                    _kw[_v] = _h({**_named, **_kw})
            _prep, _ = _nbx_launcher.prepare(_inner, _probe_args, _kw)
            return _prep.shared

        # The shrink stops at the backend's floor, not at 16: a candidate the
        # backend refuses is not a candidate.
        _cands, _m = [(BLOCK_M, BLOCK_N)], BLOCK_M
        while _m > max(16, _fa_min_tile()):
            _m //= 2
            _cands.append((_m, BLOCK_N))
        _sel, _read = _flash_tile_within_bound(_cands, _compiled_shared, _smem_budget)
        if _sel != (BLOCK_M, BLOCK_N):
            _need = _read.get((BLOCK_M, BLOCK_N))
            _log.debug(f"[flash] tile {(BLOCK_M, BLOCK_N)} "
                       + (f"needs {_need} bytes of shared memory and this device declares {_smem_budget}"
                          if _need is not None else "did not compile within the bound")
                       + f" - using {_sel}")
            BLOCK_M, BLOCK_N = _sel
            # the log-sum-exp and its scratch stay: rows rounded to the taller tile are whole tiles of its halves

    for rows, q_r, bias_r, o_r, lse_r, tmp_r in _flash_slices(_bias_rows, q, bias, o, lse, tmp):
        for n, q_n, k_n, v_n, bias_n, o_n, lse_n, tmp_n in axis_slices(batch, q_r, k, v, bias_r, o_r, lse_r, tmp_r,
                                                                          per=nheads):
            flash_attention_forward_kernel[(triton.cdiv(rows, BLOCK_M), n * nheads)](
                q_n, k_n, v_n, bias_n,
                o_n, lse_n, tmp_n,
                softmax_scale,
                q.stride(0), q.stride(1), q.stride(2),
                k.stride(0), k.stride(1), k.stride(2),
                v.stride(0), v.stride(1), v.stride(2),
                bias_r.stride(0), bias_r.stride(1), bias_r.stride(-2),
                o.stride(0), o.stride(1), o.stride(2),
                nheads, rows, seqlen_k, seqlen_q_rounded, headdim,
                seqlen_q // 32, seqlen_k // 32,  # cache keys
                BIAS_TYPE=bias_type,
                BLOCK_HEADDIM=BLOCK_HEADDIM,
                BLOCK_M=BLOCK_M,
                BLOCK_N=BLOCK_N,
                GQA_GROUPS=gqa_groups,
                QK_CHUNK=QK_CHUNK,
                WIDE_WEIGHTS=wide_weights,
                **_flash_launch_meta,
            )
    # Fully-masked-row guard at the SDPA-op level - parity with PyTorch's fused
    # SDPA backends (which NeuroBrix compiled mode uses as the numerical oracle).
    # A query row whose every key is masked (an additive attn_mask of -inf on ALL
    # keys - e.g. the Open-Sora-v2 VAE mid-block self-attention) has no finite
    # score, so the online-softmax flash kernel emits NaN/-inf for that row while
    # the efficient backend emits 0. Scrub it -> 0 HERE at the wrapper, NOT inside
    # the kernel: editing the @triton.jit body perturbs Triton register
    # allocation and changes the bit-exact result of EVERY attention (measured:
    # TinyLlama greedy output drifted with an in-kernel guard, byte-identical with
    # this one). Only an explicit additive mask can fully-mask a row (causal /
    # no-mask attention never does), so gate on attn_mask: inert (skipped) for
    # causal + plain self-attention, and a value-identity (nan_to_num on a finite
    # tensor) for any masked attention with no fully-masked row. posinf/neginf ->
    # 0 so a fully-masked row that resolves to -inf rather than NaN is also
    # zeroed. Behaviour-symmetric (R30) with the math path guard in
    # _math_attention.
    if attn_mask is not None:
        o = _ew.nan_to_num_wrapper(o, nan=0.0, posinf=0.0, neginf=0.0, inplace=True)
    return (o, _lse_rows(lse.narrow(2, 0, seqlen_q))) if return_lse else o


# ---------------------------------------------------------------------------
# The cost the math attention declares (M3, nbxtensor/docs/design/COST.md): its buffers in its order, read from the decisions
# it takes (the GEMM family's `linalg_wrappers.bmm_cost`, the element-wise and softmax declarations of `_cost`). A
# causal bias is the wrapper's cache (`_get_causal_bias`, built once per shape and kept): not this call's.
# ---------------------------------------------------------------------------

def math_attention_cost(q, k, v, mask=None, is_causal=False, native_bf16=None, force_accum=None,
                        contract_half: bool = False, unit=None, weights=None):
    """`_math_attention` on q [B, H, Tq, D], k [B, Hk, Tk, D], v [B, Hk, Tk, Dv] and an optional additive `mask`
    (`operand.Spec`s; q as the wrapper hands it, contiguous): the scores' product (`bmm_cost`, k walked by its strides),
    the scale (a new buffer, the product dropped), the bias added (a mask broadcast to the grouped scores and made
    dense at the scores' dtype, then the sum; the causal bias is the cached one), the softmax (`_cost.softmax`), the
    scores dropped, the probabilities cleaned in place, cast to `launch_keys.attention_weights_dtype` when they differ
    (`weights`: a planner's declaration for the device it plans, None the profile in force's), the output's
    product (`bmm_cost`, at the store `contract_half` names, False the conservative one, as the wrapper's argument),
    the probabilities dropped, the output cast to q's dtype when they differ."""
    from nbxtensor._impl.ops import _cost as C
    from nbxtensor._impl.ops import linalg_wrappers as _lw
    from nbxtensor.shape import contiguous_strides
    B, H, Tq, D = (int(d) for d in q.shape)
    Hk, Tk, Dv = int(k.shape[1]), int(k.shape[2]), int(v.shape[3])
    groups = H // Hk
    BH, M = B * Hk, groups * Tq
    st = C._Steps()
    held = {}

    def bind(name, index):
        old = held.get(name)
        held[name] = index
        if old is not None and old not in held.values():
            st.free(old)

    def drop(name):
        old = held.pop(name, None)
        if old is not None and old not in held.values():
            st.free(old)

    if mask is not None:
        _validate_attn_mask_dtype(parse_dtype(mask.dtype))
    bool_bias = None
    if mask is not None and not is_causal and mask.dtype == "bool":
        bbytes = _entries_held(mask.shape, mask.strides) * dtype_size(DType[q.dtype])
        bool_bias = st.alloc("bool mask as additive bias", bbytes)
    facts = dict(native_bf16=native_bf16, force_accum=force_accum, contract_half=contract_half, unit=unit)
    q3 = C.Spec((BH, M, D), contiguous_strides((BH, M, D)), q.dtype)
    ks = k.strides
    k3t = C.Spec((BH, D, Tk), (ks[1], ks[3], ks[2]), k.dtype)            # merged (B, Hk), transposed: a view
    # the scores are never under the contract, never fp16 (no graph op names them: `_math_attention`); the output's
    # product is under the contract
    s_cost = _lw.bmm_cost(q3, k3t, allow_strided_b=True, **dict(facts, contract_half=False, keep_range=True))
    scores_dt = next(b for b in s_cost.buffers if b.returned)
    sdt = None
    for name in ("float32", "float16", "bfloat16", "float64"):
        if scores_dt.nbytes == BH * M * Tk * dtype_size(DType[name]):
            sdt = name
            break
    out_idx = st.nest(s_cost, "scores")
    bind("scores", out_idx[0])
    sbytes = BH * M * Tk * dtype_size(DType[sdt])
    bind("scores", st.alloc("scores scaled", sbytes))
    if mask is not None and not is_causal:
        m = st.alloc("mask made dense at the scores' dtype", sbytes)
        bind("scores", st.alloc("scores with the mask", sbytes))
        st.free(m)
        if bool_bias is not None:
            st.free(bool_bias)
    elif is_causal and mask is None:
        bind("scores", st.alloc("scores with the causal bias", sbytes))
    p_cost = C.softmax(C.Spec.contiguous((BH, M, Tk), sdt), -1)
    p_idx = st.nest(p_cost, "softmax")
    bind("p", p_idx[0])
    drop("scores")
    pdt = sdt
    to = _lk.attention_weights_dtype(DType[sdt], DType[v.dtype], weights).name
    if pdt != to:
        bind("p", st.alloc("probabilities cast to the value's dtype", BH * M * Tk * dtype_size(DType[to])))
        pdt = to
    vs = v.strides
    v3 = C.Spec((BH, Tk, Dv), (vs[1], vs[2], vs[3]), v.dtype)
    o_cost = _lw.bmm_cost(C.Spec.contiguous((BH, M, Tk), pdt), v3, allow_strided_b=True, wide_a=pdt != v.dtype, **facts)
    o_idx = st.nest(o_cost, "output")
    bind("out", o_idx[0])
    drop("p")
    odt = next(b for b in o_cost.buffers if b.returned)
    if odt.nbytes != BH * M * Dv * dtype_size(DType[q.dtype]):
        bind("out", st.alloc("output cast to q's dtype", BH * M * Dv * dtype_size(DType[q.dtype])))
    out = held.pop("out")
    st.buffers[out][4] = True
    st.buffers[out][3] = None
    return st.done(2 * B * H * Tq * Tk * (D + Dv))


def chunked_math_attention_cost(q, k, v, chunk_rows: int, mask=None, is_causal=False, native_bf16=None,
                                force_accum=None, contract_half: bool = False, unit=None, weights=None):
    """`_math_attention_chunked`: the whole output at q's dtype, then per chunk of `chunk_rows` query rows (the last
    one shorter) the chunk's query made dense and its math attention (`math_attention_cost`, the chunk's mask rows),
    the chunk's result copied into the output. Python's lifetimes, as the wrapper has them: `q_c` and `o` are rebound,
    not dropped, so the next chunk's query is made while the previous one is alive, and the previous chunk's result
    lives until the next chunk's attention has RETURNED - the dearest chunk is the second, not the first (measured: one
    chunk's result short, 16 384 elements on the test's case)."""
    from nbxtensor._impl.ops import _cost as C
    B, H, Tq, D = (int(d) for d in q.shape)
    Dv = int(v.shape[3])
    if mask is not None:
        _validate_attn_mask_dtype(parse_dtype(mask.dtype))
    st = C._Steps()
    bool_bias = None
    mask_chunk_dtype = None if mask is None else mask.dtype
    by_rows = (mask is not None and len(mask.shape) > 1 and int(mask.shape[-2]) > 1
               and int(mask.strides[-2]) != 0)     # `_mask_has_rows`
    if mask is not None and not is_causal and mask.dtype == "bool" and not by_rows:
        bool_bias = st.alloc("bool mask as additive bias",
                             _entries_held(mask.shape, mask.strides) * dtype_size(DType[q.dtype]))
        mask_chunk_dtype = q.dtype
    st.alloc("output", B * H * Tq * Dv * dtype_size(DType[q.dtype]), returned=True)
    rows, q0 = [], 0
    while q0 < Tq:
        rows.append(min(int(chunk_rows), Tq - q0))
        q0 += rows[-1]
    prev_q, prev_o = None, []
    for n, c in enumerate(rows):
        start = sum(rows[:n])
        # q[:, :, q0:q0 + c, :].contiguous(): a copy unless the slice already lies row-major
        sliced = C.Spec(tuple((B, H, c, D)), tuple(q.strides), q.dtype)
        qi = C._contiguous_copy(st, sliced, f"chunk {n}'s query made dense")
        if prev_q is not None:
            st.free(prev_q)                          # the previous q_c, rebound
        prev_q = qi
        qc = C.Spec.contiguous((B, H, c, D), q.dtype)
        if is_causal and mask is None:
            # the cached causal bias, built once in float32, handed to each chunk as its rows: an explicit mask
            m = C.Spec.contiguous((c, int(k.shape[2])), "float32")
        else:
            m = None if mask is None else C.Spec.contiguous(tuple(mask.shape[:-2]) + (c, int(mask.shape[-1])),
                                                            mask_chunk_dtype)
            if m is not None and m.dtype == "bool":      # converted for the chunk on the entries it holds
                m = C.Spec(m.shape, tuple(mask.strides), "bool")
        outs = st.nest(math_attention_cost(qc, k, v, m, False, native_bf16, force_accum, contract_half, unit, weights),
                       f"chunk {n} (rows {start}..{start + c})")
        for i in prev_o:
            st.free(i)                               # the previous chunk's result, rebound once this one returned
        prev_o = outs
    for i in prev_o:
        st.free(i)
    if prev_q is not None:
        st.free(prev_q)
    if bool_bias is not None:
        st.free(bool_bias)
    return st.done(2 * B * H * Tq * int(k.shape[2]) * (D + Dv))


def _flash_mask_spec(mask, B: int, H: int, Tq: int, Tk: int):
    """The mask's `operand.Spec` as the flash route broadcasts it: [B, H, Tq, Tk], stride 0 on every axis it is constant
    over ([Tq, Tk], [B, Tq, Tk] and [B, H, Tq, Tk] masks)."""
    from nbxtensor._impl.ops import _cost as C
    shape, strides = [int(d) for d in mask.shape], [int(d) for d in mask.strides]
    if len(shape) == 3:
        shape.insert(1, 1)
        strides.insert(1, 0)
    lead = 4 - len(shape)
    shape, strides = [1] * lead + shape, [0] * lead + strides
    want = (B, H, Tq, Tk)
    return C.Spec(want, tuple(0 if d == 1 and w > 1 else t for d, w, t in zip(shape, want, strides)), mask.dtype)


def flash_attention_cost(q, k, v, budget_bytes: int, mask=None, is_causal=False, native_bf16=None, force_accum=None,
                         contract_half: bool = False, unit=None, min_chunk_rows=None, max_chunks=None, weights=None):
    """The flash route of `scaled_dot_product_attention_wrapper` on q [B, H, Tq, D], k [B, Hk, Tk, D], v [B, Hk, Tk, D]
    (`operand.Spec`s at the dtypes the route aligned, q contiguous), on a device whose math attention may hold
    `budget_bytes` of scores: k and v made dense, the mask's bias, the output, the fp32 log-sum-exp, and its scratch
    off the matrix unit (`launch_keys.unit_flash`; `unit` as there). The output's masked rows are cleaned in place.

    The bias of a floating mask is the mask itself; of a boolean one, its conversion at q's dtype on the entries it
    holds, whole up to the bound and two slices of rows past it (`_bias_slice_rows`): a longer mask can cost less than
    a shorter one that is still converted whole. A key axis that is not unit-stride adds a dense copy. The causal and
    the zero bias are the wrapper's caches: not this call's. The log-sum-exp's rows are rounded to the tallest tile.

    A head dim the kernel does not run at (`launch_keys.flash_headdim_detour`) pays its three padded operands, the
    route the padded call takes and the narrowed output; `min_chunk_rows` and `max_chunks` are that route's (the
    profile's in force when None), as `native_bf16`, `force_accum`, `contract_half` and `weights` are its products'."""
    from nbxtensor._impl.ops import _cost as C
    B, H, Tq, D = (int(d) for d in q.shape)
    Hk, Tk, Dv = int(k.shape[1]), int(k.shape[2]), int(v.shape[3])
    if mask is not None:
        _validate_attn_mask_dtype(parse_dtype(mask.dtype))
    st = C._Steps()
    _contiguous = C._contiguous_copy
    _contiguous(st, k, "k made dense")
    _contiguous(st, v, "v made dense")
    flops = 2 * B * H * Tq * Tk * (D + Dv)

    wide = _lk.flash_headdim_detour(D)
    if wide != D:
        pad, padded, held = wide - D, [], []
        for name, x in (("q", q), ("k", k), ("v", v)):
            zeros = C.Spec.contiguous(tuple(x.shape[:-1]) + (pad,), x.dtype)
            dense = C.Spec.contiguous(tuple(x.shape[:-1]) + (int(x.shape[-1]) + pad,), x.dtype)
            z = st.alloc(f"{name}'s zero columns", zeros.nbytes)
            held.append(st.alloc(f"{name} padded", dense.nbytes))
            st.free(z)
            st.moved += 2 * dense.nbytes
            padded.append(dense)
        dq, dk, dv = (DType[x.dtype] for x in padded)
        route, rows = _lk.sdpa_route(
            B, H, Tq, Tk, wide, Dv + pad, budget_bytes,
            _sdpa_math_min_chunk_rows() if min_chunk_rows is None else min_chunk_rows,
            _sdpa_math_max_chunks() if max_chunks is None else max_chunks,
            unit_flash=_lk.unit_flash_takes(wide, dq, dk, dv, unit))
        facts = dict(mask=mask, is_causal=is_causal, native_bf16=native_bf16, force_accum=force_accum,
                     contract_half=contract_half, unit=unit, weights=weights)
        if route == "math":
            inner = math_attention_cost(*padded, **facts)
        elif route == "chunked":
            inner = chunked_math_attention_cost(*padded, rows, **facts)
        else:
            inner = flash_attention_cost(*padded, budget_bytes, **facts)
        st.nest(inner, "padded call")
        for i in held:
            st.free(i)
        out_bytes = B * H * Tq * Dv * dtype_size(DType[q.dtype])
        st.alloc("output", out_bytes, returned=True)
        st.moved += 2 * out_bytes
        return st.done(flops)

    size = dtype_size(DType[q.dtype])
    rows, slice_bytes, slice_dense = 0, 0, 0
    if mask is not None:
        m = _flash_mask_spec(mask, B, H, Tq, Tk)
        if m.dtype == "bool":
            rows = _bias_slice_rows(m.shape, m.strides, DType[q.dtype], budget_bytes)
            held = _entries_held(m.shape, m.strides) * size
            keys_broadcast = Tk > 1 and int(m.strides[3]) == 0
            if rows:
                slice_bytes, slice_dense = held // Tq, B * H * Tk * size if keys_broadcast else 0
            else:
                st.alloc("boolean mask as additive bias", held)
                if keys_broadcast:
                    st.alloc("bias made dense", B * H * Tq * Tk * size)
        elif int(m.strides[3]) != 1:
            _contiguous(st, m, "bias made dense")
    st.alloc("output", B * H * Tq * D * size, returned=True)
    on_unit = _lk.unit_flash(D, DType[q.dtype], DType[k.dtype], DType[v.dtype], unit) is not None
    lse_bytes = B * H * math.ceil(Tq / _FLASH_TILE_ROWS) * _FLASH_TILE_ROWS * 4
    st.alloc("log-sum-exp", lse_bytes)
    if not on_unit:
        st.alloc("log-sum-exp scratch", lse_bytes)
    # `_flash_slices`: the next slice's bias is made while the last one is bound
    part = dense = None
    for start in range(0, Tq, rows) if rows else ():
        n = min(rows, Tq - start)
        new = st.alloc("a slice of the mask as additive bias", n * slice_bytes)
        st.free(part)
        part = new
        if slice_dense:
            new = st.alloc("a slice of the bias made dense", n * slice_dense)
            st.free(dense)
            dense = new
    st.moved += sum(C.Spec.contiguous(tuple(x.shape), x.dtype).nbytes for x in (q, k, v)) + B * H * Tq * D * size
    return st.done(flops)
