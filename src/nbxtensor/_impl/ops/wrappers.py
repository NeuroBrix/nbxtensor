"""Triton Kernel Wrappers - triton mode execution layer.

Each wrapper:
  1. Receives Tensor
  2. Allocates output via the tensor module's empty (cudaMalloc)
  3. Launches @triton.jit kernel
  4. Returns Tensor

Dependencies: triton, Tensor. Used exclusively by dispatch.py.
"""

import nbxtensor.tensor as _nt
import os
import triton
import nbxtensor._impl.ops._launch_seam  # noqa: F401  this module's launches go through nbxtensor's launcher
# The bucket of a request-dependent key dimension (kernels/autotune_bucket.py): the key
# carries the bucket's top, the kernel runs the true size (the maintainer's decision, 2026-09-21).
from nbxtensor.ops.autotune_bucket import bucket_of as _bucket_of
from nbxtensor.ops import launch_keys as _lk

from nbxtensor.tensor import Tensor
from nbxtensor.dtype.nbx_dtype import DType, dtype_size
from nbxtensor.memory.allocator import DeviceAllocator
from nbxtensor.backend.runtime import set_device
from nbxtensor.shape import MAX_NDIM as _NBX_MAX_NDIM, broadcast_shapes, max_linear_offset
from nbxtensor.dtype.itemsize import canonical_name, kind, storage_dtype
from nbxtensor.dtype.promotion import binary_result, float_math_input, scalar_result, zero_dim_result
from nbxtensor.dtype.nbx_dtype import parse_dtype
from nbxtensor.backend.capabilities import fa_min_tile as _fa_min_tile
from nbxtensor.backend.capabilities import reduce_tile_max as _reduce_tile_max
from nbxtensor.backend.capabilities import backend_has_fp64 as _backend_has_fp64
from nbxtensor.backend.faults import device_fault_buffer, device_fault_code_cached, fault_channel
from nbxtensor.tensor import _upload_int64_array as _nbx_upload_int64, _saturating_cast as _nbx_saturating_cast
from nbxtensor._impl.ops._configs import sdpa_block_ceiling as _sdpa_block_ceiling
from nbxtensor._impl.ops._configs import sdpa_launch_meta as _sdpa_launch_meta
from nbxtensor._impl.ops.matrix_units import matrix_unit as _matrix_unit
from nbxtensor._impl.ops._configs import matrix_unit_mm_tile as _matrix_unit_mm_tile
from nbxtensor._impl.ops._configs import largest_tile_within_smem as _largest_tile_within_smem
from nbxtensor.backend import launcher as _nbx_launcher

# Route this module's kernel[grid] sites through the engine's launcher.
#
# `kernels/dispatch.py` already calls install(), and for a full engine run
# that is enough. It is not enough for anything that reaches a wrapper
# WITHOUT going through dispatch - a unit test, a tool, a probe - which then
# silently runs upstream Triton's launch path instead of the engine's, and
# on a backend whose upstream driver cannot load our artifacts it simply
# fails. Worse, whether it happened depended on whether some earlier import
# in the same process had pulled dispatch: nine kernels tests changed state
# on 2026-09-06 because an unrelated import reordered.
#
# install() is idempotent and honours NBX_LAUNCHER=triton, so the
# differential arm is unaffected. The launch sites live in this module; the
# routing of those sites belongs with them.
from nbxtensor.backend.launcher import install as _install_launcher
import logging
from nbxtensor.backend.runtime import gpu_backend as _gpu_backend
_log = logging.getLogger(__name__)

_install_launcher()


_FLOOR_CONFLICTS_SAID = set()


def _announce_floor_over_ceiling(clamped, taken, floor) -> None:
    """Say, once per (clamped, floor) pair, that a profile row lost to the floor.

    Once per pair and not per call: attention wrappers run thousands of times
    a decode, and a line repeated thousands of times is a line the next
    reader has learned to skip - the same rule as the autotune exclusions.
    """
    token = (clamped, floor)
    if token in _FLOOR_CONFLICTS_SAID:
        return
    _FLOOR_CONFLICTS_SAID.add(token)
    _log.debug(f"[SDPA_TILE] the profile ceiling proposed {clamped} but this "
               f"backend's attention lowering refuses tile dimensions under "
               f"{floor}; using {taken}. The profile row promises a tile the "
               f"backend will not lower - the row should be raised or scoped to "
               f"the template path that measured it.")


def _autotune_headroom_guard(launch):
    """Wrap an autotuned kernel launch (`kernel[grid]`) against the ONE
    device allocation the engine does not own: the Triton autotuner's
    benchmark buffer (its cache-flush scratch, sized from the device file's
    last-level cache and taken at the device's first bench). On an edge row the allocator pool
    and the deferred dead-tensor queues may hold the headroom that
    allocation needs - the pool flushes on OUR malloc failures only.
    On an out-of-memory failure of the launch, return the pool to the
    driver, drain the registered reclaimers, say so once, and retry the
    launch ONCE; a second failure raises unchanged. Zero cost on the
    cached-key path (one try/except around the call). 2026-09-02,
    xlong int4 row: the first attention chunk's autotune bench found
    121 MiB free on a 32 GB card.

    A compile worker's answer (`backend/compile_bound`) is never read as
    a refused buffer, whatever its text: it carried the worker's
    "out of memory" and was retried here as one (the V100-32GB certify
    run of 2026-12-04); the sweep answers it itself."""
    from nbxtensor.backend import compile_bound as _cb
    _worker_answers = (_cb.CompileWorkerDied, _cb.CompileRefused, _cb.CompileUnbounded)

    def _run(*args, **kwargs):
        try:
            return launch(*args, **kwargs)
        except RuntimeError as exc:
            if isinstance(exc, _worker_answers) or "out of memory" not in str(exc).lower():
                raise
            freed = DeviceAllocator.release_cached()
            reclaimed = 0
            try:
                dev = DeviceAllocator.get_device()
            except Exception:
                dev = None
            for hook in list(getattr(DeviceAllocator, "_oom_reclaim_hooks", ())):
                try:
                    reclaimed += int(hook(dev, 0) or 0)
                except Exception as hook_err:
                    _log.warning(f"[AUTOTUNE_HEADROOM] reclaim hook error: {hook_err}")
            _log.warning(f"[AUTOTUNE_HEADROOM] the autotune benchmark buffer was refused "
                       f"({str(exc).splitlines()[0][:90]}); pool flushed {freed / 2**20:.0f}MB, "
                       f"reclaimers freed {reclaimed / 2**20:.0f}MB - retrying the launch once")
            return launch(*args, **kwargs)
    return _run

# === Activations ===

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

# === Unary element-wise ===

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

# === Binary element-wise ===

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

# === Comparisons ===

from nbxtensor._impl.ops.gt import gt_forward_kernel, gt_scalar_kernel
from nbxtensor._impl.ops.ge import ge_forward_kernel, ge_scalar_kernel
from nbxtensor._impl.ops.lt import lt_forward_kernel, lt_scalar_kernel
from nbxtensor._impl.ops.eq import eq_forward_kernel, eq_scalar_kernel
from nbxtensor._impl.ops.ne import ne_forward_kernel, ne_scalar_kernel

# === Normalization ===

from nbxtensor._impl.ops.layernorm import layer_norm_forward_kernel
from nbxtensor._impl.ops.rmsnorm import rms_norm_forward_kernel

# === Softmax ===

from nbxtensor._impl.ops.softmax import softmax_forward_kernel, softmax_forward_looped_kernel

# === Matmul ===

from nbxtensor._impl.ops.matmul import matmul_kernel, addmm_kernel
from nbxtensor._impl.ops._autotune_policy import NBX_FORCE_FP32_ACCUM

# === Fused MoE ===

from nbxtensor._impl.ops.fused_moe import fused_moe_kernel, silu_and_mul_kernel, silu_mul_split_kernel
from nbxtensor._impl.ops.dtype_convert import bf16_to_fp16_kernel

# === Embedding ===

from nbxtensor._impl.ops.embedding import embedding_kernel, EMBEDDING_OOB

# === Reductions ===

from nbxtensor._impl.ops.sum import sum_forward_kernel
from nbxtensor._impl.ops.mean import mean_forward_kernel
from nbxtensor._impl.ops.amax import amax_forward_kernel

# === GLU ===

from nbxtensor._impl.ops.glu import glu_forward_kernel

# === New kernels (Phase 2) ===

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

# === Simple element-wise (Phase 3) ===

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

# === Phase 4: Remaining kernels ===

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

# === Phase 5: RoPE, spatial, RNG, remaining ===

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

# === Phase 6: Video + Audio ops ===

from nbxtensor._impl.ops.upsample_nearest3d import upsample_nearest3d_kernel
from nbxtensor._impl.ops.weight_norm import weight_norm_kernel_first, weight_norm_kernel_last
from nbxtensor._impl.ops.repeat_interleave import repeat_interleave_tensor_kernel

# An element-wise launch's tile and warps: its element count's class, certified (`ops/elementwise_launch.py`).
from nbxtensor._impl.ops.elementwise_launch import ew_meta as _ew_meta, ew_grid as _ew_grid


# The process's compute settings (compute dtype, native bfloat16, hardware profile) live in ONE
# record, `nbxtensor.dtype.policy.Compute`; these names are its doors, imported (the same functions), never copies.
from nbxtensor.dtype.policy import (compute as _compute, set_compute as _set_compute,  # noqa: E402,F401
                                    has_native_bf16, set_compute_dtype, get_compute_dtype)


def set_hardware_profile(profile) -> None:
    """Bind the application's hardware profile (any object with `has_native_bf16` and `devices`, each with `brand`
    and `architecture`; None changes nothing): `Compute.hardware_profile` and `Compute.native_bf16` from it, and the
    kernels' float64 capability, the backend's own fact (`device_facts.kernels_carry_fp64`), declared to the
    capabilities the Python-scalar promotion (`_result_dtype`) and the cast door ask; an application that states it
    otherwise sets it after this call (`capabilities.set_backend_has_fp64`). (API.md section 11: a NeuroBrix notion,
    going back to the engine.)"""
    if profile is None:
        return
    _set_compute(hardware_profile=profile, native_bf16=bool(getattr(profile, "has_native_bf16", True)))
    from nbxtensor.backend.device_facts import kernels_carry_fp64
    from nbxtensor.backend.capabilities import set_backend_has_fp64
    set_backend_has_fp64(kernels_carry_fp64())


def get_hardware_profile():
    """`Compute.hardware_profile`: the profile `set_hardware_profile` was given, or None."""
    return _compute().hardware_profile


# --- Fixed block sizes for kernels without @triton.autotune ---
_MM_BM, _MM_BN, _MM_BK = 64, 64, 32      # matmul / addmm / baddbmm
_MM_GROUP = 8                              # matmul GROUP_M
_CONV_BHW, _CONV_OUTF, _CONV_INF = 64, 64, 32  # conv2d
_BILINEAR_BX, _BILINEAR_BY = 16, 16       # upsample_bilinear2d


# ===========================================================================
# UNIVERSAL LAUNCH LAYER
#
# Handles broadcasting, device context, scalar tensors, and contiguity
# for ALL Triton kernel wrappers. One place, all concerns, all ops.
# ===========================================================================

def _to_scalar(x):
    """Extract Python scalar from 0-d tensor or scalar."""
    if isinstance(x, (int, float, bool)):
        return x
    if hasattr(x, 'ndim') and x.ndim == 0:
        if os.environ.get("NBX_SCALAR_DIAG") == "1":
            import traceback as _tb
            site = next((f"{_f.name}@{_f.lineno}" for _f in
                         reversed(_tb.extract_stack()[:-1])
                         if "wrappers.py" in _f.filename), "?")
            _log.debug(f"[SCALAR_DIAG] device-0d .item() via {site} "
                       f"dtype={getattr(x, 'nbx_dtype', '?')}")
        return x.item()
    if hasattr(x, 'numel') and x.numel() == 1:
        if os.environ.get("NBX_SCALAR_DIAG") == "1":
            import traceback as _tb
            site = next((f"{_f.name}@{_f.lineno}" for _f in
                         reversed(_tb.extract_stack()[:-1])
                         if "wrappers.py" in _f.filename), "?")
            _log.debug(f"[SCALAR_DIAG] device-1el .item() via {site} "
                       f"shape={getattr(x, 'shape', '?')}")
        return x.item()
    return x


def _is_scalar(x):
    """Check if x is a scalar (Python number or 0-d tensor)."""
    if isinstance(x, (int, float, bool)):
        return True
    if hasattr(x, 'ndim') and x.ndim == 0:
        return True
    return False


def _accumulator(x):
    """The dtype a reduction of `x` accumulates in: float64 for a float64 `x`, float32 for every other."""
    return DType.float64 if x._dtype == DType.float64 else DType.float32


def _sum_accumulator(x):
    """The dtype a sum or a scan of `x` carries its partial sums in: whole numbers stay whole (a float32 sum of integers is
    wrong past 2^24), a float64 `x` stays float64, every other float is summed in float32."""
    return _accumulator(x) if x.is_floating_point() else DType.int64


def _is_whole(t) -> bool:
    """Whether `t` holds whole numbers (int or uint; a bool is neither)."""
    return kind(canonical_name(t._dtype)) in ("int", "uint")


def _is_whole_or_bool(t) -> bool:
    return _is_whole(t) or t._dtype == DType.bool_


def _number(t, v):
    """The number `v` as a kernel over `t`'s elements takes it: whole beside whole numbers (as fp32 it was wrong past
    2^24), a float otherwise."""
    if _is_whole(t) and v == v and abs(v) != float("inf") and v == int(v):
        return int(v)
    return float(v)


_PAST_FP32 = 2.0 ** 128 - 2.0 ** 103                         # the first magnitude fp32 rounds to an infinity


def _operand(t, v):
    """The number `v` as the operand of an element-wise op over `t`: `_number`, and an infinity when it is past fp32
    (a kernel over fp64 takes its numbers in fp64). A value to write (`masked_fill`, a pad, a clamp) is not one."""
    v = _number(t, v)
    if type(v) is float and abs(v) >= _PAST_FP32 and t._dtype != DType.float64:
        return math.copysign(math.inf, v)
    return v


def _factor(t, alpha):
    """The factor `alpha` of an `alpha * tensor`: whole beside whole numbers, as it was given beside floats."""
    return _number(t, alpha) if _is_whole(t) else alpha


def _ensure_cuda(t):
    """Ensure CUDA runtime device matches tensor device."""
    set_device(t)
    return t


def _wider_dtype(a_dtype, b_dtype):
    """The dtype a binary element-wise op computes in: nbxtensor's one rule (`dtype.promotion.binary_result`)."""
    if a_dtype == b_dtype:
        return a_dtype
    return parse_dtype(binary_result(canonical_name(a_dtype), canonical_name(b_dtype)))


def _result_dtype(a, b):
    """The DType a binary element-wise op of `a` and `b` computes and writes in, at least one of them a tensor: two
    tensors with dimensions `binary_result`, a tensor with dimensions and a 0-d one `zero_dim_result`, a tensor and a
    Python scalar `scalar_result` - `dtype.promotion`, the one rule. A float64 or complex128 result of a tensor and a
    Python scalar (a float64 tensor's own dtype included) is held as the backend stores it (`storage_dtype`: float32
    or complex64 where its kernels have no float64)."""
    if not hasattr(a, "_dtype"):
        a, b = b, a
    if not hasattr(b, "_dtype"):
        name = scalar_result(canonical_name(a._dtype), _to_scalar(b))
        if storage_dtype(name, stores_fp64=False) != name:
            name = storage_dtype(name, _backend_has_fp64())
        return parse_dtype(name)
    if (a.ndim == 0) != (b.ndim == 0):
        t, z = (b, a) if a.ndim == 0 else (a, b)
        return parse_dtype(zero_dim_result(canonical_name(t._dtype), canonical_name(z._dtype)))
    return _wider_dtype(a._dtype, b._dtype)


def _is_complex(*operands) -> bool:
    """True when one of `operands`, tensor or Python number, is complex."""
    return any(x.is_complex() if isinstance(x, Tensor) else isinstance(x, complex) for x in operands)


def _refuse_complex(op: str, *operands) -> None:
    """A kernel over real numbers would read the two parts of a complex one as two elements."""
    for x in operands:
        if _is_complex(x):
            held = canonical_name(x._dtype) if isinstance(x, Tensor) else "complex"
            raise TypeError(f"{op}: an operand holds {held}; it takes real numbers")


def _prepare_unary(x):
    """Prepare a single tensor for kernel launch."""
    x = x.contiguous()
    set_device(x)
    return x, x.numel(), None


def _spread_first_operand(a, b):
    """A scalar or 0-d first operand of a non-commutative op, spread to `b`'s shape on `b`'s device at the result
    dtype: the op then runs on two tensors and `a` keeps its place (`2.5 - t` is never computed as `t - 2.5`)."""
    if isinstance(a, Tensor) and a._device != "cpu":
        refuse_apart("binary", input=a, other=b)
    set_device(b)
    dtype = _result_dtype(a, b)
    if isinstance(a, Tensor) and (a._device, getattr(a, "_device_idx", None)) == (
            b._device, getattr(b, "_device_idx", None)):
        return a.to(dtype).expand(*b.shape)
    return _one_entry(_to_scalar(a), b, dtype).expand(*b.shape)


def _one_entry(number, beside, dtype):
    """`number` as a tensor of one element on `beside`'s device, of its rank: what a walk reads at stride 0."""
    return _nt._fill_number(_nt.empty((1,) * beside.ndim, dtype, beside.device), number, "operand")


def _keep_first_operand(a, b):
    """`a`, spread over `b`'s shape as a view when it is the scalar of a non-commutative op whose `b` is not one."""
    if not _is_scalar(a) or not isinstance(b, Tensor):
        return a
    host_0d_over_device = isinstance(a, Tensor) and a._device == "cpu" and b._device != "cpu"
    if not _is_scalar(b) or not isinstance(a, Tensor) or host_0d_over_device:
        return _spread_first_operand(a, b)
    return a


def _walk(operands, shape):
    """The operands of one element-wise launch over `shape`, and how its kernel reads them: (operands, None) when every
    one is contiguous at that shape (the flat kernels), else the operands spread as VIEWS and (shape buffer, stride
    buffers in the operands' order, rank), which the kernels of `binary_strided.py` walk: an operand smaller than the
    answer costs its own bytes and never the answer's. A rank past `_NBX_MAX_NDIM` is copied."""
    shape = tuple(shape)
    if all(tuple(t.shape) == shape and t.is_contiguous() for t in operands):
        return list(operands), None
    views = [t if tuple(t.shape) == shape else t.expand(*shape) for t in operands]
    if len(shape) > _NBX_MAX_NDIM:
        return [t.contiguous() for t in views], None
    card = views[0]._device_idx
    set_device(views[0])
    return views, (_nbx_upload_int64(shape or (1,), card),
                   [_nbx_upload_int64(tuple(t._strides) or (0,), card) for t in views], max(len(shape), 1))


def _prepare_binary(a, b, commutative=True):
    """Prepare two tensors for a binary element-wise kernel.

    UNIVERSAL CONTRACT:
      - Scalar position normalized: tensor ALWAYS in `a`, scalar ALWAYS in `b`; a scalar or 0-d `a` of a
        non-commutative op (`commutative=False`) is never moved: it is spread to `b`'s shape (`_keep_first_operand`)
      - Dtype aligned: the tensor (both tensors) at the result dtype `_result_dtype` gives
      - Device aligned: both on same GPU
      - Shape broadcast: two tensors are read at the common shape by `_walk`, a smaller or strided one in place;
        beside a scalar the tensor is contiguous

    Returns: (a, b_or_scalar, output, n_elements, walk, is_scalar)
    When is_scalar=True: a is tensor, b is Python scalar (int/float/bool).
    """
    _refuse_complex("a binary operation over the reals", a, b)
    # --- Scalar path: normalize so tensor=a, scalar=b ---
    # Device-resident 0-d operands stay ON DEVICE (is_scalar="dev"):
    # the host .item() here was 1,196 syncs per Ming request and made
    # the denoiser bucket replay-ineligible (per-step timestep baked
    # into launch scalars). The *_scalar_dev kernels load the scalar
    # in-register with bit-exact host-path arithmetic (2026-08-15).
    def _dev_scalar(x):
        # the allocator's own token lives in _device ('cuda' for any card,
        # 'cpu' for the host); t.device is the public Device.
        if not (isinstance(x, Tensor) and getattr(x, 'ndim', None) == 0
                and str(getattr(x, '_device', 'cpu')).startswith('cuda')):
            return False
        # A float64 scalar on a backend whose kernels have no float64 is not loaded, it is misread: the *_scalar_dev
        # kernels' f64 load left the output unwritten on Metal (2026-12-13). Refused by name, as the cast door refuses
        # it (`backend_has_fp64`, asked only when fp64 is in play).
        if x._dtype == DType.float64 and not _backend_has_fp64():
            raise RuntimeError(
                f"ZERO FALLBACK: a float64 0-d device scalar on the '{_gpu_backend()}' backend, whose kernels have "
                f"no float64: the device-scalar kernels would read it as garbage. Pass the scalar as a host value, "
                f"or place it at a dtype this backend has.")
        return True

    def _number_over_0d():
        return not isinstance(a, Tensor) and isinstance(b, Tensor)

    def _host_0d_over_device():
        return (
            isinstance(a, Tensor) and a.ndim == 0 and a._device == "cpu"
            and isinstance(b, Tensor) and b._device != "cpu"
        )

    if not commutative:
        a = _keep_first_operand(a, b)

    if _is_scalar(b) and not _number_over_0d() and not _host_0d_over_device():
        if isinstance(b, Tensor) and b._device != "cpu":
            refuse_apart("binary", input=a, other=b)
        set_device(a)
        a = a.to(_result_dtype(a, b)).contiguous()
        output = _nt.empty_like(a)
        if _dev_scalar(b):
            return a, b, output, a.numel(), None, "dev"
        return a, _to_scalar(b), output, a.numel(), None, True

    if _is_scalar(a):
        # Swap: tensor goes to `a`, scalar goes to `b`
        if isinstance(a, Tensor) and a._device != "cpu":
            refuse_apart("binary", input=a, other=b)
        set_device(b)
        b = b.to(_result_dtype(a, b)).contiguous()
        output = _nt.empty_like(b)
        if _dev_scalar(a):
            return b, a, output, b.numel(), None, "dev"
        return b, _to_scalar(a), output, b.numel(), None, True

    # --- Two-tensor path ---
    refuse_apart("binary", input=a, other=b)

    # 1) Align dtypes (upcast to wider)
    common_dtype = _wider_dtype(a._dtype, b._dtype)
    if a._dtype != common_dtype:
        a = a.to(common_dtype)
    if b._dtype != common_dtype:
        b = b.to(common_dtype)

    # 2) Broadcast shapes
    out_shape = tuple(broadcast_shapes(a.shape, b.shape))
    (a, b), walk = _walk((a, b), out_shape)
    set_device(a)
    output = _nt.empty(out_shape, a._dtype, a.device)
    return a, b, output, output.numel(), walk, False


def _prepare_binary_strided(a, b):
    """The two-tensor case read by strides: (a, b, output, n, shape_buf, a_strides_buf,
    b_strides_buf, NDIM) with both operands broadcast to the common shape as VIEWS -
    no `expand(...).contiguous()` transient. Returns (None, a, b) when the flat path
    applies (both contiguous at the same shape: the flat kernel's indexing is cheaper),
    with a and b ALREADY aligned in dtype and device so the caller's `_prepare_binary`
    casts nothing twice (the first form did: 45 casts a token on TinyLlama, 2026-09-08).
    The dtype cast stays a copy (an in-kernel widen moves the compiler's contraction -
    the RoPE lesson, 2026-09-07)."""
    if _is_scalar(a) or _is_scalar(b) or not (hasattr(a, "_dtype") and hasattr(b, "_dtype")):
        return None, a, b
    refuse_apart("binary", input=a, other=b)
    common_dtype = _wider_dtype(a._dtype, b._dtype)
    if a._dtype != common_dtype:
        a = a.to(common_dtype)
    if b._dtype != common_dtype:
        b = b.to(common_dtype)
    out_shape = tuple(broadcast_shapes(a.shape, b.shape))
    (a, b), walk = _walk((a, b), out_shape)
    if walk is None:
        return None, a, b
    shape_buf, (a_st, b_st), ndim = walk
    output = _nt.empty(out_shape, a._dtype, f"{_gpu_backend()}:{a._device_idx}")
    return a, b, output, output.numel(), shape_buf, a_st, b_st, ndim


def _prepare_scalar_strided(a, b):
    """The tensor-and-host-scalar case with a strided tensor: (tensor, scalar, output, n,
    shape_buf, strides_buf, NDIM), the tensor read in place by the strided scalar kernel -
    or None when the flat path applies (a contiguous tensor, a device-resident 0-d
    scalar, whose kernel reads it in-register, or a result dtype other than the tensor's:
    the flat path casts). A chunk of an adaLN vector, `1 + scale` on a
    (2, 1, 1152) slice of (2, 6, 1152), used to be copied contiguous per modulation."""
    if _is_scalar(a) and not _is_scalar(b):
        a, b = b, a
    if not (_is_scalar(b) and hasattr(a, "_strides")) or a.is_contiguous():
        return None
    if isinstance(b, Tensor):          # a device-resident 0-d scalar: the *_scalar_dev kernels' path
        return None
    if _result_dtype(a, b) != a._dtype:
        return None
    ndim = max(a.ndim, 1)
    if ndim > _NBX_MAX_NDIM:
        return None
    shape = tuple(a.shape) or (1,)
    st = tuple(a._strides) or (0,)
    set_device(a)
    output = _nt.empty(tuple(a.shape), a._dtype, f"{_gpu_backend()}:{a._device_idx}")
    return (a, _to_scalar(b), output, output.numel(),
            _nbx_upload_int64(shape, a._device_idx), _nbx_upload_int64(st, a._device_idx), ndim)


def _prepare_comparison(a, b):
    """Prepare two tensors for a comparison kernel (output is bool).

    Same guards and same returns as _prepare_binary (dtype align, device align,
    broadcast read by `_walk`) but the output tensor is always bool dtype: two
    vectors spread over a table cost the table's booleans and nothing else. A
    0-d operand of the device is walked too, at stride 0.

    CONTRACT: when is_scalar=True, tensor is in `a`, scalar is in `b`. The swap of a Python scalar `a` keeps the
    meaning of a symmetric comparison only: an ordered one (lt, le, gt, ge) mirrors itself before coming here.
    """
    _refuse_complex("a comparison over the reals", a, b)
    if _is_scalar(b) and (not isinstance(b, Tensor) or b._device == "cpu") and isinstance(a, Tensor):
        set_device(a)
        a = a.contiguous()
        output = _nt.empty(a.shape, DType.bool_, device=a.device)
        return a, _to_scalar(b), output, a.numel(), None, True

    if _is_scalar(a) and (not isinstance(a, Tensor) or a._device == "cpu") and isinstance(b, Tensor):
        # Swap: tensor goes to `a`, scalar goes to `b`
        set_device(b)
        b = b.contiguous()
        output = _nt.empty(b.shape, DType.bool_, device=b.device)
        return b, _to_scalar(a), output, b.numel(), None, True

    refuse_apart("comparison", input=a, other=b)

    # Align dtypes for comparison (both must be same type for the kernel)
    common_dtype = _wider_dtype(a._dtype, b._dtype)
    if a._dtype != common_dtype:
        a = a.to(common_dtype)
    if b._dtype != common_dtype:
        b = b.to(common_dtype)

    out_shape = tuple(broadcast_shapes(a.shape, b.shape))
    (a, b), walk = _walk((a, b), out_shape)
    set_device(a)
    output = _nt.empty(out_shape, DType.bool_, device=a.device)
    return a, b, output, output.numel(), walk, False


def _nbx_to_numpy(t):
    """Generic Tensor → numpy (D2H)."""
    import numpy as np
    nb_dtype_to_np = {
        DType.float32: np.float32,
        DType.float16: np.float16,
        DType.int32:   np.int32,
        DType.int64:   np.int64,
    }
    dt = t.nbx_dtype
    if dt == DType.bfloat16:
        t = t.to(DType.float32)
        dt = DType.float32
    np_dtype = nb_dtype_to_np.get(dt)
    if np_dtype is None:
        t = t.to(DType.float32)
        np_dtype = np.float32
    arr = np.empty(t.shape, dtype=np_dtype)
    import ctypes as _ct  # noqa: F401 - force DeviceAllocator path
    DeviceAllocator.memcpy(arr.ctypes.data, t.data_ptr(), arr.nbytes, kind=2)
    return arr


def refuse_argument(op: str, name: str, value, computed: str):
    """Raise on a legal value of a graph operation's argument the handler does not compute: named, never dropped."""
    raise ValueError(f"ZERO FALLBACK: aten::{op}'s {name} is {value!r}; {computed}")


def refuse_apart(op: str, **operands) -> None:
    """Refuse, before the first launch, operands the kernels of `op` cannot address together: one in host memory (its
    kernels are handed device memory alone), or two on different devices. `operands`: name -> tensor, or None when the
    call has none. The error names the operand and both devices; nothing is moved in silence. A call wholly on the host
    gets the refusal every operation gives it (`set_device`)."""
    held = {name: t for name, t in operands.items() if t is not None}
    on_device = next((name for name, t in held.items() if t._device != "cpu"), None)
    if on_device is None:
        return set_device(next(iter(held.values())))
    home = held[on_device]
    for name, t in held.items():
        if t._device == "cpu" or t._device_idx != home._device_idx:
            raise RuntimeError(f"{op}: {name} is on {t.device} and {on_device} on {home.device}; "
                               f"the operands of one call are on one device")


def refuse_generator(op: str, generator) -> None:
    """A generator given to a drawing operation is refused: the library draws from its own seeded stream."""
    if generator is not None:
        refuse_argument(op, "generator", generator, "the library draws from its own stream (nbxtensor.manual_seed)")


def _refuse_whole_numbers(op: str, x) -> None:
    """A mean, a spread or a norm of integers or booleans is neither: refused by name, empty or not."""
    if not (x.is_floating_point() or x.is_complex()):
        from nbxtensor.errors import DTypeRefused

        raise DTypeRefused(f"{op}: the tensor holds {x.nbx_dtype.name.rstrip('_')} and the answer is a fraction; cast "
                           "it to a floating dtype first")


def _reduction_dtype(op, dtype):
    """The `dtype` keyword of aten::sum / aten::mean as a DType (None when absent). ATen casts the INPUT to it
    before reducing, and the result carries it (`sum(x, -1, keepdim=True, dtype=float32)` over a bf16 router's
    top-k weights, Ming-Lite-Omni-1.5's language model, 2026-10-14). A string the NBX dtypes do not know is refused."""
    if dtype is None or isinstance(dtype, DType):
        return dtype
    if isinstance(dtype, dict) and dtype.get("type") == "dtype":
        dtype = dtype.get("value")
    name = str(dtype).rpartition(".")[2]   # the last name of a dotted dtype
    nbx = getattr(DType, name, None)
    if nbx is None:
        raise RuntimeError(f"ZERO FALLBACK: {op} dtype {dtype!r} is not a known DType.")
    return nbx


# ===========================================================================
# CONV2D WRAPPER - Extracted from FlagGems
# ===========================================================================

# Spatial band-streaming threshold for conv2d. When the per-launch output
# tensor would exceed `tiling_sizes.conv2d_band_bytes()` (`conv2d.band_bytes` in
# nbxtensor/ops/tiling.yml), conv2d_wrapper runs it in the tiles of
# `tiling_sizes.conv2d_tiles`. This is the kernel-level tiling lever
# (P-SANA-4KPX-RUNTIME, Step 1 - internal to the wrapper, not a Prism op-level
# interceptor). The TilingEngine's sizing half is the one definition Prism, the
# launch keys and this wrapper share.
from nbxtensor.ops import tiling_sizes as _ts


import math


def _arch_param(section: str, key: str, default):
    """One `<section>.<key>` value of the executing device's description - its device file merged with the
    application's half (`device_files.param`) under the application's hardware profile, the device file of the
    launch target alone without one; `default` when no description holds the key, or the loader fails (R23: hardware
    params come from the yml, never from code, and never from a driver query in a hot path).

    Shared reader for every per-architecture knob - the memory policy
    (`memory.sdpa_math_min_chunk_rows`, `memory.alloc_pool_parked_cap_fraction`,
    …) and the pipelining budget (`pipelining.max_num_stages`)."""
    prof = get_hardware_profile()
    devices = getattr(prof, "devices", None) if prof is not None else None
    if not devices:
        # the library alone, no application profile: the device the launch target names, read from its device file
        # (`device_files.in_force`) - the facts the kernels read are the library's own (the maintainer 2026-11-04 06:00:
        # an application's profile only lies over them); the conformance suite's reductions were refused here on CUDA
        from nbxtensor.backend.device_files import in_force
        sec = in_force().get(section)
        if isinstance(sec, dict) and key in sec:
            return sec[key]
        return default
    try:
        from nbxtensor.backend.device_files import param as vendor_param   # one key of the device, both halves
        _brand = devices[0].brand
        _vendor = getattr(_brand, "value", _brand)
        return vendor_param(_vendor, devices[0].architecture, section, key, default)
    except Exception:
        return default


def _arch_dispatch_param(key: str, default):
    """One `dispatch.<key>` value for the executing hardware profile.

    The launch path's own knobs live here - how many command buffers a queue
    may hold in flight, and anything else about how work reaches the device.
    They belong to the device, so they are read from its profile rather than
    written into the driver."""
    return _arch_param("dispatch", key, default)


def _arch_memory_param(key: str, default):
    """One `memory.<key>` value for the executing hardware profile.
    Thin alias of `_arch_param("memory", ...)`, kept because the memory
    knobs are read from many call sites."""
    return _arch_param("memory", key, default)


#: the family modules of the wrappers, in the order a name is looked up (`function`)
_FAMILY_MODULES = ("elementwise_wrappers", "shape_wrappers", "conv_wrappers", "linalg_wrappers", "reduction_wrappers",
                   "attention_wrappers", "spectral_wrappers", "index_wrappers", "norm_wrappers", "random_wrappers",
                   "loss_wrappers", "moe_wrappers")
_MISSING = object()


def function(name: str, default=_MISSING):
    """The wrapper called `name`, wherever the split put it (this module or one of its families): the lookup for a
    wrapper NAMED BY DATA (an op table, an in-place map, a candidate list). A name no module defines is refused by name,
    unless a `default` is given."""
    import importlib
    if name in globals() and callable(globals()[name]):
        return globals()[name]
    for fam in _FAMILY_MODULES:
        mod = importlib.import_module(f"nbxtensor._impl.ops.{fam}")
        fn = getattr(mod, name, None)
        if fn is not None:
            return fn
    if default is not _MISSING:
        return default
    raise AttributeError(f"no wrapper named {name!r} in nbxtensor._impl.ops.wrappers or its families ({', '.join(_FAMILY_MODULES)})")
