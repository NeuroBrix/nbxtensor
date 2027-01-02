"""Linear-algebra wrappers: matmul, bmm, addmm, baddbmm, addmv, mv, dot, gemv. Cut out of wrappers.py by family (M2, 2026-10-29), unchanged; shared launch layer and run context stay in wrappers.py."""
from __future__ import annotations

import nbxtensor.tensor as _nt
import os
import triton
from nbxtensor.ops.autotune_bucket import GEMM_ROWS, bucket_of as _bucket_of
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
from nbxtensor.backend.capabilities import fa_min_tile as _fa_min_tile
from nbxtensor.backend.capabilities import reduce_tile_max as _reduce_tile_max
from nbxtensor.backend.faults import device_fault_buffer, device_fault_code_cached, fault_channel
from nbxtensor.tensor import _upload_int64_array as _nbx_upload_int64, _saturating_cast as _nbx_saturating_cast
from nbxtensor._impl.ops._configs import sdpa_block_ceiling as _sdpa_block_ceiling
from nbxtensor._impl.ops._configs import sdpa_launch_meta as _sdpa_launch_meta
from nbxtensor._impl.ops.matrix_units import matrix_unit as _matrix_unit
from nbxtensor._impl.ops.operand_layout import a_few_rows_copy as _a_few_rows_copy, repeats_inside as _repeats_inside
from nbxtensor._impl.ops._configs import matrix_unit_mm_tile as _matrix_unit_mm_tile
from nbxtensor._impl.ops._configs import largest_tile_within_smem as _largest_tile_within_smem
from nbxtensor._impl.ops._configs import certified_config
from nbxtensor._impl.ops import gemv_vec as _gemv_vec
from nbxtensor.ops.launch_observer import launch_observer
from nbxtensor.quant.quantized_tensor import QuantizedTensor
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
from fractions import Fraction
from nbxtensor._impl.ops import elementwise_wrappers as _ew
from nbxtensor._impl.ops import shape_wrappers as _sh
from nbxtensor._impl.ops import wrappers as _core
import logging
from nbxtensor._impl.kernel_identity import name_of as _name_of
_log = logging.getLogger(__name__)


# ===========================================================================
# MATMUL WRAPPERS
# ===========================================================================

def _matmul_out_dtype(a, M: int = 1, force_fp32: bool = False, contract_half: bool = False):
    """Output dtype for mm/bmm/addmm/mv/addmv.

    Kernels accumulate in fp32. Three overlapping policies decide the
    *store* dtype:

    1. **Hardware gate - fp16 on pre-Ampere (no native bf16)**: force
       fp32 output unconditionally for fp16 inputs. Mirrors what the
       native DtypeEngine AMP already does on V100/Turing - fp16
       accumulation over K can exceed 65,504 even when per-element
       magnitudes look reasonable, and the store saturates to ±Inf
       which cascades through residual adds (openaudio DualAR
       Apr-2026, Qwen3-30B earlier). On Ampere+ / any bf16-capable
       card this path is a no-op and the legacy M-gated rule applies.
       The flag comes from `PrismProfile.has_native_bf16` via
       `set_hardware_profile()` - ZERO V100 hardcode, data-driven
       hardware capability. See the NeuroBrix universal-engine rule
       in the design guide §5.

    2. **M <= 4 (decode path)**: store fp32 even with bf16 inputs or
       on bf16-capable hardware. Tiny tensors (1 row × N), negligible
       memory cost, catches rare decode-loop drift.

    3. **M > 4 (prefill / spatial path), bf16-capable hardware**:
       store in input dtype. Keeps diffusion spatial mm (PixArt-Sigma
       M=4096 × CFG=2) within VRAM budget. Prefill-magnitude
       activations stay within the dtype range because a single
       forward pass doesn't chain accumulations like a deep decode.

    `force_fp32=True` overrides everything (used by bmm for diffusion
    attention on all hardware).

    `contract_half` is the caller's word for THIS product: True when the
    caller's dtype engine measured its output fp16-safe (an fp16 product
    above the decode rows then stores fp16 on hardware without native
    bf16). False, the default, is the conservative store. No process-wide
    switch decides it: a caller that says nothing gets the conservative
    width.

    **Phase 1.5 attempt (2026-05) - REVERTED.** A bypass of hardware
    gate (1) for fp16-safe activations was prototyped on the
    intuition that fp16-safe activations would unlock HMMA-fp16 via
    Triton. Empirical measurement on Sana 1024 (M=2048×2240) refuted
    this: pure fp16 path was 6.52 ms vs 2.82 ms current path (2.3×
    WORSE). Triton fp16×fp16 → fp32 accumulator on Volta does NOT
    lower to HMMA-fp16 in this kernel - it falls back to fp32
    emulation. cuBLAS reaches 0.295 ms via its own dedicated HMMA-fp16
    code path that we cannot replicate by toggling a flag. The
    force_fp32 hardware gate stays unconditional. Real speedup
    requires either a HMMA-tuned Triton kernel OR adopting
    FlagGems / similar - see Phase 1.5 follow-up.
    """
    dt = a.nbx_dtype
    # The decision is `launch_keys.matmul_out_dtype` - the one the derived census computes keys
    # with (NBX_FORCE_FP32_ACCUM first, then the hardware gate, then the M / force_fp32 gate).
    return _lk.matmul_out_dtype(dt, M, force_fp32, _core._compute().native_bf16, NBX_FORCE_FP32_ACCUM,
                                contract_half=bool(contract_half))


def _apply_matmul_epilogue(c, epilogue_code: int):
    """Unfused epilogue application for matmul fallback paths (decode
    M <= 4 mv/addmv routing). Calls the SAME standalone wrappers the
    unfused graph would dispatch, in the same order - byte-identical to
    the unfused pair by construction, zero-risk on the decode path.
    Codes mirror kernels/ops/matmul.py EPILOGUE_*."""
    if epilogue_code == 0:
        return c
    if epilogue_code == 1:
        return _ew.silu(c)
    if epilogue_code in (2, 3):
        return _ew.gelu(c, approximate=('tanh' if epilogue_code == 3 else 'none'))
    if epilogue_code == 4:
        return _ew.relu(c)
    if epilogue_code == 5:
        return _ew.tanh_wrapper(c)
    return _ew.sigmoid_wrapper(c)


def _sum_of_none(shape, dtype, device, epilogue_code: int = 0):
    """A product that launches no kernel (`launch_keys.empty_product`): no value to write, or the sum of no term, 0, in
    each, then the epilogue."""
    if 0 in shape:
        return _nt.empty(shape, device=device, dtype=dtype)
    return _apply_matmul_epilogue(_nt.zeros(shape, device=device, dtype=dtype), epilogue_code)


def _bias_alone(bias, beta, shape, dtype, epilogue_code: int = 0):
    """`_sum_of_none` beside a bias: `beta` * `bias` spread over `shape`, computed in float32 as the kernels accumulate
    (float64 for a float64 bias) and rounded once to `dtype`, then the epilogue."""
    if 0 in shape:
        return _nt.empty(shape, device=bias.device, dtype=dtype)
    c = _nt.empty(shape, device=bias.device, dtype=dtype)
    wide = bias.nbx_dtype if bias.nbx_dtype == DType.float64 else DType.float32
    weighted = _ew.mul(bias if bias.nbx_dtype == wide else bias.to(wide), beta)
    return _apply_matmul_epilogue(c.copy_(weighted), epilogue_code)


_DEQUANT_GEMV_MIN_PROGRAMS = None  # lazy: read once per process

#: Waves of programs per multiprocessor the M=1 dequant-GEMV grid aims for: the value behind every figure the device
#: files stated before the count was read live (V100 2 x 80 = 160, A100 2 x 108 = 216, H100 2 x 132 = 264, MI100
#: 2 x 120 = 240). A device file may state its own (`block_sizes.dequant_gemv.waves`).
DEQUANT_GEMV_WAVES = 2


def _dequant_gemv_config() -> dict:
    """The device file's `block_sizes.dequant_gemv` entry for the profiled device, `{}` when it states none or no
    hardware profile is bound."""
    prof = _core.get_hardware_profile()
    devices = getattr(prof, "devices", None) if prof else None
    if not devices:
        return {}
    from nbxtensor.backend.device_files import describe   # the device, both halves
    brand = getattr(devices[0].brand, "value", devices[0].brand)
    entry = (describe(brand, devices[0].architecture).get("block_sizes") or {}).get("dequant_gemv")
    return entry if isinstance(entry, dict) else {}


def _whole(config: dict, key: str, low: int):
    """`config[key]` as a whole number >= `low`, None when absent; anything else refused by name."""
    if key not in config:
        return None
    value = config[key]
    if isinstance(value, bool) or not isinstance(value, int) or value < low:
        raise ValueError(f"block_sizes.dequant_gemv.{key} must be a whole number >= {low}, the device file says "
                         f"{value!r}")
    return value


def _dequant_gemv_min_programs() -> int:
    """The grid the M=1 dequant-GEMV aims for: the device file's `min_programs` where it states one (0 turns the
    adaptation off), else `waves` (default `DEQUANT_GEMV_WAVES`) times the device's live multiprocessor count. A
    backend that reports no count keeps the pinned BLOCK_N (0), and says so once."""
    config = _dequant_gemv_config()
    stated = _whole(config, "min_programs", 0)
    waves = _whole(config, "waves", 1) or DEQUANT_GEMV_WAVES
    if stated is not None:
        return stated
    from nbxtensor.backend.launcher import multiprocessor_count
    count = multiprocessor_count()
    if count is None:
        _log.info("[DEQUANT_GEMV] this backend reports no multiprocessor count: the M=1 dequant-GEMV keeps its "
                  "pinned BLOCK_N at every width.")
        return 0
    return waves * count


def _dequant_gemv_block_n(N: int) -> int:
    """Occupancy-adapted BLOCK_N for the M=1 dequant-GEMV grid.

    The tier's pinned parity BLOCK_N under-fills the device at small N
    (the MoE router mv is N=128 -> a 2-program grid on 80 SMs, ~38 us
    latency-bound). Halve BLOCK_N (pow2, floor 1) until the grid
    reaches `_dequant_gemv_min_programs()`, read once per process.
    BLOCK_N only partitions OUTPUT columns; the parity oracle runs the
    SAME adapted config, so fused == ref by construction at every width.
    Large-N grids that already meet the target are untouched.
    """
    from nbxtensor._impl.ops.dequant_gemv import BLOCK_N
    global _DEQUANT_GEMV_MIN_PROGRAMS
    if _DEQUANT_GEMV_MIN_PROGRAMS is None:
        _DEQUANT_GEMV_MIN_PROGRAMS = _dequant_gemv_min_programs()
    bn = BLOCK_N
    target = _DEQUANT_GEMV_MIN_PROGRAMS
    if target:
        while bn > 1 and -(-N // bn) < target:
            bn //= 2
    return bn


def _refuse_another_contraction(op, a_shape, b_shape, batched: bool = False) -> None:
    """The shapes a product of two matrices is computed at, for its wrapper and its cost: [M, K] by [K, N], or [B, M, K]
    by [B, K, N] when `batched`. The kernels take K and B from one operand and walk the other with them: any other pair
    would be read past its end, or in the wrong place, so it is refused by name before anything is copied."""
    a_shape, b_shape = (tuple(int(d) for d in s) for s in (a_shape, b_shape))
    wanted = "[B, M, K] by [B, K, N]" if batched else "[M, K] by [K, N]"
    if not len(a_shape) == len(b_shape) == (3 if batched else 2):
        raise ValueError(f"{op}: {a_shape} by {b_shape} is not a product {wanted}")
    if a_shape[-1] != b_shape[-2]:
        raise ValueError(f"{op}: {a_shape} by {b_shape}: the contracted dimension differs, "
                         f"{a_shape[-1]} against {b_shape[-2]} ({wanted})")
    if batched and a_shape[0] != b_shape[0]:
        raise ValueError(
            f"{op}: {a_shape} by {b_shape}: the batch differs, {a_shape[0]} against {b_shape[0]} ({wanted})")


def _refuse_another_vector(op, mat_shape, vec_shape) -> None:
    """The shapes a matrix [N, K] by a vector is computed at: a vector of K, no other. The kernels read K elements."""
    mat_shape, vec_shape = (tuple(int(d) for d in s) for s in (mat_shape, vec_shape))
    if len(mat_shape) != 2 or vec_shape != mat_shape[1:]:
        raise ValueError(f"{op}: a matrix {mat_shape} by a vector {vec_shape}: a matrix [N, K] takes a vector [K]")


def _refuse_another_bias(op, shape, product) -> None:
    """The bias of `addr`, `addmv` and `baddbmm`: what `aten::expand` spreads over the product's shape, no more dims
    than it has and each, from the last, its extent or 1. A kernel walks the bias by the product's extents, so any other
    shape would be read past its end."""
    shape = tuple(int(d) for d in shape)
    if len(shape) > len(product) or any(d not in (1, p) for d, p in zip(reversed(shape), reversed(product))):
        raise ValueError(f"{op}: a bias of shape {shape} does not spread over a product {list(product)}")


def _mm_quantized(a, qt, _epilogue: int = 0, contract_half: bool = False):
    """mm where B is an int4-g128-asym QuantizedTensor (weight triplet).

    The graph's `t(weight) -> mm` marks the triplet transposed - which
    IS the packed layout's natural [K, N] orientation. Decode (M == 1)
    runs the fused byte-gated dequant-GEMV with the family's pinned
    parity config; prefill (M > 1) dequantizes to a transient dense
    tensor via the family's standalone kernel (the byte oracle's own
    dequant) and re-enters the normal mm path. Output dtype mirrors
    the dense path (a's dtype).
    """
    import triton as _tr
    from nbxtensor._impl.ops.dequant_gemv import (
        BLOCK_K,
        BLOCK_N,
        NUM_WARPS,
        GROUP_SIZE,
        PACK,
        dequant_gemv_int4_kernel,
        dequant_int4_kernel,
    )
    if not qt.transposed:
        raise NotImplementedError(
            "quantized mm without the graph-side transpose marker is "
            "outside the v1 contract (the packed layout is [K, N]; "
            "the container's linear always transposes) - named follow-up.")
    _refuse_another_contraction("mm", a.shape if a.ndim != 1 else (1, *a.shape), qt.shape)
    _core.refuse_apart("mm", input=a, other=qt)
    a = _core._ensure_cuda(a)
    K, N = qt.shape
    M = a.shape[0] if a.ndim == 2 else 1
    wq, sc, mn = qt.qweight, qt.scales, qt.qmins
    set_device(wq)

    if a.ndim == 2 and M == 1 or a.ndim == 1:
        x = a.contiguous().view(-1)
        out32 = _nt.empty((N,), dtype=DType.float32,
                                device=a.device)
        bn = _dequant_gemv_block_n(N)
        dequant_gemv_int4_kernel[(_tr.cdiv(N, bn),)](
            x, wq, sc, mn, out32, K, N,
            wq.stride(0), wq.stride(1), sc.stride(0), sc.stride(1),
            BLOCK_K_C=BLOCK_K, BLOCK_N_C=bn,
            GROUP_C=GROUP_SIZE, PACK_C=PACK,
            num_warps=NUM_WARPS, num_stages=2)
        out = out32.to(a.nbx_dtype) if a.nbx_dtype != DType.float32 \
            else out32
        return out.view(1, N) if a.ndim == 2 else out

    # Prefill: transient dense via the family's standalone dequant.
    dense32 = _nt.empty((K, N), dtype=DType.float32,
                              device=a.device)
    dequant_int4_kernel[(_tr.cdiv(K, BLOCK_K), _tr.cdiv(N, BLOCK_N))](
        wq, sc, mn, dense32, K, N,
        wq.stride(0), wq.stride(1), sc.stride(0), sc.stride(1),
        dense32.stride(0), dense32.stride(1),
        BLOCK_K_C=BLOCK_K, BLOCK_N_C=BLOCK_N,
        GROUP_C=GROUP_SIZE, PACK_C=PACK,
        num_warps=NUM_WARPS, num_stages=2)
    dense = dense32.to(a.nbx_dtype) if a.nbx_dtype != DType.float32 \
        else dense32
    return mm(a, dense, _epilogue=_epilogue, contract_half=contract_half)


_MM_UNIT_TILE_CACHE: dict[tuple, object] = {}


def _gemm_unit_tile(a: DType, b: DType, M: int, N: int):
    """The matrix unit's tile for a GEMM of these two operand dtypes, with how it carries each operand
    (`split_a` / `split_b`: the DtypeEngine's representation, `launch_keys.matrix_unit_operands`), else None. Two
    native operands take a `matrix_unit.mm` row (their products are exact in the fp32 accumulator, as on the tl.dot
    path); a split one takes a `matrix_unit.fp32_split.mm` row (its three terms hold three accumulators)."""
    mu = _matrix_unit()
    key = (a, b, M, N)
    cached = _MM_UNIT_TILE_CACHE.get(key)
    if cached is not None and cached[0] is mu:
        return cached[1]
    reps = _lk.matrix_unit_operands(a, b, M)   # the census keys with the same function
    if reps is None:
        _MM_UNIT_TILE_CACHE[key] = (mu, None)
        return None
    split = "split" in reps
    tile = _matrix_unit_mm_tile(M, N, mu["fp32_split"] if split else mu)
    tile["split_a"], tile["split_b"] = reps[0] == "split", reps[1] == "split"
    _MM_UNIT_TILE_CACHE[key] = (mu, tile)
    return tile


_CERT_MOD = None
_LAUNCH_OBSERVER_FN = None
_GEMM_ROUTE_CACHE: dict[tuple, dict] = {}
_M8N8K4_IMPORTS = None
_MM_LAYOUTS_CACHE: dict[tuple, dict] = {}
_NBX_MM_SHAPES = os.environ.get("NBX_MM_SHAPES") == "1"


def _gemm_route(tuner, args, kwargs, unit_tile, m: int, n: int, k: int, c_dtype, bias_dtype=None):
    """The tile a GEMM the matrix unit can take (`unit_tile`, `_gemm_unit_tile`) runs at on the unit, or None for its
    FMA kernel. THE RULE decides, never a timing: a GEMM whose operands the profile's unit carries and whose rows fill
    its smallest tile runs on the unit, on every machine, with every certificate and with none (a certificate's
    `NBX_AUTOTUNE_CERTIFIED=off`, a confirmation run, an autotune sweep of the FMA kernel change nothing here). The
    certificate picks only among the unit's own tiles (`autotune_certified.ruled_unit_tile`), and an entry that names
    the FMA kernel is refused by name. A census shadow and the certifier's sweep take the FMA kernel (its key is
    recorded, its configurations measured, the unit's tiles beside them); their output is not an answer. Where the
    profile declares one tile, no certificate is read and no shadow records a key (`launch_keys.matrix_unit_rules`)."""
    if unit_tile is None:
        return None
    global _CERT_MOD, _LAUNCH_OBSERVER_FN
    if _CERT_MOD is None:
        from nbxtensor.ops import autotune_certified as _cert
        from nbxtensor.ops.launch_observer import launch_observer
        _CERT_MOD = _cert
        _LAUNCH_OBSERVER_FN = launch_observer
    if _CERT_MOD.certifying():
        return None
    split_a, split_b = unit_tile["split_a"], unit_tile["split_b"]
    mu = _matrix_unit()
    rows = (mu["fp32_split"] if split_a or split_b else mu)["mm"]
    if len(rows) > 1 and _LAUNCH_OBSERVER_FN().active():
        return None
    # WHY explicit (m, n, k, c_dtype, bias_dtype) instead of positional args[3..5]:
    # addmm_kernel passes its newly allocated output Tensor `c_b` at args[3]; keying on
    # args[3] retained every addmm output in _GEMM_ROUTE_CACHE forever (~960 MB/step on
    # Sana_1600M) and missed the cache on every call.
    route_key = (
        _name_of(tuner),            # what the certificate is filed under; an `id` would be handed on by a freed tuner
        args[0].nbx_dtype, args[1].nbx_dtype, c_dtype, bias_dtype,
        int(m), int(n), int(k),
        kwargs.get("IEEE_PRECISION"), kwargs.get("PROMOTE_B"),
        kwargs.get("PROMOTE_A"), kwargs.get("PROMOTE_BIAS"),
        kwargs.get("EPILOGUE"),
        unit_tile["block_m"], unit_tile["block_n"], unit_tile["block_k"], split_a, split_b,
    )
    cached = _GEMM_ROUTE_CACHE.get(route_key)
    if cached is not None:
        return cached
    rule_tile = {f: int(unit_tile[f]) for f in _CERT_MOD._UNIT_TILE_FIELDS}
    tile = _CERT_MOD.ruled_unit_tile(tuner, args, kwargs, rule_tile, rows) if len(rows) > 1 else rule_tile
    res = {**tile, "split_a": split_a, "split_b": split_b}
    _GEMM_ROUTE_CACHE[route_key] = res
    return res


def matrix_unit_runs(tuner, args, kwargs):
    """(tile, run) for each matrix-unit tile the hardware profile declares for this `matmul_kernel` / `addmm_kernel`
    launch (its arguments as the autotuner receives them), where the unit can take the GEMM
    (`launch_keys.matrix_unit_operands`): the rows of `matrix_unit.mm`, or of `fp32_split.mm` for an operand carried
    as hi + lo. Each run writes the launch's own output on the unit, so a certifier can prove it against the launch's
    oracle and time it (the certificate then names the unit's fastest tile; the unit itself is the rule's, never the
    faster of the two routes). Empty where the rule gives the GEMM to the FMA kernel."""
    from nbxtensor.ops import autotune_certified as _cert
    if _name_of(tuner) not in ("matmul", "matmul.addmm"):
        return []
    named = dict(zip(tuner.arg_names, args))
    a, b, c = named["a_ptr"], named["b_ptr"], named["c_ptr"]
    reps = _lk.matrix_unit_operands(a.nbx_dtype, b.nbx_dtype, int(named["M"]))
    if reps is None:
        return []
    mu = _matrix_unit()
    bias = named.get("bias_ptr")
    alpha, beta = float(named.get("alpha", 1.0)), float(named.get("beta", 0.0))
    promote_bias, epilogue = bool(kwargs.get("PROMOTE_BIAS", False)), int(kwargs.get("EPILOGUE", 0))
    bias_strides = (0, int(named["N"]), 1) if kwargs.get("BIAS_PER_ROW", False) else None
    out = []
    for row in (mu["fp32_split"] if "split" in reps else mu)["mm"]:
        tile = {f: int(row[f]) for f in _cert._UNIT_TILE_FIELDS}
        run_tile = {**tile, "split_a": reps[0] == "split", "split_b": reps[1] == "split"}
        out.append((tile, (lambda t=run_tile: _gemm_m8n8k4(a, b, bias, c, alpha, beta, promote_bias, epilogue, t,
                                                                  bias_strides))))
    return out


def _gemm_m8n8k4(a, b, bias, c, alpha, beta, promote_bias, epilogue, tile, bias_strides=None):
    """C = A @ B (+ beta * bias, alpha scaling) on the m8n8k4 matrix unit (ops/matmul_m8n8k4.py). 2-D or batched
    3-D operands: `a` row-major per batch, `b` walked by its strides, `bias` None or broadcast by `bias_strides`
    (batch, row, column; default a [N] / [1, N] row). The batch runs on grid axis 1, cut by `axis_slices`."""
    global _M8N8K4_IMPORTS
    if _M8N8K4_IMPORTS is None:
        from nbxtensor._impl.ops.matmul_m8n8k4 import matmul_m8n8k4_kernel, mm_layouts
        from nbxtensor.dtype.operands import matrix_unit_split_scale
        _M8N8K4_IMPORTS = (matmul_m8n8k4_kernel, mm_layouts, matrix_unit_split_scale)
    matmul_m8n8k4_kernel, mm_layouts, matrix_unit_split_scale = _M8N8K4_IMPORTS
    batched = a.ndim == 3
    Z = a.shape[0] if batched else 1
    M, K = a.shape[-2:]
    N = b.shape[-1]
    sa = (a.stride(0) if batched else 0, a.stride(-2), a.stride(-1))
    sb = (b.stride(0) if batched else 0, b.stride(-2), b.stride(-1))
    sc = (c.stride(0) if batched else 0, c.stride(-2), c.stride(-1))
    sx = (0, 0, bias.stride(-1)) if bias is not None and bias_strides is None else (bias_strides or (0, 0, 0))
    MB, NB = tile["block_m"] // 16, tile["block_n"] // 16
    b_k_contig = sb[1] == 1 and N > 1
    lay_key = (MB, NB, tile["warps_m"], tile["warps_n"], tile["block_k"], b_k_contig)
    lay = _MM_LAYOUTS_CACHE.get(lay_key)
    if lay is None:
        lay = _MM_LAYOUTS_CACHE[lay_key] = mm_layouts(*lay_key)
    hi_exp, lo_shift = matrix_unit_split_scale(_matrix_unit())
    set_device(a)
    for zb, a_z, b_z, c_z, x_z in axis_slices(Z, a, b, c, bias if sx[0] else None):
        grid = (triton.cdiv(M, tile["block_m"]) * triton.cdiv(N, tile["block_n"]), zb)
        matmul_m8n8k4_kernel.run(
            a_z, b_z, bias if x_z is None else x_z, c_z,
            M, N, K, *sa, *sb, *sc, *sx,
            float(alpha), float(beta),
            grid=grid,
            HAS_BIAS=bias is not None, PROMOTE_BIAS=bool(promote_bias), EPILOGUE=int(epilogue),
            B_K_CONTIG=b_k_contig, SPLIT_A=tile["split_a"], SPLIT_B=tile["split_b"], HI_EXP=hi_exp,
            LO_SHIFT=lo_shift, MB=MB, NB=NB, BK=tile["block_k"], GROUP_M=tile["group_m"],
            num_warps=tile["warps_m"] * tile["warps_n"], **lay)


def _in_out_dtype(op: str, out_dtype, *operands):
    """The operands of a product in the dtype its output is asked in (the `.dtype` overloads of `aten::mm`, `bmm`,
    `addmm` and `baddbmm`): a half operand is exact in float32, so the product is accumulated there."""
    dtype = _core._reduction_dtype(op, out_dtype)
    return operands if dtype is None else tuple(t if t.nbx_dtype == dtype else t.to(dtype) for t in operands)


def mm(a, b, out_dtype=None, *, _epilogue: int = 0, contract_half: bool = False, _store_fp32: bool = False) :
    """Matrix multiplication: C = A @ B.
    Kernel accumulates in fp32 (hardware). Output matches input dtype.
    DtypeEngine handles fp16/bf16 overflow protection externally.

    `_epilogue` (fusion_vertical pass): fused elementwise epilogue code
    (0 none, 1 silu, 2 gelu exact, 3 gelu tanh, 4 relu, 5 tanh, 6 sigmoid) executed in-kernel with
    per-stage rounding emulation - see kernels/ops/matmul.py. The
    M <= 4 decode path stays UNFUSED (mv routing + standalone epilogue
    wrapper) so decode bytes are untouched by construction.

    `contract_half`: the store width the caller decided for this product (`_matmul_out_dtype`); False, the default,
    stores conservative.

    Small-M fast path (`launch_keys.gemv_takes`: M <= 4, and up to 8 where the matrix unit does not take the GEMM): the
    rows' GEMVs, one weight read for all of them (`_gemv_rows`). matmul_kernel
    tiles on BLOCK_M=64 and wastes 63/64 threads when M=1 (decode). mv_kernel
    parallelises on N only and is ~10–15× faster in that regime. Universal:
    works for LLM decode (M=1), short-sequence audio, small-batch inference.
    For M > 4, stays on matmul_kernel which is optimal for larger GEMM
    (diffusion spatial mm with M in the thousands).

    `_store_fp32`: a half product stored as the kernel accumulates it, in fp32, on every hardware - for a caller that
    goes on accumulating (the overlap-add of a transposed convolution). The operands stay half.

    `out_dtype` (`aten::mm.dtype`): see `_in_out_dtype`.
    """
    quantized = isinstance(b, QuantizedTensor)
    if not quantized:                                  # `_mm_quantized` checks its own, in the packed layout
        _refuse_another_contraction("mm", a.shape, b.shape)
    if quantized:
        if out_dtype is not None:
            _core.refuse_apart("mm", input=a, other=b)
            a, b = _in_out_dtype("mm", out_dtype, a, b)
        return _mm_quantized(a, b, _epilogue, contract_half=contract_half)
    _core.refuse_apart("mm", input=a, other=b)
    if out_dtype is not None:
        a, b = _in_out_dtype("mm", out_dtype, a, b)
    a = _core._ensure_cuda(a)

    # Hardware-gated fp16 overflow protection. On GPUs without native bf16
    # (Volta/Turing/older), fp16 inputs whose upstream producers had large
    # magnitudes get saturated to ±Inf when a graph-level _to_copy cast
    # them back to fp16 - the next mm then propagates Inf through HMMA →
    # NaN cascade. Mirror the native DtypeEngine AMP path: upcast the
    # ACTIVATION to fp32. On bf16-capable hardware this branch is a no-op.
    # Tensor.dtype returns triton.language.dtype (for kernel dispatch);
    # Tensor.nbx_dtype returns the DType enum used by these guards.
    #
    # NOTE (Phase 1.5 attempt, reverted): an fp16-safe opt-in
    # bypass was prototyped but empirically slower on Sana 1024 (6.5 vs
    # 2.8 ms - Triton fp16×fp16 does NOT lower to HMMA on Volta in this
    # kernel; cuBLAS reaches 0.295 ms via dedicated HMMA path we cannot
    # match by flag-flipping). Real speedup needs a HMMA-tuned Triton
    # kernel or FlagGems adoption - see Phase 1.5 follow-up.
    # The operand decisions are `launch_keys.mm_dtypes` - the function the derived census keys
    # with; the wrapper only performs the casts it names. NBX_FORCE_FP32_ACCUM (a diagnostic)
    # widens both half inputs first.
    #
    # The fp16 activation is NOT materialised as fp32 any more: the kernels widen it in
    # registers - matmul_kernel through PROMOTE_A, the GEMV kernels on every load - the same
    # numbers the copy produced (an exact widening), without the copy per matmul. The store
    # dtype is decided by _matmul_out_dtype from the hardware gate, as before (fp32 here).
    a_to, b_to, promote_a, promote_b = _lk.mm_dtypes(a.nbx_dtype, b.nbx_dtype,
                                                     _core._compute().native_bf16, NBX_FORCE_FP32_ACCUM)
    if a.nbx_dtype != a_to:
        a = a.to(a_to)
    if b.nbx_dtype != b_to:
        b = b.to(b_to)

    # Dtype alignment (decided in `launch_keys.mm_dtypes`). Three situations:
    #   1. Same dtype  → no-op.
    #   2. fp32 act × fp16 weight on pre-Ampere → this is the common case
    #      (the activation widened in-kernel). Keep the weight fp16 in memory; the kernel
    #      promotes the b tile to fp32 inline via PROMOTE_B. No heap alloc.
    #   3. Anything else (fp32 × bf16, bf16 × fp16, etc.) → widen to the
    #      common dtype. Rare; typically a downstream force_fp32 bmm feeding
    #      the next matmul.
    # A NARROW WEIGHT IS PROMOTED IN THE KERNEL, NOT MATERIALISED.
    #
    # `PROMOTE_B` makes the kernel do `b = b.to(a.dtype)` on the loaded tile -
    # it is dtype-agnostic (matmul.py:243) and has always been able to take
    # bf16. The `not Compute.native_bf16` guard is a pre-Ampere CUDA
    # condition, and it excluded every machine that HAS native bf16 from a path
    # that has nothing to do with bf16 arithmetic: here `a_eff` is fp32, so the
    # math is fp32 either way and the only question is whether the weight is
    # widened in memory first.
    #
    # It was being widened, on EVERY call, for a weight that never changes.
    # Measured on an M4 Pro (TinyLlama-1.1B, 120 tokens, 2026-09-18):
    # `strided_copy_nd_kernel` was 1408 calls and 11.86 s of a 19.74 s decode -
    # 60% - and its four dominant shapes are weight-sized with transposing
    # strides, e.g. shape (2048, 5632) src (1, 2048) -> dst (5632, 1) at
    # ~5.5 GB/s against the 80.97 GB/s a contiguous copy reaches. Every one came
    # from this line via `b.to(widest)`.
    #
    # bf16 -> fp32 is lossless, so promoting per tile yields the same fp32
    # values the materialised cast did; the outputs are expected to be
    # bit-identical and that is checked, not assumed.
    M, K = a.shape
    N = b.shape[1]

    # === TEMP DIAGNOSTIC: record M,N,K per call ===
    if _NBX_MM_SHAPES:
        import collections, atexit
        if "_rec" not in mm.__dict__:
            mm.__dict__["_rec"] = collections.Counter()
            mm.__dict__["_call_idx"] = [0]

            def _dump_shapes():
                rec = mm.__dict__["_rec"]
                _log.debug("[NBX_MM_SHAPES] unique (M,N,K) × count:")
                for (m_, n_, k_), c in sorted(rec.items(),
                                              key=lambda x: -x[1]):
                    _log.debug(f"  M={m_:5d} N={n_:5d} K={k_:5d}  × {c}")
                _log.debug(f"[NBX_MM_SHAPES] total calls: {sum(rec.values())}")
            atexit.register(_dump_shapes)
        mm.__dict__["_rec"][(M, N, K)] += 1
    # ================================================

    # Small-M GEMV path. Do NOT call b.contiguous() on the full weight:
    # if b is a pre-transposed stride-view (from _eliminate_weight_transpose_ops),
    # b.t() restores the original contiguous layout for free. Calling
    # b.contiguous() first would copy the entire weight - defeating the point.
    if _lk.gemv_takes(a.nbx_dtype, b.nbx_dtype, M):
        set_device(a)
        a = a.contiguous()
        bt = b.t()  # (N, K); contiguous if b came from pre-transpose
        dtype_out = DType.float32 if _store_fp32 else _matmul_out_dtype(a, M, contract_half=contract_half)
        if _lk.empty_product(M, N, K):                 # no launch, the key formers agree
            return _sum_of_none((M, N), dtype_out, a.device, _epilogue)
        c = _nt.empty((M, N), device=a.device, dtype=dtype_out)
        _gemv_rows(bt, a, c, M, contract_half=contract_half)
        return _apply_matmul_epilogue(c, _epilogue)

    a = _product_operand(a)
    # The weight is walked by its own strides: matmul_kernel receives (stride_bk, stride_bn)
    # and loads the B tile through them, so a pre-transposed weight - the (K, N) stride view of
    # a (N, K) row-major buffer, stride_bk == 1 - is read in place. Materialising it here copied
    # the whole model once per prefill (TinyLlama: 154 weights, 2.2 GB, per request - the copy
    # census of 2026-09-07). Only a repeated row or column (a zero stride) is materialised: the
    # kernel's integer analysis assumes every stride positive.
    b = _product_operand(b, row_major=False)
    out_dtype = (DType.float32 if _store_fp32
                 else _matmul_out_dtype(a, M, force_fp32=promote_a, contract_half=contract_half))
    if _lk.empty_product(M, N, K):                     # no launch, the key formers agree
        return _sum_of_none((M, N), out_dtype, a.device, _epilogue)
    c = _nt.empty((M, N), device=a.device, dtype=out_dtype)
    # IEEE mode (`launch_keys.ieee_dot`, the rule the derived census keys with): strict fp32 tl.dot for an fp32
    # output without native bf16 (else tl.dot casts fp32 -> fp16 HMMA -> saturates at +-65504 -> NaN/Inf), and, on a
    # device whose default fp32 dot is TF32 (`fp32_dot.tf32_default`), for an operand that is or is promoted to fp32.
    ieee = _lk.ieee_dot(a.nbx_dtype, b.nbx_dtype, out_dtype, promote_a, promote_b, _core._compute().native_bf16)
    # Phase 1.5 autotune: BLOCK_*/GROUP_M/num_warps/num_stages chosen
    # adaptively per (M, N, K, IEEE_PRECISION, PROMOTE_B). Grid uses
    # META lambda so autotune-selected blocks drive the launch shape.
    set_device(a)
    _launch_gemm(a, b, c, _bucket_of(GEMM_ROWS, M), _gemm_unit_tile(a.nbx_dtype, b.nbx_dtype, M, N),
                 IEEE_PRECISION=ieee, PROMOTE_B=promote_b, PROMOTE_A=promote_a, EPILOGUE=_epilogue)
    return c


def _launch_gemm(a, b, c, m_bucket, unit_tile, **kwargs) -> None:
    """`c` = `a` @ `b` on the matrix unit (`unit_tile`, `_gemm_unit_tile`) or on `matmul_kernel`, its operands laid as
    the kernels take them (`_product_operand`) and `kwargs` the kernel's constants (`mm`)."""
    (M, K), N = a.shape, b.shape[1]
    # ROW BANDING above 2^31 OUTPUT ELEMENTS. A launch whose C holds more than 2^31 elements
    # writes nothing past row `2**31 // N` on the Metal backend: the offsets are promoted to
    # int64 in the kernel (matmul.py:257) and CUDA is exact, but the Metal lowering does not
    # honour it (2026-09-23; tests/unit/kernels/test_a_gemm_beyond_two_billion_elements.py).
    # Three kernel-side spellings were tried and none helped, so the launch is split instead:
    # each band's own C is under the boundary, and the arithmetic per band is untouched.
    #
    # The AUTOTUNE KEY IS PRESERVED. `M_BUCKET` is a separate argument from `M` and the key is
    # keyed on the bucket, so every band is served the configuration certified for the whole
    # shape - banding changes how many launches happen, never which entry answers for them.
    bands = [(0, M)]
    if N > 0 and M * N > _NBX_MM_MAX_OUTPUT_ELEMS:
        per = max(1, _NBX_MM_MAX_OUTPUT_ELEMS // N)
        bands = [(r, min(r + per, M)) for r in range(0, M, per)]
    for r0, r1 in bands:
        rows = r1 - r0
        a_b = a[r0:r1] if len(bands) > 1 else a
        c_b = c[r0:r1] if len(bands) > 1 else c
        args = (a_b, b, c_b, rows, N, K, m_bucket, a_b.stride(0), a_b.stride(1), b.stride(0), b.stride(1),
                c_b.stride(0), c_b.stride(1))
        tile = _gemm_route(matmul_kernel, args, kwargs, unit_tile, rows, N, K, c_dtype=c_b.nbx_dtype)
        if tile is not None:
            _gemm_m8n8k4(a_b, b, None, c_b, 1.0, 0.0, False, kwargs["EPILOGUE"], tile)
            continue
        grid = (lambda META, _m=rows: (triton.cdiv(_m, META['BLOCK_M']) * triton.cdiv(N, META['BLOCK_N']),))
        _core._autotune_headroom_guard(matmul_kernel[grid])(*args, **kwargs)


def prepare_recurrent_mm(w_hh_t, B: int, act_dtype, device):
    """The product a recurrence repeats at each step, `h` [B, K] by one weight [K, N]: returns `step(h)`, which gives
    the values, the dtype and the launches of `mm(h, w_hh_t)`. What no step changes is decided here once: the dtypes
    (`act_dtype` is the one of `h`), the weight's layout, the buckets, the route. Every step writes the SAME output,
    read before the next step is asked for. The store is always the conservative one (`contract_half` False)."""
    K, N = w_hh_t.shape
    native_bf16 = _core._compute().native_bf16
    a_to, b_to, promote_a, promote_b = _lk.mm_dtypes(act_dtype, w_hh_t.nbx_dtype, native_bf16, NBX_FORCE_FP32_ACCUM)
    w = w_hh_t if w_hh_t.nbx_dtype == b_to else w_hh_t.to(b_to)
    rows = _lk.gemv_takes(a_to, b_to, B)
    out_dtype = _lk.matmul_out_dtype(a_to, B, promote_a and not rows, native_bf16, NBX_FORCE_FP32_ACCUM,
                                     contract_half=False)
    hh = _nt.empty((B, N), device=device, dtype=out_dtype)
    if _lk.empty_product(B, N, K):                     # no launch, the key formers agree
        hh.zero_()
        return lambda h: hh
    set_device(hh)
    launch = _recurrent_gemv(w, hh) if rows else _recurrent_gemm(
        w, hh, _gemm_unit_tile(a_to, b_to, B, N), PROMOTE_B=promote_b, PROMOTE_A=promote_a, EPILOGUE=0,
        IEEE_PRECISION=_lk.ieee_dot(a_to, b_to, out_dtype, promote_a, promote_b, native_bf16))

    def step(h):
        launch(h if h.nbx_dtype == a_to else h.to(a_to))
        return hh
    return step


def _recurrent_gemm(w, hh, unit_tile, **kwargs):
    """`prepare_recurrent_mm`'s launch on the GEMM route."""
    w, m_bucket = _product_operand(w, row_major=False), _bucket_of(GEMM_ROWS, hh.shape[0])
    return lambda h: _launch_gemm(_product_operand(h), w, hh, m_bucket, unit_tile, **kwargs)


def _recurrent_gemv(w, hh):
    """`prepare_recurrent_mm`'s launch on the GEMV route, 1 to 8 rows (`_gemv_rows`)."""
    bt = w.t()
    if bt.stride(1) != 1:
        bt = bt.contiguous()            # justified: the kernel's rows must be K-contiguous
    (N, K), B = bt.shape, hh.shape[0]
    buckets = _bucket_of("N", N), _bucket_of("K", K)
    row_out = _matmul_out_dtype(bt)
    out = hh if row_out == hh.nbx_dtype else _nt.empty((B, N), device=hh.device, dtype=row_out)
    first, cfg = out[0], None

    def launch(h):
        nonlocal cfg
        h = h.contiguous()
        if B == 1:
            _launch_gemv(bt, h[0], first, *buckets)
        else:
            cfg = cfg or _gemv_rows_config(bt, h[0], first, *buckets)
            _launch_gemv_rows(bt, h, out, cfg)
        if out is not hh:
            hh.copy_(out)
    return launch


def _product_operand(x, dtype=None, row_major: bool = True):
    """`x` [rows, columns] or [B, rows, columns] as the product kernels take it: in `dtype` (None: its own), each matrix
    row-major unless `row_major` is False (a row or a column repeated by a step of 0 is laid out even then), and no
    step of 0 inside a matrix, which the kernels assume: an axis of one element, whose step is never walked, takes the
    row-major one. One matrix spread over the batch (its batch stride is 0) is cast and laid once and spread again:
    the kernels step from one matrix to the next by that stride, so a copy for each would hold the same numbers `B`
    times."""
    spread = len(x.shape) == 3 and x.shape[0] > 1 and x.stride(0) == 0
    one = x.narrow(0, 0, 1) if spread else x
    if dtype is not None and one.nbx_dtype != dtype:
        one = one.to(dtype)
    if row_major or _repeats_inside(one.shape, one.stride()):
        one = one.contiguous()
    *batch, down, along = one.stride()
    steps = (*((0,) if spread else batch), down or max(x.shape[-1], 1), along or 1)
    return one.as_strided(x.shape, steps) if spread or steps != tuple(one.stride()) else one


def bmm(a, b, out_dtype=None, *, allow_strided_b: bool = False, _epilogue: int = 0, contract_half: bool = False,
        keep_range: bool = False, wide_a: bool = False):
    """Batched matrix multiplication: C[i] = A[i] @ B[i].

    `allow_strided_b` lets the caller hand in a non-contiguous B and have
    the kernel walk it by its own strides. `baddbmm_kernel` already
    receives all three of B's strides; the unconditional `.contiguous()`
    below simply threw that generality away. Off by default - a badly
    strided operand can cost more in uncoalesced loads than the copy it
    saves, so it is opt-in per call site with its measurement, never a
    blanket change. See `_math_attention`, the first caller.
    Kernel accumulates in fp32 (hardware). Output matches input dtype.
    DtypeEngine handles overflow protection externally.

    `_epilogue` selects an in-kernel unary epilogue (0 none, 1 silu, 2 gelu exact, 3 gelu tanh, 4 relu, 5 tanh, 6 sigmoid).

    `contract_half` is the store width the caller decided for this product (True: its output was measured
    fp16-safe); False, the default, stores conservative. The caller speaks for the products it observed: a library
    composite leaves an intermediate product no graph op names at False (its census cannot have measured it).

    `keep_range=True` stores an fp16 product fp32 on every hardware (`launch_keys.bmm_out`): for an intermediate a
    composite reads before scaling it, whose sums may pass fp16's 65504.

    One batched 3D-grid launch via `baddbmm_kernel` (HAS_BIAS=False) for
    every M - P-KERNEL-LAUNCH-HYGIENE B1. The former per-batch
    matmul_kernel loop (prefill) and per-batch × per-row mv loop (decode
    M<=4) issued B (resp. B·M) launches per call; on the deterministic
    decode path (`_math_attention`, batch=B·H, M=1) that was thousands of
    launches per generated token, pure launch-bound. The batched kernel
    body is a line-for-line mirror of matmul_kernel, so results are
    value-identical to the former prefill loop under the same autotune
    config; the decode path leaves the mv reduction order for tl.dot
    tiles (fp reassociation-level difference only - products are exact in
    the fp32 accumulator for half inputs).

    `out_dtype` (`aten::bmm.dtype`): see `_in_out_dtype`.
    """
    _refuse_another_contraction("bmm", a.shape, b.shape, batched=True)
    _core.refuse_apart("bmm", input=a, other=b)
    if out_dtype is not None:
        a, b = _in_out_dtype("bmm", out_dtype, a, b)
    contract_half = bool(contract_half)
    a = _core._ensure_cuda(a)
    if _lk.empty_product(a.shape[1], b.shape[2], a.shape[2]):      # no launch, the key formers agree
        return _sum_of_none((a.shape[0], a.shape[1], b.shape[2]), _lk.bmm_out(
            a.shape[1], a.nbx_dtype, b.nbx_dtype, _core._compute().native_bf16, NBX_FORCE_FP32_ACCUM, contract_half,
            keep_range, wide_a), a.device, _epilogue)

    # The matrix unit takes two operands of its operand dtype as they are in memory: the widening below exists
    # because the tl.dot kernel has no PROMOTE_A, and an fp16 value is exact in fp32 with fp16 x fp16 products
    # exact in the fp32 accumulator, so the unit computes the same sums (the store dtype is unchanged). Rows that
    # do not fill the unit's smallest tile (decode) keep the batched kernel (launch_keys.matrix_unit_operands).
    # The store is the caller's product (`launch_keys.bmm_out`), on the unit and off it, decided before any widening:
    # a copy widened for the launch never decides what the caller gets back.
    out_dtype = _lk.bmm_out(a.shape[1], a.nbx_dtype, b.nbx_dtype, _core._compute().native_bf16, NBX_FORCE_FP32_ACCUM,
                            contract_half, keep_range, wide_a)
    _mu_tile = _gemm_unit_tile(a.nbx_dtype, b.nbx_dtype, a.shape[1], b.shape[2])
    if _mu_tile is not None:
        a, b = _product_operand(a), _product_operand(b, row_major=not allow_strided_b)
        c = _nt.empty((a.shape[0], a.shape[1], b.shape[2]), device=a.device, dtype=out_dtype)
        _gemm_m8n8k4(a, b, None, c, 1.0, 0.0, False, _epilogue, _mu_tile)
        return c

    # Hardware-gated fp16→fp32 input upcast - same rationale as mm().
    # Use nbx_dtype for guard comparisons; .dtype returns triton.language.dtype.
    # The operand decisions are `launch_keys.bmm_dtypes` - the function the derived census keys
    # with (NBX_FORCE_FP32_ACCUM first; an fp16 activation widened in memory on hardware without
    # native bf16 - bmm has no PROMOTE_A; an fp16 weight under fp32 widened in the kernel there;
    # any other mismatch widened to the widest). The wrapper only casts; the store is `out_dtype` above.
    a_to, b_to, promote_b = _lk.bmm_dtypes(a.nbx_dtype, b.nbx_dtype,
                                           _core._compute().native_bf16, NBX_FORCE_FP32_ACCUM, wide_a)
    B, M, K = a.shape
    N = b.shape[2]
    a, b = _product_operand(a, a_to), _product_operand(b, b_to, row_major=not allow_strided_b)
    c = _nt.empty((B, M, N), device=a.device, dtype=out_dtype)
    ieee = _lk.ieee_dot(a.nbx_dtype, b.nbx_dtype, out_dtype, False, promote_b, _core._compute().native_bf16)
    classes = _lk.batched_product_classes(M, N, K, a.nbx_dtype, b.nbx_dtype, out_dtype, out_dtype)

    # Match mm() - sync Triton driver to a's device immediately before launch.
    # _nt.empty(...) above can cudaSetDevice without updating Triton's
    # driver active device, and dtype alignment paths may also have touched
    # it. Without this, batched kernels on non-zero devices hit
    # "Pointer argument (at 0) cannot be accessed from Triton".
    set_device(a)
    # Batched launch - grid axis 2 walks the batch inside the kernel
    # (baddbmm_kernel HAS_BIAS=False). `c` doubles as the (dead) bias
    # pointer: with HAS_BIAS=False the bias load is compiled out, so no
    # uninitialized read; alpha/beta are likewise unused. matmul_wrapper
    # collapses ALL leading dims into B: `axis_slices` cuts a batch past the
    # grid axis ceiling (one launch and no narrow() below it).
    for zb, a_z, b_z, c_z in axis_slices(B, a, b, c):
        grid = lambda META, _zb=zb: (
            triton.cdiv(M, META['BLOCK_M']) * triton.cdiv(N, META['BLOCK_N']),
            1,
            _zb,
        )
        _core._autotune_headroom_guard(baddbmm_kernel[grid])(
            a_z, b_z, c_z, c_z,
            1.0, 0.0,
            M, N, K, *classes,
            a.stride(0), a.stride(1), a.stride(2),
            b.stride(0), b.stride(1), b.stride(2),
            c.stride(0), c.stride(1), c.stride(2),
            0, 0, 0,
            IEEE_PRECISION=ieee,
            PROMOTE_B=promote_b,
            HAS_BIAS=False,
            EPILOGUE=_epilogue,
        )
    return c


def matmul_wrapper(a, b, contract_half: bool = False):
    """General matmul dispatcher: routes to mm, bmm, or mv based on input dims; `contract_half`, the store width the
    caller decided (False: conservative), goes to the product the route takes.

    The route, by the ranks of the operands:
    - 2D × 2D → mm
    - 3D × 3D → bmm
    - 2D × 1D → mv
    - 1D × 1D → dot; a vector on the left is one row, on the right one column, and that axis leaves the result
    - ND × 2D → reshape to batched mm
    - ND × ND, 2D × ND, 3D × 3D of unequal batches → the leading dims broadcast, then folded into bmm's batch
    """
    _core.refuse_apart("matmul", input=a, other=b)
    if a.ndim == 1 and b.ndim == 1:
        return dot_wrapper(a, b)
    if a.ndim == 1 and b.ndim > 1:
        return matmul_wrapper(a.unsqueeze(0), b, contract_half=contract_half).squeeze(-2)
    if b.ndim == 1 and a.ndim > 2:
        return matmul_wrapper(a, b.unsqueeze(1), contract_half=contract_half).squeeze(-1)
    route = _lk.matmul_route(a.ndim, b.ndim)      # the route the derived census keys with
    if route == "mm":
        return mm(a, b, contract_half=contract_half)
    if route == "bmm" and a.shape[0] == b.shape[0]:
        return bmm(a, b, contract_half=contract_half)
    if route == "mv":
        return mv_wrapper(a, b, contract_half=contract_half)
    if route == "batched":
        # Batched: reshape a to (batch, M, K), mm each, reshape back
        orig_shape = a.shape
        M, K = orig_shape[-2], orig_shape[-1]
        batch = math.prod(orig_shape[:-2])
        a_3d = a.view(batch, M, K)
        # `b` keeps its own rows: a `b` of one row spread over K would be computed instead of refused
        result = bmm(a_3d, b.unsqueeze(0).expand(batch, *b.shape), contract_half=contract_half)
        return result.view(*orig_shape[:-1], b.shape[1])
    if route in ("bmm", "general"):
        _refuse_another_contraction("matmul", a.shape[-2:], b.shape[-2:])
        # General batched matmul. bmm is strictly 3D, so collapse the leading
        # batch dims into one, bmm, then restore the batch shape. Passing raw 4-D
        # tensors straight to bmm unpacked a 3-tuple → "too many values".
        M, K = a.shape[-2], a.shape[-1]
        Kb, N = b.shape[-2], b.shape[-1]
        lead_a, lead_b = tuple(a.shape[:-2]), tuple(b.shape[:-2])
        try:
            lead = broadcast_shapes(lead_a, lead_b)
        except ValueError as e:
            raise ValueError(f"matmul: {tuple(a.shape)} by {tuple(b.shape)}: the leading dims do not broadcast") from e
        batch, batch_a, batch_b = math.prod(lead), math.prod(lead_a), math.prod(lead_b)
        # both batches repeat along different axes ([2, 1] by [1, 3]): no stride walks their pairs, `view` lays them out
        if batch_a not in (1, batch):
            a = a.expand(*lead, M, K)
        if batch_b not in (1, batch):
            b = b.expand(*lead, Kb, N)
        a_3d = a.view(1, M, K).expand(batch, M, K) if batch_a == 1 != batch else a.view(batch, M, K)
        b_3d = b.view(1, Kb, N).expand(batch, Kb, N) if batch_b == 1 != batch else b.view(batch, Kb, N)
        result = bmm(a_3d, b_3d, contract_half=contract_half)
        return result.view(*lead, M, N)
    raise RuntimeError(f"matmul: unsupported shapes {a.shape} × {b.shape}")


def linear_wrapper(input, weight, bias=None, contract_half: bool = False):
    """aten::linear - y = input @ weight.T + bias.

    The operands:
      input : (..., in_features)
      weight: (out_features, in_features)   - NOT pre-transposed
      bias  : (out_features,) | None
      output: (..., out_features)

    Routes through the existing mm / bmm / addmm primitives with an
    implicit transpose on `weight`. No new kernel launches beyond what
    these helpers already do. `contract_half`: the product's store width the caller decided (False: conservative).
    """
    _core.refuse_apart("linear", input=input, weight=weight, bias=bias)
    w_t = weight.t()
    if bias is None:
        return matmul_wrapper(input, w_t, contract_half=contract_half)
    # matmul then broadcast-add, for inputs of any rank.
    # For pure 2D we could use addmm directly, but matmul_wrapper already
    # takes the mm path and `add` broadcasts cleanly.
    out = matmul_wrapper(input, w_t, contract_half=contract_half)
    return _ew.add(out, bias)


def _addmm_bias_shape(op, shape, M, N):
    """The shape the bias of a product [M, N] is read at, for `addmm` and its cost: [N], [1, N] or [M, N]. One number
    ([], [1], [1, 1]) or one number per row ([M, 1]) stands for N columns: the kernels read
    N elements of a row, so a narrower bias handed as it is would be read past its end. Any other shape is refused by
    name."""
    shape = tuple(int(d) for d in shape)
    rows, columns = shape[:-1], shape[-1] if shape else 1
    if len(rows) > 1 or (rows and rows[0] not in (1, M)):
        raise ValueError(f"{op}: a bias of shape {shape} does not spread over a product [{M}, {N}]: "
                         f"[N], [1, N] or [M, N], where one column stands for N")
    if columns not in (1, N):
        raise ValueError(f"{op}: a bias of shape {shape} has {columns} columns, the product N = {N}")
    return (*rows, N)


def addmm(bias, a, b, out_dtype=None, *,
          beta: float = 1.0, alpha: float = 1.0, _epilogue: int = 0, contract_half: bool = False) :
    """C = beta * bias + alpha * (A @ B).
    Kernel accumulates in fp32 (hardware). Output matches input dtype.
    DtypeEngine handles overflow protection externally.

    Small-M fast path (M <= 4): per-row addmv. The bias is broadcast to [M, N] (`_addmm_bias_shape`), and
    not read where `beta` is 0: a NaN it holds does not reach the output.

    `_epilogue` (fusion_vertical pass): fused elementwise epilogue code
    (0 none, 1 silu, 2 gelu exact, 3 gelu tanh, 4 relu, 5 tanh, 6 sigmoid) with per-stage rounding
    emulation in-kernel; M <= 4 decode path stays unfused (see mm()).

    `contract_half`: the store width the caller decided for this product (`_matmul_out_dtype`); False, the default,
    stores conservative.

    `out_dtype` (`aten::addmm.dtype`): see `_in_out_dtype`.
    """
    rows = (math.prod(a.shape[:-1]), *a.shape[-1:])    # an `a` of more than two dims is computed on its flat rows
    _refuse_another_contraction("addmm", rows, b.shape)
    spread = _addmm_bias_shape("addmm", bias.shape, rows[0], b.shape[1])
    _core.refuse_apart("addmm", input=bias, mat1=a, mat2=b)
    if out_dtype is not None:
        bias, a, b = _in_out_dtype("addmm", out_dtype, bias, a, b)
    a = _core._ensure_cuda(a)
    if beta == 0:
        spread = (b.shape[1],)
        bias = _nt.zeros(spread, dtype=bias.nbx_dtype, device=a.device)

    # Hardware-gated fp16→fp32 input upcast - same rationale as mm().
    # Use nbx_dtype for guard comparisons; .dtype returns triton.language.dtype.
    # The operand decisions are `launch_keys.addmm_dtypes` - the function the derived census
    # keys with (NBX_FORCE_FP32_ACCUM first; PROMOTE_A / PROMOTE_B in-kernel widenings on hardware
    # without native bf16; any other mismatch widened to the widest; the bias widened in-kernel
    # under an fp32 activation, else cast to the activation's dtype). The wrapper only casts.
    a_to, b_to, bias_to, promote_a, promote_b, promote_bias = _lk.addmm_dtypes(
        a.nbx_dtype, b.nbx_dtype, bias.nbx_dtype, _core._compute().native_bf16, NBX_FORCE_FP32_ACCUM)
    if a.nbx_dtype != a_to:
        a = a.to(a_to)
    if b.nbx_dtype != b_to:
        b = b.to(b_to)
    if bias.nbx_dtype != bias_to:
        bias = bias.to(bias_to)

    if a.ndim > 2:
        orig_lead = a.shape[:-1]
        a2d = a.contiguous().view(*rows)
        out2d = addmm(bias, a2d, b, beta=beta, alpha=alpha, _epilogue=_epilogue, contract_half=contract_half)
        return out2d.view(*orig_lead, out2d.shape[-1])

    M, K = a.shape
    N = b.shape[1]
    if _lk.empty_product(M, N, K):                     # no launch, the key formers agree
        return _bias_alone(bias, beta, (M, N), _matmul_out_dtype(a, M, force_fp32=promote_a and M > 4,
                                                                 contract_half=contract_half), _epilogue)
    if spread != tuple(bias.shape):
        bias = bias.expand(spread)              # made dense below, with any other bias of a repeated element

    if M <= 4:
        a = a.contiguous()
        bias = bias.contiguous()
        bt = b.t()
        c = _nt.empty((M, N), device=a.device,
                            dtype=_matmul_out_dtype(a, M, contract_half=contract_half))
        for i in range(M):
            br = bias if bias.ndim == 1 else bias[i if bias.shape[0] == M else 0]
            c[i] = addmv_wrapper(br, bt, a[i], beta=beta, alpha=alpha, contract_half=contract_half)
        return _apply_matmul_epilogue(c, _epilogue)

    a = _product_operand(a)
    # A pre-transposed weight is walked by its strides (as mm); only a repeated row
    # or column (stride 0) is materialised, the kernel's tile loads need a real address.
    b = _product_operand(b, row_major=False)
    bias = bias.contiguous()
    out_dtype = _matmul_out_dtype(a, M, force_fp32=promote_a, contract_half=contract_half)
    c = _nt.empty((M, N), device=a.device, dtype=out_dtype)
    ieee = _lk.ieee_dot(a.nbx_dtype, b.nbx_dtype, out_dtype, promote_a, promote_b, _core._compute().native_bf16)
    per_row = len(spread) == 2 and spread[0] != 1
    # Row banding above 2^31 output elements, exactly as `mm` - see the comment there. A bias of
    # one row is shared by every band and passed whole; a bias per row is cut with the output.
    bands = [(0, M)]
    if N > 0 and M * N > _NBX_MM_MAX_OUTPUT_ELEMS:
        per = max(1, _NBX_MM_MAX_OUTPUT_ELEMS // N)
        bands = [(r, min(r + per, M)) for r in range(0, M, per)]
    m_bucket = _bucket_of(GEMM_ROWS, M)
    _mu_tile = _gemm_unit_tile(a.nbx_dtype, b.nbx_dtype, M, N)
    for r0, r1 in bands:
        rows = r1 - r0
        a_b = a[r0:r1] if len(bands) > 1 else a
        c_b = c[r0:r1] if len(bands) > 1 else c
        bias_b = bias[r0:r1] if per_row and len(bands) > 1 else bias
        args = (a_b, b, bias_b, c_b, rows, N, K, m_bucket, a_b.stride(0), a_b.stride(1), b.stride(0), b.stride(1),
                c_b.stride(0), c_b.stride(1), alpha, beta)
        kwargs = dict(IEEE_PRECISION=ieee, PROMOTE_B=promote_b, PROMOTE_A=promote_a, PROMOTE_BIAS=promote_bias,
                      BIAS_PER_ROW=per_row, EPILOGUE=_epilogue)
        tile = _gemm_route(addmm_kernel, args, kwargs, _mu_tile, rows, N, K, c_dtype=c_b.nbx_dtype, bias_dtype=bias.nbx_dtype)
        if tile is not None:
            _gemm_m8n8k4(a_b, b, bias_b, c_b, alpha, beta, promote_bias, _epilogue, tile,
                         bias_strides=(0, N, 1) if per_row else None)
            continue
        grid = (lambda META, _m=rows: (triton.cdiv(_m, META['BLOCK_M']) * triton.cdiv(N, META['BLOCK_N']),))
        _core._autotune_headroom_guard(addmm_kernel[grid])(*args, **kwargs)
    return c


# Epilogue string -> kernel code mapping (fusion_vertical pass). Kept in
# ONE place so the emitter, the wrappers, and the kernel constexpr codes
# cannot drift apart.
_MATMUL_EPILOGUE_CODES = {
    ("silu", "none"): 1,
    ("silu", "tanh"): 1,   # approximate is silu-irrelevant; tolerate
    ("gelu", "none"): 2,
    ("gelu", "tanh"): 3,
    ("relu", "none"): 4,
    ("tanh", "none"): 5,
    ("sigmoid", "none"): 6,
}

_BINARY_MATMUL_EPILOGUES = ("add", "mul")


def _resolve_epilogue(epilogue: str, approximate: str, other):
    """Validate and resolve unary code or binary op for matmul epilogues."""
    if epilogue in _BINARY_MATMUL_EPILOGUES:
        if other is None:
            raise ValueError(f"epilogue={epilogue!r} requires a non-None 'other' tensor")
        return 0, epilogue
    if other is not None:
        raise ValueError(f"epilogue={epilogue!r} does not accept an 'other' tensor")
    code = _MATMUL_EPILOGUE_CODES.get((epilogue, approximate))
    if code is None:
        raise ValueError(f"Unsupported matmul epilogue {epilogue!r} (approximate={approximate!r})")
    return code, None


def _apply_binary_epilogue(out, binary_op: str, other):
    return _ew.add(out, other) if binary_op == "add" else _ew.mul(out, other)


def mm_epilogue_wrapper(a, b, epilogue: str = "silu",
                        approximate: str = "none", other=None, contract_half: bool = False):
    """custom::mm_epilogue - aten::mm fused with a unary or binary
    elementwise epilogue (fusion_vertical pass, EXACT gate). One kernel launch
    for unary epilogues; byte-identical to the unfused pair via per-stage
    rounding emulation + shared autotune config (same kernel function)."""
    code, binary_op = _resolve_epilogue(epilogue, approximate, other)
    out = mm(a, b, _epilogue=code, contract_half=contract_half)
    return _apply_binary_epilogue(out, binary_op, other) if binary_op else out


def addmm_epilogue_wrapper(bias, a, b, beta: float = 1.0,
                           alpha: float = 1.0, epilogue: str = "silu",
                           approximate: str = "none", other=None, contract_half: bool = False):
    """custom::addmm_epilogue - aten::addmm fused with a unary or binary
    elementwise epilogue (fusion_vertical pass, EXACT gate)."""
    code, binary_op = _resolve_epilogue(epilogue, approximate, other)
    out = addmm(bias, a, b, beta=beta, alpha=alpha, _epilogue=code, contract_half=contract_half)
    return _apply_binary_epilogue(out, binary_op, other) if binary_op else out


def bmm_epilogue_wrapper(a, b, epilogue: str = "silu",
                         approximate: str = "none", other=None, contract_half: bool = False):
    """custom::bmm_epilogue - aten::bmm with a unary (fused in-kernel) or
    binary (separate add/mul launch) elementwise epilogue."""
    code, binary_op = _resolve_epilogue(epilogue, approximate, other)
    out = bmm(a, b, _epilogue=code, contract_half=contract_half)
    return _apply_binary_epilogue(out, binary_op, other) if binary_op else out
#: A matmul launch whose OUTPUT holds more than this many elements is split along M. The
#: boundary is 2^31 because that is where an int32 element offset wraps; the margin below it
#: is deliberate, so a tile that straddles the boundary is never the last one.
_NBX_MM_MAX_OUTPUT_ELEMS = 2 ** 31 - 2 ** 20


# ---------------------------------------------------------------------------
# Dot product (2 vectors → scalar)
# ---------------------------------------------------------------------------

def dot_wrapper(x, y) :
    """Dot product of two vectors of one length: sum(x * y). Two-phase reduction for large N."""
    if x.ndim != 1 or tuple(x.shape) != tuple(y.shape):
        raise ValueError(f"dot: {tuple(x.shape)} by {tuple(y.shape)}: two vectors of one length")
    _core.refuse_apart("dot", input=x, other=y)
    x, y = x.contiguous(), y.contiguous()
    N = x.numel()
    if N == 0:
        return _sum_of_none((), x.nbx_dtype, x.device)
    BLOCK_SIZE = min(triton.next_power_of_2(N), 4096)

    if N <= BLOCK_SIZE:
        out = _nt.empty([], dtype=DType.float32, device=x.device)
        set_device(x)
        dot_kernel_small[(1,)](x, y, out, N, BLOCK_SIZE=BLOCK_SIZE)
        return out.to(x.nbx_dtype)
    else:
        mid_size = triton.cdiv(N, BLOCK_SIZE)
        mid = _nt.empty(mid_size, dtype=DType.float32, device=x.device)
        set_device(x)
        dot_kernel_partial[(mid_size,)](x, y, mid, N, BLOCK_SIZE=BLOCK_SIZE)
        BLOCK_MID = triton.next_power_of_2(mid_size)
        out = _nt.empty([], dtype=DType.float32, device=x.device)
        set_device(mid)
        dot_kernel_reduce[(1,)](mid, out, mid_size, BLOCK_MID=BLOCK_MID)
        return out.to(x.nbx_dtype)


# ---------------------------------------------------------------------------
# MV (matrix-vector multiply)
# ---------------------------------------------------------------------------

def _gemv_rows(bt, a, c, M: int, contract_half: bool = False) -> None:
    """The M rows' GEMVs into the output `c`: one launch that reads each weight tile once for all rows (`gemv_rows_kernel`,
    2 to 8 rows) - bit-for-bit M launches of the GEMV kernel - or the GEMV itself at one row. Written in place when the
    product's dtype is the output's, else converted from a product of its own dtype, the same rounding as before."""
    row_out = _matmul_out_dtype(bt, contract_half=contract_half)
    if M == 1:
        if row_out == c.nbx_dtype:
            mv_wrapper(bt, a[0], out=c[0], contract_half=contract_half)
        else:
            c[0] = mv_wrapper(bt, a[0], contract_half=contract_half)
        return
    out = c if row_out == c.nbx_dtype else _nt.empty(tuple(c.shape), device=c.device, dtype=row_out)
    gemv_rows_wrapper(bt, a, out, contract_half=contract_half)
    if out is not c:
        c.copy_(out)


def gemv_rows_wrapper(mat, vecs, out, contract_half: bool = False) -> None:
    """`out[r, i] = sum_j(mat[i, j] * vecs[r, j])` for 2 to 8 rows `r`, in one launch: bit-for-bit the rows `mv_wrapper`
    gives, the weight read once. `mat` [N, K] (K-contiguous rows, else copied once), `vecs` [M, K] contiguous, `out`
    [M, N] of `_matmul_out_dtype(mat, contract_half=contract_half)`.

    The tile is the GEMV's own certified one for the key (the N and K buckets, the dtypes): asked from its tuner
    without launching it (`certified_config`) - served the same certificate, nothing swept for the rows kernel; a key
    the directory and the machine's earlier sweeps do not hold is swept by the GEMV itself on the first row, as at one
    row. Rows per program stay the certificate's: capping them below it only slowed the launch (M4 Pro, 4 to 8 rows,
    2 048 to 5 632 wide: 1.5x to 20x slower at 1 to 2 rows per program, the same at the certificate's or above), and
    rows per program cannot move a bit (they do not enter the sum order)."""
    if vecs.ndim != 2 or not 2 <= vecs.shape[0] <= 8:
        raise ValueError(f"gemv_rows: the activation rows are {tuple(vecs.shape)}: 2 to 8 rows [M, K]")
    _refuse_another_vector("gemv_rows", mat.shape, vecs.shape[1:])
    (N, K), M = (int(d) for d in mat.shape), int(vecs.shape[0])
    store = _matmul_out_dtype(mat, contract_half=contract_half)
    if tuple(out.shape) != (M, N) or out.nbx_dtype != store:
        raise ValueError(f"gemv_rows: out is {tuple(out.shape)} {out.nbx_dtype}, the product is ({M}, {N}) {store}")
    if _lk.empty_product(M, N, K):                     # no launch, the key formers agree
        out.zero_()
        return
    if mat.stride(1) != 1:
        mat = mat.contiguous()          # justified: the kernel's rows must be K-contiguous
    if vecs.stride(1) != 1:
        vecs = vecs.contiguous()        # justified: the activation rows are read K-contiguous
    set_device(mat)
    cfg = _gemv_rows_config(mat, vecs[0], out[0], _bucket_of("N", N), _bucket_of("K", K))
    _launch_gemv_rows(mat, vecs, out, cfg)


def _gemv_rows_config(mat, vec, out, n_bucket, k_bucket):
    """The certified tile of the GEMV's key for `gemv_rows_kernel` (`gemv_rows_wrapper`); `vec` and `out` are the first
    row's, which the GEMV launches when the key has no tile yet."""
    probe = (mat, vec, out, *mat.shape, n_bucket, k_bucket,
             mat.stride(0), mat.stride(1), vec.stride(0), out.stride(0))
    cfg = certified_config(_gemv_vec.gemv_vec_kernel, probe, {})
    if cfg is None:
        _launch_gemv(mat, vec, out, n_bucket, k_bucket)    # the GEMV sweeps its key (row 0, as at one row) and keeps it
        cfg = certified_config(_gemv_vec.gemv_vec_kernel, probe, {})
        if cfg is None and launch_observer().active():
            cfg = _gemv_vec.gemv_vec_kernel.configs[0]    # an observed run sweeps nothing: its key is recorded, any tile stands for the launch it does not make
        if cfg is None:
            raise RuntimeError(f"ZERO FALLBACK: the GEMV left no configuration for its key (N={mat.shape[0]}, K={mat.shape[1]}) "
                               f"after its sweep; the rows kernel takes the GEMV's tile and has none to take")
    return cfg


def _launch_gemv_rows(mat, vecs, out, cfg) -> None:
    """One launch of `gemv_rows_kernel` at the GEMV's tile `cfg`, its operands laid out (`gemv_rows_wrapper`)."""
    N, K = mat.shape
    block_n = int(cfg.kwargs["BLOCK_N"])
    _gemv_vec.gemv_rows_kernel[(triton.cdiv(N, block_n),)](
        mat, vecs, out,
        N, K,
        mat.stride(0), mat.stride(1),
        vecs.stride(0),
        out.stride(0), out.stride(1),
        ROWS=vecs.shape[0], BLOCK_N=block_n, BLOCK_K=int(cfg.kwargs["BLOCK_K"]),
        num_warps=int(cfg.num_warps), num_stages=int(cfg.num_stages),
    )


def _launch_gemv(mat, vec, out, n_bucket, k_bucket) -> None:
    """One launch of the GEMV kernel, its operands laid out (`mv_wrapper`)."""
    N, K = mat.shape
    _gemv_vec.gemv_vec_kernel[lambda META: (triton.cdiv(N, META['BLOCK_N']),)](
        mat, vec, out,
        N, K, n_bucket, k_bucket,
        mat.stride(0), mat.stride(1),
        vec.stride(0),
        out.stride(0),
    )


def mv_wrapper(mat, vec, out=None, contract_half: bool = False) :
    """Matrix-vector multiply: out[i] = sum_j(mat[i, j] * vec[j]); written into `out` (a vector of N, any stride, the
    matmul's output dtype) when given - a small-M matmul's row, so no result is copied twice.

    The SIMT gemv_vec kernel (ops/gemv_vec.py, adopted 2026-08-24 over the FlagGems mv kernel: its (BLOCK_N,)
    per-chunk-reduced accumulator, all of K inside one program in fixed order - no split-K atomics). Its tile -
    rows per program, K chunk, warps, stages - is the certified configuration of the key (workstream 1, small-M
    GEMM): the N and K buckets from the launcher's own `bucket_of` and the dtypes of its tensors, the key the derived
    census forms (`launch_keys.mv_launches`). `contract_half`: the store width the caller decided (False:
    conservative), as `mm`.
    """
    _refuse_another_vector("mv", mat.shape, vec.shape)
    N, K = mat.shape
    store = _matmul_out_dtype(mat, contract_half=contract_half)
    if out is not None and (tuple(out.shape) != (N,) or out.nbx_dtype != store):
        raise ValueError(f"mv: out is {tuple(out.shape)} {out.nbx_dtype}, the product is ({N},) {store}")
    _core.refuse_apart("mv", input=mat, vec=vec, out=out)
    if _lk.empty_product(1, N, K):                     # no launch, the key formers agree
        return _sum_of_none((N,), store, mat.device) if out is None else out.zero_()
    # A wrapper that copies whatever it is given cannot honour a caller that took care not to
    # give it a copy. The gemv kernels take the matrix's two strides and the vector's one; what
    # they need is K-contiguous ROWS (stride(1) == 1: the pre-transposed weight layout, where
    # the loads vectorise) - a matrix whose rows are strided is copied once here and the line
    # says why; a vector is read through its stride, a broadcast (stride 0) materialised.
    if mat.stride(1) != 1:
        mat = mat.contiguous()          # justified: the kernel's rows must be K-contiguous
    if vec.stride(0) == 0:
        vec = vec.contiguous()          # justified: a broadcast vector has no stride to walk
    if out is None:
        out = _nt.empty(N, device=mat.device, dtype=store)
    set_device(mat)
    _launch_gemv(mat, vec, out, _bucket_of("N", N), _bucket_of("K", K))
    return out


# ---------------------------------------------------------------------------
# Baddbmm (batched addmm)
# ---------------------------------------------------------------------------

def baddbmm_wrapper(
    input, batch1, batch2, out_dtype=None, *,
    beta: float = 1.0, alpha: float = 1.0,
) :
    """Batched addmm: out = beta * input + alpha * (batch1 @ batch2), `input` spread over [B, M, N] as `aten::baddbmm`
    does. `out_dtype`: see `_in_out_dtype`."""
    _refuse_another_contraction("baddbmm", batch1.shape, batch2.shape, batched=True)
    (B, M, K), N = batch1.shape, batch2.shape[2]
    _refuse_another_bias("baddbmm", input.shape, (B, M, N))
    _core.refuse_apart("baddbmm", input=input, batch1=batch1, batch2=batch2)
    input, batch1, batch2 = _in_out_dtype("baddbmm", out_dtype, input, batch1, batch2)
    if beta == 0:                                      # a bias weighted by nothing is not read: its NaN stays out
        input = _nt.zeros((1, 1, 1), device=batch1.device, dtype=input.nbx_dtype)
    if _lk.empty_product(M, N, K):                     # no launch, the key formers agree
        return _bias_alone(input, beta, (B, M, N), batch1.nbx_dtype)
    batch1, batch2 = _product_operand(batch1), _product_operand(batch2)
    input = input.contiguous()
    output = _nt.empty((B, M, N), device=batch1.device, dtype=batch1.nbx_dtype)

    # A dim the bias does not have, or has at size 1, is walked with stride 0: the memory stride of a size-1 dim would
    # walk PAST the bias row or column (wrong values, out of bounds on the last batch).
    bias_batch_stride, bias_m_stride, bias_n_stride = (0,) * (3 - input.ndim) + tuple(
        input.stride(d) if input.shape[d] > 1 else 0 for d in range(input.ndim))

    _mu_tile = _gemm_unit_tile(batch1.nbx_dtype, batch2.nbx_dtype, M, N)
    if _mu_tile is not None:           # the matrix unit (same epilogue: alpha * acc + beta * bias, cast to output)
        _gemm_m8n8k4(batch1, batch2, input, output, alpha, beta, False, 0, _mu_tile,
                     bias_strides=(bias_batch_stride, bias_m_stride, bias_n_stride))
        return output

    set_device(batch1)
    classes = _lk.batched_product_classes(M, N, K, batch1.nbx_dtype, batch2.nbx_dtype, batch1.nbx_dtype, input.nbx_dtype)
    # IEEE_PRECISION=True preserves the kernel's historical
    # `allow_tf32=False` dot semantics for fp32 inputs (ignored by tl.dot
    # for half inputs). HAS_BIAS=True keeps the beta*bias epilogue.
    for zb, b1_z, b2_z, out_z, bias_z in axis_slices(B, batch1, batch2, output,
                                                     input if bias_batch_stride else None):
        bias_z = input if bias_z is None else bias_z
        grid = lambda META, _zb=zb: (
            triton.cdiv(M, META['BLOCK_M']) * triton.cdiv(N, META['BLOCK_N']),
            1,
            _zb,
        )
        _core._autotune_headroom_guard(baddbmm_kernel[grid])(
            b1_z, b2_z, out_z, bias_z,
            alpha, beta,
            M, N, K, *classes,
            batch1.stride(0), batch1.stride(1), batch1.stride(2),
            batch2.stride(0), batch2.stride(1), batch2.stride(2),
            output.stride(0), output.stride(1), output.stride(2),
            bias_batch_stride, bias_m_stride, bias_n_stride,
            IEEE_PRECISION=True,
            PROMOTE_B=False,
            HAS_BIAS=True,
        )
    return output


# ---------------------------------------------------------------------------
# Addmv (matrix-vector with bias)
# ---------------------------------------------------------------------------

def addmv_wrapper(
    input, mat, vec,
    beta: float = 1.0, alpha: float = 1.0, contract_half: bool = False,
) :
    """Matrix-vector with bias: out = beta * input + alpha * (mat @ vec), one number of `input` standing for the N as
    `aten::addmv` spreads it; `contract_half` the store width the caller decided (False: conservative), as `mm`."""
    _refuse_another_vector("addmv", mat.shape, vec.shape)
    N, M = mat.shape
    _refuse_another_bias("addmv", input.shape, (N,))
    _core.refuse_apart("addmv", input=input, mat=mat, vec=vec)
    if beta == 0:                                      # a bias weighted by nothing is not read: its NaN stays out
        input = _nt.zeros((1,), device=mat.device, dtype=input.nbx_dtype)
    if _lk.empty_product(1, N, M):                     # no launch, the key formers agree
        return _bias_alone(input, beta, (N,), _matmul_out_dtype(mat, contract_half=contract_half))
    if tuple(input.shape) != (N,):
        input = input.expand(N)                        # laid below: the kernel reads N elements
    mat, vec = mat.contiguous(), vec.contiguous()
    input = input.contiguous()
    out = _nt.empty(N, device=mat.device, dtype=_matmul_out_dtype(mat, contract_half=contract_half))
    set_device(mat)
    # rows, reduction tile, warps: the certified configuration of the key (workstream 1, small-M GEMM) - the N and M
    # buckets and the dtypes of its tensors, the key the derived census forms (`launch_keys.addmv_launches`)
    addmv_kernel[lambda META: (triton.cdiv(N, META['BLOCK_N']),)](
        mat, vec, input, out,
        N, M, _bucket_of("N", N), _bucket_of("M", M),
        alpha, beta,
        mat.stride(0), mat.stride(1),
        vec.stride(0),
        input.stride(0),
        out.stride(0),
    )
    return out


def _source_steps(size, out_size, align_corners, scale):
    """(step, start, den, last): output entry o reads the input at (o * step + start) / den, clamped to [0, last / den],
    last / den = size - 1. The fraction is exact for a step set by the sizes; a given `scale` steps by the fraction
    nearest 1 / scale whose products stay within 62 bits."""
    if align_corners:                                  # an axis of one output entry reads the first input entry
        step = Fraction(size - 1, out_size - 1) if out_size > 1 else Fraction(0)
        return 2 * step.numerator, 0, 2 * step.denominator, (size - 1) * 2 * step.denominator
    step = Fraction(size, out_size)
    if scale:
        step = Fraction(1.0 / scale)
        step = step.limit_denominator(max(1, 2 ** 60 // max(size, out_size * math.ceil(step))))
    p, q = step.numerator, step.denominator
    return 2 * p, p - q, 2 * q, (size - 1) * 2 * q


def upsample_bilinear2d_wrapper(x, output_size, align_corners=False,
                                scales_h=None, scales_w=None) :
    """Bilinear upsampling. The output is `output_size`, or without one the input times the scales, rounded down. A
    scale given sets the sampling step (1 / scale), unless `align_corners`; the `.vec` form gives both
    scales as one list, in `scales_h`'s place."""
    N, C, IH, IW = x.shape
    scales_h, scales_w = _sh.axis_scales((scales_h, scales_w))
    OH, OW = _sh.upsampled_size("upsample_bilinear2d", output_size, (IH, IW), (scales_h, scales_w))
    output = _nt.empty((N, C, OH, OW), device=x.device, dtype=x.nbx_dtype)
    if output.numel() == 0:
        return output
    steps = (*_source_steps(IH, OH, align_corners, scales_h), *_source_steps(IW, OW, align_corners, scales_w))
    # Grid must match the kernel's axis use: program_id(0)→ow (OW, BLOCK_X),
    # program_id(1)→oh (OH, BLOCK_Y). The OH/OW axes were swapped here, which is
    # invisible for square outputs (OH==OW, the image-upscaler case) but drops
    # most output columns when OH != OW - e.g. the 1-D-as-2-D path used by
    # upsample_linear1d (H=1), which the Kokoro iSTFT SineGen relies on.
    x = x.contiguous()
    set_device(x)
    for n, x_n, out_n in axis_slices(N, x, output, per=C):
        grid = (
            triton.cdiv(OW, _core._BILINEAR_BX),
            triton.cdiv(OH, _core._BILINEAR_BY),
            n * C,
        )
        upsample_bilinear2d_kernel[grid](
            x_n, out_n,
            n, C, IH, IW, OH, OW,
            *steps,
            BLOCK_X=_core._BILINEAR_BX, BLOCK_Y=_core._BILINEAR_BY,
            num_warps=4)
    return output


# ===========================================================================
# INTERPOLATION - upsample_linear1d via bilinear2d
# ===========================================================================

def upsample_linear1d_wrapper(x, output_size, align_corners: bool = False,
                              scales=None) :
    """upsample_linear1d via bilinear2d: [N,C,L] → unsqueeze → [N,C,1,L] → bilinear2d → squeeze.

    The length is `output_size`, or without one the input's times the scale, rounded down (`upsampled_size`); a scale
    beside a size sets the sampling step alone."""
    x = _core._ensure_cuda(x).contiguous()
    x_4d = x.unsqueeze(2)  # [N, C, 1, L]

    (scale,) = _sh.axis_scales((scales,))
    (out_l,) = _sh.upsampled_size("upsample_linear1d", output_size, (x.shape[-1],), (scale,))
    result_4d = upsample_bilinear2d_wrapper(x_4d, [1, out_l], align_corners, None, scale)
    return result_4d.squeeze(2)


def mm_cost(a, b, epilogue: int = 0, native_bf16=None, force_accum=None, contract_half: bool = False):
    """`mm` on `a` [M, K] and `b` [K, N] (`operand.Spec`s), in the wrapper's order: the operands cast to
    `launch_keys.mm_dtypes` (a dense copy each); then, at M <= 4, `a` made contiguous, the output [M, N] and, per row,
    the GEMV's own output (N at `matmul_out_dtype` for one row) only when that dtype is not the output's (else the row
    is written in place) - and a full copy of the weight when `mv_wrapper` makes one
    (`operand_layout.a_few_rows_copy`: a row-major weight, not a pre-transposed one nor a single row or column in one
    run) - each freed once copied into the output's row, then an epilogue (SiLU, GELU) makes its output while
    the GEMM's is alive; above, `a` made contiguous, `b` only when it repeats a row or a column
    (a zero stride), the output at `matmul_out_dtype` (fp32 when `a` was promoted), the matrix unit or the
    kernel allocating nothing more (row bands are views, the epilogue runs in the kernel). A local rebound frees its
    old buffer after the new one exists; the rest die at the return. `contract_half`: the store width the caller passes
    `mm` (False, the default: conservative). A product that launches nothing (`launch_keys.empty_product`) makes its
    output, then the epilogue's own on any M."""
    from nbxtensor._impl.ops import _cost as C
    from nbxtensor.shape import is_contiguous
    native_bf16 = bool(_core._compute().native_bf16) if native_bf16 is None else native_bf16
    force_accum = bool(NBX_FORCE_FP32_ACCUM) if force_accum is None else force_accum
    contract_half = bool(contract_half)
    st = C._Steps()
    _refuse_another_contraction("mm_cost", a.shape, b.shape)
    M, K = (int(d) for d in a.shape)
    N = int(b.shape[1])
    flops = 2 * M * N * K
    unlaunched = _lk.empty_product(M, N, K)
    held = {}

    def rebind(name, spec, label):
        i = st.alloc(label, spec.nbytes)
        old = held.get(name)
        held[name] = i
        if old is not None:
            st.free(old)
        return spec

    a_to, b_to, promote_a, _promote_b = _lk.mm_dtypes(DType[a.dtype], DType[b.dtype], native_bf16, force_accum)
    if DType[a.dtype] != a_to:
        a = rebind("a", C.Spec.contiguous(a.shape, a_to.name), "a cast")
    if DType[b.dtype] != b_to:
        b = rebind("b", C.Spec.contiguous(b.shape, b_to.name), "b cast")
    if not is_contiguous(a.shape, a.strides):
        a = rebind("a", C.Spec.contiguous(a.shape, a.dtype), "a made contiguous")
    if _lk.gemv_takes(a_to, b_to, M):
        out = _lk.matmul_out_dtype(DType[a.dtype], M, False, native_bf16, force_accum, contract_half)
        c = st.alloc("output", M * N * dtype_size(out), returned=epilogue == 0)
        row_out = _lk.matmul_out_dtype(DType[b.dtype], 1, False, native_bf16, force_accum, contract_half)
        copied = _a_few_rows_copy("mm", b.shape, b.strides)
        copy = st.alloc("the weight made K-contiguous (mv)", b.nbytes) if copied else None
        # the rows written in place into the output when the product's dtype is the output's (`mm`), else the
        # product of its own dtype (one row's GEMV, or the rows kernel's [M, N]) converted into it
        r = None if row_out == out or unlaunched else st.alloc("the GEMV rows' output", M * N * dtype_size(row_out))
        if copy is not None:
            st.free(copy)
        st.free(r)
    else:
        if _repeats_inside(b.shape, b.strides):
            b = rebind("b", C.Spec.contiguous(b.shape, b.dtype), "b broadcast made dense")
        out = _lk.matmul_out_dtype(DType[a.dtype], M, bool(promote_a), native_bf16, force_accum, contract_half)
        st.alloc("output", M * N * dtype_size(out), returned=not (epilogue and unlaunched))
        if not unlaunched:
            return st.done(flops)                            # an epilogue runs inside the kernel here (EPILOGUE)
    if epilogue:                                             # no kernel, or the GEMV rows: after, its own output
        for i in st.nest(C.elementwise_unary(C.Spec.contiguous((M, N), out.name)), "epilogue"):
            st.buffers[i][4] = True                          # the epilogue's output is the one returned
    return st.done(flops)


def addmm_cost(bias, a, b, epilogue: int = 0, native_bf16=None, force_accum=None, contract_half: bool = False):
    """`addmm` on `bias` (`_addmm_bias_shape`), `a` [..., K] and `b` [K, N] (`operand.Spec`s), in the wrapper's order:
    the three operands cast to `launch_keys.addmm_dtypes` (a dense copy each); an `a` of more than two dims made
    contiguous and flattened, the product computed on the flat rows (its view returned); then, at M <= 4, `a` and the
    bias made contiguous, the output [M, N] at `matmul_out_dtype` and per row the GEMV's own output (N for one row) -
    and the whole weight copied when `addmv_wrapper` copies it (`operand_layout.a_few_rows_copy`: a row-major weight,
    not a pre-transposed one nor a single row or column in one run) - each freed once copied into the output's row,
    then an epilogue's output beside the GEMM's; above, `a` and the bias made contiguous, `b` only when it repeats a row
    or a column, the output at `matmul_out_dtype` (fp32 when `a` was promoted), the epilogue in the kernel. A bias of
    one column is spread over N (its dense copy counted) and one of another shape refused, by the wrapper's own rule.
    `contract_half`: the store width the caller passes `addmm` (False, the default: conservative). A product that
    launches nothing (`launch_keys.empty_product`) makes what `_bias_alone` does: the output, the bias widened and
    weighted, then the epilogue's own output."""
    from nbxtensor._impl.ops import _cost as C
    from nbxtensor.shape import is_contiguous
    native_bf16 = bool(_core._compute().native_bf16) if native_bf16 is None else native_bf16
    force_accum = bool(NBX_FORCE_FP32_ACCUM) if force_accum is None else force_accum
    contract_half = bool(contract_half)
    rows = (math.prod(a.shape[:-1]), *a.shape[-1:])
    _refuse_another_contraction("addmm_cost", rows, b.shape)
    spread = _addmm_bias_shape("addmm_cost", bias.shape, rows[0], b.shape[1])
    st = C._Steps()
    held = {}

    def rebind(name, spec, label):
        i = st.alloc(label, spec.nbytes)
        old = held.get(name)
        held[name] = i
        if old is not None:
            st.free(old)
        return spec

    a_to, b_to, bias_to, promote_a, _pb, _pbias = _lk.addmm_dtypes(
        DType[a.dtype], DType[b.dtype], DType[bias.dtype], native_bf16, force_accum)
    if DType[a.dtype] != a_to:
        a = rebind("a", C.Spec.contiguous(a.shape, a_to.name), "a cast")
    if DType[b.dtype] != b_to:
        b = rebind("b", C.Spec.contiguous(b.shape, b_to.name), "b cast")
    if DType[bias.dtype] != bias_to:
        bias = rebind("bias", C.Spec.contiguous(bias.shape, bias_to.name), "bias cast")
    if len(a.shape) > 2:
        if not is_contiguous(a.shape, a.strides):
            a = rebind("a", C.Spec.contiguous(a.shape, a.dtype), "a made contiguous (flattened)")
        a = C.Spec.contiguous(rows, a.dtype)
    M, K = (int(d) for d in a.shape)
    N = int(b.shape[1])
    if _lk.empty_product(M, N, K):
        out = _lk.matmul_out_dtype(DType[a.dtype], M, promote_a and M > 4, native_bf16, force_accum, contract_half)
        epilogue = epilogue and M * N                        # no value, no epilogue
        st.alloc("output", M * N * dtype_size(out), returned=not epilogue)      # first, before the bias is weighted
        if M * N:
            wide = bias.dtype if bias.dtype == "float64" else "float32"
            cast = None if bias.dtype == wide else st.alloc("bias widened", C.Spec.contiguous(bias.shape, wide).nbytes)
            st.nest(C.elementwise_unary(C.Spec(bias.shape, bias.strides, wide)), "weighted bias")
            st.free(cast)
        if epilogue:
            for i in st.nest(C.elementwise_unary(C.Spec.contiguous((M, N), out.name)), "epilogue"):
                st.buffers[i][4] = True
        return st.done(M * N)
    if spread != tuple(bias.shape):                          # one column stands for N: a step of 0
        bias = C.Spec(spread, (*bias.strides[:-1], 0), bias.dtype)
    flops = 2 * M * N * K
    if not is_contiguous(a.shape, a.strides):
        a = rebind("a", C.Spec.contiguous(a.shape, a.dtype), "a made contiguous")
    if not is_contiguous(bias.shape, bias.strides):
        bias = rebind("bias", C.Spec.contiguous(bias.shape, bias.dtype), "bias made contiguous")
    if M <= 4:
        out = _lk.matmul_out_dtype(DType[a.dtype], M, False, native_bf16, force_accum, contract_half)
        st.alloc("output", M * N * dtype_size(out), returned=epilogue == 0)
        row_out = _lk.matmul_out_dtype(DType[b.dtype], 1, False, native_bf16, force_accum, contract_half)
        copied = _a_few_rows_copy("addmm", b.shape, b.strides)
        for _ in range(M):
            copy = st.alloc("the weight made contiguous (addmv)", b.nbytes) if copied else None
            r = st.alloc("a row's GEMV output", N * dtype_size(row_out))
            if copy is not None:
                st.free(copy)
            st.free(r)
        if epilogue:
            for i in st.nest(C.elementwise_unary(C.Spec.contiguous((M, N), out.name)), "epilogue"):
                st.buffers[i][4] = True
        return st.done(flops)
    if _repeats_inside(b.shape, b.strides):
        b = rebind("b", C.Spec.contiguous(b.shape, b.dtype), "b broadcast made dense")
    out = _lk.matmul_out_dtype(DType[a.dtype], M, bool(promote_a), native_bf16, force_accum, contract_half)
    st.alloc("output", M * N * dtype_size(out), returned=True)
    return st.done(flops)


def bmm_cost(a, b, allow_strided_b: bool = False, native_bf16=None, force_accum=None, contract_half: bool = False,
             unit=None, keep_range: bool = False, wide_a: bool = False):
    """`bmm` on `a` [B, M, K] and `b` [B, K, N] (`operand.Spec`s): on the matrix unit (`launch_keys.matrix_unit_operands`)
    `a` made contiguous and `b` unless the caller lets it be walked by its strides (one of its rows or columns repeated
    by a step of 0 is laid even then), then the output; otherwise the
    operands at `launch_keys.bmm_dtypes` (a cast each, dense), made contiguous as above, one matrix spread over the batch
    counted once (`_product_operand`), then the output at
    `launch_keys.matmul_out_dtype` (fp32 for half inputs on hardware without native bf16 unless the caller passes
    `contract_half=True`, as to the wrapper; False, the default, prices the conservative store; `keep_range` as to the
    wrapper). The facts the wrapper
    reads from the run (`native_bf16`, `force_accum`) are the run's in force when None; `unit` the profile's matrix unit when None. A local rebound frees its old buffer after
    the new one exists; the rest die at the return."""
    from nbxtensor._impl.ops import _cost as C
    from nbxtensor.shape import is_contiguous
    native_bf16 = bool(_core._compute().native_bf16) if native_bf16 is None else native_bf16
    force_accum = bool(NBX_FORCE_FP32_ACCUM) if force_accum is None else force_accum
    contract_half = bool(contract_half)
    st = C._Steps()
    _refuse_another_contraction("bmm_cost", a.shape, b.shape, batched=True)
    Bz, M, K = (int(d) for d in a.shape)
    N = int(b.shape[2])
    flops = 2 * Bz * M * N * K
    ad, bd = DType[a.dtype], DType[b.dtype]
    held = {}

    def spread(x):
        return Bz > 1 and int(x.strides[0]) == 0

    def one_matrix(x):
        return C.Spec(x.shape[1:], x.strides[1:], x.dtype)

    def copied(x):
        x = one_matrix(x) if spread(x) else x
        return not is_contiguous(x.shape, x.strides)

    def laid(x, dtype):
        dense = C.Spec.contiguous(x.shape, dtype)
        return C.Spec(x.shape, (0, *dense.strides[1:]), dtype) if spread(x) else dense

    def rebind(name, spec, label):
        i = st.alloc(label, one_matrix(spec).nbytes if spread(spec) else spec.nbytes)
        old = held.get(name)
        held[name] = i
        if old is not None:
            st.free(old)
        return spec

    if _lk.matrix_unit_operands(ad, bd, M, unit) is not None:
        if copied(a):
            a = rebind("a", laid(a, a.dtype), "a made contiguous")
        if (not allow_strided_b or _repeats_inside(b.shape, b.strides)) and copied(b):
            b = rebind("b", laid(b, b.dtype), "b made contiguous")
        out = _lk.bmm_out(M, ad, bd, native_bf16, force_accum, contract_half, keep_range, wide_a)
        st.alloc("output", Bz * M * N * dtype_size(out), returned=True)
        return st.done(flops)
    a_to, b_to, _promote = _lk.bmm_dtypes(ad, bd, native_bf16, force_accum, wide_a)
    if ad != a_to:
        a = rebind("a", laid(a, a_to.name), "a cast")
    if bd != b_to:
        b = rebind("b", laid(b, b_to.name), "b cast")
    if copied(a):
        a = rebind("a", laid(a, a.dtype), "a made contiguous")
    if (not allow_strided_b or _repeats_inside(b.shape, b.strides)) and copied(b):
        b = rebind("b", laid(b, b.dtype), "b made contiguous")
    # the store is the caller's product (`bmm_out`, as the wrapper), never decided from the copies widened above
    out = _lk.bmm_out(M, ad, bd, native_bf16, force_accum, contract_half, keep_range, wide_a)
    st.alloc("output", Bz * M * N * dtype_size(out), returned=True)
    return st.done(flops)
