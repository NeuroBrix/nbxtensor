"""Spectral wrappers: FFTs (r2c, c2r, c2c), DFT matrices, STFT and its inverse. Cut out of wrappers.py by family (M2, 2026-10-29), unchanged; shared launch layer and run context stay in wrappers.py."""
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
from nbxtensor._impl.ops import conv_wrappers as _cnv
from nbxtensor._impl.ops import elementwise_wrappers as _ew
from nbxtensor._impl.ops import linalg_wrappers as _la
from nbxtensor._impl.ops import shape_wrappers as _shp
from nbxtensor._impl.ops import wrappers as _core


def _triton_fft_rows(x_real, x_imag, inverse: bool) -> tuple:
    """The radix-2 FFT of every row along the last dim, all rows in ONE launch per step:
    one bit-reversal and log2(N) butterfly stages, unscaled in both directions.
    Returns (real, imag) in the input's shape. N must be a power of 2.

    The rows were launched one at a time from the host - an STFT of a spoken sentence
    is thousands of frames, so thousands of launches per stage: chatterbox's census
    walk spent every py-spy sample inside that loop (2026-09-28), and every live
    Triton run through `aten::stft` paid the same per-frame cost."""
    from nbxtensor._impl.ops.fft_op import bit_reverse_rows_kernel, fft_stage_rows_kernel

    N = x_real.shape[-1]
    assert N > 0 and (N & (N - 1)) == 0, f"FFT size must be power of 2, got {N}"
    orig_shape = x_real.shape
    rows = x_real.numel() // N
    if rows == 0:                                          # no row: no launch
        return _nt.empty_like(x_real), _nt.empty_like(x_imag)
    xr = x_real.reshape(rows, N).contiguous()
    xi = x_imag.reshape(rows, N).contiguous()
    out_real = _nt.empty_like(xr)
    out_imag = _nt.empty_like(xi)
    log2n = N.bit_length() - 1
    total = rows * N
    set_device(xr)
    bit_reverse_rows_kernel[_ew._1d_grid(total)](xr, xi, out_real, out_imag, N, total, log2n,
                                             **_ew_meta(total))
    pairs = rows * (N // 2)
    for stage in range(1, log2n + 1):
        fft_stage_rows_kernel[_ew._1d_grid(pairs)](out_real, out_imag, N, pairs, stage,
                                               INVERSE=inverse, **_ew_meta(pairs))
    return out_real.reshape(orig_shape), out_imag.reshape(orig_shape)


def _triton_fft_forward(x_real, x_imag) -> tuple:
    """Forward FFT of every row along the last dim. Returns (real, imag). N a power of 2."""
    return _triton_fft_rows(x_real, x_imag, inverse=False)


def _dft_rfft_matrices(N, N_bins, ref):
    """cos[k,n] and -sin[k,n] rfft basis matrices [N_bins, N] (R33-pure kernel).
    Allocated on `ref`'s device."""
    import math
    from nbxtensor._impl.ops.dft import dft_rfft_matrix_kernel
    set_device(ref)
    cos_mat = _nt.empty((N_bins, N), dtype=DType.float32, device=ref.device)
    nsin_mat = _nt.empty((N_bins, N), dtype=DType.float32, device=ref.device)
    total = N_bins * N
    dft_rfft_matrix_kernel[_ew._1d_grid(total)](
        cos_mat, nsin_mat, N_bins, N, 2.0 * math.pi / N, **_ew_meta(total))
    return cos_mat, nsin_mat


def _idft_c2r_matrices(N, N_bins, ref):
    """irfft basis matrices [N_bins, N]: real_out = X_real @ C + X_imag @ S."""
    import math
    from nbxtensor._impl.ops.dft import idft_c2r_matrix_kernel
    set_device(ref)
    C = _nt.empty((N_bins, N), dtype=DType.float32, device=ref.device)
    S = _nt.empty((N_bins, N), dtype=DType.float32, device=ref.device)
    total = N_bins * N
    idft_c2r_matrix_kernel[_ew._1d_grid(total)](
        C, S, N_bins, N, 2.0 * math.pi / N, 1.0 / N,
        1 if (N % 2 == 0) else 0, **_ew_meta(total))
    return C, S


def _dft_r2c(x, onesided):
    """Real frames [.., N] → (X_real, X_imag) [.., N_bins] via DFT matmul."""
    N = x.shape[-1]
    N_bins = N // 2 + 1 if onesided else N
    cos_mat, nsin_mat = _dft_rfft_matrices(N, N_bins, x)
    lead = tuple(x.shape[:-1])
    M = 1
    for d in lead:
        M *= d
    x2 = x.reshape(M, N)
    if x2.nbx_dtype != DType.float32:
        x2 = x2.to(DType.float32)
    Xr = _la.matmul_wrapper(x2, cos_mat.transpose(0, 1).contiguous())   # [M, N_bins]
    Xi = _la.matmul_wrapper(x2, nsin_mat.transpose(0, 1).contiguous())  # [M, N_bins]
    return Xr.reshape(*lead, N_bins), Xi.reshape(*lead, N_bins)


def _dft_c2r(x_complex, N):
    """Complex spectrum [.., N_bins] → real [.., N] via inverse-DFT matmul."""
    N_bins = x_complex.shape[-1]
    Xr = x_complex.real.contiguous()
    Xi = x_complex.imag.contiguous()
    C, S = _idft_c2r_matrices(N, N_bins, x_complex)
    lead = tuple(Xr.shape[:-1])
    M = 1
    for d in lead:
        M *= d
    Xr2 = Xr.reshape(M, N_bins)
    Xi2 = Xi.reshape(M, N_bins)
    real_out = _ew.add(_la.matmul_wrapper(Xr2, C), _la.matmul_wrapper(Xi2, S))   # [M, N]
    return real_out.reshape(*lead, N)


def _dims(dim, ndim):
    """The transformed axes of an ATen `dim` (int or int[]), counted from the front."""
    dims = list(dim) if isinstance(dim, (list, tuple)) else [dim]
    return [d % ndim for d in dims]


def _scale_of(op, normalization, n):
    """The factor ATen's `normalization` puts on a transform of `n` points: 0 none, 1 one over sqrt(n), 2 one over n."""
    if normalization not in (0, 1, 2):
        raise ValueError(f"ZERO FALLBACK: {op}: normalization={normalization!r}; ATen's are 0 (none), "
                         f"1 (by the root of the length) and 2 (by the length)")
    return (1.0, n ** -0.5, 1.0 / n)[normalization]


def _scaled(real, imag, scale):
    """The pair (real, imag), both the caller's own, scaled in place."""
    from nbxtensor._impl.ops.fft_op import scale_kernel
    if scale != 1.0:
        total = real.numel()
        set_device(real)
        scale_kernel[_ew._1d_grid(total)](real, imag, total, scale, **_ew_meta(total))
    return real, imag


def _transform(real, imag, forward):
    """The unscaled complex transform of every row along the last axis, of any length: a power of two through the
    radix-2 butterfly, another length as a product by its basis matrix. Returns (real, imag)."""
    N = real.shape[-1]
    if N & (N - 1) == 0:
        return _triton_fft_rows(real, imag, inverse=not forward)
    cos_mat, nsin_mat = (m.transpose(0, 1).contiguous() for m in _dft_rfft_matrices(N, N, real))
    if not forward:
        nsin_mat = _ew.mul(nsin_mat, -1.0)
    xr, xi = (t.reshape(real.numel() // N, N).contiguous() for t in (real, imag))
    out_real = _ew.sub(_la.matmul_wrapper(xr, cos_mat), _la.matmul_wrapper(xi, nsin_mat))
    out_imag = _ew.add(_la.matmul_wrapper(xr, nsin_mat), _la.matmul_wrapper(xi, cos_mat))
    return out_real.reshape(real.shape), out_imag.reshape(real.shape)


def fft_c2c_wrapper(x, dim, normalization, forward) :
    """`aten::_fft_c2c`: the complex transform over the axes `dim`, forward or inverse, scaled as `normalization`
    asks (`_scale_of`)."""
    x = _core._ensure_cuda(x)
    n = 1
    for d in _dims(dim, x.ndim):
        n *= x.shape[d]
        turned = x.transpose(d, -1).contiguous()
        out = _transform(turned.real.contiguous(), turned.imag.contiguous(), forward)
        x = _ew.complex_wrapper(*out).transpose(d, -1).contiguous()
    scale = _scale_of("aten::_fft_c2c", normalization, n)
    return x if scale == 1.0 else _ew.complex_wrapper(*_scaled(x.real.contiguous(), x.imag.contiguous(), scale))


def fft_r2c_wrapper(x, dim=-1, normalization=0, onesided: bool = True) :
    """`aten::_fft_r2c`: the transform of a real tensor, complex64. The last axis of `dim` is the real one, halved
    when `onesided`; the others are then transformed as complex axes. The length may be any: a power of two goes
    through the radix-2 butterfly, another one through a product by its basis matrix."""
    x = _core._ensure_cuda(x).contiguous()
    *others, last = _dims(dim, x.ndim)
    n = 1
    for d in (*others, last):
        n *= x.shape[d]
    moved = last != x.ndim - 1
    if moved:
        x = x.transpose(last, -1).contiguous()
    N = x.shape[-1]
    if N > 1 and (N & (N - 1)) == 0:
        x_real = x.to(DType.float32) if x.nbx_dtype != DType.float32 else x
        out_real, out_imag = _triton_fft_forward(x_real, _nt.zeros_like(x_real))
        if onesided:
            half = N // 2 + 1
            out_real = out_real.narrow(-1, 0, half).contiguous()
            out_imag = out_imag.narrow(-1, 0, half).contiguous()
    else:
        out_real, out_imag = _dft_r2c(x, onesided)
    result = _ew.complex_wrapper(*_scaled(out_real, out_imag, _scale_of("aten::_fft_r2c", normalization, n)))
    if moved:
        result = result.transpose(last, -1).contiguous()
    return fft_c2c_wrapper(result, others, 0, True) if others else result


def fft_c2r_wrapper(x, dim=-1, normalization=2, last_dim_size: int = None) :
    """`aten::_fft_c2r`: the real signal of a one-sided spectrum, by a product with its basis matrix, of any
    length. The last axis of `dim` is the halved one, `last_dim_size` long in the result; the others are first
    transformed back as complex axes."""
    x = _core._ensure_cuda(x)
    *others, last = _dims(dim, x.ndim)
    n = 1
    for d in others:
        n *= x.shape[d]
    if others:
        x = fft_c2c_wrapper(x, others, 0, False)
    moved = last != x.ndim - 1
    if moved:
        x = x.transpose(last, -1).contiguous()
    N = (x.shape[-1] - 1) * 2 if last_dim_size is None else last_dim_size
    if x.shape[-1] != N // 2 + 1:
        raise ValueError(f"ZERO FALLBACK: aten::_fft_c2r: {x.shape[-1]} frequencies for a signal of {N}; "
                         f"it has {N // 2 + 1}")
    result = _dft_c2r(x, N)                                # its basis already divides by N
    if normalization != 2 or others:
        result = _ew.mul(result, _scale_of("aten::_fft_c2r", normalization, n * N) * N)
    if moved:
        result = result.transpose(last, -1).contiguous()
    return result


def _resized(x, dim, length):
    """`x` cut or padded with zeros at its end to `length` along `dim`."""
    have = x.shape[dim]
    if length < have:
        return x.narrow(dim, 0, length).contiguous()
    if length > have:
        room = list(x.shape)
        room[dim] = length - have
        return _nt.cat([x.contiguous(), _nt.zeros(tuple(room), dtype=x.nbx_dtype, device=x.device)], dim=dim)
    return x


def _norm_mode(op, norm, forward):
    """The normalization code of a transform's `norm` word, in the direction of the transform."""
    modes = {None: 0 if forward else 2, "backward": 0 if forward else 2, "ortho": 1, "forward": 2 if forward else 0}
    if norm not in modes:
        raise ValueError(f"ZERO FALLBACK: {op}: norm={norm!r}; the words are None, 'backward', 'ortho', 'forward'")
    return modes[norm]


def fft_rfft_wrapper(x, n: int = None, dim: int = -1, norm: str = None) :
    """`aten::fft_rfft`: the one-sided transform of a real signal cut or padded to `n`."""
    x = _core._ensure_cuda(x)
    x = x if n is None else _resized(x, dim % x.ndim, n)
    return fft_r2c_wrapper(x, dim, _norm_mode("aten::fft_rfft", norm, True), True)


def fft_irfft_wrapper(x, n: int = None, dim: int = -1, norm: str = None) :
    """`aten::fft_irfft`: the real signal of length `n` (twice the frequencies less one when absent) of a one-sided
    spectrum, cut or padded to that length's frequencies."""
    x = _core._ensure_cuda(x)
    n = 2 * (x.shape[dim] - 1) if n is None else n
    x = _resized(x, dim % x.ndim, n // 2 + 1)
    return fft_c2r_wrapper(x, dim, _norm_mode("aten::fft_irfft", norm, False), n)


def stft_op(x, n_fft, hop_length=None, win_length=None, window=None, *rest, **kwargs):
    """The operation `stft` in either of ATen's two lists: (.., window, normalized, onesided, return_complex,
    align_to_window), framed as given (`stft_wrapper`), or `aten::stft.center`'s (.., window, center, pad_mode,
    normalized, onesided, return_complex, align_to_window), told by the padding mode standing seventh or named:
    the input is first padded by n_fft // 2 on both sides in that mode. One lone value after the window is `normalized`
    in one list and `center` in the other: refused."""
    if len(rest) == 1 and not {"center", "pad_mode", "normalized"} & set(kwargs):
        _core.refuse_argument("stft", "argument after the window", rest[0], "name it: normalized or center")
    centred = isinstance(rest[1], str) if len(rest) > 1 else (
        bool({"center", "pad_mode"} & set(kwargs)) or len(rest) == 1 and "normalized" in kwargs)
    if not centred:
        return stft_wrapper(x, n_fft, hop_length, win_length, window, *rest, **kwargs)
    return _centred_stft(x, n_fft, hop_length, win_length, window, *rest, **kwargs)


def _centred_stft(x, n_fft, hop_length=None, win_length=None, window=None, center=True, pad_mode="reflect",
                  normalized=False, onesided=None, return_complex=None, align_to_window=None):
    """`aten::stft.center`, at its own positions."""
    if center:
        half = int(n_fft) // 2
        lead = x if x.ndim > 1 else x.unsqueeze(0)
        padded = _shp.pad_wrapper(lead.contiguous().view(lead.numel() // max(x.shape[-1], 1), 1, x.shape[-1]), [half, half], pad_mode)
        x = padded.view(*x.shape[:-1], padded.shape[-1])
    return stft_wrapper(x, n_fft, hop_length, win_length, window, normalized, onesided, return_complex, align_to_window)


def _frame_window(window, win_length, n_fft, like):
    """The window of a whole frame of `n_fft`: a shorter one is centred in it, zeros around it; None for all ones."""
    if win_length == n_fft:
        return window
    left = (n_fft - win_length) // 2
    window = _nt.ones([win_length], dtype=like.nbx_dtype, device=like.device) if window is None else window
    return _shp.constant_pad_nd_wrapper(window, [left, n_fft - win_length - left], 0.0)


def stft_wrapper(x, n_fft, hop_length=None, win_length=None, window=None,
                 normalized=False, onesided=None, return_complex=None,
                 align_to_window=None) :
    """aten::stft - framing + window + rfft → complex spectrogram
    [.., n_fft//2+1, num_frames]. Built on the existing rfft (fft_r2c_wrapper,
    which already covers pow2 and non-pow2 N); framing via Tensor.unfold.
    The input is framed as it is given: a centred transform pads it first (the graph's
    explicit pad op, `nbxtensor.stft(center=True)`). `normalized` divides by sqrt(n_fft).
    A real-pair answer (`return_complex=False`) and `align_to_window=True` are refused by name.

    Real input → onesided complex spectrogram. Used by the
    chatterbox/CosyVoice s3gen vocoder (n_fft=16, hop=4)."""
    if isinstance(n_fft, (list, tuple)):
        n_fft = n_fft[0]
    hop_length = (n_fft // 4) if hop_length in (None, 0) else hop_length
    win_length = n_fft if win_length in (None, 0) else win_length
    onesided = True if onesided is None else bool(onesided)
    if return_complex is False:
        raise ValueError("ZERO FALLBACK: aten::stft's return_complex is False; the wrapper answers complex values")
    if align_to_window:
        raise ValueError("ZERO FALLBACK: aten::stft's align_to_window is True; the wrapper frames by n_fft only")

    x = _core._ensure_cuda(x).contiguous()
    squeezed = (x.ndim == 1)
    if squeezed:
        x = x.unsqueeze(0)                                 # [1, signal]

    frames = x.unfold(-1, n_fft, hop_length).contiguous()     # [..., num_frames, n_fft]
    if frames.nbx_dtype in (DType.float16, DType.bfloat16):   # the transform computes at float32: so does the window
        frames = frames.to(DType.float32)
    window = _frame_window(window, win_length, n_fft, frames)
    if window is not None:
        frames = _ew.mul(frames, window)
    if normalized:
        frames = _ew.mul(frames, n_fft ** -0.5)

    spec = fft_r2c_wrapper(frames, dim=-1, onesided=onesided)  # [..., num_frames, freq]
    spec = spec.transpose(-1, -2).contiguous()             # [..., freq, num_frames]
    if squeezed:
        spec = spec.squeeze(0)
    return spec


def istft_wrapper(x, n_fft, hop_length=None, win_length=None, window=None,
                  center=True, normalized=False, onesided=None, length=None,
                  return_complex=False) :
    """aten::istft - inverse STFT: irfft each frame + windowed overlap-add +
    window-envelope normalisation. Built on fft_c2r_wrapper (irfft) and
    unfold_backward_wrapper (the overlap-add scatter). Model-agnostic, R33-pure.
    Used by the chatterbox/CosyVoice s3gen vocoder (n_fft=16, hop=4).
    `normalized` multiplies by sqrt(n_fft), the inverse of `stft_wrapper`'s; a two-sided input and
    `return_complex=True` are refused by name."""
    if return_complex:
        raise ValueError("ZERO FALLBACK: aten::istft's return_complex is True; the wrapper answers a real signal")
    if onesided is False:
        raise ValueError("ZERO FALLBACK: aten::istft's onesided is False; the wrapper reads a real signal's bins only")
    if isinstance(n_fft, (list, tuple)):
        n_fft = n_fft[0]
    hop_length = (n_fft // 4) if hop_length in (None, 0) else hop_length
    win_length = n_fft if win_length in (None, 0) else win_length

    x = _core._ensure_cuda(x)
    squeezed = (x.ndim == 2)
    if squeezed:
        x = x.unsqueeze(0)                                 # [1, freq, frames]
    # [batch, freq, frames] -> [batch, frames, freq]
    xt = x.transpose(-1, -2).contiguous()
    n_frames = xt.shape[-2]
    batch = xt.shape[0]
    # irfft each frame -> real [batch, frames, n_fft]
    frames = fft_c2r_wrapper(xt, dim=-1, last_dim_size=n_fft)
    if normalized:
        frames = _ew.mul(frames, n_fft ** 0.5)
    window = _frame_window(window, win_length, n_fft, frames)
    if window is not None:
        frames = _ew.mul(frames, window)                       # synthesis window

    sig_len = (n_frames - 1) * hop_length + n_fft
    # overlap-add the windowed frames back into the signal
    signal = _cnv.unfold_backward_wrapper(frames, [batch, sig_len], 1, n_fft, hop_length)
    # window-energy envelope (sum of squared windows at each position), as the overlap-add inverse
    # divides by this so overlapping windows reconstruct unit gain.
    if window is not None:
        win_sq = _ew.mul(window, window)
    else:
        win_sq = _nt.ones((n_fft,), dtype=frames.nbx_dtype, device=frames.device)
    win_sq_b = win_sq.reshape([1, 1, n_fft])
    win_sq_frames = _ew.mul(_nt.ones((batch, n_frames, n_fft),
                                       dtype=frames.nbx_dtype, device=frames.device),
                        win_sq_b)
    win_env = _cnv.unfold_backward_wrapper(win_sq_frames, [batch, sig_len], 1, n_fft, hop_length)
    signal = _ew.div(signal, _ew.clamp(win_env, 1e-11, None))

    start = n_fft // 2 if center else 0
    # a `length` past the centred signal reads on in the last frame's second half, then zeros
    kept = sig_len - 2 * start if length is None else min(length, sig_len - start)
    signal = signal.narrow(-1, start, kept)
    if length is not None and length > kept:
        signal = _shp.constant_pad_nd_wrapper(signal, [0, length - kept], 0.0)
    if squeezed:
        signal = signal.squeeze(0)
    return signal
