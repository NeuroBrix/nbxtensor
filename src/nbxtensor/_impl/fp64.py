"""Which kernels hold a float64 element at its width, and the door that refuses the others by name.

A kernel that names no narrower float computes in the dtype it loads. One that does belongs to one of two sets below:
COMPUTES, where the narrower float is another dtype's branch and fp64 has its own, and REFUSES, whose arithmetic is
fp32 whatever it loads (matrix products, attention, norms, convolutions, quantised formats). A launch of a refused
kernel over an fp64 element raises: its result would be an fp32 one under an fp64 name. The launcher asks at every
binding (`backend/launcher.nbx_binder`); a kernel in neither set that narrows fails the library's own test.

A backend may hold no float64 at all (Metal): its compiler spells fp64 as fp32 and says nothing, so that a launch reads
two halves of each element as two numbers. There every launch over fp64 elements is refused (`refuse_without_fp64`).
"""
from __future__ import annotations

COMPUTES = frozenset("""
    abs.complex abs.magnitude add.scalar_dev argmin atan2 atan2.single binary_strided.elements_strided_nd
    celu.forward clamp.forward common.real copy count_nonzero count_nonzero.dim cummax.scan_part_max
    cummin.scan_part_min cumsum.scan_part_sum cumsum.scan_part_sum_abc div.scalar_dev elu.forward eq.forward
    eq.scalar erf.forward exp.forward exp.reduced exp2.forward floor.of_subnormals floor.round_forward
    floor.round_half_even floor.whole_above floor.whole_below floor_divide.of_floats floor_divide.scalar ge.forward
    ge.scalar gelu.forward glu.forward gt.forward gt.scalar le.forward le.scalar log.in_base log.parts log10.forward
    log_sigmoid.forward logical.truth lt.forward lt.scalar max_reduce maximum.forward maximum.of_floats min_reduce
    minimum.forward mish.forward mul.scalar_dev ne.forward ne.scalar neg.negative nonzero.rank1 pow.forward
    pow.normal pow.single pow.two_product pow.two_sum relu.forward remainder.forward remainder.of_floats
    remainder.scalar remainder.signed_zero rsqrt.forward rsqrt.single selu.forward sigmoid.forward softplus.forward
    sqrt.parts std.dim strided_copy.nd tan.forward tan.single tanh.forward tanh.single trace trunc_divide.scalar
""".split())

REFUSES = frozenset("""
    adaptive_avg_pool2d adaptive_avg_pool2d.tiled addmv addr attention.flash.forward attention.flash_m8n8k4
    attention.flash_m8n8k4.mma_frag avg_pool2d.forward baddbmm batch_norm.forward col2im
    conv2d.forward conv2d_m8n8k4 conv2d_m8n8k4.gather conv_depthwise2d conv_depthwise2d.bias conv_transpose2d
    conv_transpose2d.col2im1d conv_transpose2d.col2im2d decode_attn_vec.round_q decode_attn_vec.split
    depthwise_conv2d dequant_gemv.dequant_int4 dequant_gemv.gemv_ref dequant_gemv.int4 dft.idft_c2r_matrix
    dft.rfft_matrix dot.partial dot.small dtype_convert.bf16_to_fp16 fft.bit_reverse_rows fft.scale
    fft.stage_rows flash_decode.reduce fused_moe fused_moe.fp32b fused_moe.silu_and_mul fused_moe.silu_mul_split
    fused_moe.wna16 fused_moe_m8n8k4 gated_delta_rule.scan gated_delta_rule_chunked.forward_substitution
    gated_delta_rule_chunked.ieee gated_delta_rule_chunked.output gated_delta_rule_chunked.prepare
    gated_delta_rule_chunked.state gemv_rows gemv_vec gemv_vec.row_term glu.geglu glu.swiglu grid_sampler.cc1
    grid_sampler.cc2 grid_sampler.rank2 group_norm_tiled.apply
    group_norm_tiled.compensated_total group_norm_tiled.from_sums group_norm_tiled.group_sums
    group_norm_tiled.partial_sums group_norm_tiled.stats groupnorm.forward histc
    layernorm.forward lstm.cell_step matmul matmul.addmm matmul_m8n8k4 matmul_m8n8k4.bcast_cols
    matmul_m8n8k4.bcast_rows matmul_m8n8k4.hi_lo matmul_m8n8k4.pow2 matmul_m8n8k4.sigmoid
    matmul_m8n8k4.split_exponent matmul_m8n8k4.stage_split matmul_m8n8k4.tanh mma_m8n8k4.acc_rows_cols
    mma_m8n8k4.bcast_rows mma_m8n8k4.k4 mma_m8n8k4.row_layout_rows mma_m8n8k4.row_max mma_m8n8k4.row_sum
    mma_m8n8k4.stage_k_inner mma_m8n8k4.stage_k_outer modulate.adaln moe_decode_vec.down_combine_vec
    moe_decode_vec.down_split_vec moe_decode_vec.down_split_vec_half moe_decode_vec.gateup_vec
    moe_decode_vec.gateup_vec_half moe_decode_vec.part_reduce moe_device_residency.expert_miss_copy moe_route
    mse_loss.none mse_loss.partial mse_loss.reduce nllloss.backward nllloss.forward paged_decode_attn.split
    paged_kv_quant.append paged_kv_quant.append_fp8 paged_kv_quant.append_int8 paged_kv_quant.append_step
    paged_kv_quant.append_step_fp8 paged_kv_quant.append_step_int8 paged_kv_quant.e4m3_decode
    paged_kv_quant.e4m3_encode paged_kv_quant.gather paged_kv_quant.gather_fp8 paged_kv_quant.gather_int8
    paged_kv_quant.split paged_kv_quant.split_fp8 paged_kv_quant.split_int8 paged_kv_quant.store_row_fp8 rand rand.advance_rng_state rand.randn rand.randn_state rand.state rmsnorm.forward
    rmsnorm.residual_fused scaled_softmax softmax.forward softmax.forward_looped std.map std.reduce
    topk.stage1 topk.stage2 unfold.backward_1d upsample_bilinear2d upsample_nearest2d
    upsample_nearest3d var.pass1 var.pass2 var.welford vector_norm.l0_norm vector_norm.l1_norm
    vector_norm.l2_norm vector_norm.l2_norm_pass1 vector_norm.l2_norm_pass2 vector_norm.linf_norm
    vector_norm.lneginf_norm
    vector_norm.linf_norm_pass1 vector_norm.linf_norm_pass2 vector_norm.lp_norm weight_norm.first
    weight_norm.last weight_quant_dequant_int4 weight_quant_dequant_int8 weight_quant_fwht_block
    weight_quant_gemv_int4_splitk weight_quant_gemv_int8_splitk weight_quant_matmul_int4
    weight_quant_matmul_int8 weight_quant_splitk_reduce
""".split())


class Fp64Refused(RuntimeError):
    """A kernel that computes in fp32, or any kernel of a backend without float64, was launched over float64 elements."""


def refuse_narrowing(kernel) -> None:
    """Raise `Fp64Refused` when `kernel`, about to be launched over float64 elements, computes in fp32."""
    from nbxtensor._impl.kernel_identity import KernelNameMissing, name_of
    try:
        name = name_of(kernel)
    except KernelNameMissing:            # a caller's own kernel: its author's arithmetic
        return
    if name in REFUSES:
        raise Fp64Refused(
            f"ZERO FALLBACK: kernel {name!r} computes in fp32 and was given float64 elements: the result would be an "
            f"fp32 one stored as float64. Cast the operands to float32 if that is what is meant.")


def refuse_without_fp64(kernel, specialization) -> None:
    """Raise `Fp64Refused` when a launch bound to `specialization` reads or writes float64 elements on a backend whose
    kernels hold none: what was declared of it (`set_backend_has_fp64`), else its own fact (`kernels_carry_fp64`)."""
    if not any(entry[0] == "*fp64" for entry in specialization):
        return
    from nbxtensor.backend import capabilities, device_facts, runtime
    carried = capabilities._BACKEND_HAS_FP64
    if device_facts.kernels_carry_fp64() if carried is None else carried:
        return
    from nbxtensor._impl.kernel_identity import KernelNameMissing, name_of
    try:
        name = name_of(kernel)
    except KernelNameMissing:
        name = kernel.__name__
    raise Fp64Refused(
        f"ZERO FALLBACK: kernel {name!r} was given float64 elements and the kernels of backend "
        f"{runtime.gpu_backend()!r} hold none: they would be read as float32 in silence. Cast the operands to float32 "
        f"on the host if that is what is meant.")
