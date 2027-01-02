"""The autotuned kernels' launch decisions as PURE functions of shapes and dtypes.

the maintainer's ruling (2026-09-29 01:37): the census is a DERIVATION from the graphs, never an
execution. Every key a run forms is a function of the op's operand shapes, operand dtypes and
attributes, the hardware's `has_native_bf16`, and the profile's bucket ladders - so the key is
computed here, from those alone, and the wrappers make their launch decisions through the SAME
functions: one implementation, which the derived census calls without launching anything and the
wrappers call before they launch. A census shadow run is the proof that the two agree
(`census.expect_launches`: every recorded key must be one the op's derivation named).

Nothing here touches a tensor or a device. The dtypes are `DType` members; a key's dtype tags
are the launcher's own spelling (`str` of the Triton dtype, via `_get_tl_dtype`), in the kernel's
argument order, exactly as `autotune_cache.key_of` appends them.
"""
from __future__ import annotations

from typing import List, Optional, Tuple

from nbxtensor.ops import tiling_sizes as _ts
from nbxtensor.ops.autotune_bucket import (ATTENTION_KEYS, ATTENTION_ROWS, BATCHED_COLUMNS, BATCHED_DEPTH, CONV_OUT_WIDTH, CONV_PATCHES,
                                           GEMM_ROWS, LAYER_NORM_ROWS, ONE_DEEP_COLUMNS, REDUCE_ROWS, RMS_NORM_ROWS, SOFTMAX_ROWS, SPLITS,
                                           bucket_of)
from nbxtensor._impl.ops._causal_conv1d import causal_conv1d_contract
from nbxtensor.dtype.nbx_dtype import DType
from nbxtensor.tensor import _get_tl_dtype

__all__ = ["Launch", "F32", "BF16", "F16", "MATMUL", "ADDMM", "BADDBMM", "CONV2D", "DEPTHWISE", "SOFTMAX",
           "SOFTMAX_LOOPED", "ELEMENTWISE",
           "GROUP_NORM", "ROW_REDUCE", "UNIT_FLASH", "FLASH", "LAYER_NORM", "RMS_NORM", "RESIDUAL_RMS_NORM",
            "GEMV_VEC", "ADDMV",
           "FUSED_MOE", "MOE_GATEUP_HALF", "MOE_DOWN_HALF", "MOE_PART_REDUCE", "DECODE_VEC", "PAGED_DECODE",
           "DECODE_REDUCE", "GATED_DELTA_RULE", "GATED_DELTA_RULE_CHUNKED", "MOE_ROUTE", "MOE_ALIGN", "key_dtype_name",
           "declared_decode_rows", "matmul_out_dtype", "ieee_dot", "fp32_dot_takes_tf32", "mm_dtypes", "addmm_dtypes", "bmm_dtypes",
           "attention_weights_dtype",
           "matrix_unit_operands", "empty_product", "matrix_unit_takes", "matrix_unit_rules", "key_has_a_choice", "gemv_takes", "gemv_rows_max", "GEMV_ROWS_KERNEL_MAX", "gemm_row_representative",
           "matrix_unit_conv_operands", "mv_launches", "addmv_launches", "mm_launches", "addmm_launches",
           "batched_product_classes", "bmm_launches", "baddbmm_launches", "mm_out", "bmm_out", "row_breakpoints", "matmul_route",
           "matmul_launches", "lstm_launches", "gated_delta_rule_launches", "gated_delta_rule_chunked_launches",
           "gated_delta_rule_op_launches", "moe_route_launches", "dft_r2c_launches", "dft_c2r_launches",
           "stft_launches", "istft_launches", "sdpa_operand_dtypes", "decode_vec_takes", "flash_any_head_dim",
           "flash_tiles_certified", "flash_launches", "square_default_key", "sdpa_chunk_rows",
           "flash_headdim_detour", "CONV_WEIGHT_LAYOUTS", "conv_weight_layout", "conv_weight_krsc",
           "krsc_conv_weights", "is_krsc_weight", "unit_flash", "unit_flash_takes", "unit_flash_launches",
           "sdpa_route", "math_attention_launches", "chunked_math_attention_launches", "conv_width_key", "conv2d_width_key",
           "conv_patches_key",
           "conv_width_representative", "conv_dtypes", "conv_out_dtype", "conv_out_hw", "conv2d_route",
           "conv2d_launches", "tiled_conv2d_bands", "tiled_conv2d_launches", "conv_launches",
           "causal_conv1d_launches", "SOFTMAX_FUSED_MAX_FEAT", "ROW_NORM_MAX_FEAT", "softmax_feat_bucket", "softmax_launches",
           "layer_norm_launches", "rms_norm_launches", "residual_rms_norm_launches", "elementwise_launches",
           "elementwise_classes", "group_norm_launches",
           "row_reduce_launches", "fused_moe_launches", "moe_align_classes", "moe_align_launches",
           "moe_decode_vec_half_launches", "decode_reduce_launch", "decode_vec_launches", "paged_decode_launches"]

MATMUL = "matmul"
ADDMM = "matmul.addmm"
BADDBMM = "baddbmm"
CONV2D = "conv2d.forward"
DEPTHWISE = "depthwise_conv2d"
SOFTMAX = "softmax.forward"
SOFTMAX_LOOPED = "softmax.forward_looped"
ELEMENTWISE = "elementwise.launch"
GROUP_NORM = "groupnorm.forward"
ROW_REDUCE = {"mean": "mean.forward",
              "sum": "sum.forward",
              "amax": "amax.forward"}
UNIT_FLASH = "attention.flash_m8n8k4"
FLASH = "attention.flash.forward"
LAYER_NORM = "layernorm.forward"
RMS_NORM = "rmsnorm.forward"
RESIDUAL_RMS_NORM = "rmsnorm.residual_fused"
GEMV_VEC = "gemv_vec"
ADDMV = "addmv"
FUSED_MOE = "fused_moe"
MOE_GATEUP_HALF = "moe_decode_vec.gateup_vec_half"
MOE_DOWN_HALF = "moe_decode_vec.down_split_vec_half"
MOE_PART_REDUCE = "moe_decode_vec.part_reduce"
DECODE_VEC = "decode_attn_vec.split"
PAGED_DECODE = "paged_decode_attn.split"
DECODE_REDUCE = "flash_decode.reduce"
GATED_DELTA_RULE = "gated_delta_rule.scan"
GATED_DELTA_RULE_CHUNKED = tuple(f"gated_delta_rule_chunked.{part}"
                                 for part in ("prepare", "state", "output"))
MOE_ROUTE = "moe_route"
MOE_ALIGN = tuple(f"moe_align.{part}"     # in launch order
                  for part in ("count", "scan", "stage2", "scatter"))

F32, BF16, F16 = DType.float32, DType.bfloat16, DType.float16
_HALF = (F16, BF16)
_WIDEST_FIRST = (F32, BF16, F16)

Launch = Tuple[str, tuple]          # (kernel qualified name, key tuple as key_of forms it)


def key_dtype_name(dt: DType) -> str:
    """A dtype as the autotune key spells it (`str` of the Triton dtype the tensor reports)."""
    return str(_get_tl_dtype(dt))


def _widest(a: DType, b: DType) -> DType:
    return next(d for d in _WIDEST_FIRST if d in (a, b))


def declared_decode_rows() -> int:
    """The row count up to which a matrix product keeps its float32 store from half inputs: the compute record's
    `decode_rows_full_precision` when an application set it (`set_compute`), else the value the library ships with
    its evidence (`policy.shipped_decode_rows_full_precision`, data in `policy.yml`)."""
    from nbxtensor.dtype import policy as _policy
    held = _policy.compute().decode_rows_full_precision
    return held if held is not None else _policy.shipped_decode_rows_full_precision()


def matmul_out_dtype(dt: DType, M: int, force_fp32: bool, native_bf16: bool,
                     force_accum: bool = False, contract_half: bool = False) -> DType:
    """The store dtype of mm/bmm/addmm/mv/addmv (see `wrappers._matmul_out_dtype` for the why):
    fp32 for any half input under NBX_FORCE_FP32_ACCUM; fp32 for fp16 on hardware without native
    bf16 UNLESS the caller passes `contract_half=True` (its calibration measured this product's
    output fp16-safe; False, the default, is the conservative store, and no process-wide switch
    decides it; the compiled branch stores fp16 there, `_FP16_GEMM_OPS` under the contract, and a
    half graph is served half on both engines, the owner 2026-10-25 20:36); fp32
    for a half input on a decode row (M <= `declared_decode_rows()`) or when forced, on hardware without native bf16 and no contract;
    otherwise the input dtype. An island's GEMM reaches here with fp32 operands and stores fp32."""
    half = dt in _HALF
    if force_accum and half:
        return F32
    if not half:
        return dt
    rows = declared_decode_rows()
    # the contract lifts the store for the product rows the calibration observed - a graph op's prefill or spatial
    # rows; a decode row (M <= the decode rows, `declared_decode_rows`) keeps the fp32 store that catches decode-loop drift (below): stored fp16 there,
    # MiniCPM-o-4_5 decoded "The!!!!!" and VibeVoice-1.5B said "Thank you." (gate tha3, 2026-10-26; both correct
    # with the decode rows conservative, bisected on a card)
    if dt == F16 and contract_half and M > rows:
        return F16
    if dt == F16 and not native_bf16:
        return F32
    # ONE precision contract (the owner, 2026-10-25 15:26): on hardware that computes bf16 natively a half input
    # stores half - the batched attention GEMM (force_fp32) included; fp32 is stored only for an island or where the
    # hardware has no native half path (above). The compiled branch stores bf16 there (`_wrap_lower_precision`); the
    # Triton branch stored fp32 and spread it (2 017 policy sites on Sana, the reference Apple Silicon host). A DECODE ROW (M <= the declared rows) keeps its
    # fp32 store on every hardware: stored half on the M4 Pro (native bf16), whisper-large-v3-turbo's Triton decoder
    # drifted from its first tokens ("Sierrachan... lateral lateral...", stable f8def0b9 -> 58b39d7e; bisected on the
    # Mac 2026-10-28 to d4809a47, this hunk alone) - the same drift the fp16 decode rows showed (MiniCPM-o "The!!!!!").
    if half and (M <= rows or (force_fp32 and not native_bf16)):
        return F32
    return dt


def fp32_dot_takes_tf32() -> bool:
    """The profiled device's default `tl.dot` on fp32 operands takes a reduced-precision path (TF32 on Ampere and newer,
    xf32 on AMD CDNA3): its `fp32_dot.tf32_default`. Absent = strict fp32, a device with no such path gains nothing from the
    flag but a new key."""
    from nbxtensor._impl.ops import _configs
    row = (_configs.active_vendor_profile().get("fp32_dot") or {}).get("tf32_default", False)
    if not isinstance(row, bool):
        raise ValueError(f"fp32_dot.tf32_default must be true or false, the device file says {row!r}")
    return row


def ieee_dot(a: DType, b: DType, out: DType, promote_a: bool, promote_b: bool, native_bf16: bool) -> bool:
    """IEEE_PRECISION of the GEMM kernels: strict fp32 in `tl.dot`. `a` and `b` are the operands AT LAUNCH (as `mm_dtypes`,
    `addmm_dtypes` and `bmm_dtypes` return them), `promote_a` / `promote_b` the widenings the kernel does itself.

    Without native bf16 an fp32 output is strict (a promoted half input would otherwise go through an fp16 HMMA and
    saturate at +-65504). On a device whose default fp32 dot is reduced-precision (`fp32_dot_takes_tf32`: TF32 on Ampere and
    newer, xf32 on CDNA3), an operand that is or becomes fp32 is strict too; half operands there keep the Tensor Core
    path. The wrappers and the derived census key with this one function."""
    if (not native_bf16) and out == F32:
        return True
    return (a == F32 or b == F32 or bool(promote_a) or bool(promote_b)) and fp32_dot_takes_tf32()


def mm_dtypes(a: DType, b: DType, native_bf16: bool, force_accum: bool = False):
    """`mm`'s operand decisions: (a at launch, b at launch, PROMOTE_A, PROMOTE_B). An fp16
    activation on hardware without native bf16 is widened IN the kernel (PROMOTE_A, a stays fp16
    in memory); a narrow weight under an fp32 activation is widened in the kernel (PROMOTE_B, any
    hardware); any other mismatch widens both in memory to the widest of the pair."""
    if force_accum and a in _HALF:
        a = F32
    if force_accum and b in _HALF:
        b = F32
    promote_a = (not native_bf16) and a == F16
    a_eff = F32 if promote_a else a
    promote_b = a_eff == F32 and b in _HALF
    if a_eff != b and not promote_b:
        if promote_a:
            a, promote_a = F32, False
        w = _widest(a, b)
        a, b = w, w
    return a, b, promote_a, promote_b


def addmm_dtypes(a: DType, b: DType, bias: DType, native_bf16: bool,
                 force_accum: bool = False):
    """`addmm`'s operand decisions: (a, b, bias at launch, PROMOTE_A, PROMOTE_B, PROMOTE_BIAS).
    As `mm`, except PROMOTE_B is gated on hardware without native bf16 and on an fp16 weight
    only; the bias is widened in the kernel under an fp32 activation, else cast to a's dtype."""
    if force_accum and a in _HALF:
        a = F32
    if force_accum and b in _HALF:
        b = F32
    promote_a = (not native_bf16) and a == F16
    a_eff = F32 if promote_a else a
    promote_b = (not native_bf16) and a_eff == F32 and b == F16
    if a_eff != b and not promote_b:
        if promote_a:
            a, promote_a = F32, False
        w = _widest(a, b)
        a, b = w, w
        a_eff = a
    promote_bias = bias != a_eff and a_eff == F32 and bias in _HALF
    if bias != a_eff and not promote_bias:
        bias = a_eff
    return a, b, bias, promote_a, promote_b, promote_bias


def bmm_dtypes(a: DType, b: DType, native_bf16: bool, force_accum: bool = False, wide_a: bool = False):
    """`bmm`'s operand decisions: (a, b at launch, PROMOTE_B). An fp16 activation on hardware
    without native bf16 is widened in memory (bmm has no PROMOTE_A); an fp16 weight under fp32 is
    widened in the kernel on that hardware; any other mismatch widens both to the widest. `wide_a`: `a` is the fp32
    intermediate of a library composite (an attention's weights): a half `b` is widened in the kernel on every
    hardware."""
    if force_accum and a in _HALF:
        a = F32
    if force_accum and b in _HALF:
        b = F32
    if (not native_bf16) and a == F16:
        a = F32
    promote_b = a == F32 and (b in _HALF if wide_a else (not native_bf16) and b == F16)
    if a != b and not promote_b:
        w = _widest(a, b)
        a, b = w, w
    return a, b, promote_b


def matrix_unit_operands(a: DType, b: DType, M: int, unit: Optional[dict] = None):
    """(rep_a, rep_b): how the profile's matrix unit carries each operand of a GEMM with M output rows, as they are
    in memory - the DtypeEngine's `matrix_unit_representation` ("native", "split") - or None: either operand has
    none, or M does not fill the smallest tile the profile lists for that representation (a row band mostly empty
    leaves the unit idle; the GEMV / batched kernels own those rows, and a row's reduction order then never
    depends on how many rows share its launch). The wrappers' `_gemm_unit_tile` asks this same function. `unit`: a
    matrix unit already read (a planner's, for the device it plans); the profile in force's when None."""
    from nbxtensor._impl.ops.matrix_units import matrix_unit
    from nbxtensor.dtype.operands import matrix_unit_representation   # the library's operand rules
    mu = matrix_unit() if unit is None else unit
    ra, rb = matrix_unit_representation(a.name, mu), matrix_unit_representation(b.name, mu)
    if not (ra and rb):
        return None
    rows = (mu["fp32_split"] if "split" in (ra, rb) else mu)["mm"]
    return (ra, rb) if M >= min(int(r["block_m"]) for r in rows) else None


def empty_product(M: int, N: int, K: int = 1) -> bool:
    """A product [M, K] by [K, N] with no output value (M or N is 0) or no term to sum (K is 0) launches no product
    kernel, so no key is formed for it (review 1249: an empty bmm formed an M-bucket-0 key the wrapper then swept at run
    time). Over no term the sum is 0: the wrapper writes the zeros, or the weighted bias, itself. A kernel would be
    handed the null address of an operand that holds nothing, which a Metal driver refuses."""
    return 0 in (M, N, K)


#: The most activation rows one `gemv_rows` launch carries (one weight read for all of them): the kernel's own limit.
GEMV_ROWS_KERNEL_MAX = 8


def gemv_rows_max() -> int:
    """The most rows a GEMM may have and still run as GEMV rows on the profiled device: its `gemv_rows.max_rows`, 4 when
    the device file states none (rows 1 to 4 are GEMVs on every device). A device states more where the GEMM route it
    would otherwise take is the slower one - measured, not assumed: a V100's FMA GEMM at 5 to 15 rows reads the weight
    in 16 programs; an M4 Pro's matrix GEMM there beats the rows kernel (it stays at 4)."""
    from nbxtensor._impl.ops import _configs
    row = (_configs.active_vendor_profile().get("gemv_rows") or {}).get("max_rows", 4)
    if isinstance(row, bool) or not isinstance(row, int) or not 4 <= row <= GEMV_ROWS_KERNEL_MAX:
        raise ValueError(f"gemv_rows.max_rows must be a whole number from 4 to {GEMV_ROWS_KERNEL_MAX}, the device file "
                         f"says {row!r}")
    return row


def gemv_takes(a: DType, b: DType, M: int) -> bool:
    """`mm` runs this GEMM as GEMV rows (one weight read for all `M`, `gemv_rows_kernel`; `mv_wrapper` at one row): M <= 4
    always (decode, a short verify pass), M up to the device's `gemv_rows_max()` when the matrix unit does not take it.
    `a`, `b`: the operands as `mm_dtypes` casts them. The rule of the wrapper, its cost and the census (`mm_launches`)."""
    return M <= 4 or (M <= gemv_rows_max() and not matrix_unit_takes(a, b, M))


def matrix_unit_takes(a: DType, b: DType, M: int) -> bool:
    """The profile's matrix unit can run this GEMM (`matrix_unit_operands`). A batched product on it has NO autotune
    key (`bmm_launches`, `baddbmm_launches` return []); `mm` and `addmm` keep their FMA key, whose certificate names
    the unit's tile (the unit itself is the rule's, never the faster of two routes), unless the unit has only one
    (`matrix_unit_rules`)."""
    return matrix_unit_operands(a, b, M) is not None


def matrix_unit_rules(a: DType, b: DType, M: int) -> bool:
    """The matrix unit takes this GEMM and the profile declares ONE tile for how it carries the operands: nothing is
    left for a certificate to choose, so the launch forms no key (`mm_launches`, `addmm_launches`), as a batched one
    never does. On Volta every product of 64 rows or more with an fp32 or bf16 operand: its key measured the FMA kernel,
    which never runs there (512 of the 781 matmul and addmm keys of six containers, 2026-12-23)."""
    from nbxtensor._impl.ops.matrix_units import matrix_unit
    reps = matrix_unit_operands(a, b, M)
    if reps is None:
        return False
    mu = matrix_unit()
    return len((mu["fp32_split"] if "split" in reps else mu)["mm"]) == 1


def key_has_a_choice(kernel: str, key: tuple) -> bool:
    """True for a `matmul` / `matmul.addmm` key that a row count of its class forms on the bound profile (`mm_launches`,
    `addmm_launches`). False where none does, each going to the matrix unit at its only tile (`matrix_unit_rules`) or to
    the GEMV rows: a certifier given an older list drops the key, and a stored proof of it is read by nothing. The class
    is judged, not its top: a V100's unit takes an fp32 product of 64 rows, the FMA kernel runs 57 to 63 under the key
    of 64 (315 keys a certifier dropped, 2026-12-26). True for every other kernel: its pruned candidates are at least
    two (counted over the 61 788 stored keys of a V100 and of an M4 Pro, 2026-12-23)."""
    if kernel not in (MATMUL, ADDMM):
        return True
    spelled = {key_dtype_name(d): d for d in _WIDEST_FIRST}
    named = [spelled.get(x) for x in key if isinstance(x, str)][:2]
    if len(named) < 2 or None in named:
        return True
    m = gemm_row_representative(int(key[0]), *named, unit_keyed=True)
    # the largest such row count: where the GEMV rows take it, they take every smaller one
    return m is not None and not (m <= 4 if kernel == ADDMM else gemv_takes(*named, m))


def gemm_row_representative(m_bucket: int, a: DType, b: DType, unit_keyed: bool = False) -> Optional[int]:
    """The largest row count M whose GEMM launch forms the autotune key of M bucket `m_bucket`: its bucket is
    `m_bucket` (`bucket_of`) and the matrix unit leaves it its key. For a batched GEMM that is every row count the unit
    does not take (`matrix_unit_takes`); for `mm` and `addmm` (`unit_keyed`), whose key the unit's route keeps while it
    has several tiles, every one it does not take at its only tile (`matrix_unit_rules`). A bucket's top is not always
    one: on Volta the class 57..64 of an fp32 GEMM keys M_BUCKET 64, and at 64 itself the split matrix unit takes the
    GEMM (no key) - a certification synthesising M=64 never reached the autotuner (2026-10-19, 172 keys). Every row
    count down to one is a candidate: a batched GEMM keys its rows however few (`bmm_launches`, no GEMV below five rows
    as `mm` has) - stopping at five refused every bmm key of buckets 1-4 as a census defect (80 attention keys on the
    Mac, 2026-10-20). The rows a GEMV runs instead are the caller's to rule out (`key_has_a_choice`). None: the unit
    takes every row count of the bucket."""
    taken = matrix_unit_rules if unit_keyed else matrix_unit_takes
    m = int(m_bucket)
    while m >= 1 and bucket_of(GEMM_ROWS, m) == m_bucket:
        if not taken(a, b, m):
            return m
        m -= 1
    return None


def matrix_unit_conv_operands(x: DType, w: DType, M: int, N: int, kh: int, kw: int,
                              unit: Optional[dict] = None):
    """(the operands' representations, the tile rows) of a convolution's implicit GEMM on the profile's matrix unit
    (M output positions, N output channels per group, a kh x kw window), or None: the GEMM's own rule
    (`matrix_unit_operands`) and, for a split operand, a `matrix_unit.fp32_split.conv` row for that window whose tile
    the GEMM fills (M >= block_m, N >= block_n) - the split was measured faster than the FMA path only there (a 3x3 is
    slower at every tile: volta.yml). Native operands take the `mm` rows (rows None). The wrappers, their cost and the
    census ask this one function."""
    from nbxtensor._impl.ops.matrix_units import matrix_unit
    reps = matrix_unit_operands(x, w, M, unit)
    if reps is None or "split" not in reps:
        return None if reps is None else (reps, None)
    mu = matrix_unit() if unit is None else unit
    rows = [r for r in ((mu.get("fp32_split") or {}).get("conv") or [])
            if [int(v) for v in r["kernel"]] == [int(kh), int(kw)] and M >= int(r["block_m"]) and N >= int(r["block_n"])]
    return (reps, rows) if rows else None


def mv_launches(N: int, K: int, mat: DType, vec: DType, native_bf16: bool,
                force_accum: bool = False, contract_half: bool = False) -> List[Launch]:
    """`mv_wrapper` on a [N, K] matrix and a [K] vector: the SIMT GEMV's key - the N and K buckets, then the dtype
    tags of the matrix, the vector and the output (`matmul_out_dtype` of the matrix at one row)."""
    if empty_product(1, N, K):
        return []
    out = matmul_out_dtype(mat, 1, False, native_bf16, force_accum, contract_half)
    return [(GEMV_VEC, (bucket_of("N", N), bucket_of("K", K), key_dtype_name(mat), key_dtype_name(vec), key_dtype_name(out)))]


def addmv_launches(N: int, K: int, mat: DType, vec: DType, bias: DType, native_bf16: bool,
                   force_accum: bool = False, contract_half: bool = False) -> List[Launch]:
    """`addmv_wrapper` on a [N, K] matrix, a [K] vector and a [N] bias: the key - the N and K buckets (K the kernel's
    `M`), then the dtype tags of the matrix, the vector, the bias and the output (`matmul_out_dtype` at one row)."""
    if empty_product(1, N, K):
        return []
    out = matmul_out_dtype(mat, 1, False, native_bf16, force_accum, contract_half)
    return [(ADDMV, (bucket_of("N", N), bucket_of("M", K), key_dtype_name(mat), key_dtype_name(vec), key_dtype_name(bias), key_dtype_name(out)))]


def mm_launches(M: int, K: int, N: int, a: DType, b: DType, native_bf16: bool,
                force_accum: bool = False, contract_half: bool = False, store_fp32: bool = False) -> List[Launch]:
    """`mm` (and `mm_epilogue`): `gemv_takes` rows run as GEMVs on the operands as `mm_dtypes` casts them (the weight
    transposed to [N, K], each activation row the vector; the rows kernel takes the tile of the GEMV's key) - one key; none where the matrix unit
    takes it at its only tile (`matrix_unit_rules`); otherwise one key, matrix unit or not - row bands
    above 2^31 output elements keep the whole shape's M bucket. `store_fp32`: the product `mm` stores single
    whatever its operands (`_store_fp32`)."""
    if empty_product(M, N, K):
        return []
    a, b, promote_a, promote_b = mm_dtypes(a, b, native_bf16, force_accum)
    if gemv_takes(a, b, M):
        return mv_launches(N, K, b, a, native_bf16, force_accum, contract_half)
    # where the matrix unit can take it too, the key is the FMA launch's: the rule gives the GEMM to the unit
    # (`linalg_wrappers._gemm_route`), and the key's certificate names only which of the unit's tiles
    if matrix_unit_rules(a, b, M):
        return []
    out = F32 if store_fp32 else matmul_out_dtype(a, M, promote_a, native_bf16, force_accum, contract_half)
    ieee = ieee_dot(a, b, out, promote_a, promote_b, native_bf16)
    return [(MATMUL, (bucket_of(GEMM_ROWS, M), N, K, ieee, promote_b, key_dtype_name(a), key_dtype_name(b), key_dtype_name(out)))]


def addmm_launches(M: int, K: int, N: int, a: DType, b: DType, bias: DType,
                   native_bf16: bool, force_accum: bool = False, contract_half: bool = False) -> List[Launch]:
    """`addmm` on a 2-D activation (an N-D one is flattened to (numel/K, K) first): M <= 4 runs
    per-row addmv; otherwise one key, the unit running it by rule where it takes it (and at its only tile, no key:
    `matrix_unit_rules`). A bias of one row and a bias per row launch under the same key."""
    if empty_product(M, N, K):
        return []
    a, b, bias, promote_a, promote_b, _ = addmm_dtypes(a, b, bias, native_bf16, force_accum)
    if M <= 4:
        # one addmv per row on the operands as cast, the weight transposed to [N, K], the bias its row or the shared one
        return addmv_launches(N, K, b, a, bias, native_bf16, force_accum, contract_half)
    if matrix_unit_rules(a, b, M):
        return []
    out = matmul_out_dtype(a, M, promote_a, native_bf16, force_accum, contract_half)
    ieee = ieee_dot(a, b, out, promote_a, promote_b, native_bf16)
    return [(ADDMM, (bucket_of(GEMM_ROWS, M), N, K, ieee, promote_b, key_dtype_name(a), key_dtype_name(b), key_dtype_name(bias), key_dtype_name(out)))]


def batched_product_classes(M: int, N: int, K: int, a: DType, b: DType, out: DType, bias: DType) -> Tuple[int, int, int]:
    """The classes of a batched GEMM's rows, columns and depth, the three sizes its key opens on (`bmm`, `baddbmm`). A
    product that sums over one element with every tensor in fp32 classes its columns on their own ladder
    (`ONE_DEEP_COLUMNS`)."""
    one_deep = int(K) == 1 and a == b == out == bias == F32
    return bucket_of(GEMM_ROWS, M), bucket_of(ONE_DEEP_COLUMNS if one_deep else BATCHED_COLUMNS, N), bucket_of(BATCHED_DEPTH, K)


def bmm_launches(M: int, K: int, N: int, a: DType, b: DType, native_bf16: bool,
                 force_accum: bool = False, contract_half: bool = False, keep_range: bool = False,
                 wide_a: bool = False) -> List[Launch]:
    """`bmm`: always one batched launch through `baddbmm_kernel` (HAS_BIAS False, the output
    passed as the bias pointer), every dim bucketed, the output `bmm_out` (the caller's dtypes); on the matrix unit
    (M > 4, operands taken as they are in memory, before the widening) no key."""
    if empty_product(M, N, K):
        return []
    if matrix_unit_takes(a, b, M):
        return []
    out = bmm_out(M, a, b, native_bf16, force_accum, contract_half, keep_range, wide_a)
    a, b, promote_b = bmm_dtypes(a, b, native_bf16, force_accum, wide_a)
    ieee = ieee_dot(a, b, out, False, promote_b, native_bf16)
    return [(BADDBMM, (*batched_product_classes(M, N, K, a, b, out, out), ieee, promote_b, False, key_dtype_name(a), key_dtype_name(b), key_dtype_name(out), key_dtype_name(out)))]


def baddbmm_launches(M: int, K: int, N: int, a: DType, b: DType, bias: DType) -> List[Launch]:
    """`baddbmm_wrapper`: one batched launch at the operands' own dtypes (no promotion, no
    widened store: the output is batch1's dtype), IEEE_PRECISION and HAS_BIAS set, PROMOTE_B
    off, every dim bucketed; the bias pointer keyed at its own dtype. On the matrix unit (M > 4) no key."""
    if empty_product(M, N, K):
        return []
    if matrix_unit_takes(a, b, M):
        return []
    return [(BADDBMM, (*batched_product_classes(M, N, K, a, b, a, bias), True, False, True, key_dtype_name(a), key_dtype_name(b), key_dtype_name(a), key_dtype_name(bias)))]


def mm_out(M: int, a: DType, b: DType, native_bf16: bool, force_accum: bool = False, contract_half: bool = False) -> DType:
    """The dtype `mm` stores for these operands (its launch or its per-row GEMV alike)."""
    a, b, promote_a, _ = mm_dtypes(a, b, native_bf16, force_accum)
    return matmul_out_dtype(a, M, promote_a, native_bf16, force_accum, contract_half)


def bmm_out(M: int, a: DType, b: DType, native_bf16: bool, force_accum: bool = False, contract_half: bool = False,
            keep_range: bool = False, wide_a: bool = False) -> DType:
    """The dtype `bmm` stores for these operands, decided from the dtypes its CALLER gave - never from the copies
    `bmm_dtypes` widens for the launch (an fp16 activation widened in memory on hardware without native bf16 is how
    the kernel computes, not what the caller's product is). The caller's product is its operands' dtype, the widest
    of the two when they differ; on the matrix unit and off it alike (under the fp16 contract the off-unit store
    was fp32 on hardware without native bf16, where the reference stores fp16).

    `keep_range`: the product is an intermediate of a library composite, read before the factor that brings it back in
    range (an attention's raw scores): an fp16 one is stored fp32 on every hardware, since fp16 ends at 65504. A bf16
    one keeps its width, its range being fp32's. False, the default, for every product a graph op names.

    `wide_a`: `a` is a composite's fp32 intermediate standing for a value of b's dtype (an attention's weights, left
    unrounded): the caller's product is b's."""
    product = b if wide_a or a == b else _widest(a, b)
    if keep_range and product == F16:
        return F32
    return matmul_out_dtype(product, M, True, native_bf16, force_accum, contract_half)


def row_breakpoints(lo: int, hi: int) -> List[int]:
    """The row counts M in (lo, hi] at which a GEMM's launch CLASS changes on the bound profile: the GEMV bound
    (M <= 4, and up to `gemv_rows_max()` where the unit does not take it, launch no autotuned kernel of their own), the rows' buckets (the `M` ladder's and the matrix products' `GEMM_ROWS` one: exact below the matrix unit's smallest
    tile, bucketed above), and the matrix unit's take-over for the native and the split operand representations
    (no key from there on). A census that walks a token axis (a prompt's length) derives at every breakpoint and
    bisects between two: the key set at M is a step function of M only between breakpoints - below and above the
    keyed band it is empty at both ends, which a bisection alone takes for one class (TinyLlama, 2026-10-19:
    a 31-token prompt's matmul key missed under certified-only). One source: the launcher's own functions."""
    lo, hi = int(lo), int(hi)
    if hi <= lo:
        return []
    half, single = DType.float16, DType.float32
    def klass(m: int):
        return (m <= 4, m <= gemv_rows_max(), bucket_of("M", m), bucket_of(GEMM_ROWS, m), matrix_unit_takes(half, half, m), matrix_unit_takes(single, half, m))
    out: List[int] = []
    prev = klass(max(lo, 1))
    for m in range(max(lo, 1) + 1, hi + 1):
        k = klass(m)
        if k != prev:
            out.append(m)
            prev = k
    return out


def matmul_route(a_rank: int, b_rank: int) -> str:
    """`matmul_wrapper`'s route by operand ranks (a vector, a matrix, a stack of matrices): "dot" (1-D x 1-D), "mm"
    (2-D x 2-D), "bmm" (3-D x 3-D), "mv" (2-D x 1-D, the SIMT GEMV), "batched" (N-D x 2-D: the leading dims folded into
    bmm's batch), "general" (N-D x N-D and 2-D x N-D: both batches collapsed). A vector on the left is a matrix of one
    row, a vector beside a stack a matrix of one column: the route is that matrix's, the axis leaves the result."""
    if a_rank == 1 and b_rank == 1:
        return "dot"
    if a_rank == 1:
        a_rank = 2
    elif b_rank == 1 and a_rank > 2:
        b_rank = 2
    if a_rank == 2 and b_rank == 2:
        return "mm"
    if a_rank == 3 and b_rank == 3:
        return "bmm"
    if a_rank == 2 and b_rank == 1:
        return "mv"
    if a_rank >= 3 and b_rank == 2:
        return "batched"
    if a_rank >= 2 and b_rank >= 3:
        return "general"
    raise ValueError(f"matmul: unsupported ranks {a_rank} x {b_rank}")


def matmul_launches(a_shape, b_shape, a: DType, b: DType, native_bf16: bool,
                    force_accum: bool = False, contract_half: bool = False) -> List[Launch]:
    """`matmul_wrapper` (and `linear_wrapper`, which calls it with the transposed weight): the
    launch of the route `matmul_route` names - bmm's key carries no batch. A vector on the left is keyed as one row,
    beside a stack as one column; two vectors launch the dot product, whose tile is fixed: no key."""
    route = matmul_route(len(a_shape), len(b_shape))
    if route == "dot":
        return []
    if len(a_shape) == 1:
        a_shape = (1, *a_shape)
    elif len(b_shape) == 1 and len(a_shape) > 2:
        b_shape = (*b_shape, 1)
    if route == "mm":
        return mm_launches(a_shape[0], a_shape[1], b_shape[1], a, b, native_bf16, force_accum, contract_half)
    if route == "mv":
        return mv_launches(a_shape[0], a_shape[1], a, b, native_bf16, force_accum, contract_half)
    return bmm_launches(a_shape[-2], a_shape[-1], b_shape[-1], a, b, native_bf16, force_accum, contract_half)


# ---------------------------------------------------------------------------------------------
# Recurrence and spectra: `lstm_wrapper` and the DFT route of the FFT wrappers, as the matmul
# launches their generic calls make.
# ---------------------------------------------------------------------------------------------

def lstm_launches(B: int, T: int, I: int, H: int, num_layers: int, bidirectional: bool,
                  x: DType, native_bf16: bool) -> List[Launch]:
    """`lstm_wrapper` -> `_lstm_run_direction`, per layer and direction: the input projection
    x[B,T,I] @ W_ih^T (matmul's N-D x 2-D route: `bmm` over B batches of [T, I]), then one
    h[B,H] @ W_hh^T `mm` per step. The weights and the initial state are cast to the input's
    dtype `x` (`cdt`, read once); the elementwise gate arithmetic promotes to the wider operand,
    so the state after a step is the widest of the projection's, the step mm's and `x`, and a
    later layer reads the concatenation at its FIRST operand's dtype (`nbxtensor.cat`): the
    forward direction's first step. The state's dtype is iterated to its fixed point (it can
    only widen), so the step keys are every dtype the state takes."""
    nd = 2 if bidirectional else 1
    out: List[Launch] = []
    layer_in = x
    for layer in range(int(num_layers)):
        first_fwd = None
        for d in range(nd):
            out += bmm_launches(T, I if layer == 0 else H * nd, 4 * H, layer_in, x, native_bf16)   # never the contract
            wx = bmm_out(T, layer_in, x, native_bf16)
            h, seen, first = x, set(), None
            for _step in range(max(int(T), 0)):
                if h in seen:
                    break
                seen.add(h)
                out += mm_launches(B, H, 4 * H, h, x, native_bf16)          # the recurrence: never the contract
                h = _widest(_widest(wx, mm_out(B, h, x, native_bf16)), x)
                first = h if first is None else first
            if d == 0:
                first_fwd = first if first is not None else x
        layer_in = first_fwd
    return list(dict.fromkeys(out))


def gated_delta_rule_launches(dk: int, dv: int, q: DType, k: DType, v: DType, g: DType,
                              beta: DType) -> List[Launch]:
    """`gated_delta_rule_wrapper`: ONE launch of the serial scan at any length and batch (the length is the kernel's
    loop, never its key) - dk and dv, then the dtype tags of q, k, v, g, beta, the state in (float32; the state out
    stands in for it when the op starts from zeros), the output (v's dtype) and the state out (float32)."""
    return [(GATED_DELTA_RULE, (int(dk), int(dv), key_dtype_name(q), key_dtype_name(k), key_dtype_name(v), key_dtype_name(g), key_dtype_name(beta), key_dtype_name(F32), key_dtype_name(v),
                                key_dtype_name(F32)))]

def gated_delta_rule_chunked_launches(dk: int, dv: int, q: DType, k: DType, v: DType, g: DType,
                                      beta: DType) -> List[Launch]:
    """`gated_delta_rule_chunked_wrapper`: its three launches at any length and batch (the length is a loop bound and a
    grid extent, never a key), each keyed by dk and dv then its pointers' dtype tags in argument order: the prepare
    kernel (k, v, g, beta, then W, U and gc float32), the state kernel (k, then W, U, gc, the chunk states, the state
    in and the state out, float32: the state out stands in for the state in when the op starts from zeros) and the
    output kernel (q, k, then V', gc and the chunk states float32, then the output at v's dtype)."""
    prepare, state, output = GATED_DELTA_RULE_CHUNKED
    f = key_dtype_name(F32)
    return [(prepare, (int(dk), int(dv), key_dtype_name(k), key_dtype_name(v), key_dtype_name(g), key_dtype_name(beta), f, f, f)),
            (state, (int(dk), int(dv), key_dtype_name(k), f, f, f, f, f, f)),
            (output, (int(dk), int(dv), key_dtype_name(q), key_dtype_name(k), f, f, f, key_dtype_name(v)))]


def gated_delta_rule_op_launches(B: int, L: int, Hk: int, Hv: int, dk: int, dv: int, q: DType, k: DType,
                                 v: DType, g: DType, beta: DType) -> List[Launch]:
    """`gated_delta_rule_op`: the launches of the form `gated_delta_rule_path` answers for the call (refused by name
    where the path refuses: dimensions in no census cell)."""
    from nbxtensor._impl.ops.gated_delta_rule import gated_delta_rule_path
    if gated_delta_rule_path(B, L, Hk, Hv, dk, dv, v) == "serial":
        return gated_delta_rule_launches(dk, dv, q, k, v, g, beta)
    return gated_delta_rule_chunked_launches(dk, dv, q, k, v, g, beta)


def moe_route_launches(E: int, H: int, top_k: int, hidden: DType, router_weight: DType) -> List[Launch]:
    """`moe_route`: ONE launch per call, one program per token row - E, H and top_k (n_group is never in the key: the
    grouped and the ungrouped routing of one geometry share one configuration), then the dtype tags of
    the hidden row, the router weight, the choice bias (float32; the weights out stand in for it when the op has no
    bias), the indices out (int64) and the weights out (float32)."""
    return [(MOE_ROUTE, (int(E), int(H), int(top_k), key_dtype_name(hidden), key_dtype_name(router_weight), key_dtype_name(F32),
                         key_dtype_name(DType.int64), key_dtype_name(F32)))]


def dft_r2c_launches(M: int, N: int, onesided: bool, native_bf16: bool) -> List[Launch]:
    """`fft_r2c_wrapper` on a length that is not a power of two: `_dft_r2c`, the frames flattened
    to [M, N] and widened to fp32, times the fp32 cos and -sin matrices (two `mm`). A power of
    two runs the radix-2 butterfly (no autotuned kernel)."""
    if N > 1 and (N & (N - 1)) == 0:
        return []
    bins = N // 2 + 1 if onesided else N
    return mm_launches(M, N, bins, F32, F32, native_bf16)


def dft_c2r_launches(M: int, bins: int, N: int, native_bf16: bool) -> List[Launch]:
    """`fft_c2r_wrapper` -> `_dft_c2r`, any length: the complex64 spectrum's real and imaginary
    parts [M, bins] times the fp32 inverse matrices [bins, N] (two `mm`, one key)."""
    return mm_launches(M, bins, N, F32, F32, native_bf16)


def stft_launches(lead: int, length: int, n_fft: int, hop_length: Optional[int],
                  win_length: Optional[int], onesided: Optional[bool],
                  native_bf16: bool) -> List[Launch]:
    """`stft_wrapper` on a signal of `lead` rows x `length` samples: frames of n_fft every
    hop_length (`unfold`, default n_fft // 4 as the wrapper's; a shorter window is centred in its frame), then
    `fft_r2c_wrapper` over [lead x frames, n_fft] - `dft_r2c_launches`'s rule (a power-of-two n_fft runs the butterfly:
    no autotuned key)."""
    hop = (n_fft // 4) if hop_length in (None, 0) else int(hop_length)
    frames = (int(length) - int(n_fft)) // hop + 1
    return dft_r2c_launches(int(lead) * frames, int(n_fft),
                            True if onesided is None else bool(onesided), native_bf16)


def istft_launches(batch: int, bins: int, frames: int, n_fft: int,
                   native_bf16: bool) -> List[Launch]:
    """`istft_wrapper` on a [batch, bins, frames] spectrum: `fft_c2r_wrapper` over the frames
    [batch x frames, bins] to n_fft samples each (`dft_c2r_launches`); the overlap-add and the
    window envelope launch no autotuned kernel."""
    return dft_c2r_launches(int(batch) * int(frames), int(bins), int(n_fft), native_bf16)


# ---------------------------------------------------------------------------------------------
# Attention (scaled_dot_product_attention): the route, then the math route's two bmm launches.
# ---------------------------------------------------------------------------------------------

def sdpa_operand_dtypes(q: DType, k: DType, v: DType,
                        q_round: Optional[DType] = None, *, alignment: Optional[str] = None):
    """The (q, k, v, q_round) dtypes `scaled_dot_product_attention_wrapper` computes attention
    with: the DtypeEngine's decision (`nbxtensor/dtype/operands.attention_operand_dtypes`) under
    `alignment` - `precision.attention_operands` of the hardware the attention runs on. The
    wrapper and the derived census run ON that hardware and leave it None (the active profile);
    Prism plans for a profile that need not be the process's and passes that profile's answer
    (`Profile.attention_operands`, read by `triton/dtype.profile_attention_operand_alignment`). All three ask this one function, so none holds a rule of
    its own."""
    from nbxtensor.dtype.operands import attention_operand_alignment, attention_operand_dtypes   # the library's operand rules
    qj = q_round if q_round is not None else q
    if qj == k == v:
        return q, k, v, q_round
    if alignment is None:
        from nbxtensor._impl.ops._configs import active_vendor_profile
        alignment = attention_operand_alignment(active_vendor_profile())
    out = attention_operand_dtypes(q.name, k.name, v.name, alignment,
                                   q_round.name if q_round is not None else None)
    return tuple(None if d is None else DType[d] for d in out)


def decode_vec_takes(headdim: int, headdim_v: int, mask_numel: Optional[int], seqlen_k: int) -> bool:
    """Whether a single-query attention on the math route runs the vector decode kernel
    (`decode_vec_launches`) - `_try_decode_vec`'s contract: equal head dims, and a mask that is one bias
    per key (or none). Outside it, the math route's two bmm launches."""
    if headdim != headdim_v:
        return False
    return mask_numel is None or mask_numel == seqlen_k


def _pow2(n: int) -> bool:
    return n > 0 and (n & (n - 1)) == 0


def flash_any_head_dim() -> bool:
    """The arch's profile MEASURED the tl.dot flash kernel correct at every head dim (`flash.any_head_dim_correct`):
    a head dim that is not a power of two runs in the kernel's power-of-two head-dim block, the columns past it masked
    to zero on load (`EVEN_HEADDIM` False), so it routes like a power of two - on the device's scores budget - instead
    of on `sdpa.non_pow2_head_scores_bytes` to the math attention, which writes the scores. An arch that has not
    measured it keeps the math route."""
    from nbxtensor._impl.ops._configs import active_vendor_profile
    return ((active_vendor_profile().get("flash") or {}).get("any_head_dim_correct")) is True


def flash_tiles_certified() -> bool:
    """The tl.dot flash's tile is certified per key (workstream 1) where the profile declares no hand table of tiles
    (`sdpa_thresholds`); a profile that declares one launches its rows as before."""
    from nbxtensor._impl.ops._configs import active_vendor_profile
    return not active_vendor_profile().get("sdpa_thresholds")


def _attention_bias_dtype(bias: Optional[DType], target: DType) -> DType:
    """The bias tensor's dtype as an attention kernel receives it: a bool mask is converted to `target` (Q's dtype as
    the kernel reads it) before any route runs; None uses `target`."""
    return target if (bias is None or bias == DType.bool_) else bias


def flash_launches(Tq: int, Tk: int, D: int, q: DType, k: DType, v: DType,
                   bias: Optional[DType] = None) -> List[Launch]:
    """The tl.dot flash where its tile is certified (`flash_tiles_certified`): its autotune key - the query rows'
    bucket, the keys' bucket, the head dim - then, as Triton appends them, the dtypes of its seven tensors (Q, K, V, the
    bias - the mask's, or Q's for a boolean, zero or causal bias the wrapper builds -, the output like Q, the fp32
    log-sum-exp and its fp32 scratch). No key where the profile's hand table chooses the tile."""
    if not flash_tiles_certified():
        return []
    return [(FLASH, (bucket_of(ATTENTION_ROWS, Tq), bucket_of(ATTENTION_KEYS, Tk), int(D),
                     key_dtype_name(q), key_dtype_name(k), key_dtype_name(v), key_dtype_name(_attention_bias_dtype(bias, q)), key_dtype_name(q), key_dtype_name(F32), key_dtype_name(F32)))]


def square_default_key(kernel: str, key: tuple) -> Optional[tuple]:
    """The certified default of a flash key whose query rows are fewer than its keys (a continuing turn's prefill: the
    new rows attend to the cached history): the square key of the same key length, (Tk, Tk, the rest unchanged), read
    when the directory holds no entry for the key itself. Decided 2026-11-15 11:45 (task 203): the served chat on
    apple_m4_pro swept these keys at run time and two fresh installs of one release gave different bytes. The default
    serves ONLY where the directory certifies the square key for the executing card: there the choice is the same on
    every install. Where it does not (a key length whose square nothing certified, on any profile), nothing is
    served by this default: the launch sweeps at run time and says so, and a confirmation run refuses it by name.
    Which squares a profile holds is a fact of its certified table, not of this function. None: no default (another
    kernel, or q >= Tk)."""
    if kernel not in (FLASH, UNIT_FLASH) or len(key) < 2 or not int(key[0]) < int(key[1]):
        return None
    return (bucket_of(ATTENTION_ROWS, int(key[1])),) + tuple(key[1:])


def sdpa_chunk_rows(bound: int, batch: int, nheads: int, Tq: int, Tk: int,
                    min_chunk_rows: int, max_chunks: int) -> int:
    """Query rows per chunk that keep each chunk's fp32 scores within `bound`, aligned to the
    arch's row block (`memory.sdpa_math_min_chunk_rows`); 0 when the shape cannot chunk within
    the arch's chunk ceiling (`memory.sdpa_math_max_chunks`). The TilingEngine sizes it
    (`tiling_sizes.sdpa_chunk_rows`)."""
    return _ts.sdpa_chunk_rows(bound, batch, nheads, Tq, Tk, min_chunk_rows, max_chunks)


def flash_headdim_detour(D: int) -> int:
    """The head dim the flash route runs at: a power of two >= 128 is zero-padded by one
    (`scaled_dot_product_attention_wrapper`'s detour around the flash kernel's wrong answers at
    those dims), and the padded call re-enters the wrapper - routed afresh at D + 1 (and V's head
    dim + 1)."""
    if not (D >= 128 and (D & (D - 1)) == 0):
        return D
    # An arch whose profile MEASURED the flash kernel correct at these dims on its stack runs them
    # as they are: the defect was a code-generation one of an older Triton (P-FLASH-D128-CORRECTNESS,
    # Volta; Dao-AILab names the class on A100), and on Triton 3.8 the 33-case attention oracle
    # passes with the detour off on a V100 (2026-10-03). Every arch that has not measured it keeps
    # the detour.
    from nbxtensor._impl.ops._configs import active_vendor_profile
    if ((active_vendor_profile().get("flash") or {}).get("pow2_head_dim_correct")) is True:
        return D
    return D + 1


CONV_WEIGHT_LAYOUTS = ("KCRS", "KRSC")


def conv_weight_layout() -> str:
    """The order a convolution weight is stored in on this arch: the hardware profile's
    `conv.weight_layout`, "KCRS" (the container's own) or "KRSC" (channels innermost: the 3x3
    taps of one output read one contiguous channel run; +46-63 % on the M4 Pro, 2026-10-07). A
    profile that does not state it is refused by name; with no profile in force (no device) the
    weights stay in the container's order."""
    from nbxtensor._impl.ops._configs import active_vendor_profile
    profile = active_vendor_profile()
    if not profile:
        return "KCRS"
    layout = (profile.get("conv") or {}).get("weight_layout")
    if layout not in CONV_WEIGHT_LAYOUTS:
        raise ValueError(f"the hardware profile states conv.weight_layout={layout!r}; every profile "
                         f"states one of {CONV_WEIGHT_LAYOUTS}")
    return layout


def conv_weight_krsc(w_shape, groups: int, transposed: bool, layout: str) -> bool:
    """Whether a convolution weight of this shape is stored KRSC under `layout`: a 2-D, not
    transposed convolution with a spatial extent (a 1x1 weight is the same memory in both
    orders) that is not depthwise (one channel a group and a group per output: its kernel reads
    no channel stride)."""
    if layout != "KRSC" or transposed or len(w_shape) != 4:
        return False
    K, Cg, kh, kw = w_shape
    return kh * kw > 1 and not (Cg == 1 and groups == K)


def krsc_conv_weights(dag: dict, layout: str) -> set:
    """The tensor ids of the graph weights stored KRSC: every reader of the weight is a
    convolution that takes it (`conv_weight_krsc`); a weight any other op reads keeps the order
    that op expects."""
    tensors, ops = dag.get("tensors") or {}, dag.get("ops") or {}
    taken, refused = set(), set()
    for uid in dag.get("execution_order") or []:
        o = ops.get(uid) or {}
        ins = o.get("input_tensor_ids") or []
        if o.get("op_type") == "aten::convolution" and len(ins) > 1:
            at = o.get("attributes") or {}
            meta = tensors.get(ins[1]) or {}
            ok = conv_weight_krsc(meta.get("shape") or [], int(at.get("groups", 1)),
                                  bool(at.get("transposed", False)), layout)
            (taken if ok else refused).add(ins[1])
            rest = ins[:1] + ins[2:]
        else:
            rest = ins
        refused.update(rest)
    return {t for t in taken - refused if t.startswith(("param::", "buffer::"))}


def is_krsc_weight(w) -> bool:
    """A logical (K, C, R, S) weight whose memory is (K, R, S, C), contiguous."""
    if len(w.shape) != 4:
        return False
    K, C, R, S = w.shape
    return tuple(w.stride()) == (R * S * C, 1, S * C, C)


def unit_flash(D: int, q: DType, k: DType, v: DType,
               unit: Optional[dict] = None) -> Optional[Tuple[str, dict]]:
    """(representation, tile) of this attention's flash on the profile's matrix unit, or None: the DtypeEngine's
    `matrix_unit_flash_representation` ("native": the three operands are the unit's operand dtype; "split": they are
    among `fp32_split.operands`, carried as hi + lo) and the first row of `matrix_unit.flash` - or of
    `matrix_unit.fp32_split.flash` for the split - holding head dim D. The wrapper launches with this function.
    `unit`: a matrix unit already read (`matrix_units.matrix_unit(vendor_profile)`: Prism, for the device it plans); the
    profile in force's when None."""
    from nbxtensor._impl.ops.matrix_units import matrix_unit
    from nbxtensor._impl.ops._configs import matrix_unit_flash_tile
    from nbxtensor.dtype.operands import matrix_unit_flash_representation   # the library's operand rules
    mu = matrix_unit() if unit is None else unit
    rep = matrix_unit_flash_representation(q.name, k.name, v.name, mu)
    if rep is None:
        return None
    tile = matrix_unit_flash_tile(D, mu["fp32_split"] if rep == "split" else mu)
    return (rep, tile) if tile is not None else None


def unit_flash_takes(D: int, q: DType, k: DType, v: DType, unit: Optional[dict] = None) -> bool:
    """The profile's matrix unit runs this attention's flash (`unit_flash`) - the wrappers' route, the derived
    census and Prism's priced scratch ask this same function."""
    return unit_flash(D, q, k, v, unit) is not None


def unit_flash_launches(Tq: int, Tk: int, D: int, q: DType, k: DType, v: DType,
                        bias: Optional[DType] = None) -> List[Launch]:
    """The flash on the profile's matrix unit (`unit_flash`, ops/flash_attention_m8n8k4.py): its autotune key - the
    query rows' bucket, the keys' bucket, the head dim, the split representation - then, as Triton appends them, the
    dtypes of its six tensors (Q, K, V, the bias - the mask's, or Q's for the zero / causal bias the wrapper builds -,
    the output like Q, the fp32 log-sum-exp). Its tile (query rows, keys per step, warps) is certified per key
    (workstream 1: the profile's hand table of tiles per head dim retired). No key where the unit does not take it."""
    got = unit_flash(D, q, k, v)
    if got is None:
        return []
    return [(UNIT_FLASH, (bucket_of(ATTENTION_ROWS, Tq), bucket_of(ATTENTION_KEYS, Tk), int(D), got[0] == "split",
                          key_dtype_name(q), key_dtype_name(k), key_dtype_name(v), key_dtype_name(_attention_bias_dtype(bias, q)), key_dtype_name(q), key_dtype_name(F32)))]


def sdpa_route(batch: int, nheads: int, Tq: int, Tk: int, D: int, Dv: int, budget_bytes: int,
               min_chunk_rows: int, max_chunks: int, force_math: bool = False,
               unit_flash: bool = False) -> Tuple[str, int]:
    """The attention route: ("math", 0), ("chunked", rows) or ("flash", 0). Math when forced or
    when the value head dim differs; else by the fp32 scores' size against the executing device's
    budget - a non-power-of-two head dim routes on `sdpa.non_pow2_head_scores_bytes` (config/
    tiling.yml) when the arch declares none and has not measured the flash at every head dim (`flash_any_head_dim`);
    over the bound, flash when the profile's matrix unit takes it (`unit_flash_takes`: the
    deterministic m8n8k4 kernel), else chunked when the rows fit the arch's ceiling; otherwise flash."""
    if force_math or Dv != D:
        return ("math", 0)
    scores = _ts.sdpa_scores_bytes(batch, nheads, Tq, Tk)
    bound = _ts.sdpa_scores_bound(budget_bytes, _pow2(D) or flash_any_head_dim())
    if scores <= bound:
        return ("math", 0)
    if unit_flash:
        return ("flash", 0)
    if bound:
        rows = sdpa_chunk_rows(bound, batch, nheads, Tq, Tk, min_chunk_rows, max_chunks)
        if rows:
            return ("chunked", rows)
    return ("flash", 0)


def attention_weights_dtype(scores: DType, v: DType, weights: Optional[str] = None) -> DType:
    """The dtype an attention's softmaxed weights, computed at `scores`' dtype, enter their product with V at: V's own,
    except fp32 weights and a half V on a device whose `precision.attention_weights` is "single": they stay fp32 and the
    kernel widens V, so the output is rounded once. `weights`: a declaration already read (a planner's, for the device
    it plans); the profile in force's when None. Read by the math route, the flash kernel's launch, the keys
    and the cost."""
    if scores != F32 or v not in _HALF:
        return v
    if weights is None:
        from nbxtensor._impl.ops._configs import active_vendor_profile
        from nbxtensor.dtype.operands import attention_weights_precision   # the library's operand rules
        weights = attention_weights_precision(active_vendor_profile())
    return F32 if weights == "single" else v


def math_attention_launches(B: int, H: int, Hk: int, Tq: int, Tk: int, D: int, Dv: int,
                            q: DType, k: DType, v: DType, native_bf16: bool,
                            force_accum: bool = False, contract_half: bool = False,
                            weights: Optional[str] = None) -> List[Launch]:
    """`_math_attention`: scores = bmm(q as [B*Hk, groups*Tq, D], k^T) - q in its (possibly
    rounded) dtype, k in its own; then p = softmax(scores) at `attention_weights_dtype` and bmm(p, v)."""
    M = (H // Hk) * Tq
    # the scores are the first product's output (`bmm_out`: the caller's product, q's and k's dtype or the widest of
    # the two, on the matrix unit and off it alike): the route's softmax runs on B * H * Tq rows of Tk columns at that
    # dtype (`wrappers.softmax`). They are an intermediate no graph op names, so they are never under the fp16
    # contract and never stored fp16 (the route passes contract_half=False, keep_range=True); the second product, the
    # attention's output, is under the contract.
    scores = bmm_out(M, q, k, native_bf16, force_accum, False, keep_range=True)
    p = attention_weights_dtype(scores, v, weights)
    return (bmm_launches(M, D, Tk, q, k, native_bf16, force_accum, False, keep_range=True)
            + softmax_launches(B * H * Tq, Tk, False, scores, scores)
            + bmm_launches(M, Tk, Dv, p, v, native_bf16, force_accum, contract_half, wide_a=p != v))


def chunked_math_attention_launches(B: int, H: int, Hk: int, Tq: int, Tk: int, D: int, Dv: int,
                                    q: DType, k: DType, v: DType, native_bf16: bool,
                                    rows: int, force_accum: bool = False, contract_half: bool = False,
                                    weights: Optional[str] = None) -> List[Launch]:
    """`_math_attention_chunked`: the math route over query-row chunks of `rows`, the last one the
    remainder - each chunk forms its own pair of keys."""
    out: List[Launch] = []
    for c in {min(rows, Tq)} | ({Tq % rows} if Tq % rows else set()):
        out += math_attention_launches(
            B, H, Hk, c, Tk, D, Dv, q, k, v, native_bf16, force_accum, contract_half, weights)
    return out


# ---------------------------------------------------------------------------------------------
# Convolutions: conv2d (and conv1d as H=1, conv3d as kt conv2d launches), depthwise, bands.
# ---------------------------------------------------------------------------------------------

_NARROWEST_FIRST = (F16, BF16, F32)


def conv_width_key(in_h: int, out_h: int, in_w: int, out_w: int, kw: int, stride_w: int, pad_w: int,
                   dil_w: int) -> Tuple[int, int]:
    """The width a depthwise or a one-row convolution's key carries: a ONE-ROW convolution (a 1-D conv over a sequence)
    keys its width on the profile's W ladder, the output width derived from the input's top by the
    convolution's arithmetic; a 2-D depthwise one keeps its exact extents. Any other 2-D convolution: `conv2d_width_key`."""
    if int(in_h) == 1 and int(out_h) == 1:
        top = int(bucket_of("W", int(in_w)))
        return top, (top + 2 * int(pad_w) - int(dil_w) * (int(kw) - 1) - 1) // int(stride_w) + 1
    return int(in_w), int(out_w)


#: The widest kernel, in columns, whose 2-D convolutions were timed across a width class.
_CLASSED_KERNEL_WIDTH = 3


def conv2d_width_key(n: int, in_h: int, in_w: int, out_c: int, out_h: int, out_w: int, kh: int, kw: int,
                     stride_w: int, pad_w: int, dil_w: int, groups: int, x: DType, w: DType,
                     unit: Optional[dict] = None) -> Tuple[int, int]:
    """The (input, output) widths in the key of a convolution `conv2d_forward_kernel` runs - the wrapper, the census and
    the certifier read this one function. One row: `conv_width_key`. Two rows and more: the OUTPUT width is classed on
    the profile's `conv_out_width` ladder (exact where the profile states none), and the input width follows it. The
    key holds a width a launch can have: the widest of the class that the matrix unit does not take
    (`matrix_unit_conv_operands`); drawn there, a certified setting ran the kernel its key names. A width stride or
    dilation over 1 and a kernel over 3 columns keep their exact extents: the first loses more than 3 % inside a class
    (V100, 2026-12-24), the other two were not timed."""
    if int(in_h) == 1 and int(out_h) == 1:
        return conv_width_key(in_h, out_h, in_w, out_w, kw, stride_w, pad_w, dil_w)
    in_w, out_w = int(in_w), int(out_w)
    if int(stride_w) != 1 or int(dil_w) != 1 or int(kw) > _CLASSED_KERNEL_WIDTH:
        return in_w, out_w
    rows, outf = int(n) * int(out_h), int(out_c) // max(1, int(groups))
    top = int(bucket_of(CONV_OUT_WIDTH, out_w))
    for width in range(top, out_w, -1):
        if int(bucket_of(CONV_OUT_WIDTH, width)) == top and \
                matrix_unit_conv_operands(x, w, rows * width, outf, kh, kw, unit) is None:
            return in_w + width - out_w, width      # at stride 1 the input is wider by as much
    return in_w, out_w


def conv_patches_key(n: int, in_h: int, in_w: int, out_c: int, out_h: int, out_w: int, kh: int, kw: int, pad_h: int,
                     pad_w: int, groups: int, x: DType, w: DType, unit: Optional[dict] = None) -> int:
    """The batch in the key of a convolution `conv2d_forward_kernel` runs - the wrapper, the census and the certifier read
    this one function. A PATCH EMBEDDING - each image of the batch is one patch, which a kernel of its own size turns into
    one position (no padding, one group, two rows and more) - counts the patches of the request there, one key per image
    size: they are classed on the profile's `conv_patches` ladder (exact where the profile states none). The key holds a
    count a launch can have: the largest of the class that the matrix unit does not take (`matrix_unit_conv_operands`), as
    `conv2d_width_key` does for a width. Any other convolution keeps its batch: only this form was timed."""
    n = int(n)
    if int(in_h) < 2 or (int(out_h), int(out_w)) != (1, 1) or (int(kh), int(kw)) != (int(in_h), int(in_w)) \
            or int(pad_h) or int(pad_w) or int(groups) != 1:
        return n
    top = int(bucket_of(CONV_PATCHES, n))
    for count in range(top, n, -1):
        if int(bucket_of(CONV_PATCHES, count)) == top and \
                matrix_unit_conv_operands(x, w, count, int(out_c), kh, kw, unit) is None:
            return count
    return n


def conv_width_representative(n: int, in_h: int, in_w: int, out_c: int, out_h: int, kw: int, stride_w: int,
                              pad_w: int, dil_w: int, groups: int, x: DType, w: DType, kh: int,
                              unit: Optional[dict] = None) -> Optional[Tuple[int, int]]:
    """(input width, output width) a convolution key is drawn at: the largest input width whose launch forms the key -
    the key's own width for a 2-D convolution (`conv2d_width_key` writes a width that forms it), and for a ONE-ROW
    convolution the widest of its W bucket the matrix unit does not take (`matrix_unit_conv_operands`), as
    `gemm_row_representative` does for M. At the bucket's top the unit may take the conv (no key): the bucket 65..80 keys in_w 80, M = 74 goes
    to the unit, while in_w 65..69 (M 59..63 < 64) launches the FMA kernel under the SAME key, never proven there
    (review 1244, 8 conv certifications). None: no width of the bucket forms the key."""
    if not (int(in_h) == 1 and int(out_h) == 1):
        return int(in_w), conv_out_hw(1, in_w, 1, kw, 1, stride_w, 0, pad_w, 1, dil_w)[1]
    top = int(in_w)
    iw = top
    while iw >= 1 and int(bucket_of("W", iw)) == top:
        ow = conv_out_hw(1, iw, 1, kw, 1, stride_w, 0, pad_w, 1, dil_w)[1]
        if ow >= 1 and matrix_unit_conv_operands(x, w, int(n) * ow, int(out_c) // max(1, int(groups)), kh, kw,
                                                 unit) is None:
            return iw, ow
        iw -= 1
    return None


def conv_dtypes(x: DType, w: DType) -> Tuple[DType, DType]:
    """A convolution's operands, narrowed to the narrowest of the pair when they differ."""
    if x != w:
        n = next(d for d in _NARROWEST_FIRST if d in (x, w))
        return n, n
    return x, w


def conv_out_dtype(x: DType, compute: Optional[DType], graph: Optional[DType] = None,
                   contract_half: bool = False) -> DType:
    """The dtype a convolution stores (`conv_wrappers._conv_out_dtype`, its key and its cost): the input's when no
    compute dtype is set; under a float16 compute dtype in a graph traced wider (`graph`, the component's graph dtype)
    float32, the conservative store, UNLESS the caller passes `contract_half=True` (its dtype engine measured this
    op's output fp16-safe); otherwise the compute dtype. No process-wide switch decides it: without the argument, the
    conservative store."""
    if compute is None:
        return x
    if compute == F16 and not contract_half and graph is not None and graph != F16:
        return F32
    return compute


def conv_out_hw(in_h, in_w, kh, kw, sh, sw, ph, pw, dh, dw) -> Tuple[int, int]:
    """The output height and width of a 2-D convolution with these sizes."""
    return ((in_h + 2 * ph - dh * (kh - 1) - 1) // sh + 1,
            (in_w + 2 * pw - dw * (kw - 1) - 1) // sw + 1)


def conv2d_route(N: int, in_c: int, out_c: int, out_h: int, out_w: int, dh: int, dw: int, groups: int,
                 out: DType, band_bytes: int, depthwise_enabled: bool = True) -> str:
    """"depthwise" (groups == in_c == out_c at dilation 1), "band" (the output, stored at `out`, over `band_bytes`)
    or "plain" - the order the wrapper tests them in."""
    from nbxtensor.dtype.nbx_dtype import dtype_size
    if depthwise_enabled and groups == in_c and groups == out_c and dh == 1 and dw == 1:
        return "depthwise"
    if N * out_c * out_h * out_w * dtype_size(out) > band_bytes:
        return "band"
    return "plain"


def conv2d_launches(N: int, in_c: int, in_h: int, in_w: int, out_c: int, kh: int, kw: int,
                    sh: int, sw: int, ph: int, pw: int, dh: int, dw: int, groups: int,
                    x: DType, w: DType, compute: Optional[DType], band_bytes: int,
                    depthwise_enabled: bool = True, unit: Optional[dict] = None, graph: Optional[DType] = None,
                    contract_half: bool = False) -> List[Launch]:
    """`conv2d_wrapper` on a 4-D weight: narrowing; the depthwise stencil when groups == in_c ==
    out_c at dilation 1; the tiles of `tiling_sizes.conv2d_tiles` (each one this function
    again, at the original padding) when the stored output exceeds `band_bytes`; otherwise one `conv2d_forward_kernel`
    launch. The output dtype is `conv_out_dtype` of the run's compute dtype (`compute`), the component's graph dtype
    (`graph`) and the caller's `contract_half` (False: the conservative store), as the wrapper. The `fp16` key flag names an fp16 input (fixed 2026-09-29, aaad1c48; the entries were
    re-keyed in place)."""
    from nbxtensor.dtype.nbx_dtype import dtype_size
    out_h, out_w = conv_out_hw(in_h, in_w, kh, kw, sh, sw, ph, pw, dh, dw)
    if out_h <= 0 or out_w <= 0:
        return []
    x, w = conv_dtypes(x, w)
    out = conv_out_dtype(x, compute, graph, contract_half)
    route = conv2d_route(N, in_c, out_c, out_h, out_w, dh, dw, groups, out, band_bytes, depthwise_enabled)
    axis, tiles = 0, []
    if route == "depthwise":
        axis, tiles = _ts.depthwise_tiles((in_h, in_w), (out_h, out_w), (kh, kw), (sh, sw), (ph, pw))
    if route == "depthwise" and not tiles:
        iw_k, ow_k = conv_width_key(in_h, out_h, in_w, out_w, kw, sw, pw, 1)
        return [(DEPTHWISE, (in_c, in_h, iw_k, out_h, ow_k, kh, kw, sh, sw, ph, pw, x == F16,
                             key_dtype_name(x), key_dtype_name(w), key_dtype_name(out)))]
    if route == "band":
        axis, tiles = _ts.conv2d_tiles(N, out_c, (in_h, in_w), (out_h, out_w), (kh, kw), (sh, sw), (ph, pw), (dh, dw),
                                       dtype_size(out), band_bytes)
    if tiles:
        launches: List[Launch] = []
        for ih, iw in dict.fromkeys((i1 - i0, in_w) if axis == 2 else (in_h, i1 - i0)
                                    for _o0, _o1, i0, i1, _skip in tiles):
            for l in conv2d_launches(N, in_c, ih, iw, out_c, kh, kw, sh, sw, ph, pw, dh, dw,
                                     groups, x, w, compute, band_bytes, depthwise_enabled, unit, graph, contract_half):
                if l not in launches:
                    launches.append(l)
        return launches
    if matrix_unit_conv_operands(x, w, N * out_h * out_w, out_c // max(1, groups), kh, kw, unit) is not None:  # on the matrix unit: no key
        return []
    iw_k, ow_k = conv2d_width_key(N, in_h, in_w, out_c, out_h, out_w, kh, kw, sw, pw, dw, groups, x, w, unit)
    n_k = conv_patches_key(N, in_h, in_w, out_c, out_h, out_w, kh, kw, ph, pw, groups, x, w, unit)
    return [(CONV2D, (n_k, in_c, in_h, iw_k, out_c, out_h, ow_k, kh, kw, sh, sw, ph, pw, dh, dw, groups,
                      x == F16, key_dtype_name(x), key_dtype_name(w), key_dtype_name(out)))]


def tiled_conv2d_bands(IH: int, out_h: int, kh: int, sh: int, dh: int, pad_h: int, tile_factor: int):
    """The bands of Prism's op-level tiled conv - `tiling_sizes.tiled_conv2d_bands`, the one cut the run, the census
    and Prism's price of the band read."""
    return _ts.tiled_conv2d_bands(IH, out_h, kh, sh, dh, pad_h, tile_factor)


def tiled_conv2d_launches(N: int, in_c: int, IH: int, IW: int, out_c: int, kh: int, kw: int,
                          sh: int, sw: int, ph: int, pw: int, dh: int, dw: int, groups: int,
                          x: DType, w: DType, compute: Optional[DType], band_bytes: int,
                          tile_factor: int, graph: Optional[DType] = None, contract_half: bool = False) -> List[Launch]:
    """The launches of an op-level tiled conv: per band of `tiled_conv2d_bands`, the band's rows
    (padded by the image-edge rows, and by pad_w on both sides whenever any padding applies) run
    through `conv2d_wrapper` at padding 0, at the store the caller decided (`graph`, `contract_half`: `conv_out_dtype`)."""
    out_h = (IH + 2 * ph - dh * (kh - 1) - 1) // sh + 1
    out: List[Launch] = []
    for _o0, _o1, start, end, pt, pb, _ht in tiled_conv2d_bands(IH, out_h, kh, sh, dh, ph, tile_factor):
        padded = pt > 0 or pb > 0 or pw > 0
        bh = end - start + pt + pb
        bw = IW + 2 * pw if padded else IW
        for l in conv2d_launches(N, in_c, bh, bw, out_c, kh, kw, sh, sw, 0, 0, dh, dw, groups,
                                 x, w, compute, band_bytes, graph=graph, contract_half=contract_half):
            if l not in out:
                out.append(l)
    return out


def conv_launches(x_shape, w_shape, stride, padding, dilation, transposed: bool, groups: int,
                  x: DType, w: DType, compute: Optional[DType], band_bytes: int,
                  depthwise_enabled: bool = True, native_bf16: Optional[bool] = None, contract_half: bool = False,
                  output_padding=0, graph: Optional[DType] = None, chunked: bool = False) -> List[Launch]:
    """`conv2d_wrapper` by the weight's rank, at the store the caller decided (`graph`, `contract_half`:
    `conv_out_dtype`; False, the default, the conservative store): a transposed convolution with `groups == 1` derives
    `mm_launches` of its GEMM, an intermediate no graph op names, always stored fp32 (the overlap-add rounds once; grouped forms
    no autotuned key); a
    3-D weight is conv1d as conv2d at H = 1; a 5-D weight is conv3d as kt conv2d launches over
    [B*T_out, Cin, H, W] (identical keys). `chunked`: the caller runs this conv3d in chunks of output
    frames (`conv3d_chunked_wrapper`, the plan's decision), every sample's frames of a chunk stacked: one
    set of keys per distinct chunk length (`tiling_sizes.conv3d_chunk_lengths`)."""
    def _n(v, n):
        v = list(v) if isinstance(v, (list, tuple)) else [v]
        return v + [v[-1]] * (n - len(v)) if len(v) < n else v[:n]
    if transposed:
        # 1-D and 2-D transposed convs with groups == 1 run a GEMM (`_conv_transpose1d_gemm` /
        # `_conv_transpose2d_gemm`) and derive `mm_launches`; grouped (`groups > 1`) keeps the scatter kernel (no key)
        if len(w_shape) in (3, 4) and groups == 1:
            if native_bf16 is None:
                raise ValueError("ZERO FALLBACK: conv_launches of a transposed conv needs native_bf16 (its GEMM's key)")
            narrowest = next(d for d in (F16, DType.bfloat16, F32) if d in (x, w)) if x != w else x
            if len(w_shape) == 3:
                return mm_launches(int(x_shape[2]), int(w_shape[0]), int(w_shape[1]) * int(w_shape[2]),
                                   narrowest, narrowest, native_bf16, store_fp32=True)
            m_rows = int(x_shape[0]) * int(x_shape[2]) * int(x_shape[3])
            n_cols = int(w_shape[1]) * int(w_shape[2]) * int(w_shape[3])
            return mm_launches(m_rows, int(w_shape[0]), n_cols, narrowest, narrowest, native_bf16, store_fp32=True)
        return []
    if len(w_shape) == 3:
        N, C, L = x_shape
        Co, Cg, K = w_shape
        s, p, d = _n(stride, 1)[0], _n(padding, 1)[0], _n(dilation, 1)[0]
        return conv2d_launches(N, C, 1, L, Co, 1, K, 1, s, 0, p, 1, d, groups, x, w, compute,
                               band_bytes, depthwise_enabled, graph=graph, contract_half=contract_half)
    if len(w_shape) == 5:
        B, Cin, T, H, W = x_shape
        Cout, Cg, kt, kh, kw = w_shape
        st, sh, sw = _n(stride, 3)
        pt, ph, pw = _n(padding, 3)
        dt, dh, dw = _n(dilation, 3)
        T_out = (T + 2 * pt - dt * (kt - 1) - 1) // st + 1
        if T_out <= 0:
            return []
        # temporal stride 1: every tap read and written in place, ONE conv2d per batch sample over its frames
        # [T_out, Cin, H, W] (`wrappers.conv3d_wrapper`, the taps-in-place path) - the key's batch is T_out; other
        # strides: the frames of every sample stacked, [B*T_out, Cin, H, W]. Keyed B*T_out for both, a guidance-batch
        # conv3d (SANA-Video's patch embed, B=2) formed a key the census never derived (W1+Apple gate, 2026-10-22).
        batches = [T_out if st == 1 else B * T_out]
        if chunked:
            from nbxtensor.dtype.nbx_dtype import dtype_size
            _need, frame = _ts.conv3d_need(x_shape, w_shape, (st, sh, sw), (pt, ph, pw), (dt, dh, dw), dtype_size(x),
                                           dtype_size(conv_out_dtype(x, compute, graph, contract_half)))
            batches = [B * n for n in _ts.conv3d_chunk_lengths(T_out, frame)]
        return list(dict.fromkeys(
            launch for batch in batches
            for launch in conv2d_launches(batch, Cin, H, W, Cout, kh, kw, sh, sw, ph, pw, dh, dw, groups, x, w, compute,
                                          band_bytes, depthwise_enabled, graph=graph, contract_half=contract_half)))
    N, C, H, W = x_shape
    Co, Cg, kh, kw = w_shape
    sh, sw = _n(stride, 2)
    ph, pw = _n(padding, 2)
    dh, dw = _n(dilation, 2)
    return conv2d_launches(N, C, H, W, Co, kh, kw, sh, sw, ph, pw, dh, dw, groups, x, w, compute,
                           band_bytes, depthwise_enabled, graph=graph, contract_half=contract_half)


# ---------------------------------------------------------------------------------------------
# The causal convolution over the sequence with its state: `conv_wrappers.causal_conv1d_wrapper`.
# ---------------------------------------------------------------------------------------------

def causal_conv1d_launches(x_shape, w_shape, x: DType, w: DType, compute: Optional[DType],
                           band_bytes: int, depthwise_enabled: bool = True, graph: Optional[DType] = None,
                           contract_half: bool = False) -> List[Launch]:
    """`causal_conv1d_wrapper` on an input [B, C, L] and a depthwise weight of K taps: the state
    (or K-1 zero columns) joined before the input (a copy, no autotuned key), then ONE depthwise
    conv1d without padding over [B, C, K-1+L] (`conv_launches`'s keys). Whether a state is given
    changes no launch; the refusals are the wrapper's (`ops._causal_conv1d.causal_conv1d_contract`). The store is the
    caller's (`graph`, `contract_half`: `conv_out_dtype`)."""
    B, C, L, K = causal_conv1d_contract(x_shape, x, w_shape)
    return conv_launches((B, C, K - 1 + L), (C, 1, K), 1, 0, 1, False, C, x, w, compute, band_bytes,
                         depthwise_enabled, contract_half=contract_half, graph=graph)


#: The longest row the single-program softmax holds (a row's padded length in registers); a longer one runs the looped
#: kernel (`softmax_forward_looped_kernel`, one tile at a time, keyed as the single-program one). Moved here from the
#: wrapper so the wrapper and the census read ONE value.
SOFTMAX_FUSED_MAX_FEAT = 16384

#: The longest row the layer norm and the RMS norm hold in registers, padded to a power of two; a longer one is walked
#: in chunks by the group norm's kernels, a single group whose channels are the row (`norm_wrappers`).
ROW_NORM_MAX_FEAT = 32768


def softmax_feat_bucket(feat: int) -> int:
    """The row length's class in a softmax key: the padded row the program holds (`BLOCK_SIZE_FEAT`, the next power of
    two) - every config's tile, its register budget and its candidates' pruning are those of the padded row, so one
    certified entry serves every length that pads to it (keyed by the exact length, a decoder's KV positions made one
    key per position: 11 504 keys on 16 GB, 2026-10-20)."""
    return 1 << max(0, int(feat) - 1).bit_length()


def softmax_launches(rows: int, feat: int, log: bool, x: DType, out: DType) -> List[Launch]:
    """`softmax` / `log_softmax` over a row of `feat` (rows = every other element): the single-program kernel's key -
    the rows' bucket (`bucket_of(SOFTMAX_ROWS)`), the padded row length (`softmax_feat_bucket`), the log flag, the input's and the output's dtype;
    a row longer than the single program holds (`SOFTMAX_FUSED_MAX_FEAT`) the looped kernel's, keyed alike (workstream
    1: rows per program and warps certified per key; chantier 1: the looped kernel's tile and warps)."""
    if rows < 1:
        return []
    kernel = SOFTMAX_LOOPED if feat > SOFTMAX_FUSED_MAX_FEAT else SOFTMAX
    return [(kernel, (bucket_of(SOFTMAX_ROWS, rows), softmax_feat_bucket(feat), bool(log), key_dtype_name(x), key_dtype_name(out)))]


def layer_norm_launches(rows: int, feat: int, has_weight: bool, has_bias: bool, x: DType,
                        w: Optional[DType], b: Optional[DType], out: DType) -> List[Launch]:
    """`wrappers.native_layer_norm` over rows of `feat` (the normalized extent; every other element a row): the key -
    the rows' bucket (`bucket_of(LAYER_NORM_ROWS)`), the padded row (`softmax_feat_bucket`: the program holds the next power of
    two, one certified entry per padding), the weight and bias flags, the statistics always saved - then the dtype tags of its tensor arguments in order: input,
    weight (the input standing in when there is none), bias (likewise), mean and inverse deviation (fp32), output."""
    if rows < 1 or feat < 1:
        return []
    if feat > ROW_NORM_MAX_FEAT:                       # one group whose channels are the row, walked in chunks
        return group_norm_launches(rows, feat, 1, 1, has_weight, has_bias, x, w, b)
    bias = bool(has_bias)
    wt = w if has_weight else x
    bt = b if bias else x
    return [(LAYER_NORM, (bucket_of(LAYER_NORM_ROWS, rows), softmax_feat_bucket(feat), bool(has_weight), bias, True,
                          key_dtype_name(x), key_dtype_name(wt), key_dtype_name(bt), key_dtype_name(F32), key_dtype_name(F32), key_dtype_name(out)))]


def rms_norm_launches(rows: int, feat: int, has_weight: bool, x: DType, w: Optional[DType],
                      out: DType) -> List[Launch]:
    """`wrappers.rms_norm` over rows of `feat` (the last dim): the key - the rows' bucket, the padded row, the weight
    flag, the protected fp16 store (`nbx_tensor._saturating_cast` from fp32, the kernel's accumulator, to the output's
    dtype) - then the dtype tags of input, weight (the input standing in when there is none), output. A row past
    `ROW_NORM_MAX_FEAT` is summed in chunks by a kernel of fixed tile, then normalized element by element: its keys are
    the element-wise classes of one value per row, of the whole tensor and, for a weight that is not fp32, of its cast."""
    if rows < 1 or feat < 1:
        return []
    if feat > ROW_NORM_MAX_FEAT:
        counts = [rows, rows * feat] + ([feat] if has_weight and w != F32 else [])
        return list(dict.fromkeys(key for n in counts for key in elementwise_launches(n)))
    from nbxtensor.tensor import _saturating_cast
    return [(RMS_NORM, (bucket_of(RMS_NORM_ROWS, rows), softmax_feat_bucket(feat), bool(has_weight),
                        bool(_saturating_cast(F32, out)), key_dtype_name(x), key_dtype_name(w if has_weight else x), key_dtype_name(out)))]


def residual_rms_norm_launches(rows: int, feat: int, has_weight: bool, x: DType, residual: DType,
                               w: Optional[DType], out: DType) -> List[Launch]:
    """`fused_ops.fused_residual_rms_norm` over rows of `feat` (the last dim): `rms_norm(x + residual)` and the sum in
    one kernel. Its key - the rows' bucket, the padded row, the weight flag, the protected fp16 store (from fp32, the
    kernel's accumulator, to the output's dtype) - then the dtype tags of its tensor arguments in order: input,
    residual, weight (the input standing in when there is none), output, the sum (stored at the residual's dtype)."""
    if rows < 1 or feat < 1:
        return []
    from nbxtensor.tensor import _saturating_cast
    return [(RESIDUAL_RMS_NORM, (bucket_of(RMS_NORM_ROWS, rows), softmax_feat_bucket(feat), bool(has_weight),
                                 bool(_saturating_cast(F32, out)), key_dtype_name(x), key_dtype_name(residual),
                                 key_dtype_name(w if has_weight else x), key_dtype_name(out),
                                 key_dtype_name(residual)))]


def elementwise_launches(n_elements: int) -> List[Launch]:
    """One element-wise launch of `n_elements` (`ops/elementwise_launch.ew_meta`: the fused SwiGLU, GeGLU and adaLN
    modulation, every kernel that takes its tile from its count's class): its class's key, the shared copy's - the
    class's top (`autotune.buckets.elements`) and its two fp32 operands."""
    return [(ELEMENTWISE, (bucket_of("elements", max(1, int(n_elements))), key_dtype_name(F32), key_dtype_name(F32)))]


def elementwise_classes(largest: int) -> List[Launch]:
    """Every element-wise class (`ops/elementwise_launch.ew_bucket`: the profile's `elements` ladder, else its
    `default`) a component can launch: each class whose floor is at most `largest`, the most elements any tensor of
    the component holds - an element-wise launch writes or reads at most one tensor's elements (an op's output, a
    copy, a cast, a weight converted at load). Keyed as the shared copy is (`ew_launch_kernel`: the class's top and
    its two fp32 operands)."""
    from nbxtensor.ops.autotune_bucket import class_tops
    return [(ELEMENTWISE, (top, "fp32", "fp32")) for top in class_tops("elements", largest)]


def group_norm_launches(N: int, C: int, HxW: int, groups: int, has_weight: bool, has_bias: bool, x: DType,
                        w: Optional[DType], b: Optional[DType]) -> List[Launch]:
    """`wrappers.group_norm_wrapper` (one program per batch x group, the group's channel x spatial extent walked in
    chunks): the key - the programs' bucket (`bucket_of("M")`), the group's padded extent (`softmax_feat_bucket`),
    the weight and bias flags - then the dtype tags of its tensor arguments in order: input, output (the input's),
    weight and bias (the input standing in for an absent one), mean and inverse deviation (fp32)."""
    if N < 1 or C < 1 or HxW < 1 or groups < 1:
        return []
    hidden = (C // groups) * HxW
    return [(GROUP_NORM, (bucket_of("M", N * groups), softmax_feat_bucket(hidden), bool(has_weight), bool(has_bias),
                          key_dtype_name(x), key_dtype_name(x), key_dtype_name(w if has_weight else x), key_dtype_name(b if has_bias else x),
                          key_dtype_name(F32), key_dtype_name(F32)))]


def row_reduce_launches(kind: str, rows: int, feat: int, x: DType) -> List[Launch]:
    """`wrappers.mean_wrapper` / `sum_wrapper` / `amax_wrapper` over rows of `feat` (the reduced elements: one dim, a
    list flattened by `_reduce_over_dims`, or all of them; every other element a row): the key - the rows' bucket
    (`bucket_of(REDUCE_ROWS)`), the padded row (`softmax_feat_bucket`) - then the input's dtype tag (after the `dtype` keyword's
    cast) and the output's: the accumulator for mean and sum (fp64 for fp64, int64 for a sum of whole numbers, else fp32,
    cast after), the input's for amax."""
    if rows < 1 or feat < 1:
        return []
    whole = kind == "sum" and x not in (DType.float16, DType.bfloat16, DType.float32, DType.float64)
    out = x if kind == "amax" or x == DType.float64 else DType.int64 if whole else F32
    return [(ROW_REDUCE[kind], (bucket_of(REDUCE_ROWS, rows), softmax_feat_bucket(feat), key_dtype_name(x), key_dtype_name(out)))]


def fused_moe_launches(tokens: int, top_k: int, experts: int, hidden: int, inter: int, w: DType) -> List[Launch]:
    """A fused MoE layer's three grouped GEMMs (`moe_wrappers.invoke_fused_moe`, `ops.moe_fused`'s grouped passes and
    their multi-card and expert-store forms): gate and up [hidden -> inter], down [inter -> hidden] with the routing weight
    and no top-k division. Every float operand is in the experts' dtype `w` (the layer casts the hidden states and the
    scores to it), the routing tables int64. The key's length class is the valid (token, expert) pairs' bucket,
    `tokens * top_k` - the same for every launch of the layer, whatever the routing (the padded extent is not keyed) -
    and `experts` the pointer table's size (the layer's experts)."""
    if tokens < 1:
        return []
    nv = bucket_of("M", int(tokens) * int(top_k))
    t, i64 = key_dtype_name(w), key_dtype_name(DType.int64)
    dts = (t, i64, t, t, i64, i64, i64)        # a, expert_ptrs, c, topk_weights, sorted ids, expert ids, padded count
    return [(FUSED_MOE, (int(inter), int(hidden), nv, int(experts), False, True) + dts),
            (FUSED_MOE, (int(hidden), int(inter), nv, int(experts), True, False) + dts)]


def moe_align_classes(experts: int, pairs: int) -> Tuple[int, int]:
    """The MoE alignment's padded expert count (a power of two, at least 16) and its key's length class: the layer's
    (token, expert) pairs in the profile's `elements` ladder - the alignment is integer bookkeeping over a few
    thousand ids, launch-dominated as an element-wise launch is (the ladder's own measurement: at or under 65 536
    elements the launch dominates whatever the tile), so its classes are those few, certified at their floor
    (`autotune_bucket.class_floor`); the GEMM's row ladder made ~300 classes of it a memory class."""
    from triton import next_power_of_2
    return max(next_power_of_2(int(experts)), 16), bucket_of("elements", int(pairs))


def moe_align_launches(tokens: int, top_k: int, experts: int, w: DType) -> List[Launch]:
    """The four alignment launches of a fused MoE layer (`moe_wrappers.moe_align_block_size`: the chunks' counts, their
    scan, the sentinel fill, the scatter), every buffer int64: at the FMA kernel's block (`moe_wrappers._MOE_BM`) and,
    on a matrix unit that takes the experts' dtype, at every unit tile's rows (`fused_moe_unit_tiles` - the layer
    aligns again at the tile its certificate chose, one of these). The count and the scatter name no block."""
    if tokens < 1:
        return []
    from nbxtensor._impl.ops.moe_wrappers import _MOE_BM
    from nbxtensor._impl.ops.matrix_units import matrix_unit
    be, nb = moe_align_classes(experts, int(tokens) * int(top_k))
    e, i64 = int(experts), key_dtype_name(DType.int64)
    blocks = [_MOE_BM]
    if w == F16:
        blocks += sorted({int(r["block_m"]) for r in ((matrix_unit() or {}).get("mm") or [])} - {_MOE_BM})
    out: List[Launch] = [(MOE_ALIGN[0], (be, e, nb, i64, i64))]
    for bs in blocks:
        out += [(MOE_ALIGN[1], (bs, be, e, nb) + (i64,) * 5),
                (MOE_ALIGN[2], (bs, be, e, nb) + (i64,) * 4)]
    return out + [(MOE_ALIGN[3], (e, nb) + (i64,) * 4)]


def moe_decode_vec_half_launches(top_k: int, hidden: int, inter: int, w: DType) -> List[Launch]:
    """A one-token MoE layer on half-precision experts held on one card (`moe_wrappers.moe_decode_vec_half_pass`): the
    gateup with SwiGLU [hidden -> inter], the down projection's router-weighted partials [inter -> hidden], their
    fixed-order sum. The routed expert ids int64, the tables int64, the partials fp32; the activation and the router
    weights in the experts' dtype `w`."""
    if w not in (DType.float16, DType.bfloat16):
        return []
    t, i64, f32 = key_dtype_name(w), key_dtype_name(DType.int64), key_dtype_name(F32)
    bf = w == DType.bfloat16
    return [(MOE_GATEUP_HALF, (int(hidden), int(inter), int(top_k), bf, t, i64, i64, i64, f32)),
            (MOE_DOWN_HALF, (int(inter), int(hidden), int(top_k), bf, f32, i64, t, i64, f32)),
            (MOE_PART_REDUCE, (int(hidden), int(top_k), f32, f32))]


def decode_reduce_launch(splits: int, Dv: int, out: DType) -> Launch:
    """`attention_wrappers.decode_reduce`'s launch, the fixed-order combine after both split decodes: keyed by the
    splits, one row per program (GROUPS 1) and the value head dim; the partials fp32, the output in `out`."""
    f32 = key_dtype_name(F32)
    return (DECODE_REDUCE, (int(splits), 1, int(Dv), f32, f32, f32, key_dtype_name(out)))


def decode_vec_launches(H: int, Hk: int, Tk: int, D: int, Dv: int, q: DType, k: DType, v: DType,
                        bias: Optional[DType], q_round: Optional[DType] = None) -> List[Launch]:
    """`attention_wrappers._decode_attn_vec`'s split launch: one query row per program, keyed by the keys' bucket, the
    head dims, the GQA group and the bias; Q as it arrives (the kernel rounds it to `q_round`, the cache's dtype, on
    load), the partials fp32; then the shared reduce over its splits (`decode_vec_splits`), written in `q_round`, else
    in Q's dtype."""
    from nbxtensor._impl.ops.decode_attn_vec import decode_vec_splits
    f32 = key_dtype_name(F32)
    bias_dt = q if bias is None else _attention_bias_dtype(bias, q_round if q_round is not None else q)
    return [(DECODE_VEC, (bucket_of("N", Tk), int(D), int(Dv), int(H) // max(1, int(Hk)), bias is not None,
                          key_dtype_name(q), key_dtype_name(k), key_dtype_name(v), key_dtype_name(bias_dt), f32, f32, f32)),
            decode_reduce_launch(decode_vec_splits(Tk), Dv, q_round if q_round is not None else q)]


def paged_decode_launches(H: int, Hk: int, Tk: int, D: int, Dv: int, q: DType, kv: DType,
                          page_tokens: int) -> List[Launch]:
    """`attention_wrappers.paged_decode_attention`'s split launch (a decode step through the paged KV cache, the Triton
    engine's every cached decode): keyed by the class (`bucket_of(SPLITS)`) of the splits the longest sequence
    makes (`paged_decode_splits`, the replayed decode's bucket), the page, the head dims and the GQA group;
    Q as it arrives (rounded to the cache's dtype on load), the pools in the cache's, the tables int32, the partials
    fp32; then the shared reduce over those splits, written in the cache's dtype (the cache's decode rounds Q to it,
    `kv_cache.intercept`)."""
    f32, i32, c = key_dtype_name(F32), key_dtype_name(DType.int32), key_dtype_name(kv)
    from nbxtensor._impl.ops.paged_decode_attn import paged_decode_splits
    return [(PAGED_DECODE, (bucket_of(SPLITS, paged_decode_splits(Tk)), int(page_tokens), int(D), int(Dv), int(H) // max(1, int(Hk)),
                            key_dtype_name(q), c, c, i32, i32, f32, f32, f32)),
            decode_reduce_launch(paged_decode_splits(Tk), Dv, kv)]

