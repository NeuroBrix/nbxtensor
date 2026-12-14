# Rewritten by NeuroBrix (Copyright NeuroBrix, Apache-2.0); derived from FlagGems (Apache-2.0), original notice kept
# Change: rewritten as a pure Triton kernel with no PyTorch import, its launch configurations certified through nbxtensor's own autotune.
# Original notice: the provenance statement in the docstring below, unchanged, and THIRD_PARTY_NOTICES.md.
"""Vector (SIMT) fp16 GEMV - the decode projection kernel, no tl.dot.

Second member of the SIMT decode family (after ops/decode_attn_vec.py,
adopted 2026-08-23). The FlagGems-ported `mv_kernel` runs the row's
193 per-token projections at ~280 GB/s effective (7.1 ms/token, 36 us
per call measured as IN-GRAPH kernel time - launch overhead already
excluded by the captured stream replay, so the cost is kernel structure):
its (BLOCK_N=64, BLOCK_M=256) fp32 accumulator tile is 64 KB of
registers per CTA (spill class), and its N/64 grid puts 32 programs on
80 SMs at N=2048.

The 2026-08-24 web research (R16) says the structure for OUR layout -
weights pre-transposed to row-major [N, K], K contiguous per output
row - is llama.cpp's `mmvf.cu` shape: a program owns a small group of
output rows, its threads stride K with wide vectorized loads, fp32
scalar accumulators, fixed-order reduction (llama.cpp: warp shuffle +
smem, deterministic, no atomics; grid = rows). GemLite's Triton GEMV
splits K across programs and reduces with `tl.atomic_add` - refused
here: run-to-run fp ordering nondeterminism, the exact class the
replay verify and the drift gate forbid. TRT-LLM's cudaCoreGemm keeps
all of K inside one block for the same reason.

Triton translation: acc is (BLOCK_N,) - reduced PER K-CHUNK
(`tl.sum(a_tile * b_chunk[None, :], 1)`), 256x less register state
than the (BLOCK_N, BLOCK_K) end-reduced tile; BLOCK_N small (8-16
rows) so the N-grid alone fills the 80 SMs (N=2048 -> 128-256
programs); `tl.multiple_of`/`tl.max_contiguous` hints on the
K-contiguous weight offsets so ptxas emits 128-bit loads (llama.cpp
PR #9816: vectorizing exactly these loads was worth 1.27x on HBM
parts); num_stages=1 (no async-copy engine on sm_70).

Deterministic by construction: one program per output-row group, all
of K reduced inside it in fixed chunk order, no atomics.
"""

import triton
import nbxtensor._impl.ops._launch_seam  # noqa: F401  this module's launches go through nbxtensor's launcher
import triton.language as tl

from nbxtensor._impl.ops._configs import nbx_autotune, gemv_vec_configs, prune_gemv_vec
from nbxtensor._impl.ops.fixed_order import row_dot_fixed_order
from nbxtensor._impl.kernel_identity import kernel_identity


# rows per program, K chunk, warps, stages: the certified configuration of the key (workstream 1, small-M GEMM), the
# key the derived census forms (`launch_keys.mv_launches`)
@nbx_autotune(configs=gemv_vec_configs(), key=['N_BUCKET', 'K_BUCKET'],
              prune_configs_by={'early_config_prune': prune_gemv_vec}, cache_results=True)
@kernel_identity("gemv_vec")
@triton.jit
def gemv_vec_kernel(
    A_ptr,          # [N, K] weights, row-major (pre-transposed), fp16
    B_ptr,          # [K] activation (fp32 on Volta via the AMP upcast)
    C_ptr,          # [N] out
    N, K, N_BUCKET, K_BUCKET,
    stride_an, stride_am,
    stride_bm,
    stride_cn,
    BLOCK_N: tl.constexpr,   # output rows per program (small: 8-16)
    BLOCK_K: tl.constexpr,   # K-chunk width (wide: 128-512): the K loaded per iteration, NOT the order K is summed in
    K_SUB: tl.constexpr = 128,   # the fixed sub-chunk K is summed by, whatever BLOCK_K: the smallest BLOCK_K candidate
):
    # A chunk narrower than K_SUB, or not a whole number of sub-chunks, would run fewer sub-chunks than it loads
    # (none at all below K_SUB) and store a partial sum without a word: refused when the candidate is compiled.
    tl.static_assert(BLOCK_K >= K_SUB, "gemv_vec: BLOCK_K must be at least K_SUB")
    tl.static_assert(BLOCK_K % K_SUB == 0, "gemv_vec: BLOCK_K must be a whole multiple of K_SUB")
    pid = tl.program_id(0).to(tl.int64)
    offs_n = pid * BLOCK_N + tl.arange(0, BLOCK_N)
    mask_n = offs_n < N

    acc = tl.zeros((BLOCK_N,), dtype=tl.float32)
    offs_s = tl.arange(0, K_SUB)
    # The weight rows are K-contiguous (stride_am == 1 on the
    # pre-transposed layout): tell the compiler so the loads vectorize
    # to 128-bit transactions.
    offs_s = tl.max_contiguous(tl.multiple_of(offs_s, K_SUB), K_SUB)

    # ONE summation order whatever the setting: K in sub-chunks of K_SUB, in K order, each summed pairwise
    # (`ops.fixed_order`) and added to the running sum. BLOCK_K only sets how many sub-chunks one iteration loads;
    # a sub-chunk past K adds an exact zero. (Summed as BLOCK_K-wide chunks, the chunk width chosen per memory class
    # by the certified directory gave a 32 GB and a 16 GB V100 different bits, and a served conversation's fifth
    # answer, 2026-11-18.)
    for k0 in range(0, K, BLOCK_K):
        for j in tl.static_range(BLOCK_K // K_SUB):
            offs_k = k0 + j * K_SUB + offs_s
            mask_k = offs_k < K
            a = tl.load(A_ptr + offs_n[:, None] * stride_an + offs_k[None, :] * stride_am,
                        mask=mask_n[:, None] & mask_k[None, :], other=0.0).to(tl.float32)
            b = tl.load(B_ptr + offs_k * stride_bm, mask=mask_k, other=0.0).to(tl.float32)
            acc += row_dot_fixed_order(a, tl.broadcast_to(b[None, :], (BLOCK_N, K_SUB)), BLOCK_N, K_SUB)

    tl.store(C_ptr + offs_n * stride_cn, acc, mask=mask_n)


@kernel_identity("gemv_vec.row_term")
@triton.jit
def _row_term(a, B_ptr, row, stride_bm, offs_k, mask_k, BLOCK_N: tl.constexpr, K_SUB: tl.constexpr):
    """One activation row's contribution of one K sub-chunk to the output rows of the weight tile `a`: the fixed-order
    pairwise sum `gemv_vec_kernel` forms (the same expression, whatever the row)."""
    b = tl.load(B_ptr + row * stride_bm + offs_k, mask=mask_k, other=0.0).to(tl.float32)
    return row_dot_fixed_order(a, tl.broadcast_to(b[None, :], (BLOCK_N, K_SUB)), BLOCK_N, K_SUB)


@kernel_identity("gemv_rows")
@triton.jit
def gemv_rows_kernel(
    A_ptr,          # [N, K] weights, row-major (pre-transposed)
    B_ptr,          # [ROWS, K] activations, K-contiguous
    C_ptr,          # [ROWS, N] out
    N, K,
    stride_an, stride_am,
    stride_bm,
    stride_cm, stride_cn,
    ROWS: tl.constexpr,      # activation rows, 2..8: each weight tile is read ONCE and used by all of them
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    K_SUB: tl.constexpr = 128,
):
    """`ROWS` GEMVs in one launch, bit-for-bit what `ROWS` launches of `gemv_vec_kernel` give: the same K sub-chunks in
    the same order, each summed by the same pairwise tree and added to its own running sum, so the weight is read from
    memory once instead of `ROWS` times (the decode projection is bound by that read). The rows' sums are separate
    scalars-per-output (`acc0` .. `acc7`), never one tile masked by row, so an add is exactly the one of its GEMV."""
    tl.static_assert(BLOCK_K >= K_SUB, "gemv_rows: BLOCK_K must be at least K_SUB")
    tl.static_assert(BLOCK_K % K_SUB == 0, "gemv_rows: BLOCK_K must be a whole multiple of K_SUB")
    tl.static_assert((ROWS >= 2) & (ROWS <= 8), "gemv_rows: 2 to 8 rows")
    pid = tl.program_id(0).to(tl.int64)
    offs_n = pid * BLOCK_N + tl.arange(0, BLOCK_N)
    mask_n = offs_n < N
    offs_s = tl.max_contiguous(tl.multiple_of(tl.arange(0, K_SUB), K_SUB), K_SUB)
    acc0 = tl.zeros((BLOCK_N,), dtype=tl.float32)
    acc1 = tl.zeros((BLOCK_N,), dtype=tl.float32)
    acc2 = tl.zeros((BLOCK_N,), dtype=tl.float32)
    acc3 = tl.zeros((BLOCK_N,), dtype=tl.float32)
    acc4 = tl.zeros((BLOCK_N,), dtype=tl.float32)
    acc5 = tl.zeros((BLOCK_N,), dtype=tl.float32)
    acc6 = tl.zeros((BLOCK_N,), dtype=tl.float32)
    acc7 = tl.zeros((BLOCK_N,), dtype=tl.float32)
    for k0 in range(0, K, BLOCK_K):
        for j in tl.static_range(BLOCK_K // K_SUB):
            offs_k = k0 + j * K_SUB + offs_s
            mask_k = offs_k < K
            a = tl.load(A_ptr + offs_n[:, None] * stride_an + offs_k[None, :] * stride_am,
                        mask=mask_n[:, None] & mask_k[None, :], other=0.0).to(tl.float32)
            acc0 += _row_term(a, B_ptr, 0, stride_bm, offs_k, mask_k, BLOCK_N, K_SUB)
            acc1 += _row_term(a, B_ptr, 1, stride_bm, offs_k, mask_k, BLOCK_N, K_SUB)
            if ROWS > 2:
                acc2 += _row_term(a, B_ptr, 2, stride_bm, offs_k, mask_k, BLOCK_N, K_SUB)
            if ROWS > 3:
                acc3 += _row_term(a, B_ptr, 3, stride_bm, offs_k, mask_k, BLOCK_N, K_SUB)
            if ROWS > 4:
                acc4 += _row_term(a, B_ptr, 4, stride_bm, offs_k, mask_k, BLOCK_N, K_SUB)
            if ROWS > 5:
                acc5 += _row_term(a, B_ptr, 5, stride_bm, offs_k, mask_k, BLOCK_N, K_SUB)
            if ROWS > 6:
                acc6 += _row_term(a, B_ptr, 6, stride_bm, offs_k, mask_k, BLOCK_N, K_SUB)
            if ROWS > 7:
                acc7 += _row_term(a, B_ptr, 7, stride_bm, offs_k, mask_k, BLOCK_N, K_SUB)

    tl.store(C_ptr + offs_n * stride_cn, acc0, mask=mask_n)
    tl.store(C_ptr + stride_cm + offs_n * stride_cn, acc1, mask=mask_n)
    if ROWS > 2:
        tl.store(C_ptr + 2 * stride_cm + offs_n * stride_cn, acc2, mask=mask_n)
    if ROWS > 3:
        tl.store(C_ptr + 3 * stride_cm + offs_n * stride_cn, acc3, mask=mask_n)
    if ROWS > 4:
        tl.store(C_ptr + 4 * stride_cm + offs_n * stride_cn, acc4, mask=mask_n)
    if ROWS > 5:
        tl.store(C_ptr + 5 * stride_cm + offs_n * stride_cn, acc5, mask=mask_n)
    if ROWS > 6:
        tl.store(C_ptr + 6 * stride_cm + offs_n * stride_cn, acc6, mask=mask_n)
    if ROWS > 7:
        tl.store(C_ptr + 7 * stride_cm + offs_n * stride_cn, acc7, mask=mask_n)
