# Rewritten by NeuroBrix (Copyright NeuroBrix, Apache-2.0); derived from FlagGems (Apache-2.0), original notice kept
# Change: rewritten as a pure Triton kernel with no PyTorch import.
# Original notice: the provenance statement in the docstring below, unchanged, and THIRD_PARTY_NOTICES.md.
"""Top-K - pure @triton.jit kernels. Extracted from FlagGems.

Two-stage iterative-selection approach (no bitonic sort):
  topk_stage1_kernel: per-chunk top-k selection via iterative reduction
  topk_stage2_kernel: hierarchical chunk merge via iterative reduction carrying int64 indices

Supporting JIT combiners:
  _topk_combine_desc / _topk_combine_asc: stage-1 (value, local_idx) combiners
  _topk_combine_with_idx_desc / _topk_combine_with_idx_asc: stage-2 (value, local_idx, global_idx) combiners
"""

import triton
import nbxtensor._impl.ops._launch_seam  # noqa: F401  this module's launches go through nbxtensor's launcher
import triton.language as tl
from nbxtensor._impl.kernel_identity import kernel_identity


# --- Selection combiners (available i >= 0 beats -1; NaN matches torch.topk) ---


@kernel_identity("topk.combine_desc")
@triton.jit
def _topk_combine_desc(v1, i1, v2, i2):
    """Max combiner: available (i >= 0) beats unavailable, NaN > +inf > finite > -inf, ties to smaller index."""
    a1 = i1 >= 0
    a2 = i2 >= 0
    nan1 = v1 != v1
    nan2 = v2 != v2
    both_nan = nan1 & nan2
    gt = (nan1 & (~nan2)) | ((~nan2) & (v1 > v2)) | ((both_nan | (v1 == v2)) & (i1 < i2))
    take1 = (a1 & (~a2)) | (a1 & a2 & gt)
    return tl.where(take1, v1, v2), tl.where(take1, i1, i2)


@kernel_identity("topk.combine_asc")
@triton.jit
def _topk_combine_asc(v1, i1, v2, i2):
    """Min combiner: available (i >= 0) beats unavailable, -inf < finite < +inf < NaN, ties to smaller index."""
    a1 = i1 >= 0
    a2 = i2 >= 0
    nan1 = v1 != v1
    nan2 = v2 != v2
    both_nan = nan1 & nan2
    lt = ((~nan1) & nan2) | ((~nan1) & (v1 < v2)) | ((both_nan | (v1 == v2)) & (i1 < i2))
    take1 = (a1 & (~a2)) | (a1 & a2 & lt)
    return tl.where(take1, v1, v2), tl.where(take1, i1, i2)


@kernel_identity("topk.combine_with_idx_desc")
@triton.jit
def _topk_combine_with_idx_desc(v1, i1, g1, v2, i2, g2):
    """Max combiner carrying global int64 indices for stage-2 merge; ties break to smaller global index."""
    a1 = i1 >= 0
    a2 = i2 >= 0
    nan1 = v1 != v1
    nan2 = v2 != v2
    both_nan = nan1 & nan2
    gt = (nan1 & (~nan2)) | ((~nan2) & (v1 > v2)) | ((both_nan | (v1 == v2)) & (g1 < g2))
    take1 = (a1 & (~a2)) | (a1 & a2 & gt)
    return tl.where(take1, v1, v2), tl.where(take1, i1, i2), tl.where(take1, g1, g2)


@kernel_identity("topk.combine_with_idx_asc")
@triton.jit
def _topk_combine_with_idx_asc(v1, i1, g1, v2, i2, g2):
    """Min combiner carrying global int64 indices for stage-2 merge; ties break to smaller global index."""
    a1 = i1 >= 0
    a2 = i2 >= 0
    nan1 = v1 != v1
    nan2 = v2 != v2
    both_nan = nan1 & nan2
    lt = ((~nan1) & nan2) | ((~nan1) & (v1 < v2)) | ((both_nan | (v1 == v2)) & (g1 < g2))
    take1 = (a1 & (~a2)) | (a1 & a2 & lt)
    return tl.where(take1, v1, v2), tl.where(take1, i1, i2), tl.where(take1, g1, g2)


# --- Stage 1: per-chunk top-k ---


@kernel_identity("topk.stage1")
@triton.jit(do_not_specialize=["k", "N"])
def topk_stage1_kernel(
    y_ptr,
    index_ptr,
    x_ptr,
    k,
    N,
    CHUNK_SIZE: tl.constexpr,
    DESCENDING: tl.constexpr,
):
    cur_batch = tl.program_id(0).to(tl.int64)
    cur_chunk_idx = tl.program_id(1).to(tl.int64)
    chunk_num = tl.num_programs(1).to(tl.int64)

    y_ptr += cur_batch * chunk_num * k + cur_chunk_idx * k
    index_ptr += cur_batch * chunk_num * k + cur_chunk_idx * k

    chunk_offset = cur_chunk_idx * CHUNK_SIZE
    x_ptr += cur_batch * N + chunk_offset

    cols = tl.arange(0, CHUNK_SIZE)
    mask = (chunk_offset + cols) < N

    x_val = tl.load(x_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    active = tl.where(mask, cols, -1)
    neg_one = tl.full((), -1, tl.int64)

    for k_idx in range(k):
        if DESCENDING:
            val, sel = tl.reduce((x_val, active), axis=0, combine_fn=_topk_combine_desc)
        else:
            val, sel = tl.reduce((x_val, active), axis=0, combine_fn=_topk_combine_asc)

        tl.store(y_ptr + k_idx, val)
        out_idx = tl.where(sel >= 0, sel.to(tl.int64) + chunk_offset, neg_one)
        tl.store(index_ptr + k_idx, out_idx)
        active = tl.where(cols == sel, -1, active)


# --- Stage 2: hierarchical merge via iterative selection ---


@kernel_identity("topk.stage2")
@triton.jit(do_not_specialize=["k", "N"])
def topk_stage2_kernel(
    y_ptr,
    index_ptr,
    chunk_x,
    chunk_index,
    k,
    N,
    BLOCK_SIZE: tl.constexpr,
    DESCENDING: tl.constexpr,
):
    cur_batch = tl.program_id(0).to(tl.int64)
    cur_chunk_idx = tl.program_id(1).to(tl.int64)
    chunk_num = tl.num_programs(1).to(tl.int64)

    chunk_offset = cur_chunk_idx * BLOCK_SIZE
    chunk_x += cur_batch * N + chunk_offset
    chunk_index += cur_batch * N + chunk_offset
    y_ptr += cur_batch * chunk_num * k + cur_chunk_idx * k
    index_ptr += cur_batch * chunk_num * k + cur_chunk_idx * k

    cols = tl.arange(0, BLOCK_SIZE)
    mask = (chunk_offset + cols) < N

    x_val = tl.load(chunk_x + cols, mask=mask, other=0.0).to(tl.float32)
    global_idx = tl.load(chunk_index + cols, mask=mask, other=-1).to(tl.int64)
    active = tl.where(mask & (global_idx >= 0), cols, -1)
    neg_one = tl.full((), -1, tl.int64)

    for k_idx in range(k):
        if DESCENDING:
            val, sel, gsel = tl.reduce(
                (x_val, active, global_idx), axis=0, combine_fn=_topk_combine_with_idx_desc
            )
        else:
            val, sel, gsel = tl.reduce(
                (x_val, active, global_idx), axis=0, combine_fn=_topk_combine_with_idx_asc
            )

        tl.store(y_ptr + k_idx, val)
        tl.store(index_ptr + k_idx, tl.where(sel >= 0, gsel, neg_one))
        active = tl.where(cols == sel, -1, active)
