# Rewritten by NeuroBrix (Copyright NeuroBrix, Apache-2.0); derived from FlagGems (Apache-2.0), original notice kept
# Change: rewritten as a pure Triton kernel with no PyTorch import.
# Original notice: the provenance statement in the docstring below, unchanged, and THIRD_PARTY_NOTICES.md.
"""Max reduction - pure @triton.jit kernels.

Global two-pass max and dim-specific max (returns value + index).
Extracted from FlagGems (Apache-2.0).

Note: FlagGems uses `get_dtype_min` from utils.limits. We inline the
sentinel via float('-inf') which Triton handles for all float dtypes.
For the dim kernel, bf16 accumulation is promoted to fp32.
"""

import triton
import nbxtensor._impl.ops._launch_seam  # noqa: F401  this module's launches go through nbxtensor's launcher
import triton.language as tl
from nbxtensor._impl.kernel_identity import kernel_identity


# ---------------------------------------------------------------------------
# Global reduction: two-pass max
# ---------------------------------------------------------------------------

@kernel_identity("max_reduce.mid")
@triton.jit
def max_kernel_mid(
    inp,
    mid,
    M,
    BLOCK_SIZE: tl.constexpr,
):
    """Pass 1: compute block-local max."""
    pid = tl.program_id(0).to(tl.int64)
    offset = pid.to(tl.int64) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)   # 64-bit from the program id: the product itself wraps past 2^31 elements (register 58)
    inp_ptrs = inp + offset
    mask = offset < M
    dtype = inp.type.element_ty
    neg_inf = -(1 << 63) if dtype is tl.int64 else (-(1 << 31) if dtype is tl.int32 else (-(1 << 15) if dtype is tl.int16 else (-128 if dtype is tl.int8 else (0 if dtype is tl.uint8 else (0 if dtype is tl.int1 else float('-inf'))))))
    inp_val = tl.load(inp_ptrs, mask=mask, other=neg_inf)
    max_val = tl.max(inp_val)
    mid_ptr = mid + pid
    tl.store(mid_ptr, max_val)


@kernel_identity("max_reduce.result")
@triton.jit
def max_kernel_result(mid, out, mid_size, BLOCK_MID: tl.constexpr):
    """Pass 2: reduce partial maxes into scalar."""
    offset = tl.arange(0, BLOCK_MID)
    mid_ptrs = mid + offset
    mask = offset < mid_size
    dtype = mid.type.element_ty
    neg_inf = -(1 << 63) if dtype is tl.int64 else (-(1 << 31) if dtype is tl.int32 else (-(1 << 15) if dtype is tl.int16 else (-128 if dtype is tl.int8 else (0 if dtype is tl.uint8 else (0 if dtype is tl.int1 else float('-inf'))))))
    mid_val = tl.load(mid_ptrs, mask=mask, other=neg_inf)
    max_val = tl.max(mid_val)
    tl.store(out, max_val)


# ---------------------------------------------------------------------------
# Dim-specific: max along one axis (returns value + argmax index)
# ---------------------------------------------------------------------------

@kernel_identity("max_reduce")
@triton.jit
def max_kernel(
    inp,
    out_value,
    out_index,
    M,
    N,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    """Max reduction along compressed inner dim N.

    inp: [M, N] (dim-compressed) → out_value: [M], out_index: [M] (int64)
    Tracks both maximum value and its index (argmax).
    bf16 inputs are accumulated in fp32 to avoid precision issues.
    """
    pid_m = tl.program_id(0).to(tl.int64)
    m_offset = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)

    dtype = inp.type.element_ty
    acc_type = tl.float32 if dtype is tl.bfloat16 else dtype
    neg_inf = -(1 << 63) if acc_type is tl.int64 else (-(1 << 31) if acc_type is tl.int32 else (-(1 << 15) if acc_type is tl.int16 else (-128 if acc_type is tl.int8 else (0 if acc_type is tl.uint8 else (0 if acc_type is tl.int1 else float('-inf'))))))
    result_value = tl.full([BLOCK_M], value=neg_inf, dtype=acc_type)
    result_index = tl.zeros([BLOCK_M], dtype=tl.int64)
    for i in range(0, N, BLOCK_N):
        n_offset = i + tl.arange(0, BLOCK_N)
        offset = m_offset[:, None] * N + n_offset[None, :]
        mask = (m_offset[:, None] < M) & (n_offset[None, :] < N)
        inp_ptrs = inp + offset
        inp_vals = tl.load(inp_ptrs, mask=mask, other=neg_inf)
        max_value, max_index = tl.max(inp_vals, axis=1, return_indices=True)
        update_mask = max_value > result_value
        result_value = tl.where(update_mask, max_value, result_value)
        result_index = tl.where(update_mask, i + max_index, result_index)

    mask1 = m_offset < M
    offset_index = m_offset
    out_value_ptrs = out_value + offset_index
    out_index_ptrs = out_index + offset_index
    tl.store(out_value_ptrs, result_value, mask=mask1)
    tl.store(out_index_ptrs, result_index, mask=mask1)
