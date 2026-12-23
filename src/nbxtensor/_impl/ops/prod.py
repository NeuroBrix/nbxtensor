# Rewritten by NeuroBrix (Copyright NeuroBrix, Apache-2.0); derived from FlagGems (Apache-2.0), original notice kept
# Change: rewritten as a pure Triton kernel with no PyTorch import.
# Original notice: the provenance statement in the docstring below, unchanged, and THIRD_PARTY_NOTICES.md.
"""Product reduction - pure @triton.jit kernels.

Global reduction via two-pass (mid → result) and dim-specific reduction.
Extracted from FlagGems (Apache-2.0).
"""

import triton
import nbxtensor._impl.ops._launch_seam  # noqa: F401  this module's launches go through nbxtensor's launcher
import triton.language as tl
from nbxtensor._impl.kernel_identity import kernel_identity
from nbxtensor._impl.ops._common import accumulator_dtype


@kernel_identity("prod.reduce_mul")
@triton.jit
def reduce_mul(a, b):
    return a * b


# ---------------------------------------------------------------------------
# Global reduction: two-pass partial products
# ---------------------------------------------------------------------------

@kernel_identity("prod.mid")
@triton.jit
def prod_kernel_mid(
    inp,
    mid,
    M,
    BLOCK_SIZE: tl.constexpr,
):
    """Pass 1: each program computes a partial product over its BLOCK_SIZE chunk."""
    pid = tl.program_id(0).to(tl.int64)
    offset = pid.to(tl.int64) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)   # 64-bit from the program id: the product itself wraps past 2^31 elements (register 58)
    inp_ptrs = inp + offset
    mask = offset < M
    inp_val = tl.load(inp_ptrs, mask=mask, other=1.0).to(accumulator_dtype(inp.dtype.element_ty))
    mid_value = tl.reduce(inp_val, axis=0, combine_fn=reduce_mul)
    mid_ptr = mid + pid
    tl.store(mid_ptr, mid_value.to(inp_val.dtype))


@kernel_identity("prod.result")
@triton.jit
def prod_kernel_result(mid, out, mid_size, BLOCK_MID: tl.constexpr):
    """Pass 2: reduce all partial products into a single scalar."""
    offset = tl.arange(0, BLOCK_MID)
    mid_ptrs = mid + offset
    mask = offset < mid_size
    mid_val = tl.load(mid_ptrs, mask=mask, other=1.0).to(accumulator_dtype(mid.dtype.element_ty))
    prod_val = tl.reduce(mid_val, axis=0, combine_fn=reduce_mul)
    tl.store(out, prod_val)


# ---------------------------------------------------------------------------
# Dim-specific reduction: product along one axis
# ---------------------------------------------------------------------------

@kernel_identity("prod")
@triton.jit
def prod_kernel(
    inp,
    out,
    M,
    N,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    """Reduce product along the compressed inner dimension N.

    inp: [M, N] (dim-compressed) → out: [M]
    """
    pid_m = tl.program_id(0).to(tl.int64)
    m_offset = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)

    acc = tl.full((BLOCK_M, BLOCK_N), value=1, dtype=accumulator_dtype(inp.dtype.element_ty))
    for start_n in range(0, N, BLOCK_N):
        n_offset = start_n + tl.arange(0, BLOCK_N)
        offset = m_offset[:, None] * N + n_offset[None, :]
        mask = (m_offset[:, None] < M) & (n_offset[None, :] < N)
        inp_ptrs = inp + offset
        inp_vals = tl.load(inp_ptrs, mask=mask, other=1.0).to(accumulator_dtype(inp.dtype.element_ty))
        acc *= inp_vals
    result = tl.reduce(acc, axis=1, combine_fn=reduce_mul)

    out_ptrs = out + m_offset
    mask1 = m_offset < M
    tl.store(out_ptrs, result, mask=mask1)
