"""Histogram over equal bins - pure @triton.jit kernel.

Deterministic by construction: each program owns a block of bins and scans every element, so no two programs write one
count and no atomic is needed (a backend without a 64-bit one runs it as it is).
"""

import triton
import nbxtensor._impl.ops._launch_seam  # noqa: F401  this module's launches go through nbxtensor's launcher
import triton.language as tl
from nbxtensor._impl.kernel_identity import kernel_identity


@kernel_identity("histc")
@triton.jit
def histc_kernel(
    x_ptr, out_ptr,
    low, high,
    n_elements, n_bins,
    BINS_BLOCK: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    """out[b] = how many x fall in bin b of `n_bins` equal ones over [low, high]; `high` itself is in the last bin, and
    an element outside the range, a NaN included, in none."""
    bins = tl.program_id(0).to(tl.int64) * BINS_BLOCK + tl.arange(0, BINS_BLOCK)
    count = tl.zeros((BINS_BLOCK,), dtype=tl.int64)
    for start in range(0, n_elements, BLOCK_SIZE):
        offs = start + tl.arange(0, BLOCK_SIZE)
        in_range = offs < n_elements
        x = tl.load(x_ptr + offs, mask=in_range, other=0).to(tl.float32)
        counted = in_range & (x >= low) & (x <= high)
        at = tl.where(counted, (x - low) * n_bins / (high - low), 0.0).to(tl.int32)
        at = tl.minimum(at, n_bins - 1)
        hit = (at[:, None] == bins[None, :]) & counted[:, None]
        count += tl.sum(hit.to(tl.int64), axis=0)
    tl.store(out_ptr + bins, count.to(out_ptr.dtype.element_ty), mask=bins < n_bins)
