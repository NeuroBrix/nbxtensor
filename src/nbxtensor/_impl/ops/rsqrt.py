"""Reciprocal square root - pure @triton.jit kernel."""

import triton
import nbxtensor._impl.ops._launch_seam  # noqa: F401  this module's launches go through nbxtensor's launcher
import triton.language as tl

from nbxtensor._impl.ops.ew_tile import tile_dependent, tile_independent  # noqa: F401  (ops/ew_tile.py)
from nbxtensor._impl.kernel_identity import kernel_identity


@tile_independent
@kernel_identity("rsqrt.forward")
@triton.jit
def rsqrt_forward_kernel(
    input_ptr, output_ptr,
    n_elements,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    offset = pid.to(tl.int64) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)   # 64-bit from the program id: the product itself wraps past 2^31 elements (register 58)
    mask = offset < n_elements

    x = tl.load(input_ptr + offset, mask=mask)
    # In fp64 the division is written: Triton lowers `tl.rsqrt` of a double to NVIDIA's bare `rsqrt.approx.f64`,
    # an estimate nothing refines.
    if x.dtype == tl.float64:
        tl.store(output_ptr + offset, 1.0 / tl.sqrt(x), mask=mask)
    else:
        tl.store(output_ptr + offset, tl.rsqrt(x.to(tl.float32)), mask=mask)
