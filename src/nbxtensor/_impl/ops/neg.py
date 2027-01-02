"""Negation - pure @triton.jit kernel."""

import triton
import nbxtensor._impl.ops._launch_seam  # noqa: F401  this module's launches go through nbxtensor's launcher
import triton.language as tl

from nbxtensor._impl.ops.ew_tile import tile_dependent, tile_independent  # noqa: F401  (ops/ew_tile.py)
from nbxtensor._impl.kernel_identity import kernel_identity


@kernel_identity("neg.negative")
@triton.jit
def _negative(x):
    """-x. A float32 or a half has its sign bit turned over: an Apple GPU's own negation makes a zero of a subnormal."""
    if x.dtype == tl.float32:
        out = (x.to(tl.int32, bitcast=True) ^ -0x80000000).to(tl.float32, bitcast=True)
    elif (x.dtype == tl.float16) | (x.dtype == tl.bfloat16):
        out = (x.to(tl.int16, bitcast=True) ^ -0x8000).to(x.dtype, bitcast=True)
    else:
        out = -x
    return out


@tile_independent
@kernel_identity("neg.forward")
@triton.jit
def neg_forward_kernel(
    input_ptr, output_ptr,
    n_elements,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    offset = pid.to(tl.int64) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)   # 64-bit from the program id: the product itself wraps past 2^31 elements (register 58)
    mask = offset < n_elements

    x = tl.load(input_ptr + offset, mask=mask)
    tl.store(output_ptr + offset, _negative(x), mask=mask)
