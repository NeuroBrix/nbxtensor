"""Division - pure @triton.jit kernel."""

import triton
import nbxtensor._impl.ops._launch_seam  # noqa: F401  this module's launches go through nbxtensor's launcher
import triton.language as tl

from nbxtensor._impl.ops.ew_tile import tile_dependent, tile_independent  # noqa: F401  (ops/ew_tile.py)
from nbxtensor._impl.ops.ew_tile import synthetic  # noqa: E402  the tile proof's synthetic recipe (ops/ew_synthetic.py)
from nbxtensor._impl.ops.ew_synthetic import flat  # noqa: E402
from nbxtensor._impl.kernel_identity import kernel_identity
from nbxtensor._impl.ops._common import real


@kernel_identity("div.quotient")
@triton.jit
def _quotient(x, y):
    """x / y correctly rounded, in fp64 for fp64 operands and in fp32 for every other dtype: the `/` of a fp32 is an
    approximation, one unit off on a quotient as plain as 1 / 41."""
    if (x.dtype == tl.float64) | (y.dtype == tl.float64):
        out = x / y
    else:
        out = tl.math.div_rn(real(x), real(y))
    return out


@tile_independent
@kernel_identity("div.forward")
@triton.jit
def div_forward_kernel(
    x_ptr, y_ptr, output_ptr,
    n_elements,
    BLOCK_SIZE: tl.constexpr,
):
    """out = x / y (tensor / tensor)"""
    pid = tl.program_id(0).to(tl.int64)
    offset = pid.to(tl.int64) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)   # 64-bit from the program id: the product itself wraps past 2^31 elements (register 58)
    mask = offset < n_elements

    x = tl.load(x_ptr + offset, mask=mask)
    y = tl.load(y_ptr + offset, mask=mask)
    tl.store(output_ptr + offset, _quotient(x, y), mask=mask)

@synthetic(flat("n_elements"))
@tile_independent
@kernel_identity("div.scalar")
@triton.jit
def div_scalar_kernel(
    x_ptr, output_ptr,
    n_elements,
    scalar,
    BLOCK_SIZE: tl.constexpr,
):
    """out = x / scalar"""
    pid = tl.program_id(0).to(tl.int64)
    offset = pid.to(tl.int64) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)   # 64-bit from the program id: the product itself wraps past 2^31 elements (register 58)
    mask = offset < n_elements

    x = tl.load(x_ptr + offset, mask=mask)
    tl.store(output_ptr + offset, _quotient(x, scalar), mask=mask)


@synthetic(flat("n_elements", s_ptr=1))
@tile_independent
@kernel_identity("div.scalar_dev")
@triton.jit
def div_scalar_dev_kernel(
    x_ptr, s_ptr, output_ptr,
    n_elements,
    BLOCK_SIZE: tl.constexpr,
):
    """out = x / s where s is a 0-d DEVICE tensor. Bit-exact mirror
    of div_scalar_kernel (host float(s) -> f32 arg == load -> f64 ->
    f32). Device-scalar increment 2026-08-15."""
    pid = tl.program_id(0).to(tl.int64)
    offset = pid.to(tl.int64) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)   # 64-bit from the program id: the product itself wraps past 2^31 elements (register 58)
    mask = offset < n_elements
    if x_ptr.dtype.element_ty == tl.float64:
        s = tl.load(s_ptr).to(tl.float64)
    else:
        s = tl.load(s_ptr).to(tl.float64).to(tl.float32)
    x = tl.load(x_ptr + offset, mask=mask)
    tl.store(output_ptr + offset, _quotient(x, s), mask=mask)


@tile_independent
@kernel_identity("div.int_div")
@triton.jit
def int_div_kernel(
    x_ptr, y_ptr, output_ptr,
    n_elements,
    FLOOR: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    """out = x // y on integers, computed in the integers: truncated toward zero (C), or toward
    -inf when FLOOR (ATen's floor_divide). Exact at every magnitude of the dtype, where a float
    round-trip is not: Metal's float32 divide is not correctly rounded (-3403868 / 13 gave
    -261836.02, floor -261837; 4435 of 10000 quotients differ from IEEE, 2026-10-08)."""
    pid = tl.program_id(0).to(tl.int64)
    offset = pid.to(tl.int64) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)   # 64-bit from the program id: the product itself wraps past 2^31 elements (register 58)
    mask = offset < n_elements

    x = tl.load(x_ptr + offset, mask=mask, other=0)
    y = tl.load(y_ptr + offset, mask=mask, other=1)
    q = x // y
    if FLOOR:
        r = x - q * y
        q = q - ((r != 0) & ((r < 0) != (y < 0))).to(q.dtype)
    tl.store(output_ptr + offset, q, mask=mask)
