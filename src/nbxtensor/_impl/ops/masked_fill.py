"""Masked fill — pure @triton.jit kernel."""

import triton
import nbxtensor._impl.ops._launch_seam  # noqa: F401  this module's launches go through nbxtensor's launcher
import triton.language as tl

from nbxtensor._impl.ops.ew_tile import tile_dependent, tile_independent  # noqa: F401  (ops/ew_tile.py)
from nbxtensor._impl.ops.ew_tile import synthetic  # noqa: E402  the tile proof's synthetic recipe (ops/ew_synthetic.py)
from nbxtensor._impl.ops.ew_synthetic import flat  # noqa: E402
from nbxtensor._impl.kernel_identity import kernel_identity


@synthetic(flat("n_elements"))
@tile_independent
@kernel_identity("masked_fill.forward")
@triton.jit
def masked_fill_forward_kernel(
    input_ptr, mask_ptr, output_ptr,
    n_elements,
    fill_value,
    BLOCK_SIZE: tl.constexpr,
):
    """out = fill_value where mask is True, else input."""
    pid = tl.program_id(0).to(tl.int64)
    offset = pid.to(tl.int64) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)   # 64-bit from the program id: the product itself wraps past 2^31 elements (register 58)
    mask = offset < n_elements

    x = tl.load(input_ptr + offset, mask=mask)
    m = tl.load(mask_ptr + offset, mask=mask)
    # the condition as int1: a uint8 mask (the causal bias's) made Triton warn "tl.where with a non-boolean condition
    # is deprecated" on every first compile; `.to(tl.int1)` is the `!= 0` tl.where already applied (ops/where.py),
    # the TTIR is identical (2026-11-08, both pointer types)
    out = tl.where(m.to(tl.int1), fill_value, x)
    tl.store(output_ptr + offset, out, mask=mask)
