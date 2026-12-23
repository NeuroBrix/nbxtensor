"""Base-10 logarithm - pure @triton.jit kernel."""

import triton
import nbxtensor._impl.ops._launch_seam  # noqa: F401  this module's launches go through nbxtensor's launcher
import triton.language as tl
from triton.language.extra import libdevice

from nbxtensor._impl.ops.ew_tile import tile_dependent, tile_independent  # noqa: F401  (ops/ew_tile.py)
from nbxtensor._impl.kernel_identity import kernel_identity

LOG10_E = tl.constexpr(0.4342944819032518)     # 1 / ln(10); `tl.math` has no log10


@tile_independent
@kernel_identity("log10.forward")
@triton.jit
def log10_forward_kernel(
    input_ptr, output_ptr,
    n_elements,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    offset = pid.to(tl.int64) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)   # 64-bit from the program id: the product itself wraps past 2^31 elements (register 58)
    mask = offset < n_elements

    x = tl.load(input_ptr + offset, mask=mask)
    if x.dtype == tl.float64:
        tl.store(output_ptr + offset, libdevice.log10(x), mask=mask)
    else:
        tl.store(output_ptr + offset, tl.log(x.to(tl.float32)) * LOG10_E, mask=mask)
