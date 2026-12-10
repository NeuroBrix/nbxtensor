"""Random number generation — pure @triton.jit kernels.

rand_kernel: uniform [0, 1) using tl.rand(seed, offset)
randn_kernel: standard normal N(0,1) using tl.randn(seed, offset)

Both use Triton's built-in PRNG which implements Philox counter-based RNG.
"""

import triton
import nbxtensor._impl.ops._launch_seam  # noqa: F401  this module's launches go through nbxtensor's launcher
import triton.language as tl

from nbxtensor._impl.ops.ew_tile import synthetic, tile_dependent, tile_independent  # noqa: F401  (ops/ew_tile.py)
from nbxtensor._impl.ops.ew_synthetic import flat
from nbxtensor._impl.kernel_identity import kernel_identity

# The synthetic launches of both kernels (`ops/ew_synthetic.py`): flat over `n_elements`, the output buffer of the
# count, the grid cdiv(n_elements, tile) as every call site's `_1d_grid(n)`; `seed` a drawn small scalar of the
# variant's specialization (any seed reaches the same addresses).
_RAND_RECIPE = flat("n_elements")


@synthetic(_RAND_RECIPE)
@tile_independent
@kernel_identity("rand")
@triton.jit
def rand_kernel(
    output_ptr,
    n_elements,
    seed,
    BLOCK_SIZE: tl.constexpr,
):
    """Fill output with uniform random values in [0, 1).

    Args:
        output_ptr: pointer to output tensor (flattened)
        n_elements: total number of elements
        seed: RNG seed (int)
    """
    pid = tl.program_id(0).to(tl.int64)
    offset = pid.to(tl.int64) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)   # 64-bit from the program id: the product itself wraps past 2^31 elements (register 58)
    mask = offset < n_elements

    r = tl.rand(seed, offset)
    tl.store(output_ptr + offset, r, mask=mask)

@synthetic(_RAND_RECIPE)
@tile_independent
@kernel_identity("rand.randn")
@triton.jit
def randn_kernel(
    output_ptr,
    n_elements,
    seed,
    BLOCK_SIZE: tl.constexpr,
):
    """Fill output with standard normal random values N(0, 1).

    Args:
        output_ptr: pointer to output tensor (flattened)
        n_elements: total number of elements
        seed: RNG seed (int)
    """
    pid = tl.program_id(0).to(tl.int64)
    offset = pid.to(tl.int64) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)   # 64-bit from the program id: the product itself wraps past 2^31 elements (register 58)
    mask = offset < n_elements

    r = tl.randn(seed, offset)
    tl.store(output_ptr + offset, r, mask=mask)


@synthetic(_RAND_RECIPE)
@tile_independent
@kernel_identity("rand.state")
@triton.jit
def rand_state_kernel(
    output_ptr,
    n_elements,
    state_ptr,
    BLOCK_SIZE: tl.constexpr,
):
    """Fill output with uniform random values in [0, 1) using device-resident `(seed, offset)`."""
    pid = tl.program_id(0).to(tl.int64)
    elem_idx = pid.to(tl.int64) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = elem_idx < n_elements
    seed = tl.load(state_ptr + 0).to(tl.int32)
    base_offset = tl.load(state_ptr + 1)
    r = tl.rand(seed, base_offset + elem_idx)
    tl.store(output_ptr + elem_idx, r, mask=mask)


@synthetic(_RAND_RECIPE)
@tile_independent
@kernel_identity("rand.randn_state")
@triton.jit
def randn_state_kernel(
    output_ptr,
    n_elements,
    state_ptr,
    BLOCK_SIZE: tl.constexpr,
):
    """Fill output with standard normal random values N(0, 1) using device-resident `(seed, offset)`."""
    pid = tl.program_id(0).to(tl.int64)
    elem_idx = pid.to(tl.int64) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = elem_idx < n_elements
    seed = tl.load(state_ptr + 0).to(tl.int32)
    base_offset = tl.load(state_ptr + 1)
    r = tl.randn(seed, base_offset + elem_idx)
    tl.store(output_ptr + elem_idx, r, mask=mask)


@kernel_identity("rand.advance_rng_state")
@triton.jit
def advance_rng_state_kernel(
    state_ptr,
    advance_amount,
):
    """Advance the device-resident RNG offset `state_ptr[1]` by `advance_amount` on-device."""
    cur = tl.load(state_ptr + 1)
    tl.store(state_ptr + 1, cur + advance_amount)
