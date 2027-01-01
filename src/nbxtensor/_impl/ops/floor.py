"""Floor - pure @triton.jit kernel."""

import triton
import nbxtensor._impl.ops._launch_seam  # noqa: F401  this module's launches go through nbxtensor's launcher
import triton.language as tl


from nbxtensor._impl.ops.ew_tile import tile_dependent, tile_independent  # noqa: F401  (ops/ew_tile.py)
from nbxtensor._impl.kernel_identity import kernel_identity
from nbxtensor._impl.ops._common import float_dtype


# A float32 below the smallest normal number (1.18e-38) is decided on its bits. An Apple GPU reads such a number as zero
# wherever it computes or compares, and its floor, ceil, trunc and rint hand the operand back as it came:
# floor(8.8e-39) was 8.8e-39, and `x < 0` is false for -8.8e-39. No compiler flag changes it (the metallib is built with
# the safe math mode already), so nothing here asks the device's arithmetic about one. Every other value, and fp64, takes
# the device's own operation: the answers of a device that computes on subnormals are unchanged.
@kernel_identity("floor.sign_bit")
@triton.jit
def _sign_bit(x):
    """Whether the sign bit of `x` is set: true of -0.0 and of a negative subnormal too."""
    if x.dtype == tl.float64:
        negative = x.to(tl.int64, bitcast=True) < 0
    else:
        negative = x.to(tl.int32, bitcast=True) < 0
    return negative


@kernel_identity("floor.not_zero")
@triton.jit
def _not_zero(x):
    """Whether `x` is not a zero, a subnormal included."""
    if x.dtype == tl.float64:
        other = x != 0.0
    else:
        other = (x.to(tl.int32, bitcast=True) & 0x7FFFFFFF) != 0
    return other


@kernel_identity("floor.of_subnormals")
@triton.jit
def _with_subnormals(x, whole, below: tl.constexpr, above: tl.constexpr):
    """`whole` (the device's rounding of the fp32 `x`), with the bits `below` for a negative subnormal and `above` for a
    positive one."""
    bits = x.to(tl.int32, bitcast=True)
    size = bits & 0x7FFFFFFF
    answer = tl.where(bits < 0, tl.zeros_like(bits) + below, tl.zeros_like(bits) + above)
    kept = tl.where((size != 0) & (size < 0x00800000), answer, whole.to(tl.int32, bitcast=True))
    return kept.to(tl.float32, bitcast=True)


@kernel_identity("floor.whole_below")
@triton.jit
def _floor(x):
    """The whole number at or under `x` (fp32 or fp64), a subnormal's included: -1 or 0."""
    whole = tl.math.floor(x)
    if x.dtype == tl.float32:
        whole = _with_subnormals(x, whole, -0x40800000, 0)               # the bits of -1.0
    return whole


@kernel_identity("floor.whole_above")
@triton.jit
def _ceil(x):
    """The whole number at or over `x` (fp32 or fp64), a subnormal's included: -0.0 or 1."""
    whole = tl.math.ceil(x)
    if x.dtype == tl.float32:
        whole = _with_subnormals(x, whole, -0x80000000, 0x3F800000)      # the bits of -0.0, and of 1.0
    return whole


@kernel_identity("floor.toward_zero")
@triton.jit
def _trunc(x):
    """`x` (fp32 or fp64) without its fraction, with its sign. Triton's math has no trunc: the floor of the positives,
    the ceil of the negatives."""
    return tl.where(_sign_bit(x), _ceil(x), _floor(x))


@kernel_identity("floor.round_half_even")
@triton.jit
def _round_half_even(x):
    """Round to nearest, ties to even - what torch.round and libm nearbyint do.

    Built from `tl.floor` because Triton 3.8.0 exposes no portable `round`,
    `rint` or `nearbyint`; the only implementation available was
    `tl.extra.CUDA.libdevice.nearbyint`, which is NVIDIA's device library and
    fails to lower on every other backend ("PassManager::run failed" on
    triton-ext, measured 2026-09-17).
    """
    # From the floor and the exact remainder, never from `floor(x + 0.5)`: that sum is itself rounded, and an odd
    # whole number past 2^23 (2^52 in fp64) came back as its even neighbour (8388609 gave 8388610).
    r = _floor(x)
    d = x - r
    odd = (r - tl.floor(r * 0.5) * 2.0) != 0.0
    out = tl.where((d > 0.5) | ((d == 0.5) & odd), r + 1.0, r)
    # A zero result keeps the SIGN of its input: round(-0.5) is -0.0, and so are
    # round(-0.3) and round(-0.0). `floor(x + 0.5)` cannot produce -0.0 at all -
    # it maps every x in (-0.5, 0] to +0.0 - so the sign is restored here. The
    # reference GPU host measured this on CUDA against an fp64 oracle: round(-0.5) gave +0.0
    # where main and the oracle give -0.0. The ties were already right; only the
    # sign was lost, and a sign of zero is not cosmetic - it is what tells a
    # downstream divide which infinity to produce.
    #
    # Read from the sign bit rather than from `x < 0`, which is false for -0.0:
    # a bitcast to int32 is negative exactly when the sign bit is set.
    # Restored through the INTEGER view, not a floating select: on CUDA the
    # reference GPU host measured `tl.where(zero & neg, -0.0, out)` returning +0.0 for -0.5,
    # -0.0 and -1e-7 (2026-09-20, against main and the fp64 oracle). Triton
    # compiles floating arithmetic with no-signed-zeros permitted, so a -0.0
    # constant selected into a zero is a value the compiler may write as +0.0.
    # The sign bit copied as a bit is not arithmetic and is never folded.
    if x.dtype == tl.float64:
        xb = x.to(tl.int64, bitcast=True)
        ob = out.to(tl.int64, bitcast=True)
        res = tl.where(out == 0.0, ob | ((xb >> 63) << 63), ob).to(tl.float64, bitcast=True)
    else:
        xb = x.to(tl.int32, bitcast=True)
        sign_bits = (xb >> 31) << 31                      # 0x80000000 when x is negative, else 0
        ob = out.to(tl.int32, bitcast=True)
        ob = tl.where(out == 0.0, ob | sign_bits, ob)
        res = ob.to(tl.float32, bitcast=True)
    return res


# Triton's floor / ceil / trunc take fp32 or fp64 only ("Expected dtype
# ['fp32', 'fp64'] but got fp16" - parakeet --triton, 2026-09-05). A half
# input is rounded in fp32 - exact: every half value is an fp32 value and
# the integer result is representable - and stored back in its own dtype;
# fp32 inputs take the same path unchanged.
@tile_independent
@kernel_identity("floor.forward")
@triton.jit
def floor_forward_kernel(input_ptr, output_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0).to(tl.int64)
    offset = pid.to(tl.int64) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)   # 64-bit from the program id: the product itself wraps past 2^31 elements (register 58)
    mask = offset < n_elements
    x = tl.load(input_ptr + offset, mask=mask)
    tl.store(output_ptr + offset, _floor(x.to(float_dtype(x.dtype))).to(x.dtype), mask=mask)


@tile_independent
@kernel_identity("floor.ceil_forward")
@triton.jit
def ceil_forward_kernel(input_ptr, output_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0).to(tl.int64)
    offset = pid.to(tl.int64) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)   # 64-bit from the program id: the product itself wraps past 2^31 elements (register 58)
    mask = offset < n_elements
    x = tl.load(input_ptr + offset, mask=mask)
    tl.store(output_ptr + offset, _ceil(x.to(float_dtype(x.dtype))).to(x.dtype), mask=mask)


@tile_independent
@kernel_identity("floor.round_forward")
@triton.jit
def round_forward_kernel(input_ptr, output_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0).to(tl.int64)
    offset = pid.to(tl.int64) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)   # 64-bit from the program id: the product itself wraps past 2^31 elements (register 58)
    mask = offset < n_elements
    x = tl.load(input_ptr + offset, mask=mask)
    # Round-half-to-even, matching torch.round. `libdevice.nearbyint` stood here
    # and is NVIDIA-only: Kokoro-82M died at aten.round::0 (1, 55) with
    # "PassManager::run failed" on triton-ext. A half input is rounded in fp32
    # (exact) and stored back in its dtype (Kokoro --triton, 2026-09-05).
    tl.store(output_ptr + offset,
             _round_half_even(x.to(float_dtype(x.dtype))).to(x.dtype), mask=mask)


@tile_independent
@kernel_identity("floor.trunc_forward")
@triton.jit
def trunc_forward_kernel(input_ptr, output_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0).to(tl.int64)
    offset = pid.to(tl.int64) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)   # 64-bit from the program id: the product itself wraps past 2^31 elements (register 58)
    mask = offset < n_elements
    x = tl.load(input_ptr + offset, mask=mask)
    tl.store(output_ptr + offset, _trunc(x.to(float_dtype(x.dtype))).to(x.dtype), mask=mask)
