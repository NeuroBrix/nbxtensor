# Rewritten by NeuroBrix (Copyright NeuroBrix, Apache-2.0); derived from attorch (MIT), original notice kept
# Change: rewritten as a pure Triton kernel with no PyTorch import.
# Original notice: the provenance statement in the docstring below, unchanged, and THIRD_PARTY_NOTICES.md.
"""Shared activation element functions - pure @triton.jit, no pointers.

These operate on already-loaded values and compose naturally.
Ported from attorch (MIT license).
"""

import triton
import nbxtensor._impl.ops._launch_seam  # noqa: F401  this module's launches go through nbxtensor's launcher
import triton.language as tl
from nbxtensor._impl.kernel_identity import kernel_identity


@tl.constexpr
def float_dtype(dtype: tl.dtype) -> tl.dtype:
    """The dtype an element-wise kernel computes in over elements of `dtype`: fp64 as asked, fp32 for every other."""
    return tl.float64 if dtype == tl.float64 else tl.float32


@tl.constexpr
def accumulator_dtype(dtype: tl.dtype) -> tl.dtype:
    """The dtype a sum or a product of elements of `dtype` is carried in: int64 for whole numbers (a float32 one is wrong
    past 2^24), as torch's, `float_dtype` for the others."""
    if dtype.is_int():
        return tl.int64
    return tl.float64 if dtype == tl.float64 else tl.float32


@tl.constexpr
def lowest(dtype: tl.dtype):
    """The value no element of `dtype` is under: what a maximum starts from (-inf names no whole number)."""
    if not dtype.is_int():
        return float('-inf')
    bits = dtype.primitive_bitwidth
    return 0 if bits == 1 or dtype.is_int_unsigned() else -(1 << (bits - 1))


@tl.constexpr
def highest(dtype: tl.dtype):
    """The value no element of `dtype` is over: what a minimum starts from."""
    if not dtype.is_int():
        return float('inf')
    bits = dtype.primitive_bitwidth
    return (1 << bits) - 1 if bits == 1 or dtype.is_int_unsigned() else (1 << (bits - 1)) - 1


@kernel_identity("common.real")
@triton.jit
def real(x):
    """The element `x` in the dtype it is computed in (`float_dtype`). A bfloat16 is the upper half of a float32 and is
    widened by its bits: an Apple GPU reads a subnormal one as zero when it converts it."""
    if x.dtype == tl.bfloat16:
        out = (x.to(tl.int16, bitcast=True).to(tl.int32) << 16).to(tl.float32, bitcast=True)
    else:
        out = x.to(float_dtype(x.dtype))
    return out


@kernel_identity("common.sigmoid")
@triton.jit
def sigmoid(x):
    """Sigmoid: 1 / (1 + exp(-x))"""
    return 1.0 / (1.0 + tl.exp(-x))


@kernel_identity("common.tanh")
@triton.jit
def tanh_fn(x):
    """Tanh via sigmoid: 2 * sigmoid(2x) - 1"""
    return 2.0 * sigmoid(2.0 * x) - 1.0


@kernel_identity("common.relu")
@triton.jit
def relu_fn(x):
    """ReLU: max(0, x)"""
    return tl.maximum(0, x)


@kernel_identity("common.relu6")
@triton.jit
def relu6_fn(x):
    """ReLU6: min(max(0, x), 6)"""
    return tl.minimum(relu_fn(x), 6)
