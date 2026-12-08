"""An element-wise activation written into the buffer it reads.

An activation reads one tensor and writes another of the same shape. Where the caller knows the input has no other
reader, the second buffer is pure waste for the length of one kernel: `unary_` writes the result into the input. Which
op may do it (the caller's liveness) and from what size it is worth it (`min_bytes`, the caller's configuration) are
the caller's decisions; this module is the mechanism. Its in-place add twin is
`nbxtensor._impl.ops.elementwise_wrappers.add_inplace_nbx`.
"""
from __future__ import annotations

__all__ = ["INPLACE_SAFE", "unary_"]

#: The activations whose kernels may write into their input: strictly element-wise with MATCHED OFFSETS (one load at
#: an offset, one store at the same offset, no cross-lane read), so one buffer passed as both input and output is
#: correct by construction. An op that reduces, gathers, shifts or reads a neighbour does not belong here, however
#: element-wise it looks from outside; tests/test_the_mechanisms_leaving_the_triton_engine.py runs each both ways.
INPLACE_SAFE = frozenset({"leaky_relu", "relu", "silu", "gelu", "hardswish", "elu", "mish"})


def unary_(name: str, x, *args, min_bytes: int, **kwargs):
    """The activation `name` of Tensor `x`, written INTO `x` when `x` holds at least `min_bytes` and is contiguous;
    a new tensor otherwise (a small tensor gains nothing, and a strided view's wrapper works on a contiguous copy, so
    an in-place write would land in that copy's memory, not the view's). `args` and `kwargs` are the activation's own
    (a leaky_relu slope, a gelu approximation). An activation outside `INPLACE_SAFE` is refused by name."""
    if name not in INPLACE_SAFE:
        raise ValueError(f"unary_: {name!r} is not an activation that may write into its input "
                         f"(in-place safe: {sorted(INPLACE_SAFE)})")
    from nbxtensor._impl.ops import wrappers as _w
    fn = _w.function(name)
    n = 1
    for d in x.shape:
        n *= int(d)
    if n * x.element_size() >= min_bytes and x.is_contiguous():
        return fn(x, *args, out=x, **kwargs)
    return fn(x, *args, **kwargs)
