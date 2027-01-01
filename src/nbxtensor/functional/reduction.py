"""Reductions and orderings by torch's names (`nbxtensor.sum`, `max`, `softmax`, `sort`, ...): each one call of the op
map. `dim` None reduces every entry; `keepdim` keeps the reduced axes with size 1, as torch's."""
from __future__ import annotations

import builtins

from nbxtensor.functional._door import _dtype, _op, _refuse

__all__ = ["all", "amax", "any", "argmax", "argmin", "bincount", "cumsum", "equal", "histc", "is_nonzero", "max", "mean",
           "min", "nonzero", "norm", "numel", "prod", "safe_softmax", "softmax", "sort", "std", "sum", "trace",
           "var"]


def _dims(dim):
    """torch's "every axis" spellings (None, an empty tuple or list) as None; anything else as given."""
    return None if dim is None or (isinstance(dim, (tuple, list)) and len(dim) == 0) else dim


def sum(input, dim=None, keepdim=False, *, dtype=None):
    """The sum of `input`'s entries along `dim`, accumulated in `dtype` when given (op `sum`)."""
    return _op("sum")(input, _dims(dim), keepdim, _dtype(dtype))


def mean(input, dim=None, keepdim=False, *, dtype=None, out=None):
    """The mean of `input`'s entries along `dim`, computed in `dtype` when given (op `mean`)."""
    _refuse("mean", out=out)
    return _op("mean")(input, _dims(dim), keepdim, _dtype(dtype))


def prod(input, dim=None, keepdim=False, *, dtype=None):
    """The product of `input`'s entries along one `dim`, or of all of them, the input cast to `dtype` first when given
    (op `prod`)."""
    return _op("prod")(input, dim, keepdim, dtype=_dtype(dtype))


def amax(input, dim=(), keepdim=False, *, out=None):
    """The largest entries along `dim` (every axis when empty), values only (op `amax`)."""
    _refuse("amax", out=out)
    return _op("amax")(input, _dims(dim), keepdim)


def max(input, dim=None, keepdim=False, *, out=None):
    """The largest entry (`dim` None), or (values, indices) along `dim` (ops `max`, `maximum`). Given a tensor as second argument it
    is `maximum(input, other)`, as torch's."""
    _refuse("max", out=out)
    if dim is not None and not isinstance(dim, int):
        return _op("maximum")(input, dim)
    return _op("max")(input, dim, keepdim)


def min(input, dim=None, keepdim=False, *, out=None):
    """The smallest entry (`dim` None), or (values, indices) along `dim` (ops `min`, `minimum`). Given a tensor as second argument
    it is `minimum(input, other)`, as torch's."""
    _refuse("min", out=out)
    if dim is not None and not isinstance(dim, int):
        return _op("minimum")(input, dim)
    return _op("min")(input, dim, keepdim)


def argmax(input, dim=None, keepdim=False):
    """The index of the largest entry, of the flattened input when `dim` is None (op `argmax`)."""
    return _op("argmax")(input, dim, keepdim)


def argmin(input, dim=None, keepdim=False):
    """The index of the smallest entry, of the flattened input when `dim` is None (op `argmin`)."""
    return _op("argmin")(input, dim, keepdim)


def all(input, dim=None, keepdim=False, *, out=None):
    """True where every entry along `dim` is non-zero (op `all`)."""
    _refuse("all", out=out)
    return _op("all")(input, dim, keepdim)


def any(input, dim=None, keepdim=False, *, out=None):
    """True where some entry along `dim` is non-zero (op `any`)."""
    _refuse("any", out=out)
    return _op("any")(input, dim, keepdim)


def std(input, dim=None, *, correction=1, keepdim=False, out=None):
    """The standard deviation along `dim`, `correction` subtracted from the count (1: Bessel's) (op `std`)."""
    _refuse("std", out=out)
    return _op("std")(input, _dims(dim), correction, keepdim)


def var(input, dim=None, *, correction=1, keepdim=False, out=None):
    """The variance along `dim`, `correction` subtracted from the count (1: Bessel's) (op `var`)."""
    _refuse("var", out=out)
    return _op("var")(input, _dims(dim), correction, keepdim)


def norm(input, p="fro", dim=None, keepdim=False, out=None, dtype=None):
    """The 2-norm of `input`'s entries along `dim` ("fro" or 2; other orders are `nbxtensor.linalg.vector_norm`'s), the
    input cast to `dtype` first when given (op `norm`)."""
    _refuse("norm", out=out)
    if p != "fro" and float(p) != 2.0:
        raise NotImplementedError(f"nbxtensor.norm: p={p!r}; this name takes 'fro' or 2, any other order is "
                                  f"nbxtensor.linalg.vector_norm(input, ord, dim, keepdim)")
    return _op("norm")(input, 2, _dims(dim), keepdim, _dtype(dtype))


def cumsum(input, dim, *, dtype=None, out=None):
    """The running sum along `dim`, in `dtype` when given (op `cumsum`)."""
    _refuse("cumsum", out=out)
    return _op("cumsum")(input, dim, _dtype(dtype))


def softmax(input, dim, *, dtype=None):
    """exp(input) / sum(exp(input)) along `dim`; the input is cast to `dtype` first when given, as torch's
    (op `softmax`)."""
    if dtype is not None:
        input = input.to(_dtype(dtype))
    return _op("softmax")(input, dim)


def safe_softmax(input, dim, *, dtype=None):
    """`softmax` along `dim`, but 0 where every entry along `dim` is -inf (a fully masked row), which softmax answers
    with NaN; the input is cast to `dtype` first when given (op `_safe_softmax`)."""
    if dtype is not None:
        input = input.to(_dtype(dtype))
    return _op("_safe_softmax")(input, dim)


def sort(input, dim=-1, descending=False, *, stable=False, out=None):
    """(values, indices) of `input` sorted along `dim` (op `sort`)."""
    _refuse("sort", out=out)
    return _op("sort")(input, dim, descending, stable)


def bincount(input, weights=None, minlength=0):
    """How many times each non-negative integer occurs in a 1-D `input`, at least `minlength` bins, or with
    `weights` the sum of the weights that fall in each bin (op `bincount`)."""
    return _op("bincount")(input, weights, minlength)


def histc(input, bins=100, min=0, max=0, *, out=None):
    """How many entries of a floating point `input` fall in each of `bins` equal bins over [min, max], in `input`'s
    dtype; `max` itself is in the last bin, an entry outside in none. Equal ends ask for the range of `input`
    (op `histc`)."""
    _refuse("histc", out=out)
    return _op("histc")(input, bins, min, max)


def nonzero(input, *, out=None, as_tuple=False):
    """The coordinates of the non-zero entries, int64 [count, input.ndim], in row-major order (op `nonzero`)."""
    _refuse("nonzero", out=out, as_tuple=as_tuple or None)
    return _op("nonzero")(input)


def trace(input):
    """The sum of a matrix's diagonal (op `trace`)."""
    return _op("trace")(input)


def numel(input) -> int:
    """The number of entries of `input` (op `numel`)."""
    return _op("numel")(input)


def equal(input, other) -> bool:
    """True when both have the same shape and entries (op `equal`)."""
    return builtins.bool(_op("equal")(input, other))


def is_nonzero(input) -> bool:
    """Whether a one-entry tensor's entry is non-zero; refused for any other size (op `is_nonzero`)."""
    return builtins.bool(_op("is_nonzero")(input).item())
