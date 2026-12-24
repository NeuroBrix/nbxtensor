"""ATen operations computed on the host processor, on numpy arrays, at the width each array has.

What a graph computes from its shapes alone (a position table: a range, its powers, their sines) needs no device. On a
device whose kernels hold no float64 it is also the only place such a table is exact. `evaluate` computes one operation:

    from nbxtensor import host_ops
    t = host_ops.evaluate("aten::arange", (0, 28, 1), {"dtype": "float64"})
    t = host_ops.evaluate("aten::div", (t, 28.0))

Operands of several dtypes meet at ATen's common one (`_result_dtype`): an integer beside a float takes the float, two
floats the wider, and an array of no dimension, or a number, widens one that has some only from a higher kind. An
operation the table does not hold is refused by name (`supports` asks first), never sent elsewhere.

`host_decode_partial` is the attention's own host kernel: the share of the positions a sequence keeps in host memory.
"""
from __future__ import annotations

from typing import Any, Callable, Dict, Mapping, Optional, Sequence

import numpy as np

__all__ = ["evaluate", "supports", "operations", "host_decode_partial"]


def _np_dtype(dtype: Any) -> np.dtype:
    from nbxtensor.dtype.itemsize import canonical_name
    return np.dtype(canonical_name(dtype))


def _floating(x, op: str):
    """`x`, whose operation is floating arithmetic: an integer array is refused (ATen would read it in the default
    float; the caller casts it to the width it means)."""
    if isinstance(x, np.ndarray) and x.dtype.kind not in "fc":
        raise TypeError(f"host_ops: {op} of an array of {x.dtype}: cast it to the float it is meant in")
    return x


def _arange(*bounds, dtype=None, **_placement):
    if len(bounds) == 1:
        bounds = (0, bounds[0])
    start, end, step = (*bounds, 1)[:3]
    whole = all(isinstance(v, (int, np.integer)) for v in (start, end, step))
    to = _np_dtype(dtype) if dtype is not None else np.dtype("int64" if whole else "float32")
    count = max(0, int(np.ceil((end - start) / step)))
    return (start + np.arange(count, dtype="int64" if whole else "float64") * step).astype(to)


def _view(x, *shape):
    shape = shape[0] if len(shape) == 1 and isinstance(shape[0], (list, tuple)) else shape
    return x.reshape(tuple(int(s) for s in shape))


def _expand(x, *shape, implicit=False):
    shape = shape[0] if len(shape) == 1 and isinstance(shape[0], (list, tuple)) else shape
    lead = len(shape) - x.ndim
    return np.broadcast_to(x, tuple(int(s) if s != -1 else x.shape[i - lead] for i, s in enumerate(shape)))


def _slice(x, dim=0, start=None, end=None, step=1):
    cut = [slice(None)] * x.ndim
    cut[dim] = slice(start, end, step)
    return x[tuple(cut)]


def _cast(x, dtype=None, **_placement):
    return x if dtype is None else np.asarray(x).astype(_np_dtype(dtype))


def _wider(a: Optional[np.dtype], b: Optional[np.dtype]) -> Optional[np.dtype]:
    """ATen's `promote_types`: numpy's, but an integer beside a float takes the float as it is (int64 with fp16 is fp16)."""
    if a is None or b is None:
        return a if b is None else b
    if (a.kind in "fc") != (b.kind in "fc"):
        return a if a.kind in "fc" else b
    return np.promote_types(a, b)


def _result_dtype(*operands) -> np.dtype:
    """ATen's `result_type`: arrays with dimensions decide; an array of none, then a number, widens them only from a
    higher kind (boolean, integer, floating), a number being an int64 or the default float."""
    ranks: list = [None, None, None]                      # with dimensions, without, numbers
    for v in operands:
        rank = (0 if v.ndim else 1) if isinstance(v, (np.ndarray, np.generic)) else 2
        own = v.dtype if rank < 2 else np.dtype(bool if isinstance(v, bool) else "int64" if isinstance(v, int)
                                                else "complex64" if isinstance(v, complex) else "float32")
        ranks[rank] = _wider(ranks[rank], own)
    kind = lambda t: "biufc".index(t.kind) if t.kind in "bfc" else 1
    decided = None
    for lower in ranks:
        if decided is None or (lower is not None and kind(lower) > kind(decided)):
            decided = _wider(decided, lower)
    return decided


def _paired(*operands) -> list:
    """The operands as arrays of their common dtype (`_result_dtype`)."""
    to = _result_dtype(*operands)
    return [np.asarray(v).astype(to, copy=False) for v in operands]


def _scaled(fn: Callable) -> Callable:
    def op(a, b, alpha=1):
        a, b = _paired(a, b)
        return fn(a, b if alpha == 1 else np.multiply(b, np.asarray(alpha, b.dtype)))
    return op


def _unary(name: str, fn: Callable) -> Callable:
    return lambda x: fn(_floating(x, name))


def _binary(name: str, fn: Callable) -> Callable:
    return lambda a, b: fn(*_paired(_floating(a, name), _floating(b, name)))


def _ones(shape, dtype=None, **_placement):
    return np.ones(tuple(int(s) for s in shape), _np_dtype(dtype) if dtype is not None else np.float32)


def _accumulated(x, dtype):
    """The array a sum runs over: at `dtype`, else ATen's, an integer or a boolean in int64."""
    return x.astype(_np_dtype(dtype) if dtype is not None else (np.int64 if x.dtype.kind in "biu" else x.dtype))


def _sum(x, dim=None, keepdim=False, *, dtype=None):
    axes = None if dim is None or dim == [] else tuple(np.atleast_1d(dim).tolist())
    x = _accumulated(x, dtype)
    return x.sum(axis=axes, keepdims=keepdim, dtype=x.dtype)


def _cumsum(x, dim, *, dtype=None):
    x = _accumulated(x, dtype)
    return np.cumsum(x, axis=dim, dtype=x.dtype)


def _convolution(x, weight, bias=None, stride=1, padding=0, dilation=1, transposed=False, output_padding=0, groups=1,
                 *_backend_flags):
    """A direct convolution of `x` [batch, channels, extents...], every window multiplied and summed: for the small
    counting kernels a graph measures its own extents with. Transposed or grouped: refused by name."""
    if transposed or groups != 1:
        raise NotImplementedError(f"host_ops: a convolution with transposed={transposed}, groups={groups}")
    n = x.ndim - 2
    per = lambda v: [int(v)] * n if isinstance(v, int) else ([int(i) for i in v] * n)[:n]
    stride, padding, dilation = per(stride), per(padding), per(dilation)
    x = np.pad(x, [(0, 0), (0, 0)] + [(p, p) for p in padding])
    spans = [(k - 1) * d + 1 for k, d in zip(weight.shape[2:], dilation)]
    seen = np.lib.stride_tricks.sliding_window_view(x, spans, axis=tuple(range(2, 2 + n)))
    seen = seen[(slice(None), slice(None)) + tuple(slice(None, None, s) for s in stride)
                + tuple(slice(None, None, d) for d in dilation)]
    inner = [1] + list(range(2 + n, 2 + 2 * n))
    out = np.moveaxis(np.tensordot(seen, weight, axes=(inner, list(range(1, 2 + n)))), -1, 1)
    return out if bias is None else out + bias.reshape((1, -1) + (1,) * n)


_TABLE: Dict[str, Callable] = {
    "arange": _arange, "ones": _ones,
    "ones_like": lambda x, dtype=None, **_: np.ones(x.shape, _np_dtype(dtype) if dtype is not None else x.dtype),
    "sum": _sum, "cumsum": _cumsum, "convolution": _convolution,
    "add": _scaled(np.add), "sub": _scaled(np.subtract), "rsub": lambda a, b, alpha=1: _scaled(np.subtract)(b, a, alpha),
    "mul": lambda a, b: np.multiply(*_paired(a, b)), "neg": np.negative,
    "div": _binary("div", np.divide), "pow": _binary("pow", np.power),
    "reciprocal": _unary("reciprocal", lambda x: 1 / x),
    "exp": _unary("exp", np.exp), "log": _unary("log", np.log), "sqrt": _unary("sqrt", np.sqrt),
    "sin": _unary("sin", np.sin), "cos": _unary("cos", np.cos),
    "cat": lambda xs, dim=0: np.concatenate(_paired(*xs), axis=dim),
    "stack": lambda xs, dim=0: np.stack(_paired(*xs), axis=dim),
    "slice": _slice, "select": lambda x, dim, index: np.take(x, index, axis=dim),
    "unsqueeze": lambda x, dim: np.expand_dims(x, dim if dim >= 0 else dim + x.ndim + 1),
    "squeeze": lambda x, dim=None: np.squeeze(x) if dim is None else (np.squeeze(x, dim) if x.shape[dim] == 1 else x),
    "transpose": lambda x, a, b: np.swapaxes(x, a, b), "permute": lambda x, dims: np.transpose(x, dims),
    "expand": _expand, "repeat": lambda x, times: np.tile(x, times),
    "view": _view, "reshape": _view, "_unsafe_view": _view, "flatten": lambda x, start_dim=0, end_dim=-1: x.reshape(
        x.shape[:start_dim] + (-1,) + x.shape[(end_dim % max(x.ndim, 1)) + 1:]),
    "clone": lambda x, **_: np.array(x), "contiguous": lambda x, **_: np.ascontiguousarray(x),
    "detach": lambda x: x, "alias": lambda x: x, "to": _cast, "_to_copy": _cast,
}


def _name(op: str) -> str:
    return op.split("::")[-1].split(".")[0]


def operations() -> frozenset:
    """The names (without `aten::`) this module computes."""
    return frozenset(_TABLE)


def supports(op: str) -> bool:
    """Whether `evaluate` computes `op` (`aten::sin`, `sin`, `aten::add.Tensor` alike)."""
    return _name(op) in _TABLE


def evaluate(op: str, args: Sequence[Any] = (), kwargs: Optional[Mapping[str, Any]] = None) -> np.ndarray:
    """The result of one ATen operation on numpy arrays and Python numbers, on the host."""
    fn = _TABLE.get(_name(op))
    if fn is None:
        raise NotImplementedError(f"host_ops: {op} is not computed on the host (known: {', '.join(sorted(_TABLE))})")
    return np.asarray(fn(*args, **dict(kwargs or {})))


def host_decode_partial(q: np.ndarray, k: np.ndarray, v: np.ndarray, n_tokens: int, groups: int, scale: float,
                        scores_bytes: Optional[int] = None):
    """The attention of query rows `q` [H, D] over the `n_tokens` first positions of `k` [H / groups, cap, D] and `v`
    [H / groups, cap, D_v], float32 host arrays: (acc [H, D_v], m [H], l [H]), the unnormalised sum of exp(s - m) v, the
    highest score and the sum of exp(s - m), to join with the device's share. `scores_bytes`: the host memory the
    scores may take at once (None: unbounded)."""
    from nbxtensor._impl.ops.host_decode_partial import host_decode_partial as _fn
    return _fn(q, k, v, n_tokens, groups, scale, scores_bytes)
