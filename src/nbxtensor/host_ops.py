"""ATen operations computed on the host processor, on numpy arrays, at the width each array has.

What a graph computes from its shapes alone (a position table: a range, its powers, their sines) needs no device. On a
device whose kernels hold no float64 it is also the only place such a table is exact. `evaluate` computes one operation:

    from nbxtensor import host_ops
    t = host_ops.evaluate("aten::arange", (0, 28, 1), {"dtype": "float64"})
    t = host_ops.evaluate("aten::div", (t, 28.0))

A number beside an array takes the array's dtype, as ATen's scalars do; two arrays take the wider of the two. An
operation the table does not hold is refused by name (`supports` asks first), never sent elsewhere.
"""
from __future__ import annotations

from typing import Any, Callable, Dict, Mapping, Optional, Sequence

import numpy as np

__all__ = ["evaluate", "supports", "operations"]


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


def _scaled(fn: Callable) -> Callable:
    return lambda a, b, alpha=1: fn(a, b if alpha == 1 else b * alpha)


def _unary(name: str, fn: Callable) -> Callable:
    return lambda x: fn(_floating(x, name))


def _binary(name: str, fn: Callable) -> Callable:
    return lambda a, b: fn(_floating(a, name), _floating(b, name))


_TABLE: Dict[str, Callable] = {
    "arange": _arange,
    "add": _scaled(np.add), "sub": _scaled(np.subtract), "rsub": lambda a, b, alpha=1: b - a * alpha,
    "mul": np.multiply, "neg": np.negative,
    "div": _binary("div", np.divide), "pow": _binary("pow", np.power),
    "reciprocal": _unary("reciprocal", lambda x: 1 / x),
    "exp": _unary("exp", np.exp), "log": _unary("log", np.log), "sqrt": _unary("sqrt", np.sqrt),
    "sin": _unary("sin", np.sin), "cos": _unary("cos", np.cos),
    "cat": lambda xs, dim=0: np.concatenate(list(xs), axis=dim),
    "stack": lambda xs, dim=0: np.stack(list(xs), axis=dim),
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
