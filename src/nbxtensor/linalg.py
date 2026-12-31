"""Linear algebra by name (`nbxtensor.linalg.norm`, `nbxtensor.linalg.vector_norm`): each name one call of the op
map (`ops.dispatch`), as `nbxtensor.functional`'s are."""
from __future__ import annotations

__all__ = ["norm", "vector_norm"]


def norm(x, ord=None, dim=None, keepdim: bool = False, dtype=None):
    """The vector or Frobenius norm of `x` along `dim` (`ord=None` or 'fro' defaults to L2, op `linalg_norm`)."""
    from nbxtensor.functional._door import _op
    return _op("linalg_norm")(x, ord, dim, keepdim, dtype)


def vector_norm(x, ord: float = 2.0, dim=None, keepdim: bool = False):
    """The `ord`-norm of `x`'s entries along `dim` (an int, a sequence of them; None or an empty sequence: every
    entry): ord 2 the Euclidean norm, 1 the sum of magnitudes, inf the largest magnitude, 0 the count of non-zeros,
    any other p (sum |x|^p)^(1/p) (op `linalg_vector_norm`)."""
    from nbxtensor.functional._door import _op
    return _op("linalg_vector_norm")(x, ord, dim, keepdim)
