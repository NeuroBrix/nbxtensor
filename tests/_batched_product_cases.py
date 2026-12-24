"""The products `test_no_batched_product_contradicts_an_assumption_of_its_kernel` runs, on a device and on Triton's
interpreter (`_batched_product_interpreter_run.py`): the same operands, written once. Each run hands in one operand,
both or none as ONE matrix stretched over the batch by the caller."""
import numpy as np

from nbxtensor._impl.ops import linalg_wrappers as W
from nbxtensor.tensor import Tensor

#: (M, K, N): an inner axis of one element on each side of the product, on both, and none
SHAPES = {"N=1": (5, 7, 1), "K=1": (5, 1, 6), "K=1 N=1": (5, 1, 1), "M=1": (1, 7, 6), "M=1 K=1": (1, 1, 6),
          "all 1": (1, 1, 1), "none of 1": (5, 7, 6)}
BATCHES = (1, 3)


def numbers(*shape):
    return np.random.default_rng(11).standard_normal(shape).astype(np.float32)


def _bmm(a, b, on):
    return W.bmm(a, b)


def _bmm_walked(a, b, on):
    return W.bmm(a, b, allow_strided_b=True)


def _baddbmm(a, b, on):
    return W.baddbmm_wrapper(on(np.zeros((a.shape[0], a.shape[1], b.shape[2]), np.float32)), a, b)


OPS = {"bmm": _bmm, "bmm, b walked": _bmm_walked, "baddbmm": _baddbmm}


def _stretched(name):
    """(run on the operands as a caller stretches them, the same operands as full arrays) of the case `name`."""
    op, side, batch, shape = name.split(" | ")
    B, (M, K, N) = int(batch), SHAPES[shape]
    a, b = numbers(B, M, K), numbers(B, K, N)
    a, b = (np.repeat(x[:1], B, 0) if s in side.split(" and ") else x for s, x in (("a", a), ("b", b)))

    def run(on):
        ta, tb = (on(x[:1].copy()).expand(*x.shape) if s in side.split(" and ") else on(x)
                  for s, x in (("a", a), ("b", b)))
        return OPS[op](ta, tb, on)
    return run, a, b


def _by_one_matrix(name):
    """`matmul` and `linear` of a batch by one matrix, which the library itself stretches."""
    op, _side, batch, shape = name.split(" | ")
    B, (M, K, N) = int(batch), SHAPES[shape]
    a, w = numbers(B, M, K), numbers(K, N)
    run = {"matmul": lambda on: W.matmul_wrapper(on(a), on(w)),
           "linear": lambda on: W.linear_wrapper(on(a), on(np.ascontiguousarray(w.T)))}[op]
    return run, a, np.repeat(w[None], B, 0)


def _repeated_inside(name):
    """`b` walked by its steps, one of its rows or columns repeated by the caller."""
    _op, side, batch, _shape = name.split(" | ")
    B, (M, K, N) = int(batch), SHAPES["none of 1"]
    a, one = numbers(B, M, K), numbers(B, *((1, N) if side == "row of b" else (K, 1)))
    return (lambda on: W.bmm(on(a), on(one).expand(B, K, N), allow_strided_b=True)), a, \
        np.ascontiguousarray(np.broadcast_to(one, (B, K, N)))


CASES = {f"{op} | {side} | {B} | {shape}": _stretched
         for op in OPS for side in ("a", "b", "a and b", "none") for B in BATCHES for shape in SHAPES}
CASES.update({f"{op} | w | {B} | {shape}": _by_one_matrix
              for op in ("matmul", "linear") for B in BATCHES for shape in SHAPES})
CASES.update({f"bmm, b walked | {side} of b | {B} | none of 1": _repeated_inside
              for side in ("row", "column") for B in BATCHES})


def case(name):
    """(run(on) -> the product, the full array of `a`, the full array of `b`); `on` places an array."""
    return CASES[name](name)
