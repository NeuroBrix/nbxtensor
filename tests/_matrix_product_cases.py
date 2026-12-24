"""The products `test_no_matrix_product_contradicts_an_assumption_of_its_kernel` runs, on a device and on Triton's
interpreter (`_matrix_product_interpreter_run.py`): the same operands, written once. Each run hands in one operand,
several or none as the caller stretches them: ONE matrix over the batch, or a matrix of `mm` and `addmm` over itself
(a step of 0 on each axis of one element)."""
import numpy as np

from nbxtensor._impl.ops import linalg_wrappers as W
from nbxtensor.tensor import Tensor

#: (M, K, N): an inner axis of one element on each side of the product, on both, and none
SHAPES = {"N=1": (5, 7, 1), "K=1": (5, 1, 6), "K=1 N=1": (5, 1, 1), "M=1": (1, 7, 6), "M=1 K=1": (1, 1, 6),
          "all 1": (1, 1, 1), "none of 1": (5, 7, 6)}
BATCHES = (1, 3)
#: the rows of `mm` and `addmm` that reach their kernels: up to 4 run as matrix-vector products
ROWS = tuple(shape for shape, (M, _K, _N) in SHAPES.items() if M > 4)


def numbers(*shape):
    return np.random.default_rng(11).standard_normal(shape).astype(np.float32)


def _bmm(a, b, on):
    return W.bmm(a, b)


def _bmm_walked(a, b, on):
    return W.bmm(a, b, allow_strided_b=True)


def _baddbmm(a, b, on):
    return W.baddbmm_wrapper(on(np.zeros((a.shape[0], a.shape[1], b.shape[2]), np.float32)), a, b)


OPS = {"bmm": _bmm, "bmm, b walked": _bmm_walked, "baddbmm": _baddbmm}


def _batch(run, a, b):
    """The case of a batched product: beside `run`, `bmm` of the same operands as full arrays, and numpy's product."""
    return run, lambda on: W.bmm(on(a), on(b)), np.matmul(a, b)


def _stretched(name):
    """`a`, `b`, both or none handed in as one matrix the caller stretches over the batch."""
    op, side, batch, shape = name.split(" | ")
    B, (M, K, N) = int(batch), SHAPES[shape]
    a, b = numbers(B, M, K), numbers(B, K, N)
    a, b = (np.repeat(x[:1], B, 0) if s in side.split(" and ") else x for s, x in (("a", a), ("b", b)))

    def run(on):
        ta, tb = (on(x[:1].copy()).expand(*x.shape) if s in side.split(" and ") else on(x)
                  for s, x in (("a", a), ("b", b)))
        return OPS[op](ta, tb, on)
    return _batch(run, a, b)


def _by_one_matrix(name):
    """`matmul` and `linear` of a batch by one matrix, which the library itself stretches."""
    op, _side, batch, shape = name.split(" | ")
    B, (M, K, N) = int(batch), SHAPES[shape]
    a, w = numbers(B, M, K), numbers(K, N)
    run = {"matmul": lambda on: W.matmul_wrapper(on(a), on(w)),
           "linear": lambda on: W.linear_wrapper(on(a), on(np.ascontiguousarray(w.T)))}[op]
    return _batch(run, a, np.repeat(w[None], B, 0))


def _repeated_inside(name):
    """`b` walked by its steps, one of its rows or columns repeated by the caller."""
    _op, side, batch, _shape = name.split(" | ")
    B, (M, K, N) = int(batch), SHAPES["none of 1"]
    a, one = numbers(B, M, K), numbers(B, *((1, N) if side == "row of b" else (K, 1)))
    return _batch(lambda on: W.bmm(on(a), on(one).expand(B, K, N), allow_strided_b=True), a,
                  np.ascontiguousarray(np.broadcast_to(one, (B, K, N))))


def _of_two_matrices(name):
    """`mm` or `addmm`, in one launch or in bands of two rows (the last holds one): the operands `side` names are
    stretched by the caller, or `b` shows one row or one column several times, or the bias one number."""
    op, side, rows, shape = name.split(" | ")
    M, K, N = SHAPES[shape]
    sides = side.split(" and ")
    held = {"a": numbers(M, K), "bias": numbers(1, 1 if "bias" in sides else N),
            "b": numbers(1 if "row of b" in sides else K, 1 if "column of b" in sides else N)}
    full = {k: np.ascontiguousarray(np.broadcast_to(held[k], s)) for k, s in
            (("a", (M, K)), ("b", (K, N)), ("bias", (1, N)))}

    def product(a, b, bias):
        whole = W._NBX_MM_MAX_OUTPUT_ELEMS
        W._NBX_MM_MAX_OUTPUT_ELEMS = 2 * N if rows == "bands" else whole
        try:
            return W.mm(a, b) if op == "mm" else W.addmm(bias, a, b)
        finally:
            W._NBX_MM_MAX_OUTPUT_ELEMS = whole

    def run(on):
        return product(*(on(held[k]).expand(*full[k].shape) if any(s.split(" of ")[-1] == k for s in sides)
                         else on(held[k]) for k in ("a", "b", "bias")))
    return run, lambda on: product(*(on(full[k]) for k in ("a", "b", "bias"))), \
        full["a"] @ full["b"] + (full["bias"] if op == "addmm" else 0)


CASES = {f"{op} | {side} | {B} | {shape}": _stretched
         for op in OPS for side in ("a", "b", "a and b", "none") for B in BATCHES for shape in SHAPES}
CASES.update({f"{op} | w | {B} | {shape}": _by_one_matrix
              for op in ("matmul", "linear") for B in BATCHES for shape in SHAPES})
CASES.update({f"bmm, b walked | {side} of b | {B} | none of 1": _repeated_inside
              for side in ("row", "column") for B in BATCHES})
CASES.update({f"{op} | {side} | {rows} | {shape}": _of_two_matrices
              for op, more in (("mm", ()), ("addmm", ("bias", "a and b and bias")))
              for side in ("a", "b", "a and b", "row of b", "column of b", "none") + more
              for rows in ("one launch", "bands") for shape in ROWS})


def case(name):
    """(run(on) -> the product, the same one of row-major operands (on), numpy's); `on` places an array."""
    return CASES[name](name)
