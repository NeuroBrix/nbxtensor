"""The products `test_a_product_reads_no_operand_past_its_end` runs, on a device and on Triton's interpreter
(`_matrix_product_interpreter_run.py shapes`): every shape ATen spreads a bias from, and every pair of leading dims
`matmul` broadcasts. The operand under test is a view over a longer memory whose rest holds `BEYOND`: a value read past
its end shows in the product."""
import itertools

import numpy as np

from nbxtensor._impl.ops import elementwise_wrappers as E
from nbxtensor._impl.ops import linalg_wrappers as W

BEYOND = 1.0e4
B, M, K, N = 3, 5, 7, 6
BETA, ALPHA = 0.5, 2.0
#: every shape `aten::expand` spreads over [B, M, N]
BIASES = [shape for rank in range(4) for shape in itertools.product(*((1, d) for d in (B, M, N)[3 - rank:]))]
LEADS = [((2, 3), (2, 3)), ((2, 1), (1, 3)), ((1, 3), (2, 1)), ((2, 3), (3,)), ((3,), (2, 3)), ((2, 3), (1,)),
         ((1, 1), (2, 3)), ((2, 1), (2, 3)), ((2, 3), (2, 1)), ((1,), (1, 1)),
         ((1,), (3,)), ((3,), (1,)), ((), (3,)), ((), (2, 3)), ((3,), ()), ((2, 3), ())]


def numbers(*shape):
    return np.random.default_rng(int(np.prod(shape)) + len(shape)).standard_normal(shape).astype(np.float32)


def guarded(on, x):
    """`x` placed by `on` at the head of a longer memory."""
    flat = np.concatenate([np.ravel(x), np.full(64, BEYOND, np.float32)]).astype(np.float32)
    return on(flat).narrow(0, 0, x.size).view(*x.shape)


def _baddbmm(shape):
    bias, a, b = numbers(*shape), numbers(B, M, K), numbers(B, K, N)
    return (lambda on: W.baddbmm_wrapper(guarded(on, bias), guarded(on, a), guarded(on, b), beta=BETA, alpha=ALPHA),
            lambda t: t.baddbmm(*map(t.from_numpy, (bias, a, b)), beta=BETA, alpha=ALPHA))


def _addmv(shape):
    bias, a, x = numbers(*shape), numbers(N, K), numbers(K)
    return (lambda on: W.addmv_wrapper(guarded(on, bias), guarded(on, a), guarded(on, x), beta=BETA, alpha=ALPHA),
            lambda t: t.addmv(*map(t.from_numpy, (bias, a, x)), beta=BETA, alpha=ALPHA))


def _addr(shape):
    bias, x, y = numbers(*shape), numbers(M), numbers(N)
    return (lambda on: E.addr_wrapper(guarded(on, bias), guarded(on, x), guarded(on, y), beta=BETA, alpha=ALPHA),
            lambda t: t.addr(*map(t.from_numpy, (bias, x, y)), beta=BETA, alpha=ALPHA))


def _mv(_shape):
    a, x = numbers(N, K), numbers(K)
    return lambda on: W.mv_wrapper(guarded(on, a), guarded(on, x)), lambda t: t.mv(*map(t.from_numpy, (a, x)))


def _gemv_rows(rows):
    a, x = numbers(N, K), numbers(*rows, K)

    def run(on):
        out = on(np.zeros((*rows, N), np.float32))
        W.gemv_rows_wrapper(guarded(on, a), guarded(on, x), out)
        return out
    return run, lambda t: t.from_numpy(x) @ t.from_numpy(a).T


def _dot(length):
    x, y = numbers(*length), numbers(*length)[::-1].copy()
    return lambda on: W.dot_wrapper(guarded(on, x), guarded(on, y)), lambda t: t.dot(*map(t.from_numpy, (x, y)))


def _matmul(leads):
    a, b = numbers(*leads[0], M, K), numbers(*leads[1], K, N)
    return (lambda on: W.matmul_wrapper(guarded(on, a), guarded(on, b)),
            lambda t: t.matmul(*map(t.from_numpy, (a, b))))


SHAPE_CASES = {f"{op.__name__[1:]} {shape}": (op, shape) for op, shapes in (
    (_baddbmm, BIASES), (_addmv, [(), (1,), (N,)]),
    (_addr, [(), (1,), (N,), (1, 1), (M, 1), (1, N), (M, N)]),
    (_mv, [()]), (_gemv_rows, [(2,), (8,)]), (_dot, [(1,), (7,)]),
    (_matmul, LEADS)) for shape in shapes}


def shape_case(name):
    """(run(on) -> the library's product, its operands placed by `on`; aten(torch) -> ATen's of the same numbers)."""
    op, shape = SHAPE_CASES[name]
    return op(shape)
