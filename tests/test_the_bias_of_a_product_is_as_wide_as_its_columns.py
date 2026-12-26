"""`addmm` reads its bias N columns wide: one number ([], [1], [1, 1]), or one per row ([M, 1]) at the few rows served
one by one, is spread over the N columns as `aten::addmm` does; any other width is refused, the shape and N named, by
the wrapper and by its cost alike.

What this test would do if the code were wrong: a bias of one number handed to the kernel as it is makes it read the
elements that follow in the buffer, set here to a value no result can hide (red); a bias of K numbers with K neither 1
nor N computes something instead of being refused (red); a cost that forgets the spread copy announces too few bytes
(red, `test_the_price_of_a_matrix_product_is_what_it_allocates`)."""
from types import SimpleNamespace

import numpy as np
import pytest

from nbxtensor import DType
from nbxtensor._impl.ops import _cost as C, linalg_wrappers as W
from nbxtensor.tensor import Tensor

K, N = 7, 6
BEYOND = 1.0e4          #: what lies in the buffer after the bias


def _bias(shape, dtype):
    """(the bias on the device, cut out of a buffer holding `BEYOND` past it, its numbers)."""
    want = np.arange(1, 1 + int(np.prod(shape, dtype=int)), dtype=dtype).reshape(shape)
    if len(shape) < 2:
        held = np.full(4 * N, BEYOND, dtype)
        held[:want.size] = want.ravel()
        cut = Tensor.from_numpy(held).to_device(0).narrow(0, 0, want.size)
        return (cut if shape else cut.select(0, 0)), want
    held = np.full((shape[0], 4 * N), BEYOND, dtype)
    held[:, :shape[1]] = want
    return Tensor.from_numpy(held).to_device(0).narrow(1, 0, shape[1]), want


@pytest.mark.usefixtures("needs_device")
@pytest.mark.parametrize("dtype", [np.float32, np.float16])
@pytest.mark.parametrize("beta, alpha", [(1.0, 1.0), (0.5, 2.0)])
@pytest.mark.parametrize("M, shape", [(M, s) for M in (1, 3, 4, 5, 33) for s in ((), (1,), (1, 1), (N,), (1, N))]
                         + [(M, (M, c)) for M in (3, 4) for c in (1, N)])
def test_a_bias_is_spread_over_the_columns(M, shape, beta, alpha, dtype):
    rng = np.random.default_rng(5)
    a, b = (rng.integers(-3, 4, s).astype(dtype) for s in ((M, K), (K, N)))     # whole numbers: every width is exact
    bias, want = _bias(shape, dtype)
    assert tuple(bias.shape) == shape
    got = W.addmm(bias, *(Tensor.from_numpy(x).to_device(0) for x in (a, b)), beta=beta, alpha=alpha).numpy()
    np.testing.assert_array_equal(got, np.broadcast_to(beta * want + alpha * (a @ b), (M, N)))


@pytest.mark.cardless
@pytest.mark.parametrize("M, shape, says", [
    (3, (4,), "4 columns, the product N = 6"), (33, (4,), "4 columns, the product N = 6"),
    (3, (1, 2), "2 columns, the product N = 6"), (33, (1, 7), "7 columns, the product N = 6"),
    (3, (3, 5), "5 columns, the product N = 6"), (33, (0,), "0 columns, the product N = 6"),
    (3, (2, 6), "does not spread over a product [3, 6]"), (33, (2, 1), "does not spread over a product [33, 6]"),
    (3, (1, 1, 6), "does not spread over a product [3, 6]"),
    (33, (33, 1), "per-row bias (33, 1) is served at M <= 4 only"),
    (5, (5, 6), "per-row bias (5, 6) is served at M <= 4 only")])
def test_another_shape_is_refused_by_the_product_and_by_its_cost(M, shape, says, monkeypatch):
    monkeypatch.setattr(W._core, "_ensure_cuda", lambda t: t)
    monkeypatch.setattr(W._core, "_compute", lambda: SimpleNamespace(native_bf16=False))
    f32, shapes = DType.float32, (shape, (M, K), (K, N))
    with pytest.raises(ValueError) as product:
        W.addmm(*(SimpleNamespace(nbx_dtype=f32, shape=s, ndim=len(s)) for s in shapes))
    with pytest.raises(ValueError) as cost:
        W.addmm_cost(*(C.Spec.contiguous(s, f32.name) for s in shapes))
    assert says in str(product.value) and str(shape) in str(product.value)
    assert str(cost.value) == str(product.value).replace("addmm:", "addmm_cost:", 1)
