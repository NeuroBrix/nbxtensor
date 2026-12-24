"""`Tensor.view` shows a strided tensor under another shape without a copy whenever strides can say it, and a product of a
batch by one matrix lays that matrix once, never once for each member of the batch. The bytes are the allocator's own
(`counted_allocations`); the values are numpy's.

What this test would do if the code were wrong: a view that makes its tensor row-major first allocates (red) and a write
through it never reaches the source (red); strides computed from the wrong axis show other values (red); a matrix copied
once for each member of the batch takes that many times its bytes (red); a cost that prices either differs from what the
allocator hands out (red)."""
import numpy as np
import pytest

from nbxtensor._impl.ops import _cost as C
from nbxtensor._impl.ops import linalg_wrappers as W
from nbxtensor.shape import contiguous_strides
from nbxtensor.tensor import Tensor

pytestmark = pytest.mark.usefixtures("needs_device")


def _on(a):
    return Tensor.from_numpy(a).to_device(0)


def _buffers(sizes):
    """What was allocated for values: the few words a strided copy passes its kernel (its strides, 24 bytes) set apart."""
    return [n for n in sizes if n > 64]


def _numbers(*shape, dtype=np.float32):
    return np.random.default_rng(7).standard_normal(shape).astype(dtype)


#: name: (the source's shape, the reading of it, the shape asked); each reading works on a Tensor and on an array alike
VIEWS = {
    "turned, a width split": ((6, 4, 10), lambda x: x.transpose(0, 1) if isinstance(x, Tensor) else x.swapaxes(0, 1), (4, 6, 2, 5)),
    "cut, the rows folded": ((3, 8, 20), lambda x: x[:, :, :10], (24, 10)),
    "cut in the rows, the width split": ((3, 8, 20), lambda x: x[:, 2:6], (3, 4, 4, 5)),
    "stretched, the width split": ((3, 1, 20),
                                   lambda x: x.expand(3, 7, 20) if isinstance(x, Tensor) else np.broadcast_to(x, (3, 7, 20)),
                                   (3, 7, 4, 5)),
    "turned, an axis of one added": ((6, 10), lambda x: x.t() if isinstance(x, Tensor) else x.T, (10, 1, 6)),
}


@pytest.mark.parametrize("name", sorted(VIEWS))
def test_a_view_strides_can_say_copies_nothing(name, counted_allocations):
    shape, read, asked = VIEWS[name]
    a = _numbers(*shape)
    x = read(_on(a))
    assert not x.is_contiguous()
    sizes = counted_allocations()
    v = x.view(*asked)
    assert list(sizes) == []
    assert tuple(v.shape) == asked and v.data_ptr() == x.data_ptr()
    assert np.array_equal(v.contiguous().numpy(), read(a).reshape(asked))


def test_a_view_no_strides_can_say_is_one_copy(counted_allocations):
    a = _numbers(6, 10)
    x = _on(a).t()
    sizes = counted_allocations()
    v = x.view(60)
    assert _buffers(sizes) == [a.nbytes]
    assert np.array_equal(v.numpy(), a.T.reshape(60))


def test_a_reshape_of_a_strided_tensor_stays_row_major(counted_allocations):
    """`reshape` is the caller's way to a row-major result: it copies where `view` would not."""
    a = _numbers(6, 4, 10)
    x = _on(a).transpose(0, 1)
    sizes = counted_allocations()
    r = x.reshape(4, 6, 2, 5)
    assert _buffers(sizes) == [a.nbytes] and tuple(r.stride()) == tuple(contiguous_strides((4, 6, 2, 5)))
    assert np.array_equal(r.numpy(), a.swapaxes(0, 1).reshape(4, 6, 2, 5))


def test_a_write_through_a_view_of_a_strided_tensor_reaches_its_source():
    a = _numbers(6, 4, 10)
    source = _on(a)
    source.transpose(0, 1).view(4, 6, 2, 5)[1].fill_(3.0)
    a[:, 1] = 3.0
    assert np.array_equal(source.numpy(), a)


def test_a_view_of_another_count_is_refused_on_a_strided_tensor():
    with pytest.raises((RuntimeError, ValueError)):
        _on(_numbers(6, 10)).t().view(7, 9)


B, M, K, N = 6, 40, 48, 64
OUT, MATRIX = B * M * N * 4, K * N * 4


def _turned(a):
    """The same matrix lying turned in memory."""
    return _on(np.ascontiguousarray(a.swapaxes(-1, -2))).transpose(-1, -2)


#: name: (what runs, the bytes it allocates); `x` the batch [B, M, K], `w` one matrix [K, N], both arrays
PRODUCTS = {
    "matmul by a dense matrix": (lambda x, w: W.matmul_wrapper(_on(x), _on(w)), [OUT]),
    "matmul by a turned matrix": (lambda x, w: W.matmul_wrapper(_on(x), _turned(w)), [MATRIX, OUT]),
    "linear": (lambda x, w: W.linear_wrapper(_on(x), _on(np.ascontiguousarray(w.T))), [MATRIX, OUT]),
    "matmul, two axes of batch": (lambda x, w: W.matmul_wrapper(_on(x.reshape(2, 3, M, K)), _on(w)), [OUT]),
    "matmul by a batch of one": (lambda x, w: W.matmul_wrapper(_on(x.reshape(2, 3, M, K)), _turned(w[None, None])),
                                 [MATRIX, OUT]),
    "bmm, one matrix spread": (lambda x, w: W.bmm(_on(x), _on(w[None]).expand(B, K, N)), [OUT]),
    "bmm, a turned one walked": (lambda x, w: W.bmm(_on(x), _turned(w[None]).expand(B, K, N), allow_strided_b=True), [OUT]),
    "baddbmm": (lambda x, w: W.baddbmm_wrapper(_on(np.zeros((B, M, N), np.float32)), _on(x),
                                               _turned(w[None]).expand(B, K, N)), [MATRIX, OUT]),
}


@pytest.mark.parametrize("name", sorted(PRODUCTS))
def test_a_product_by_one_matrix_lays_it_once(name, counted_allocations):
    """The uploads of the arrays are counted with the product's own allocations: each is taken off the list."""
    run, want = PRODUCTS[name]
    x, w = _numbers(B, M, K), _numbers(K, N)
    run(x, w)                       # a key met for the first time may be swept, on operands of the sweep's own
    sizes = counted_allocations()
    got = run(x, w)
    made = _buffers(sizes)
    for upload in ([B * M * N * 4] if name == "baddbmm" else []) + [x.nbytes, w.nbytes]:
        made.remove(upload)
    assert made == want
    assert np.allclose(got.numpy().reshape(B, M, N), np.matmul(x, w), atol=2e-4)


@pytest.mark.parametrize("name", ["matmul by a turned matrix", "linear", "baddbmm"])
def test_the_matrix_laid_once_gives_the_bytes_of_a_copy_for_each(name):
    run, _want = PRODUCTS[name]
    x, w = _numbers(B, M, K), _numbers(K, N)
    each = W.bmm(_on(x), _on(np.ascontiguousarray(np.broadcast_to(w, (B, K, N)))))
    assert run(x, w).numpy().tobytes() == each.numpy().tobytes()


def _spec(t):
    return C.Spec(tuple(t.shape), tuple(t.stride()), t.nbx_dtype.name)


@pytest.mark.parametrize("dtype", [np.float32, np.float16])
@pytest.mark.parametrize("walked", [False, True])
@pytest.mark.parametrize("side", ["a", "b", "neither"])
@pytest.mark.parametrize("lies", ["dense", "turned"])
def test_the_price_of_a_product_is_what_it_allocates(lies, side, walked, dtype, counted_allocations):
    lay = _turned if lies == "turned" else _on
    a, b = _numbers(B, M, K, dtype=dtype), _numbers(B, K, N, dtype=np.float32)
    ta = lay(a[:1]).expand(B, M, K) if side == "a" else lay(a)
    tb = lay(b[:1]).expand(B, K, N) if side == "b" else lay(b)
    W.bmm(ta, tb, allow_strided_b=walked)       # the key's first launch may sweep it
    sizes = counted_allocations()
    W.bmm(ta, tb, allow_strided_b=walked)
    cost = W.bmm_cost(_spec(ta), _spec(tb), allow_strided_b=walked)
    assert [x.nbytes for x in cost.buffers] == _buffers(sizes)


UNIT = {"mm": [{"block_m": 16}], "operand_dtype": "float16",
        "fp32_split": {"mm": [{"block_m": 16}], "operands": ["float32"]}}


@pytest.mark.parametrize("side", ["a", "b"])
def test_on_the_unit_a_turned_matrix_spread_over_the_batch_is_laid_once(side):
    a, b = C.Spec.contiguous((B, M, K), "float16"), C.Spec.contiguous((B, K, N), "float16")
    if side == "a":
        a = C.Spec((B, M, K), (0, 1, M), "float16")
    else:
        b = C.Spec((B, K, N), (0, 1, K), "float16")
    cost = W.bmm_cost(a, b, native_bf16=False, force_accum=False, unit=UNIT)
    assert [x.nbytes for x in cost.buffers if not x.returned] == [{"a": M * K, "b": K * N}[side] * 2]


@pytest.mark.parametrize("side", ["a", "b"])
def test_off_the_unit_a_matrix_widened_for_the_batch_is_widened_once(side):
    """fp16 operands on hardware without native bf16: each is widened, the one spread over the batch as one matrix."""
    one = {"a": C.Spec((B, M, K), (0, K, 1), "float16"), "b": C.Spec((B, K, N), (0, N, 1), "float16")}
    full = {"a": C.Spec.contiguous((B, M, K), "float16"), "b": C.Spec.contiguous((B, K, N), "float16")}
    cost = W.bmm_cost(*({**full, side: one[side]}[s] for s in "ab"), native_bf16=False, force_accum=True, unit=None)
    sizes = {"a": M * K * 4, "b": K * N * 4}
    held = [x.nbytes for x in cost.buffers if not x.returned]
    assert held == [sizes[s] * (1 if s == side else B) for s in "ab"]
