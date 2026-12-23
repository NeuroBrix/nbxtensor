"""An operation on whole numbers computes on whole numbers: none passes through float32, where 2 ** 24 + 1 is 2 ** 24.

Before: the number beside a tensor, the quotient of a remainder, the powers, the roundings, the trace and the values of a
top-k went through float32, and a maximum over whole numbers started from an infinity that names none of them. `argmax`
along an axis other than the last read the last one, whatever the dtype."""
import numpy as np
import pytest

pytest.importorskip("triton")

import nbxtensor as nt  # noqa: E402
from nbxtensor._impl.ops import wrappers as W  # noqa: E402
from nbxtensor._impl.ops.elementwise_wrappers import add_inplace_nbx  # noqa: E402
from nbxtensor._impl.ops.index_wrappers import masked_fill  # noqa: E402

card = pytest.mark.usefixtures("needs_device")
S = 2 ** 24 + 1


def _numbers(dtype, shape=(6, 700), seed=3849):
    rng = np.random.default_rng(seed)
    x = (rng.integers(2 ** 24, 2 ** (40 if dtype == "int64" else 27), shape) | 1) * rng.choice([-1, 1], shape)
    x[..., :4] = [S - 1, S, S + 1, -S]
    return x.astype(dtype)


BESIDE_A_NUMBER = {
    "add": (lambda x: nt.add(x, S), lambda x: x + S), "add alpha": (lambda x: nt.add(x, S, alpha=3), lambda x: x + 3 * S),
    "sub": (lambda x: nt.sub(x, S), lambda x: x - S), "mul": (lambda x: nt.mul(x, 3), lambda x: x * 3),
    "rsub": (lambda x: S - x, lambda x: S - x),
    "add_": (lambda x: add_inplace_nbx(x, nt.full_like(x, 3), alpha=S), lambda x: x + 3 * S),
    "remainder": (lambda x: nt.remainder(x, S), lambda x: x % S),
    "remainder <0": (lambda x: nt.remainder(x, -S), lambda x: x % -S),
    "eq": (lambda x: nt.eq(x, S), lambda x: x == S), "ne": (lambda x: nt.ne(x, S), lambda x: x != S),
    "gt": (lambda x: nt.gt(x, S), lambda x: x > S), "ge": (lambda x: nt.ge(x, S), lambda x: x >= S),
    "lt": (lambda x: nt.lt(x, S), lambda x: x < S), "le": (lambda x: nt.le(x, S), lambda x: x <= S),
    "clamp": (lambda x: nt.clamp(x, -S, S), lambda x: np.clip(x, -S, S)),
    "masked_fill": (lambda x: masked_fill(x, nt.gt(x, 0), S), lambda x: np.where(x > 0, S, x)),
    "pad": (lambda x: nt.pad(x, (2, 3), value=S), lambda x: np.pad(x, ((0, 0), (2, 3)), constant_values=S)),
    "pad 2d": (lambda x: nt.pad(x.view((1, 6, 70, 10)), (1, 2, 3, 0), value=S),
               lambda x: np.pad(x.reshape(1, 6, 70, 10), ((0, 0), (0, 0), (3, 0), (1, 2)), constant_values=S)),
    "pad 3d": (lambda x: nt.pad(x.view((6, 70, 10)), (0, 1, 2, 0, 1, 1), value=S),
               lambda x: np.pad(x.reshape(6, 70, 10), ((1, 1), (2, 0), (0, 1)), constant_values=S)),
}
ALONE = {
    "floor": (nt.floor, lambda x: x), "ceil": (nt.ceil, lambda x: x), "round": (nt.round, lambda x: x),
    "trunc": (nt.trunc, lambda x: x), "nan_to_num": (nt.nan_to_num, lambda x: x),
    "pow": (lambda x: nt.pow(nt.remainder(x, 1001), 3), lambda x: (x % 1001) ** 3),
    "pow 0": (lambda x: nt.pow(x, 0), np.ones_like),
    "tril": (nt.tril, np.tril), "triu": (nt.triu, np.triu),
    "trace": (nt.trace, lambda x: np.trace(x.astype(np.int64))),
    "topk": (lambda x: nt.topk(x, 5, -1)[0], lambda x: -np.sort(-x, -1)[:, :5]),
    "topk least": (lambda x: nt.topk(x, 5, -1, largest=False)[0], lambda x: np.sort(x, -1)[:, :5]),
}


@card
@pytest.mark.parametrize("dtype", ["int64", "int32"])
@pytest.mark.parametrize("name", [*BESIDE_A_NUMBER, *ALONE])
def test_whole_numbers_stay_whole(name, dtype):
    ours, theirs = {**BESIDE_A_NUMBER, **ALONE}[name]
    x = _numbers(dtype)
    want = np.asarray(theirs(x))
    got = ours(nt.tensor(x.copy())).numpy()
    assert np.array_equal(got, want if want.dtype == bool or name == "trace" else want.astype(dtype))


@card
@pytest.mark.parametrize("dtype", ["int64", "int32"])
@pytest.mark.parametrize("name, theirs", [("eq", np.equal), ("ne", np.not_equal), ("gt", np.greater), ("ge", np.greater_equal),
                                          ("lt", np.less), ("le", np.less_equal)])
def test_two_tensors_of_whole_numbers_are_compared_whole(name, theirs, dtype):
    x = _numbers(dtype)
    y = x + np.random.default_rng(1).integers(-1, 2, x.shape).astype(dtype)
    assert np.array_equal(getattr(nt, name)(nt.tensor(x), nt.tensor(y)).numpy(), theirs(x, y))


@card
@pytest.mark.parametrize("name", ["add", "sub", "mul", "remainder"])
def test_a_whole_number_held_by_the_device_stays_whole(name):
    x, s = _numbers("int64") % 2 ** 30, np.array(S)
    want = {"add": x + s, "sub": x - s, "mul": x * s, "remainder": x % s}[name]
    assert np.array_equal(getattr(nt, name)(nt.tensor(x), nt.tensor(s)).numpy(), want)


@card
@pytest.mark.parametrize("dtype", ["int32", "uint8", "bool"])
def test_a_running_sum_of_small_whole_numbers_is_int64(dtype):
    x = (np.random.default_rng(3849).integers(0, 2 ** 27, (6, 700)) >> (0 if dtype == "int32" else 20)).astype(dtype)
    got = nt.cumsum(nt.tensor(x), 1).numpy()
    assert got.dtype == np.int64 and np.array_equal(got, np.cumsum(x, 1, dtype=np.int64))


@card
@pytest.mark.parametrize("divisor", [7, 50, 1])
def test_the_remainder_of_bytes(divisor):
    x = np.arange(256, dtype=np.uint8)
    assert np.array_equal(nt.remainder(nt.tensor(x), divisor).numpy(), x % divisor)


@card
@pytest.mark.parametrize("dtype, answer", [("uint8", np.uint8), ("int64", np.bool_), ("bool", np.bool_)])
def test_any_and_all_over_bytes_answer_bytes(dtype, answer):
    x = np.array([[0, 0, 0], [2, 0, 128], [1, 2, 3]]).astype(dtype)
    for ours, theirs in ((nt.any, np.any), (nt.all, np.all)):
        got = ours(nt.tensor(x), 1).numpy()
        assert got.dtype == answer and np.array_equal(got.astype(bool), theirs(x, axis=1))


@card
def test_the_remainder_of_two_whole_tensors_has_the_sign_of_the_divisor():
    x, y = _numbers("int64"), _numbers("int64", seed=1)
    assert np.array_equal(nt.remainder(nt.tensor(x), nt.tensor(y)).numpy(), x % y)


@card
@pytest.mark.parametrize("dtype", ["int64", "int32", "uint8", "float32"])
@pytest.mark.parametrize("dim", [None, 0, 1, 2])
@pytest.mark.parametrize("name", ["max", "min", "argmax", "argmin"])
def test_an_extreme_is_found_along_every_axis(name, dim, dtype):
    x = np.random.default_rng(3849).permutation(5 * 7 * 6).reshape(5, 7, 6)          # one extreme per slice, no tie
    x = x if dtype == "uint8" else -x - 3                                            # all negative: 0 would show
    if dtype == "int64":
        x = x - 2 ** 40
    x = x.astype(dtype)
    got = getattr(nt, name)(nt.tensor(x)) if dim is None else getattr(nt, name)(nt.tensor(x), dim)
    values = got[0] if isinstance(got, tuple) else got                               # max and min also give the place
    assert np.array_equal(values.numpy(), getattr(np, name)(x, axis=dim))
    if name == "max" and dim is not None:
        assert np.array_equal(nt.amax(nt.tensor(x), dim).numpy(), x.max(dim))


def test_a_number_is_whole_only_beside_whole_numbers():
    class T:
        def __init__(self, d): self._dtype = d
    from nbxtensor.dtype.nbx_dtype import DType
    for d in (DType.int64, DType.int32, DType.uint8):
        assert type(W._number(T(d), 3.0)) is int and type(W._number(T(d), 0.5)) is float
    for d in (DType.float32, DType.bfloat16, DType.float64):
        assert type(W._number(T(d), 3)) is float and W._factor(T(d), 2) == 2


@card
def test_a_sort_and_a_mask_splice_count_in_whole_numbers():
    from nbxtensor._impl.ops.index_wrappers import masked_scatter_wrapper
    rng = np.random.default_rng(3849)
    x, mask = rng.standard_normal((9, 5000)).astype(np.float32), rng.random((9, 5000)) < 0.3
    source = np.arange(mask.sum() + 7, dtype=np.float32)
    want = x.copy()
    want[mask] = source[:mask.sum()]
    assert np.array_equal(masked_scatter_wrapper(nt.tensor(x), nt.tensor(mask), nt.tensor(source)).numpy(), want)
    values, places = nt.sort(nt.tensor(x), -1)
    assert np.array_equal(values.numpy(), np.sort(x, -1)) and np.array_equal(places.numpy(), np.argsort(x, -1, kind="stable"))
