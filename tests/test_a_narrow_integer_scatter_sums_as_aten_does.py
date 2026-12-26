"""scatter_add and scatter_reduce answer as ATen for an int8 and an int16, a sum that overflows included, and refuse an
index into a dimension that holds nothing.

Before: both asked for an atomic narrower than 32 bits, which Triton's compiler refuses on every device; the owner
path, which launches one program per output cell, launched none for an empty dimension and gave the empty tensor back
where ATen refuses the index; and a kernel launched on an empty output left its fault, on NVIDIA, to be raised by the
next operation that waited for the device."""
import numpy as np
import pytest

pytest.importorskip("triton")

from nbxtensor._impl.ops import index_wrappers as IX, reduction_wrappers as RW  # noqa: E402
from nbxtensor.tensor import Tensor  # noqa: E402

pytestmark = pytest.mark.usefixtures("needs_device")
#: name -> (ours, torch's), each of (input, index, source) along dim 0
OPS = {"scatter_add": (lambda x, i, s: IX.scatter_add_wrapper(x, 0, i, s), lambda x, i, s: x.scatter_add(0, i, s))}
for _mode in ("sum", "amax", "amin"):
    for _self in (True, False):
        OPS[f"scatter_reduce {_mode} {'with' if _self else 'without'} self"] = (
            lambda x, i, s, m=_mode, k=_self: RW.scatter_reduce_wrapper(x, 0, i, s, m, include_self=k),
            lambda x, i, s, m=_mode, k=_self: x.scatter_reduce(0, i, s, m, include_self=k))
OWNED = ("bool", "uint8", "int8", "int16", "int64")
EVERY = (*OWNED, "int32", "float16", "float32")


@pytest.mark.parametrize("dtype", ("int8", "int16"))
@pytest.mark.parametrize("op", OPS)
def test_a_narrow_integer_is_reduced_as_aten_reduces_it(op, dtype):
    torch = pytest.importorskip("torch")
    held, rng = np.iinfo(dtype), np.random.default_rng(4045)
    x, source = (rng.integers(held.min, held.max, (n, 3), dtype=dtype, endpoint=True) for n in (5, 40))
    index = rng.integers(0, 4, (40, 3))         # row 4 is reached by no index, the four others about ten times each
    ours, atens = OPS[op]
    want = atens(torch.from_numpy(x.copy()), torch.from_numpy(index), torch.from_numpy(source)).numpy()
    if op == "scatter_add":
        exact = x.astype(np.int64)
        np.add.at(exact, (index, np.arange(3)[None].repeat(40, 0)), source.astype(np.int64))
        assert (exact != want).any(), "the case overflows the dtype"
    got = ours(Tensor.from_numpy(x), Tensor.from_numpy(index), Tensor.from_numpy(source)).numpy()
    assert got.dtype == want.dtype and np.array_equal(got, want)


def _empty(dtype, rows):
    return np.zeros((0, 3), dtype), np.zeros((rows, 3), np.int64), np.ones((rows, 3), dtype)


@pytest.mark.parametrize("dtype", EVERY)
@pytest.mark.parametrize("op", OPS)
def test_an_index_into_an_empty_dimension_is_refused(op, dtype):
    torch = pytest.importorskip("torch")
    ours, atens = OPS[op]
    with pytest.raises(RuntimeError):
        atens(*map(torch.from_numpy, _empty(dtype, 1)))
    with pytest.raises(RuntimeError, match=f"^{op.split()[0]}: index out of range: 3 indices into dimension 0"):
        ours(*map(Tensor.from_numpy, _empty(dtype, 1)))
    held = Tensor.from_numpy(np.arange(3, dtype=np.float32))
    assert (held + held).numpy().tolist() == [0, 2, 4], "the refusal leaves no fault for the next operation"


@pytest.mark.parametrize("dtype", OWNED)
def test_an_index_put_into_no_row_is_refused(dtype):
    torch = pytest.importorskip("torch")
    x, index, values = _empty(dtype, 1)
    with pytest.raises(IndexError):
        torch.from_numpy(x).index_put((torch.from_numpy(index[:, 0]),), torch.from_numpy(values), accumulate=True)
    with pytest.raises(IndexError, match="index_put: index out of range"):
        IX.index_put_wrapper(Tensor.from_numpy(x), [Tensor.from_numpy(index[:, 0])], Tensor.from_numpy(values), True)


@pytest.mark.parametrize("dtype", EVERY)
@pytest.mark.parametrize("op", (*OPS, "index_put"))
def test_no_index_into_an_empty_dimension_is_accepted(op, dtype):
    x, index, source = map(Tensor.from_numpy, _empty(dtype, 0))
    got = (IX.index_put_wrapper(x, [Tensor.from_numpy(np.zeros(0, np.int64))], source, True) if op == "index_put"
           else OPS[op][0](x, index, source))
    assert tuple(got.shape) == (0, 3) and got.numpy().dtype == np.dtype(dtype)
