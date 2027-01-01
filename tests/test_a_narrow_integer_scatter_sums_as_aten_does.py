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


def _scatter_add_np(x, index, source):
    out = x.copy()
    cols = np.broadcast_to(np.arange(x.shape[1]), index.shape)
    np.add.at(out, (index, cols), source)
    return out


def _scatter_reduce_np(x, index, source, mode, include_self):
    out = x.copy()
    if mode == "sum":
        cols = np.broadcast_to(np.arange(x.shape[1]), index.shape)
        if not include_self:
            out[index, cols] = 0
        np.add.at(out, (index, cols), source)
        return out
    for r in range(x.shape[0]):
        for c in range(x.shape[1]):
            vals = source[index[:, c] == r, c].tolist()
            if include_self:
                vals.append(x[r, c].item())
            if vals:
                out[r, c] = max(vals) if mode == "amax" else min(vals)
    return out


#: name -> (ours, numpy reference), each of (input, index, source) along dim 0
OPS = {"scatter_add": (lambda x, i, s: IX.scatter_add_wrapper(x, 0, i, s), _scatter_add_np)}
for _mode in ("sum", "amax", "amin"):
    for _self in (True, False):
        OPS[f"scatter_reduce {_mode} {'with' if _self else 'without'} self"] = (
            lambda x, i, s, m=_mode, k=_self: RW.scatter_reduce_wrapper(x, 0, i, s, m, include_self=k),
            lambda x, i, s, m=_mode, k=_self: _scatter_reduce_np(x, i, s, m, k))
OWNED = ("bool", "uint8", "int8", "int16", "int64")
EVERY = (*OWNED, "int32", "float16", "float32")


@pytest.mark.parametrize("dtype", ("int8", "int16"))
@pytest.mark.parametrize("op", OPS)
def test_a_narrow_integer_is_reduced_as_aten_reduces_it(op, dtype):
    held, rng = np.iinfo(dtype), np.random.default_rng(4045)
    x, source = (rng.integers(held.min, held.max, (n, 3), dtype=dtype, endpoint=True) for n in (5, 40))
    index = rng.integers(0, 4, (40, 3))         # row 4 is reached by no index, the four others about ten times each
    ours, ref_fn = OPS[op]
    want = ref_fn(x, index, source)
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
    ours, _ = OPS[op]
    with pytest.raises(RuntimeError, match=f"^{op.split()[0]}: index out of range: 3 indices into dimension 0"):
        ours(*map(Tensor.from_numpy, _empty(dtype, 1)))
    held = Tensor.from_numpy(np.arange(3, dtype=np.float32))
    assert (held + held).numpy().tolist() == [0, 2, 4], "the refusal leaves no fault for the next operation"


@pytest.mark.parametrize("dtype", OWNED)
def test_an_index_put_into_no_row_is_refused(dtype):
    x, index, values = _empty(dtype, 1)
    with pytest.raises(IndexError, match="index_put: index out of range"):
        IX.index_put_wrapper(Tensor.from_numpy(x), [Tensor.from_numpy(index[:, 0])], Tensor.from_numpy(values), True)


@pytest.mark.parametrize("dtype", EVERY)
@pytest.mark.parametrize("op", (*OPS, "index_put"))
def test_no_index_into_an_empty_dimension_is_accepted(op, dtype):
    x, index, source = map(Tensor.from_numpy, _empty(dtype, 0))
    got = (IX.index_put_wrapper(x, [Tensor.from_numpy(np.zeros(0, np.int64))], source, True) if op == "index_put"
           else OPS[op][0](x, index, source))
    assert tuple(got.shape) == (0, 3) and got.numpy().dtype == np.dtype(dtype)
