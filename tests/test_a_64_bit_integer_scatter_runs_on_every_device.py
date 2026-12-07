"""A 64-bit integer scatter_add / scatter_reduce runs on every device and is exact.

Their atomic kernels cannot be compiled for 64-bit integers on a device without 64-bit atomics (Metal: no 64-bit
atomic add; Triton's Apple backend failed with "PassManager::run failed" on main 4c06efd). They now reduce by one owner
per output cell (`scatter_op.scatter_owner_kernel`), which an integer reduction allows without changing the answer:
a sum, maximum or minimum of integers is exact in any order. Values past 2^53 prove no float is on the path, and an
index out of range is refused by name, as the atomic kernels refuse it. Seen red on main 4c06efd on the M4 Pro: every
case of this file (the compile failure)."""
import numpy as np
import pytest

from nbxtensor.tensor import NBXTensor

BIG = (1 << 62) - 12345           # past 2^53: a float64 path would round it


def _coords(index, dim):
    c = list(np.indices(index.shape))
    c[dim] = index
    return tuple(c)


def _case(seed, dim):
    rng = np.random.default_rng(seed)
    shape, out_shape = [3, 4, 5], [3, 4, 5]
    out_shape[dim] = 7
    x = rng.integers(-1000, 1000, size=out_shape).astype(np.int64)
    src = rng.integers(-1000, 1000, size=shape).astype(np.int64)
    src.flat[0] = BIG
    x.flat[1] = -BIG
    index = rng.integers(0, out_shape[dim], size=shape, dtype=np.int64)
    return x, index, src


@pytest.mark.parametrize("dim", [0, 1, 2])
def test_scatter_add_of_int64_is_exact(dim):
    from nbxtensor.ops.index_wrappers import scatter_add_wrapper
    x, index, src = _case(dim, dim)
    ref = x.copy()
    np.add.at(ref, _coords(index, dim), src)
    got = scatter_add_wrapper(NBXTensor.from_numpy(x), dim, NBXTensor.from_numpy(index), NBXTensor.from_numpy(src))
    assert got.numpy().dtype == np.int64 and np.array_equal(got.numpy(), ref)


@pytest.mark.parametrize("mode,ufunc", [("sum", np.add), ("amax", np.maximum), ("amin", np.minimum)])
@pytest.mark.parametrize("dim", [0, 1, 2])
def test_scatter_reduce_of_int64_is_exact_with_self(mode, ufunc, dim):
    from nbxtensor.ops.reduction_wrappers import scatter_reduce_wrapper
    x, index, src = _case(10 + dim, dim)
    ref = x.copy()
    ufunc.at(ref, _coords(index, dim), src)
    got = scatter_reduce_wrapper(NBXTensor.from_numpy(x), dim, NBXTensor.from_numpy(index),
                                 NBXTensor.from_numpy(src), mode, include_self=True)
    assert np.array_equal(got.numpy(), ref)


@pytest.mark.parametrize("which", ["scatter_add", "scatter_reduce"])
def test_an_int64_index_out_of_range_is_refused_by_name(which):
    from nbxtensor.ops.index_wrappers import scatter_add_wrapper
    from nbxtensor.ops.reduction_wrappers import scatter_reduce_wrapper
    x, index, src = _case(99, 1)
    index[1, 2, 3] = 7                                  # the output's extent on dim 1 is 7: one past the last
    args = (NBXTensor.from_numpy(x), 1, NBXTensor.from_numpy(index), NBXTensor.from_numpy(src))
    with pytest.raises(Exception, match=f"{which}: index out of range"):
        out = scatter_add_wrapper(*args) if which == "scatter_add" else scatter_reduce_wrapper(*args, "sum")
        out.numpy()
