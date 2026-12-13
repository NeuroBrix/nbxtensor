"""The Triton engine's slice_scatter / select_scatter are ATen's, element for element.

They are the functional form the container builder records for an in-place write into a slice / select view
(`GraphBuilder.write_back_view`): Swin's shifted-window mask `img_mask[:, h, w, :] = cnt` reached the containers as a
fill nothing read - an all-zero mask (2026-10-21). The compiled engine runs ATen's own ops; this holds the Triton
metadata ops (ops/dispatch.py `_meta_slice_scatter`, `_meta_select_scatter`) to them, at the bounds the build
records: a negative start, a negative end, Python's open end (the int64 maximum), a step of two, a negative index.

What this test does if the code is wrong: a write at the wrong place, a base mutated instead of copied, or a bound
read another way than ATen's gives other values than the reference write: red.
"""
import numpy as np
import pytest
from nbxtensor.backend.runtime import gpu_backend
from nbxtensor._impl.ops.dispatch import _meta_select_scatter, _meta_slice_scatter
from nbxtensor import Tensor

OPEN = 2 ** 63 - 1


pytestmark = pytest.mark.skipif(gpu_backend() is None, reason="needs a device")


def _nbx(a):
    return Tensor.from_numpy(np.ascontiguousarray(a), device=0)


@pytest.mark.parametrize("dim,start,end,step", [
    (1, 0, -4, 1), (1, -4, -2, 1), (1, -2, OPEN, 1), (2, 0, OPEN, 1), (2, 1, 7, 2), (0, 0, OPEN, 1),
])
def test_a_slice_scatter_writes_where_aten_s_does(dim, start, end, step):
    rng = np.random.default_rng(dim * 100 + step)
    base = rng.standard_normal((1, 12, 9, 2)).astype(np.float32)
    window = (slice(None),) * dim + (slice(start, end, step),)       # Python's slice: the bounds ATen reads
    src = rng.standard_normal(base[window].shape).astype(np.float32)
    want = base.copy()
    want[window] = src
    x = _nbx(base)
    got = _meta_slice_scatter(x, _nbx(src), dim, start, end, step)
    assert tuple(got.shape) == want.shape
    assert np.array_equal(got.contiguous().numpy(), want)
    assert np.array_equal(x.contiguous().numpy(), base), "the base was written in place, not copied"


@pytest.mark.parametrize("dim,index", [(1, 3), (1, -1), (2, 0), (3, -2)])
def test_a_select_scatter_writes_where_aten_s_does(dim, index):
    rng = np.random.default_rng(dim * 10 + index + 50)
    base = rng.standard_normal((1, 12, 9, 2)).astype(np.float32)
    at = (slice(None),) * dim + (index,)
    src = rng.standard_normal(base[at].shape).astype(np.float32)
    want = base.copy()
    want[at] = src
    got = _meta_select_scatter(_nbx(base), _nbx(src), dim, index)
    assert np.array_equal(got.contiguous().numpy(), want)
