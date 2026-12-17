"""Card-less unit tests for nbxtensor avg_pool1d (#3549)."""
from __future__ import annotations

import numpy as np
import pytest

import nbxtensor.nn.functional as F
from nbxtensor._impl.ops import conv_wrappers
from nbxtensor.tuning import resolve_op


class _FakeTensor:
    def __init__(self, arr: np.ndarray):
        self._arr = np.ascontiguousarray(arr)

    @property
    def ndim(self) -> int:
        return self._arr.ndim

    @property
    def shape(self) -> tuple[int, ...]:
        return self._arr.shape

    def contiguous(self):
        return self

    def reshape(self, shape):
        return _FakeTensor(self._arr.reshape(shape))


def _ref_avg_pool2d(x4: _FakeTensor, k, s, p, ceil_mode=False, count_include_pad=True):
    arr = x4._arr
    N, C, H, W = arr.shape
    kh, kw = k
    sh, sw = s
    ph, pw = p
    assert kh == 1 and sh == 1 and ph == 0 and H == 1
    ow = (W + 2 * pw - kw + sw - 1) // sw + 1 if ceil_mode else (W + 2 * pw - kw) // sw + 1
    out = np.zeros((N, C, 1, ow), dtype=arr.dtype)
    for n in range(N):
        for c in range(C):
            for o in range(ow):
                start = o * sw - pw
                end = start + kw
                vs = max(start, 0)
                ve = min(end, W)
                denom = kw if count_include_pad else max(ve - vs, 1)
                out[n, c, 0, o] = arr[n, c, 0, vs:ve].sum() / denom
    return _FakeTensor(out)


def test_avg_pool1d_public_export_and_dispatch():
    assert "avg_pool1d" in F.__all__
    assert callable(F.avg_pool1d)
    assert resolve_op("avg_pool1d") is conv_wrappers.avg_pool1d_wrapper


def test_avg_pool1d_3d_and_2d_exact_values_and_list_params(monkeypatch):
    monkeypatch.setattr(conv_wrappers, "avg_pool2d_wrapper", _ref_avg_pool2d)

    # 3D [N, C, L] with 1-element list kernel_size/stride/padding
    x3 = _FakeTensor(np.arange(12, dtype=np.float32).reshape(1, 2, 6))
    y3 = conv_wrappers.avg_pool1d_wrapper(x3, [2], stride=[2], padding=[0])
    assert y3.shape == (1, 2, 3)
    np.testing.assert_allclose(y3._arr, np.array([[[0.5, 2.5, 4.5], [6.5, 8.5, 10.5]]], dtype=np.float32))

    # Empty stride list defaults to kernel_size
    y3_def = conv_wrappers.avg_pool1d_wrapper(x3, [3], stride=[], padding=0)
    assert y3_def.shape == (1, 2, 2)
    np.testing.assert_allclose(y3_def._arr, np.array([[[1.0, 4.0], [7.0, 10.0]]], dtype=np.float32))

    # 2D [C, L] with padding=1, count_include_pad=False
    x2 = _FakeTensor(np.array([[2.0, 4.0, 6.0, 8.0]], dtype=np.float32))
    y2 = conv_wrappers.avg_pool1d_wrapper(x2, 3, stride=2, padding=1, count_include_pad=False)
    assert y2.shape == (1, 2)
    np.testing.assert_allclose(y2._arr, np.array([[3.0, 6.0]], dtype=np.float32))


def test_avg_pool1d_rejects_invalid_rank():
    x1 = _FakeTensor(np.zeros((4,), dtype=np.float32))
    with pytest.raises(ValueError, match="avg_pool1d expects 2D"):
        conv_wrappers.avg_pool1d_wrapper(x1, 2)
