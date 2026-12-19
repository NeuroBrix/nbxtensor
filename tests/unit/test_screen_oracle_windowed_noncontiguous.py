"""Unit tests for non-contiguous tensor refusal in the windowed conv screen oracle."""

from types import SimpleNamespace
import numpy as np

from nbxtensor._impl.ops import screen_oracle as so


class _FakeTensor:
    def __init__(self, arr: np.ndarray, *, contiguous: bool):
        self._arr = np.ascontiguousarray(arr, dtype=np.float32)
        self._contiguous = contiguous
        self.shape = self._arr.shape
        self.ndim = self._arr.ndim
        self.dtype = SimpleNamespace(name="fp32")

    def is_contiguous(self) -> bool:
        return self._contiguous

    def numpy(self) -> np.ndarray:
        return self._arr


def _make_tuner(x, w, out):
    nargs = {
        "input_pointer": x,
        "weight_pointer": w,
        "output_pointer": out,
        "batch_dim": 1,
        "in_feat_dim": 2,
        "in_height": 3,
        "in_width": 3,
        "out_feat_dim": 2,
        "out_height": 1,
        "out_width": 1,
        "kernel_height": 3,
        "kernel_width": 3,
        "stride_height": 1,
        "stride_width": 1,
        "padding_height": 0,
        "padding_width": 0,
        "dilation_height": 1,
        "dilation_width": 1,
        "groups": 1,
    }
    return SimpleNamespace(fn=SimpleNamespace(__kernel_name__="conv2d.forward", __name__="conv2d_forward_kernel"), nargs=nargs)


def test_windowed_conv_refuses_noncontiguous_input():
    x = _FakeTensor(np.ones((1, 2, 3, 3), dtype=np.float32), contiguous=False)
    w = _FakeTensor(np.ones((2, 2, 3, 3), dtype=np.float32), contiguous=True)
    out = _FakeTensor(np.zeros((1, 2, 1, 1), dtype=np.float32), contiguous=True)
    so.set_last_refusal(None)
    res = so.windowed_reference(_make_tuner(x, w, out), {}, (0, 2))
    assert res is None
    assert "non-contiguous" in (so.last_refusal() or "")


def test_windowed_conv_refuses_noncontiguous_output():
    x = _FakeTensor(np.ones((1, 2, 3, 3), dtype=np.float32), contiguous=True)
    w = _FakeTensor(np.ones((2, 2, 3, 3), dtype=np.float32), contiguous=True)
    out = _FakeTensor(np.zeros((1, 2, 1, 1), dtype=np.float32), contiguous=False)
    so.set_last_refusal(None)
    res = so.windowed_reference(_make_tuner(x, w, out), {}, (0, 2))
    assert res is None
    assert "non-contiguous" in (so.last_refusal() or "")
