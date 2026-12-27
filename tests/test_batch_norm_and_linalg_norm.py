"""Card-less unit tests for batch_norm_wrapper (9-arg ATen signature + shape restore) and linalg_norm (#3557)."""
from __future__ import annotations

import inspect

import nbxtensor.linalg as nbx_linalg
from nbxtensor._impl.ops import norm_wrappers
from nbxtensor.tuning import resolve_op


def test_batch_norm_wrapper_accepts_nine_aten_args():
    fn = resolve_op("batch_norm")
    assert fn is norm_wrappers.batch_norm_wrapper
    sig = inspect.signature(fn)
    # PyTorch aten::batch_norm passes 9 positional args:
    # (input, weight, bias, running_mean, running_var, training, momentum, eps, cudnn_enabled)
    bound = sig.bind(None, None, None, None, None, False, 0.1, 1e-5, False)
    assert bound.arguments["cudnn_enabled"] is False


def test_batch_norm_wrapper_restores_4d_and_2d_shape(monkeypatch):
    class _FakeTensor:
        def __init__(self, shape):
            self.shape = tuple(shape)
            self.ndim = len(self.shape)
            self.device = "cuda:0"
            self._device = "cuda"
            self._device_idx = 0

        def unsqueeze(self, dim):
            return _FakeTensor(self.shape + (1,))

        def flatten(self, start, end):
            flat = 1
            for s in self.shape[start:]:
                flat *= s
            return _FakeTensor(self.shape[:start] + (flat,))

        def contiguous(self):
            return self

        def stride(self, i):
            return 1

        def reshape(self, shape):
            return _FakeTensor(shape)

    class _FakeKernel:
        def __getitem__(self, grid):
            return lambda *args, **kwargs: None

    monkeypatch.setattr(norm_wrappers, "_nt", type("_NT", (), {
        "empty_like": staticmethod(lambda x: _FakeTensor(x.shape)),
        "empty": staticmethod(lambda *a, **kw: _FakeTensor((a[0],))),
    })())
    monkeypatch.setattr(norm_wrappers, "set_device", lambda x: None)
    monkeypatch.setattr(norm_wrappers, "batch_norm_forward_kernel", _FakeKernel())

    out4 = norm_wrappers.batch_norm_wrapper(
        _FakeTensor((1, 32, 80, 1098)), None, None, _FakeTensor((32,)), _FakeTensor((32,)), False, 0.1, 1e-5, False
    )
    assert out4.shape == (1, 32, 80, 1098)

    out2 = norm_wrappers.batch_norm_wrapper(
        _FakeTensor((4, 16)), None, None, _FakeTensor((16,)), _FakeTensor((16,)), False, 0.1, 1e-5, False
    )
    assert out2.shape == (4, 16)


def test_linalg_norm_dispatch_and_public_api(monkeypatch):
    fn = resolve_op("linalg_norm")
    assert fn is norm_wrappers.linalg_norm_wrapper
    sig = inspect.signature(fn)
    sig.bind(None, None, [1], True)

    calls = []

    class _FakeOut:
        def __init__(self, val):
            self.val = val
            self.cast_to = None

        def to(self, dtype):
            self.cast_to = dtype
            return self

    def _fake_vn(x, ord=2.0, dim=None, keepdim=False):
        calls.append((x, ord, dim, keepdim))
        return _FakeOut((ord, dim, keepdim))

    monkeypatch.setattr(norm_wrappers, "vector_norm_wrapper", _fake_vn)

    res1 = norm_wrappers.linalg_norm_wrapper("t", None, [1], True)
    assert res1.val == (2.0, [1], True)
    assert res1.cast_to is None

    res2 = norm_wrappers.linalg_norm_wrapper("t", "fro", (1, 2), False, dtype="float32")
    assert res2.val == (2.0, (1, 2), False)
    assert res2.cast_to == "float32"

    res3 = nbx_linalg.norm("t", 1.0, dim=-1, keepdim=True)
    assert res3.val == (1.0, -1, True)
