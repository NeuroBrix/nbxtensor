"""Cardless tests for explicit dtype=None / device=None shadowing and multi-GPU device preservation."""
from __future__ import annotations

import pytest

import nbxtensor
import nbxtensor.tensor as _nt
from nbxtensor._impl.ops import elementwise_wrappers as _ew
from nbxtensor._impl.ops import norm_wrappers as _nw
from nbxtensor._impl.ops import random_wrappers as _rw
from nbxtensor.backend.runtime import gpu_backend
from nbxtensor.device import Device
from nbxtensor.dtype.nbx_dtype import DType
from nbxtensor.memory.allocator import DeviceAllocator
from nbxtensor.random import rng_stream


def _fake_tensor(shape=(2, 3), dtype: DType = DType.float16, dev_idx: int = 1) -> _nt.Tensor:
    strides = (1,) * len(shape) if shape else ()
    return _nt.Tensor(0, tuple(shape), strides, dtype, "cuda", 0, False, int(dev_idx))


@pytest.mark.parametrize("dt", [DType.float16, DType.bfloat16, DType.float32])
def test_randn_like_and_rand_like_preserve_dtype_and_device_when_none_passed(monkeypatch, dt):
    x = _fake_tensor((2, 4), dtype=dt, dev_idx=1)
    calls = []

    def _stub_empty(shape, dtype=DType.float32, device=None):
        calls.append((tuple(shape), dtype, device))
        return _fake_tensor(shape, dtype=dtype, dev_idx=device.index if isinstance(device, Device) else 0)

    monkeypatch.setattr(_nt, "empty", _stub_empty)
    monkeypatch.setattr(_rw, "_launch_state_rng", lambda *_a, **_kw: None)
    monkeypatch.setattr("nbxtensor.backend.runtime.gpu_backend", lambda: "cuda")

    # functional.sampling.randn_like with explicit dtype=None, device=None (as passed by Allegro euler)
    out = nbxtensor.randn_like(x, dtype=None, device=None)
    assert out._dtype == dt
    assert calls[-1] == ((2, 4), dt, Device("cuda", 1))

    # direct wrapper rand_like_wrapper with explicit dtype=None, device=None
    out_u = _rw.rand_like_wrapper(x, dtype=None, device=None)
    assert out_u._dtype == dt
    assert calls[-1] == ((2, 4), dt, Device("cuda", 1))


@pytest.mark.parametrize("dt", [DType.float16, DType.bfloat16, DType.float32])
def test_rand_and_randn_seeded_and_unseeded_with_explicit_none(monkeypatch, dt):
    seen_empty = []
    seen_devs = []

    def _stub_empty(shape, dtype=DType.float32, device=None):
        seen_empty.append((tuple(shape), dtype, device))
        return _fake_tensor(shape, dtype=dtype, dev_idx=0)

    def _stub_from_numpy(arr, device=None):
        return _fake_tensor(arr.shape, dtype=DType.float32, dev_idx=0)

    def _stub_to(self, target_dt):
        return _fake_tensor(self._shape, dtype=target_dt, dev_idx=self._device_idx)

    monkeypatch.setattr(_nt, "empty", _stub_empty)
    monkeypatch.setattr(_nt.Tensor, "from_numpy", staticmethod(_stub_from_numpy))
    monkeypatch.setattr(_nt.Tensor, "to", _stub_to)
    monkeypatch.setattr(DeviceAllocator, "set_device", staticmethod(lambda idx: seen_devs.append(int(idx))))
    monkeypatch.setattr(_rw, "_launch_state_rng", lambda *_a, **_kw: None)
    monkeypatch.setattr("nbxtensor.backend.runtime.gpu_backend", lambda: "cuda")

    # Unseeded with explicit dtype=None, device=None -> defaults to float32, current device
    r1 = nbxtensor.rand(2, 3, dtype=None, device=None)
    r2 = nbxtensor.randn(2, 3, dtype=None, device=None)
    assert r1._dtype == DType.float32 and r2._dtype == DType.float32
    assert seen_empty[0][1] == DType.float32 and seen_empty[1][1] == DType.float32

    # Seeded via rng_stream with explicit dtype=dt and device="cuda:1"
    rng_stream.set_run_seed(42)
    try:
        r3 = nbxtensor.rand(2, 3, dtype=dt, device="cuda:1")
        r4 = nbxtensor.randn(2, 3, dtype=dt, device="cuda:1")
        x = _fake_tensor((2, 3), dtype=dt, dev_idx=1)
        r5 = nbxtensor.randn_like(x, dtype=None, device=None)
        assert r3._dtype == dt and r4._dtype == dt and r5._dtype == dt
        assert seen_devs[-3:] == [1, 1, 1]
    finally:
        rng_stream.set_run_seed(None)


def test_select_draw_device_handles_device_tensor_ordinal_zero_and_str(monkeypatch):
    seen = []
    monkeypatch.setattr(DeviceAllocator, "set_device", staticmethod(lambda idx: seen.append(int(idx))))
    _ew._select_draw_device(Device("cuda", 1))
    _ew._select_draw_device(_fake_tensor(dev_idx=2))
    _ew._select_draw_device(0)  # ordinal 0 is falsy: must still select 0
    _ew._select_draw_device("cuda:3")
    _ew._select_draw_device(Device("cpu", 0))
    assert seen == [1, 2, 0, 3]


def test_normal_wrapper_explicit_none_defaults(monkeypatch):
    seen = []

    def _stub_empty(shape, dtype=DType.float32, device=None):
        seen.append((tuple(shape), dtype, device))
        return _fake_tensor(shape, dtype=dtype, dev_idx=0)

    monkeypatch.setattr(_nt, "empty", _stub_empty)
    monkeypatch.setattr(_rw, "_launch_state_rng", lambda *_a, **_kw: None)
    out = _nw.normal_wrapper(mean=None, std=None, size=(2, 2), dtype=None, device=None)
    assert out._dtype == DType.float32
    assert seen == [((2, 2), DType.float32, gpu_backend())]


@pytest.mark.parametrize("dt", [DType.float16, DType.bfloat16, DType.float32])
def test_like_and_new_methods_preserve_dtype_and_device_when_none(monkeypatch, dt):
    x = _fake_tensor((2, 3), dtype=dt, dev_idx=1)
    calls = []

    def _stub_zeros(shape, dtype=DType.float32, device=None):
        calls.append(("zeros", tuple(shape), dtype, device))
        return _fake_tensor(shape, dtype=dtype, dev_idx=device.index if isinstance(device, Device) else 0)

    def _stub_ones(shape, dtype=DType.float32, device=None):
        calls.append(("ones", tuple(shape), dtype, device))
        return _fake_tensor(shape, dtype=dtype, dev_idx=device.index if isinstance(device, Device) else 0)

    def _stub_empty(shape, dtype=DType.float32, device=None):
        calls.append(("empty", tuple(shape), dtype, device))
        return _fake_tensor(shape, dtype=dtype, dev_idx=device.index if isinstance(device, Device) else 0)

    monkeypatch.setattr(_nt, "zeros", _stub_zeros)
    monkeypatch.setattr(_nt, "ones", _stub_ones)
    monkeypatch.setattr(_nt, "empty", _stub_empty)
    monkeypatch.setattr(_nt, "_NATIVE", type("_N", (), {"fast_empty_like": staticmethod(lambda *_a: None)})())

    _nt.zeros_like(x, dtype=None, device=None)
    _nt.ones_like(x, dtype=None, device=None)
    _nt.empty_like(x, dtype=None, device=None)
    import nbxtensor._impl.ops.dispatch as _disp
    monkeypatch.setattr(_disp, "_ew", lambda _n: {})
    monkeypatch.setattr("nbxtensor._impl.ops.fill_op.fill_kernel", type("_K", (), {"__getitem__": lambda self, _g: (lambda *a, **kw: None)})())
    monkeypatch.setattr("nbxtensor.backend.runtime.gpu_backend", lambda: "cuda")
    monkeypatch.setattr(_disp, "set_device", lambda _t: None)   # the fake tensor is on no real card
    nbxtensor.full_like(x, 1.0, dtype=None, device=None)
    x.new_zeros((4,), dtype=None, device=None)
    x.new_ones((4,), dtype=None, device=None)
    x.new_empty((4,), dtype=None, device=None)

    assert calls == [
        ("zeros", (2, 3), dt, "cuda:1"),
        ("ones", (2, 3), dt, "cuda:1"),
        ("empty", (2, 3), dt, "cuda:1"),
        ("empty", (2, 3), dt, "cuda:1"),
        ("zeros", (4,), dt, Device("cuda", 1)),
        ("ones", (4,), dt, Device("cuda", 1)),
        ("empty", (4,), dt, Device("cuda", 1)),
    ]


def test_pinned_seed_paths_select_device_for_rand_and_randn_like(monkeypatch):
    import numpy as np
    import nbxtensor.random.rng_pin as rng_pin

    seen_devs = []

    def _stub_from_numpy(arr, device=None):
        return _fake_tensor(arr.shape, dtype=DType.float32, dev_idx=0)

    def _stub_to(self, target_dt):
        return _fake_tensor(self._shape, dtype=target_dt, dev_idx=self._device_idx)

    monkeypatch.setattr(_nt.Tensor, "from_numpy", staticmethod(_stub_from_numpy))
    monkeypatch.setattr(_nt.Tensor, "to", _stub_to)
    monkeypatch.setattr(DeviceAllocator, "set_device", staticmethod(lambda idx: seen_devs.append(int(idx))))
    monkeypatch.setattr(rng_pin, "pinned_seed", lambda: 123)
    monkeypatch.setattr(rng_pin, "pinned_uniform", lambda shape: np.zeros(shape, dtype=np.float32))
    monkeypatch.setattr(rng_pin, "pinned_normal", lambda shape: np.zeros(shape, dtype=np.float32))
    monkeypatch.setattr("nbxtensor.backend.runtime.gpu_backend", lambda: "cuda")

    x1 = _fake_tensor((2, 3), dtype=DType.float16, dev_idx=1)
    out_like = _rw.randn_like_wrapper(x1, dtype=None, device=None)
    assert out_like._dtype == DType.float16

    x0 = _fake_tensor((2, 3), dtype=DType.float16, dev_idx=0)
    _rw.randn_like_wrapper(x0, dtype=None, device=None)

    out_rand_0 = _rw.rand_wrapper((2, 3), dtype=DType.float16, device=0)
    out_rand_2 = _rw.rand_wrapper((2, 3), dtype=DType.bfloat16, device=Device("cuda", 2))
    assert out_rand_0._dtype == DType.float16
    assert out_rand_2._dtype == DType.bfloat16
    assert seen_devs == [1, 0, 0, 2]
