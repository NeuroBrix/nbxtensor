"""Regression tests: _gemm_route must never retain Tensor objects in _GEMM_ROUTE_CACHE."""
from __future__ import annotations

import gc
import weakref
from types import SimpleNamespace

from nbxtensor._impl.ops import linalg_wrappers as LW
from nbxtensor.dtype import DType


class _DummyTensor:
    def __init__(self, dtype: DType):
        self.nbx_dtype = dtype


def test_gemm_route_addmm_and_matmul_never_retain_tensors_and_hit_cache(monkeypatch):
    LW._GEMM_ROUTE_CACHE.clear()
    calls = []
    fake_cert = SimpleNamespace(
        _UNIT_TILE_FIELDS=("block_m", "block_n", "block_k", "warps_m", "warps_n", "group_m"),
        certifying=lambda: False,
        ruled_unit_tile=lambda tuner, args, kwargs, rule_tile, rows: (calls.append(1) or rule_tile),
    )
    monkeypatch.setattr(LW, "_CERT_MOD", fake_cert)
    monkeypatch.setattr(LW, "_LAUNCH_OBSERVER_FN", lambda: SimpleNamespace(active=lambda: False))
    monkeypatch.setattr(
        LW,
        "_matrix_unit",
        lambda: {"mm": [{"block_m": 128, "block_n": 64, "block_k": 32, "warps_m": 4, "warps_n": 1, "group_m": 8},
                     {"block_m": 64, "block_n": 64, "block_k": 32, "warps_m": 2, "warps_n": 2, "group_m": 8}]},
    )

    unit_tile = {
        "block_m": 64, "block_n": 64, "block_k": 32,
        "warps_m": 2, "warps_n": 2, "group_m": 8,
        "split_a": False, "split_b": False,
    }
    a = _DummyTensor(DType.float16)
    b = _DummyTensor(DType.float16)
    bias = _DummyTensor(DType.float32)

    # Simulate addmm_kernel arg layout where args[3] is output tensor c_b.
    addmm_tuner = SimpleNamespace(__kernel_name__="addmm")
    c1 = _DummyTensor(DType.float32)
    c1_ref = weakref.ref(c1)
    args1 = (a, b, bias, c1, 2040, 2240, 2240, 2040, 2240, 1, 1, 2240, 2240, 1, 1.0, 1.0)
    kwargs = {"IEEE_PRECISION": False, "PROMOTE_B": False, "PROMOTE_A": False, "PROMOTE_BIAS": True, "EPILOGUE": 0}
    r1 = LW._gemm_route(addmm_tuner, args1, kwargs, unit_tile, 2040, 2240, 2240,
                       c_dtype=c1.nbx_dtype, bias_dtype=bias.nbx_dtype)
    del c1, args1
    gc.collect()
    assert c1_ref() is None, "_GEMM_ROUTE_CACHE retained addmm output tensor c_b"

    # Second addmm call with a new c_b at the same shape/dtypes must hit the cache.
    c2 = _DummyTensor(DType.float32)
    args2 = (a, b, bias, c2, 2040, 2240, 2240, 2040, 2240, 1, 1, 2240, 2240, 1, 1.0, 1.0)
    r2 = LW._gemm_route(addmm_tuner, args2, kwargs, unit_tile, 2040, 2240, 2240,
                       c_dtype=c2.nbx_dtype, bias_dtype=bias.nbx_dtype)
    assert r1 == r2
    assert len(calls) == 1

    # Verify matmul_kernel layout also caches and retains no tensors in keys.
    mm_tuner = SimpleNamespace(__kernel_name__="matmul")
    c3 = _DummyTensor(DType.float32)
    c3_ref = weakref.ref(c3)
    mm_args = (a, b, c3, 2040, 2240, 2240, 2040, 2240, 1, 1, 2240, 2240, 1)
    mm_kwargs = {"IEEE_PRECISION": False, "PROMOTE_B": False, "PROMOTE_A": False, "EPILOGUE": 0}
    LW._gemm_route(mm_tuner, mm_args, mm_kwargs, unit_tile, 2040, 2240, 2240, c_dtype=c3.nbx_dtype)
    del c3, mm_args
    gc.collect()
    assert c3_ref() is None

    for key in LW._GEMM_ROUTE_CACHE:
        for item in key:
            assert not isinstance(item, _DummyTensor)


class _FakeAddmmTensor:
    def __init__(self, shape, dtype: DType, strides=None, device: str = "cuda:0"):
        self.shape = tuple(shape)
        self.ndim = len(self.shape)
        self.nbx_dtype = dtype
        self.device = device
        self._device = str(device).partition(":")[0]
        self._device_idx = int(str(device).partition(":")[2] or 0)
        if strides is None:
            acc = 1
            s = []
            for d in reversed(self.shape):
                s.append(acc)
                acc *= d
            self._strides = tuple(reversed(s))
        else:
            self._strides = tuple(strides)

    def stride(self, dim=None):
        return self._strides if dim is None else self._strides[dim]

    def contiguous(self):
        return self

    def to(self, dtype):
        return _FakeAddmmTensor(self.shape, dtype, self._strides, self.device)


def test_addmm_wrapper_passes_explicit_scalars_to_gemm_route(monkeypatch):
    LW._GEMM_ROUTE_CACHE.clear()
    seen = []
    unit_tile = {
        "block_m": 64, "block_n": 64, "block_k": 32,
        "warps_m": 2, "warps_n": 2, "group_m": 8,
        "split_a": False, "split_b": False,
    }
    monkeypatch.setattr(LW, "_gemm_unit_tile", lambda a, b, M, N: unit_tile)
    monkeypatch.setattr(LW, "_matmul_out_dtype", lambda a, M, force_fp32=False, contract_half=False: DType.float32)
    monkeypatch.setattr(LW._nt, "empty", lambda shape, device=None, dtype=None: _FakeAddmmTensor(shape, dtype, device=device))

    def _spy_route(*args, **kwargs):
        seen.append((args, kwargs))
        return unit_tile

    monkeypatch.setattr(LW, "_gemm_route", _spy_route)
    monkeypatch.setattr(LW, "_gemm_m8n8k4", lambda *a, **k: None)

    a = _FakeAddmmTensor((128, 64), DType.float16)
    b = _FakeAddmmTensor((64, 32), DType.float16)
    bias = _FakeAddmmTensor((32,), DType.float32)

    out = LW.addmm(bias, a, b)
    assert out.shape == (128, 32)
    assert len(seen) == 1
    pos_args, kw_args = seen[0]
    # Pins the addmm wrapper call-site: it must pass explicit scalars, never its output tensor.
    assert pos_args[4:7] == (128, 32, 64)
    assert kw_args["c_dtype"] == DType.float32
    assert kw_args["bias_dtype"] == DType.float16


def test_gemm_route_distinguishes_bias_dtype_and_promote_bias(monkeypatch):
    LW._GEMM_ROUTE_CACHE.clear()
    calls = []
    fake_cert = SimpleNamespace(
        _UNIT_TILE_FIELDS=("block_m", "block_n", "block_k", "warps_m", "warps_n", "group_m"),
        certifying=lambda: False,
        ruled_unit_tile=lambda tuner, args, kwargs, rule_tile, rows: (calls.append(1) or rule_tile),
    )
    monkeypatch.setattr(LW, "_CERT_MOD", fake_cert)
    monkeypatch.setattr(LW, "_LAUNCH_OBSERVER_FN", lambda: SimpleNamespace(active=lambda: False))
    monkeypatch.setattr(
        LW,
        "_matrix_unit",
        lambda: {"mm": [{"block_m": 128, "block_n": 64, "block_k": 32, "warps_m": 4, "warps_n": 1, "group_m": 8},
                     {"block_m": 64, "block_n": 64, "block_k": 32, "warps_m": 2, "warps_n": 2, "group_m": 8}]},
    )

    unit_tile = {
        "block_m": 64, "block_n": 64, "block_k": 32,
        "warps_m": 2, "warps_n": 2, "group_m": 8,
        "split_a": False, "split_b": False,
    }
    tuner = SimpleNamespace(__kernel_name__="addmm")
    a = _DummyTensor(DType.float16)
    b = _DummyTensor(DType.float16)
    c = _DummyTensor(DType.float32)

    kw_false = {"IEEE_PRECISION": False, "PROMOTE_B": False, "PROMOTE_A": False, "PROMOTE_BIAS": False, "EPILOGUE": 0}
    kw_true = {"IEEE_PRECISION": False, "PROMOTE_B": False, "PROMOTE_A": False, "PROMOTE_BIAS": True, "EPILOGUE": 0}

    LW._gemm_route(tuner, (a, b), kw_false, unit_tile, 256, 512, 512, c_dtype=c.nbx_dtype, bias_dtype=DType.float16)
    LW._gemm_route(tuner, (a, b), kw_false, unit_tile, 256, 512, 512, c_dtype=c.nbx_dtype, bias_dtype=DType.float32)
    LW._gemm_route(tuner, (a, b), kw_true, unit_tile, 256, 512, 512, c_dtype=c.nbx_dtype, bias_dtype=DType.float32)
    assert len(calls) == 3
