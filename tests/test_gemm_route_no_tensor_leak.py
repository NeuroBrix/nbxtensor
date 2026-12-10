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
        lambda: {"mm": [{"block_m": 64, "block_n": 64, "block_k": 32, "warps_m": 2, "warps_n": 2, "group_m": 8}]},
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
    addmm_tuner = SimpleNamespace(__name__="addmm")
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
    mm_tuner = SimpleNamespace(__name__="matmul")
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
