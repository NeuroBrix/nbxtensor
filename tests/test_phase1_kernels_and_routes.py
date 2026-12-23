"""Card-less unit tests for Phase 1 kernel & wrapper fixes (cat, transpose_2d, matmul)."""

from __future__ import annotations

import dataclasses
from types import SimpleNamespace
from unittest.mock import patch

import nbxtensor.tensor as nt
from nbxtensor.dtype import policy as P
from nbxtensor.dtype.nbx_dtype import DType
from nbxtensor._impl.ops import linalg_wrappers as LW


def test_cat_dim0_uses_single_cat_copy_kernel_4(monkeypatch):
    """cat(..., dim=0) with >=2 tensors launches cat_copy_kernel_4 instead of N memcpy calls."""
    launched = []

    class _FakeKernel:
        def __getitem__(self, grid):
            def _call(*args, **kwargs):
                launched.append((grid, args, kwargs))
            return _call

    t1 = nt.Tensor(0x1000, (256, 1024), (1024, 1), DType.float16, "cuda:0", 0, device_idx=0)
    t2 = nt.Tensor(0x2000, (256, 1024), (1024, 1), DType.float16, "cuda:0", 0, device_idx=0)
    out = nt.Tensor(0x3000, (512, 1024), (1024, 1), DType.float16, "cuda:0", 0, device_idx=0)

    monkeypatch.setattr(nt, "_CAT_COPY_KERNELS", {4: _FakeKernel(), 8: _FakeKernel(), 16: _FakeKernel()})
    monkeypatch.setattr(nt, "empty", lambda shape, dtype, dev: out)
    monkeypatch.setattr(nt.DeviceAllocator, "set_device", lambda idx: None)
    monkeypatch.setattr(nt._rt, "set_device", lambda t: None)
    monkeypatch.setattr(nt._rt, "gpu_backend", lambda: "cuda")
    monkeypatch.setattr(nt, "_ew_meta", lambda n: {"BLOCK_SIZE": 256, "num_warps": 4})
    monkeypatch.setattr(nt, "_ew_grid_of", lambda n, y: (n, y))
    monkeypatch.setattr(nt, "_per_tile", lambda n: (n + 255) // 256)
    monkeypatch.setattr(
        nt.DeviceAllocator, "memcpy",
        lambda *a, **kw: (_ for _ in ()).throw(AssertionError("memcpy should not be called")),
    )

    res = nt.cat([t1, t2], dim=0)
    assert res is out
    assert len(launched) == 1


def test_a_cat_takes_the_narrowest_form_that_holds_its_inputs(monkeypatch):
    """Each launch takes the narrowest of the 4, 8 and 16-slot forms that holds the inputs left (every slot is bound,
    live or not, so a wider form than needed costs more than it saves): 5 to 8 inputs one 8-slot launch, 9 to 16 one
    16-slot launch, past 16 a 16-slot launch per 16 then the narrowest form for the rest; each launch's grid covers
    only its live inputs."""
    calls = []

    class _Kernel:
        def __init__(self, width):
            self.width = width

        def __getitem__(self, grid):
            def _call(*args, **kwargs):
                calls.append((self.width, grid[1], len(args)))
            return _call

    def cat_of(n):
        calls.clear()
        ins = [nt.Tensor(0x1000 * (i + 1), (2, 8), (8, 1), DType.float16, "cuda:0", 0, device_idx=0) for i in range(n)]
        out = nt.Tensor(0x100000, (2, 8 * n), (8 * n, 1), DType.float16, "cuda:0", 0, device_idx=0)
        monkeypatch.setattr(nt, "empty", lambda shape, dtype, dev: out)
        nt.cat(ins, dim=1)
        return list(calls)

    monkeypatch.setattr(nt, "_CAT_COPY_KERNELS", {4: _Kernel(4), 8: _Kernel(8), 16: _Kernel(16)})
    monkeypatch.setattr(nt.DeviceAllocator, "set_device", lambda idx: None)
    monkeypatch.setattr(nt._rt, "set_device", lambda t: None)
    monkeypatch.setattr(nt._rt, "gpu_backend", lambda: "cuda")
    monkeypatch.setattr(nt, "_ew_meta", lambda n: {"BLOCK_SIZE": 256, "num_warps": 4})
    monkeypatch.setattr(nt, "_ew_grid_of", lambda n, y: (n, y))
    monkeypatch.setattr(nt, "_per_tile", lambda n: (n + 255) // 256)
    # (kernel width, live inputs on the grid's second axis, arguments: out + 4 per slot + 2)
    assert cat_of(3) == [(4, 3, 19)]
    assert cat_of(5) == [(8, 5, 35)]
    assert cat_of(8) == [(8, 8, 35)]
    assert cat_of(9) == [(16, 9, 67)]
    assert cat_of(16) == [(16, 16, 67)]
    assert cat_of(21) == [(16, 16, 67), (8, 5, 35)]
    assert cat_of(20) == [(16, 16, 67), (4, 4, 19)]


def test_strided_copy_2d_transpose_uses_transpose_2d_kernel(monkeypatch):
    """2D/3D transposed _strided_copy dispatches to transpose_2d_kernel without _upload_index_array."""
    launched = []

    class _FakeKernel:
        def __getitem__(self, grid):
            def _call(*args, **kwargs):
                launched.append((grid, args, kwargs))
            return _call

    src = nt.Tensor(0x1000, (512, 256), (2, 1024), DType.float16, "cuda:0", 0, device_idx=0)
    dst = nt.Tensor(0x2000, (512, 256), (256, 1), DType.float16, "cuda:0", 0, device_idx=0)

    monkeypatch.setattr(nt, "_TRANSPOSE_2D_KERNEL", _FakeKernel())
    monkeypatch.setattr(nt._rt, "set_device", lambda t: None)
    monkeypatch.setattr(
        nt, "_upload_index_array",
        lambda *a, **kw: (_ for _ in ()).throw(AssertionError("no H2D index upload")),
    )

    nt._strided_copy(src, dst)
    assert len(launched) == 1
    assert launched[0][0] == (16, 8, 1)


def test_matmul_out_dtype_is_the_caller_s_word_whatever_the_compute_dtype():
    """fp16 x fp16 on prefill rows without native bf16: fp32 (conservative) unless the caller passes contract_half=True,
    with or without a compute dtype bound (no rule of its own for a call outside an engine)."""
    prev = P.compute()
    try:
        a = SimpleNamespace(nbx_dtype=DType.float16, dtype=DType.float16)
        for dt in (None, DType.float16):
            P.set_compute(dtype=dt, native_bf16=False)
            assert LW._matmul_out_dtype(a, M=1024) == DType.float32
            assert LW._matmul_out_dtype(a, M=1024, contract_half=True) == DType.float16
    finally:
        P.set_compute(**{f.name: getattr(prev, f.name) for f in dataclasses.fields(prev)})


def test_gemm_route_caches_identical_keys(monkeypatch):
    """_gemm_route caches ruled_unit_tile lookups when observer/certifier are inactive."""
    LW._GEMM_ROUTE_CACHE.clear()
    calls = []
    fake_cert = SimpleNamespace(
        _UNIT_TILE_FIELDS=("block_m", "block_n", "block_k", "warps_m", "warps_n", "group_m"),
        certifying=lambda: False,
        ruled_unit_tile=lambda tuner, args, kwargs, rule_tile, rows: (calls.append(1) or rule_tile),
    )
    monkeypatch.setattr(LW, "_CERT_MOD", fake_cert)
    monkeypatch.setattr(LW, "_LAUNCH_OBSERVER_FN", lambda: SimpleNamespace(active=lambda: False))
    monkeypatch.setattr(LW, "_matrix_unit", lambda: {"mm": [{"block_m": 128, "block_n": 64, "block_k": 32, "warps_m": 4, "warps_n": 1, "group_m": 8},
                     {"block_m": 64, "block_n": 64, "block_k": 32, "warps_m": 2, "warps_n": 2, "group_m": 8}]})

    tuner = SimpleNamespace(__kernel_name__="matmul")
    a = SimpleNamespace(nbx_dtype=DType.float16)
    b = SimpleNamespace(nbx_dtype=DType.float16)
    args = (a, b, None, 1024, 1024, 2048, 1024)
    kwargs = {"IEEE_PRECISION": False, "PROMOTE_B": False, "PROMOTE_A": False, "EPILOGUE": 0}
    unit_tile = {"block_m": 64, "block_n": 64, "block_k": 32, "warps_m": 2, "warps_n": 2, "group_m": 8, "split_a": False, "split_b": False}

    r1 = LW._gemm_route(tuner, args, kwargs, unit_tile, 1024, 1024, 2048, DType.float32)
    r2 = LW._gemm_route(tuner, args, kwargs, unit_tile, 1024, 1024, 2048, DType.float32)
    assert r1 == r2
    assert len(calls) == 1
