"""Universality (Intel XPU fp64 dynamic resolution) and dynamic arbitrary-shape OpFastPathCache tests."""

from __future__ import annotations

import gc
import pathlib
from types import SimpleNamespace

import pytest
import yaml

from nbxtensor.backend import device_facts, device_files
from nbxtensor.dtype.nbx_dtype import DType

try:
    from nbxtensor import _nbxtensor_native as native
except Exception:
    native = None

DEVICES_DIR = pathlib.Path(__file__).resolve().parents[1] / "src" / "nbxtensor" / "backend" / "devices"


def test_xpu_kernels_carry_fp64_resolves_dynamically_from_profiles(monkeypatch):
    """kernels_carry_fp64 resolves Intel XPU dynamically from profile (pvc=True, dg2=False), never statically."""
    from nbxtensor.backend import runtime as rt

    pvc = yaml.safe_load((DEVICES_DIR / "intel" / "pvc.yml").read_text())
    dg2 = yaml.safe_load((DEVICES_DIR / "intel" / "dg2.yml").read_text())

    monkeypatch.setattr(rt, "gpu_backend", lambda: "xpu")
    assert device_facts.kernels_carry_fp64(pvc) is True
    assert device_facts.kernels_carry_fp64(dg2) is False

    monkeypatch.setattr(device_files, "in_force", lambda: pvc)
    assert device_facts.kernels_carry_fp64() is True

    monkeypatch.setattr(device_files, "in_force", lambda: dg2)
    assert device_facts.kernels_carry_fp64() is False


def test_xpu_kernels_carry_fp64_queries_level_zero_extensions_when_no_profile(monkeypatch):
    """When no profile is in force, XPU fp64 queries Level Zero device_extensions for cl_khr_fp64."""
    from nbxtensor.backend import level_zero as lz
    from nbxtensor.backend import runtime as rt

    monkeypatch.setattr(rt, "gpu_backend", lambda: "xpu")
    monkeypatch.setattr(device_files, "in_force", lambda: {})
    monkeypatch.setattr(lz, "runtime", lambda: SimpleNamespace(properties=lambda idx=None: SimpleNamespace(deviceId=0x0BD5)))

    monkeypatch.setattr(lz, "device_extensions", lambda did: ["cl_intel_subgroups", "cl_khr_fp64"])
    assert device_facts.kernels_carry_fp64() is True

    monkeypatch.setattr(lz, "device_extensions", lambda did: ["cl_intel_subgroups"])
    assert device_facts.kernels_carry_fp64() is False


def test_dynamic_arbitrary_prime_shapes_fast_empty_and_op_cache():
    """fast_empty, fast_empty_like, and OpFastPathCache handle arbitrary/prime shapes and non-contiguous fallbacks."""
    import nbxtensor.tensor as nt

    if native is None:
        pytest.skip("_nbxtensor_native not built")

    np = native.NativeSegmentPool(81)
    np.clear()
    np.register_segment(0xF00000, 0x400000)
    np.release(0xF00000, 0x400000)

    shapes = [(37, 113), (5, 19, 64), (7, 13, 29, 3), (1,)]
    for sh in shapes:
        t = native.fast_empty(nt.Tensor, sh, DType.float16, "cuda", 81, 2, 0)
        assert t is not None and t._shape == sh and t._contig
        t2 = native.fast_empty_like(nt.Tensor, t, 0)
        assert t2 is not None and t2._shape == sh
        del t, t2
        gc.collect()
        assert np.free_bytes == 0x400000

    # Consecutive shape/rank/dtype changes & non-contiguous fallbacks must never hit stale cache entries
    a_37x113 = native.fast_empty(nt.Tensor, (37, 113), DType.float16, "cuda", 81, 2, 0)
    b_113x37 = native.fast_empty(nt.Tensor, (113, 37), DType.float16, "cuda", 81, 2, 0)
    c_5x19x64 = native.fast_empty(nt.Tensor, (5, 19, 64), DType.float16, "cuda", 81, 2, 0)
    w_113 = native.fast_empty(nt.Tensor, (113,), DType.float16, "cuda", 81, 2, 0)
    non_contig = a_37x113.transpose(0, 1)
    assert not non_contig._contig

    assert native.op_softmax_fast(nt.Tensor, a_37x113, -1, 0, 0) is None
    assert native.op_softmax_fast(nt.Tensor, non_contig, -1, 0, 0) is None
    assert native.op_rms_norm_fast(nt.Tensor, a_37x113, w_113, 0, 0, 0) is None
    assert native.op_matmul_fast(nt.Tensor, a_37x113, b_113x37, 0, 0) is None
    assert native.op_sdpa_fast(nt.Tensor, c_5x19x64, c_5x19x64, c_5x19x64, 0, 0, 0, 0) is None
    assert native.op_cat_fast(nt.Tensor, [a_37x113, a_37x113], 0, 0, 0) is None
    assert native.op_cat_dim0_memcpy_fast(nt.Tensor, [a_37x113, non_contig], 0, 0, "cuda", 0) is None
    assert native.op_contig_strided_fast(nt.Tensor, non_contig, 0, 0) is None
    assert native.op_contig_strided_fast(nt.Tensor, a_37x113, 0, 0) is None

    del a_37x113, b_113x37, c_5x19x64, w_113, non_contig
    gc.collect()
    assert np.free_bytes == 0x400000
    np.clear()
