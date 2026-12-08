"""Regression tests for Windows RTX 4070 / Ada / old triton-windows / NVML+iGPU backend selection."""
from __future__ import annotations

import ctypes
import sys
import types
from pathlib import Path
import pytest
import yaml


def test_every_candidate_refused_enforces_single_source_triton_floor(monkeypatch):
    from nbxtensor.backend import triton_floor
    from nbxtensor._impl.ops import _configs

    triton_floor.reset()
    fake_errors = types.ModuleType("triton.runtime.errors")
    fake_errors.OutOfResources = type("OutOfResources", (Exception,), {})
    # Intentionally omit PTXASError (as in triton-windows 3.2)
    monkeypatch.setitem(sys.modules, "triton.runtime.errors", fake_errors)
    fake_triton = types.ModuleType("triton")
    fake_triton.__version__ = "3.2.0"
    monkeypatch.setitem(sys.modules, "triton", fake_triton)

    try:
        with pytest.raises(triton_floor.TritonBelowFloor, match="3.5.0"):
            _configs.every_candidate_refused(object(), (), RuntimeError("boom"))
    finally:
        triton_floor.reset()


def test_nvml_gpu_count_uses_libnames_without_nameerror(monkeypatch):
    from nbxtensor.backend import libnames, runtime

    tried = []

    class FakeNvml:
        def nvmlInit_v2(self):
            return 0

        def nvmlDeviceGetCount_v2(self, out_ptr):
            ctypes.cast(out_ptr, ctypes.POINTER(ctypes.c_uint)).contents.value = 2
            return 0

        def nvmlShutdown(self):
            return 0

    def fake_cdll(name):
        tried.append(name)
        return FakeNvml()

    monkeypatch.setattr(ctypes, "CDLL", fake_cdll)
    assert runtime._nvml_gpu_count() == 2
    assert tried == [libnames.NVML[0]]


def test_nvml_gpu_count_returns_zero_when_nvml_absent(monkeypatch):
    from nbxtensor.backend import libnames, runtime

    tried = []

    def fail_cdll(name):
        tried.append(name)
        raise OSError(f"missing {name}")

    monkeypatch.setattr(ctypes, "CDLL", fail_cdll)
    assert runtime._nvml_gpu_count() == 0
    assert tried == list(libnames.NVML)


def test_gpu_backend_refuses_missing_cudart_when_nvml_detects_nvidia_instead_of_hip(monkeypatch):
    from nbxtensor.backend import runtime

    runtime.gpu_backend.cache_clear()
    monkeypatch.delenv("NBX_GPU_BACKEND", raising=False)
    monkeypatch.setattr(runtime, "_nvml_gpu_count", lambda: 1)

    def fake_load(lib):
        if "hip" in str(lib).lower():
            return object()
        raise OSError(f"cannot load {lib}")

    monkeypatch.setattr(ctypes.cdll, "LoadLibrary", fake_load)
    try:
        with pytest.raises(runtime.NoGpuRuntime, match="CUDA runtime"):
            runtime.gpu_backend()
    finally:
        runtime.gpu_backend.cache_clear()


@pytest.mark.parametrize("profile", ["ada", "turing", "blackwell", "blackwell_consumer", "pascal", "maxwell"])
def test_nvidia_profiles_declare_autotune_buckets_ladder(profile):
    p = Path(__file__).resolve().parents[1] / "src" / "nbxtensor" / "backend" / "devices" / "nvidia" / f"{profile}.yml"
    doc = yaml.safe_load(p.read_text(encoding="utf-8"))
    autotune = doc.get("autotune") or {}
    assert autotune.get("compile_bound_s") == 120
    buckets = autotune.get("buckets") or {}
    assert "elements" in buckets and "default" in buckets and "W" in buckets, f"{profile}.yml missing autotune.buckets"


def test_all_device_profiles_have_no_duplicate_yaml_keys():
    class UniqueKeyLoader(yaml.SafeLoader):
        pass

    def construct_mapping(loader, node, deep=False):
        mapping = {}
        for key_node, value_node in node.value:
            key = loader.construct_object(key_node, deep=deep)
            if key in mapping:
                raise AssertionError(f"Duplicate YAML key {key!r} at line {key_node.start_mark.line + 1}")
            mapping[key] = loader.construct_object(value_node, deep=deep)
        return mapping

    UniqueKeyLoader.add_constructor(yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG, construct_mapping)

    devices_root = Path(__file__).resolve().parents[1] / "src" / "nbxtensor" / "backend" / "devices"
    ymls = sorted(devices_root.rglob("*.yml"))
    assert ymls, "no device YAML profiles found"
    for p in ymls:
        yaml.load(p.read_text(encoding="utf-8"), Loader=UniqueKeyLoader)


def test_triton_floor_names_triton_windows_on_win32(monkeypatch):
    from nbxtensor.backend import triton_floor

    triton_floor.reset()
    monkeypatch.setattr(triton_floor.sys, "platform", "win32")
    try:
        with pytest.raises(triton_floor.TritonBelowFloor, match=r"triton-windows>=3\.5\.0"):
            triton_floor.ensure("3.2.0")
    finally:
        triton_floor.reset()


def test_every_candidate_refused_names_triton_windows_when_ptxas_import_fails_on_win32(monkeypatch):
    from nbxtensor.backend import triton_floor
    from nbxtensor._impl.ops import _configs

    triton_floor.reset()
    monkeypatch.setattr(triton_floor.sys, "platform", "win32")
    fake_errors = types.ModuleType("triton.runtime.errors")
    fake_errors.OutOfResources = type("OutOfResources", (Exception,), {})
    # Intentionally omit PTXASError even when __version__ claims 3.5.0
    monkeypatch.setitem(sys.modules, "triton.runtime.errors", fake_errors)
    fake_triton = types.ModuleType("triton")
    fake_triton.__version__ = "3.5.0"
    monkeypatch.setitem(sys.modules, "triton", fake_triton)
    try:
        with pytest.raises(ImportError, match=r"triton-windows>=3\.5\.0"):
            _configs.every_candidate_refused(object(), (), RuntimeError("boom"))
    finally:
        triton_floor.reset()


def test_gpu_backend_on_windows_names_cuda_runtime_package_and_never_falls_back_to_hip(monkeypatch):
    from nbxtensor.backend import runtime

    runtime.gpu_backend.cache_clear()
    monkeypatch.delenv("NBX_GPU_BACKEND", raising=False)
    monkeypatch.setattr(runtime, "_nvml_gpu_count", lambda: 1)

    def fake_load(lib):
        if "hip" in str(lib).lower():
            return object()
        raise OSError(f"cannot load {lib}")

    monkeypatch.setattr(ctypes.cdll, "LoadLibrary", fake_load)
    try:
        with pytest.raises(runtime.NoGpuRuntime) as ei:
            runtime.gpu_backend()
        msg = str(ei.value)
        assert "nvidia-cuda-runtime-cu12" in msg
        assert "NVIDIA GPU detected via NVML" in msg
    finally:
        runtime.gpu_backend.cache_clear()
