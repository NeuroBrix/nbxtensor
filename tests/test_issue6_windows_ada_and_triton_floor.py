"""Regression tests for Windows RTX 4070 / Ada / old triton-windows / NVML+iGPU backend selection."""
from __future__ import annotations

import ctypes
import sys
import types
from pathlib import Path
import pytest
import yaml


def test_triton_floor_refuses_missing_ptxas_error_by_name(monkeypatch):
    from nbxtensor.ops import _configs

    fake_errors = types.ModuleType("triton.runtime.errors")
    fake_errors.OutOfResources = type("OutOfResources", (Exception,), {})
    # Intentionally omit PTXASError (as in triton-windows 3.2)
    monkeypatch.setitem(sys.modules, "triton.runtime.errors", fake_errors)
    fake_triton = types.ModuleType("triton")
    fake_triton.__version__ = "3.2.0"
    monkeypatch.setitem(sys.modules, "triton", fake_triton)

    with pytest.raises(RuntimeError, match="3.5.0"):
        _configs.every_candidate_refused(object(), (), RuntimeError("boom"))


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
    buckets = (doc.get("autotune") or {}).get("buckets") or {}
    assert "elements" in buckets and "default" in buckets and "W" in buckets, f"{profile}.yml missing autotune.buckets"


def test_nbxtensor_version_uses_importlib_metadata():
    init_src = (Path(__file__).resolve().parents[1] / "src" / "nbxtensor" / "__init__.py").read_text(encoding="utf-8")
    assert "importlib.metadata" in init_src
