"""On Windows WDDM, NVML reports per-process usedGpuMemory as NVML_VALUE_NOT_AVAILABLE (None).
measure_runtime_context() must keep exact per-process NVML when available (Linux/TCC), fall back
to device-level NVML used-memory delta around context creation on WDDM, return 0 if concurrent
desktop activity made delta <= 0, and return None when even device-level NVML is absent.

Also verifies that nbxtensor.ops._configs, nbxtensor.memory.chunk_rule, and
nbxtensor.memory.kv_host_pages (HostPages) do not eagerly import triton at module import time.
"""
from __future__ import annotations

import os
from pathlib import Path
import subprocess
import sys
from unittest import mock

import pytest

MiB = 1024 * 1024


def test_measure_runtime_context_uses_per_process_nvml_when_available(monkeypatch):
    from nbxtensor.backend import process_memory as pm
    from nbxtensor.memory.allocator import DeviceAllocator

    total_b = 12000 * MiB
    ctx_b = 306 * MiB
    monkeypatch.setattr(pm, "device_memory_info", lambda d: (12288 * MiB, 11000 * MiB, 1288 * MiB))
    monkeypatch.setattr(DeviceAllocator, "mem_get_info", classmethod(lambda cls, d=None: (total_b - ctx_b, total_b)))
    monkeypatch.setattr(pm, "process_device_bytes", lambda d: ctx_b)

    assert pm.measure_runtime_context(0) == (total_b, ctx_b)


def test_measure_runtime_context_wddm_falls_back_to_device_memory_delta(monkeypatch):
    from nbxtensor.backend import process_memory as pm
    from nbxtensor.memory.allocator import DeviceAllocator

    total_b = 12000 * MiB
    delta_b = 280 * MiB
    readings = iter([
        (12288 * MiB, 11000 * MiB, 1288 * MiB),            # before CUDA context creation
        (12288 * MiB, 11000 * MiB - delta_b, 1288 * MiB + delta_b),  # after CUDA context creation
    ])
    monkeypatch.setattr(pm, "device_memory_info", lambda d: next(readings))
    monkeypatch.setattr(DeviceAllocator, "mem_get_info", classmethod(lambda cls, d=None: (10720 * MiB, total_b)))
    monkeypatch.setattr(pm, "process_device_bytes", lambda d: None)  # WDDM NVML_VALUE_NOT_AVAILABLE

    assert pm.measure_runtime_context(0) == (total_b, delta_b)


def test_measure_runtime_context_wddm_clamps_non_positive_delta_to_zero(monkeypatch):
    from nbxtensor.backend import process_memory as pm
    from nbxtensor.memory.allocator import DeviceAllocator

    total_b = 12000 * MiB
    # Concurrent desktop activity freed 50 MiB between before and after
    readings = iter([
        (12288 * MiB, 10000 * MiB, 2288 * MiB),
        (12288 * MiB, 10050 * MiB, 2238 * MiB),
    ])
    monkeypatch.setattr(pm, "device_memory_info", lambda d: next(readings))
    monkeypatch.setattr(DeviceAllocator, "mem_get_info", classmethod(lambda cls, d=None: (10050 * MiB, total_b)))
    monkeypatch.setattr(pm, "process_device_bytes", lambda d: None)

    assert pm.measure_runtime_context(0) == (total_b, 0)


def test_measure_runtime_context_returns_none_when_device_nvml_absent(monkeypatch):
    from nbxtensor.backend import process_memory as pm
    from nbxtensor.memory.allocator import DeviceAllocator

    monkeypatch.setattr(pm, "device_memory_info", lambda d: None)
    monkeypatch.setattr(DeviceAllocator, "mem_get_info", classmethod(lambda cls, d=None: (11000 * MiB, 12000 * MiB)))
    monkeypatch.setattr(pm, "process_device_bytes", lambda d: None)

    assert pm.measure_runtime_context(0) is None


def test_vendor_profile_chunk_rule_and_host_pages_import_without_triton():
    code = """
import sys
sys.modules["triton"] = None
sys.modules["triton.language"] = None
from nbxtensor.ops import _configs
from nbxtensor.memory import chunk_rule
from nbxtensor.memory.kv_host_pages import HostPages
assert _configs.next_power_of_2(1) == 1
assert _configs.next_power_of_2(17) == 32
assert callable(_configs.active_vendor_profile)
assert callable(chunk_rule.vmm_chunk_bytes)
assert HostPages is not None
print("NO_TRITON_OK")
"""
    env = {**os.environ, "PYTHONPATH": str(Path(__file__).resolve().parents[1] / "src")}
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=env)
    assert proc.returncode == 0, f"stdout={proc.stdout}\nstderr={proc.stderr}"
    assert "NO_TRITON_OK" in proc.stdout
