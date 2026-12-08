"""Windows WDDM: NVML reports per-process usedGpuMemory as NVML_VALUE_NOT_AVAILABLE (None).
measure_runtime_context() must:
- keep exact per-process NVML when available (Linux/TCC),
- fall back to a fresh child Python process measuring device-level NVML used-memory delta around
  CUDA context initialization on WDDM, retrying up to 3 attempts if transient desktop activity
  yields delta <= 0,
- NEVER clamp delta <= 0 to 0 (return None if all attempts yield delta <= 0 or NVML is absent).

Also verifies that nbxtensor._impl.ops._configs, nbxtensor.memory.chunk_rule, and
nbxtensor.memory.kv_host_pages (HostPages) import cleanly both when triton is absent and when
triton raises an unexpected import error (e.g., broken triton-windows install).
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys

import pytest

MiB = 1024 * 1024


def test_measure_runtime_context_uses_per_process_nvml_when_available(monkeypatch):
    from nbxtensor.backend import process_memory as pm
    from nbxtensor.memory.allocator import DeviceAllocator

    total_b = 12000 * MiB
    ctx_b = 306 * MiB

    def no_child(*a, **kw):
        raise AssertionError("per-process NVML path must not spawn a WDDM child process")

    monkeypatch.setattr(pm.subprocess, "run", no_child)
    monkeypatch.setattr(DeviceAllocator, "_mem_get_info", classmethod(lambda cls, d=None: (total_b - ctx_b, total_b)))
    monkeypatch.setattr(pm, "process_device_bytes", lambda d: ctx_b)

    assert pm.measure_runtime_context(0) == (total_b, ctx_b)


def test_measure_runtime_context_wddm_uses_fresh_child_and_retries_non_positive_delta(monkeypatch):
    from nbxtensor.backend import process_memory as pm
    from nbxtensor.memory.allocator import DeviceAllocator

    total_b = 12000 * MiB
    delta_b = 280 * MiB
    child_outputs = iter([
        f"NBX_WDDM_CTX {json.dumps([total_b, -50 * MiB])}\n",   # attempt 1: transient desktop free
        f"NBX_WDDM_CTX {json.dumps([total_b, delta_b])}\n",     # attempt 2: clean positive delta
    ])
    calls = []

    def fake_run(argv, **kw):
        calls.append(argv)
        return subprocess.CompletedProcess(argv, 0, next(child_outputs), "")

    monkeypatch.setattr(pm.subprocess, "run", fake_run)
    monkeypatch.setattr(pm, "device_memory_info", lambda d: (12288 * MiB, 11000 * MiB, 1288 * MiB))
    monkeypatch.setattr(DeviceAllocator, "_mem_get_info", classmethod(lambda cls, d=None: (10720 * MiB, total_b)))
    monkeypatch.setattr(pm, "process_device_bytes", lambda d: None)  # WDDM NVML_VALUE_NOT_AVAILABLE

    assert pm.measure_runtime_context(0) == (total_b, delta_b)
    assert len(calls) == 2
    assert calls[0][0] == sys.executable and calls[0][1] == "-c" and calls[0][-1] == "0"
    assert calls[1][0] == sys.executable and calls[1][1] == "-c" and calls[1][-1] == "0"


def test_measure_runtime_context_wddm_returns_none_when_all_deltas_non_positive(monkeypatch):
    from nbxtensor.backend import process_memory as pm
    from nbxtensor.memory.allocator import DeviceAllocator

    total_b = 12000 * MiB
    child_outputs = iter([
        f"NBX_WDDM_CTX {json.dumps([total_b, 0])}\n",
        f"NBX_WDDM_CTX {json.dumps([total_b, -50 * MiB])}\n",
        f"NBX_WDDM_CTX {json.dumps([total_b, 0])}\n",
    ])
    calls = []

    def fake_run(argv, **kw):
        calls.append(argv)
        return subprocess.CompletedProcess(argv, 0, next(child_outputs), "")

    monkeypatch.setattr(pm.subprocess, "run", fake_run)
    monkeypatch.setattr(pm, "device_memory_info", lambda d: (12288 * MiB, 10000 * MiB, 2288 * MiB))
    monkeypatch.setattr(DeviceAllocator, "_mem_get_info", classmethod(lambda cls, d=None: (10050 * MiB, total_b)))
    monkeypatch.setattr(pm, "process_device_bytes", lambda d: None)

    assert pm.measure_runtime_context(0) is None
    assert len(calls) == 3


def test_measure_runtime_context_returns_none_when_device_nvml_absent(monkeypatch):
    from nbxtensor.backend import process_memory as pm
    from nbxtensor.memory.allocator import DeviceAllocator

    def no_child(*a, **kw):
        raise AssertionError("must not spawn WDDM child when device-level NVML is absent")

    monkeypatch.setattr(pm.subprocess, "run", no_child)
    monkeypatch.setattr(pm, "device_memory_info", lambda d: None)
    monkeypatch.setattr(DeviceAllocator, "_mem_get_info", classmethod(lambda cls, d=None: (11000 * MiB, 12000 * MiB)))
    monkeypatch.setattr(pm, "process_device_bytes", lambda d: None)

    assert pm.measure_runtime_context(0) is None


def test_vendor_profile_chunk_rule_and_host_pages_import_without_triton():
    code = """
import sys
sys.modules["triton"] = None
sys.modules["triton.language"] = None
from nbxtensor._impl.ops import _configs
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


def test_host_pages_imports_cleanly_when_triton_install_is_broken():
    code = """
import importlib.abc
import sys

class _BrokenTritonFinder(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname == "triton" or fullname.startswith("triton."):
            raise OSError("broken triton-windows DLL load failed")
        return None

sys.meta_path.insert(0, _BrokenTritonFinder())
from nbxtensor.memory.kv_host_pages import HostPages, triton
assert triton is None
assert HostPages is not None
print("BROKEN_TRITON_OK")
"""
    env = {**os.environ, "PYTHONPATH": str(Path(__file__).resolve().parents[1] / "src")}
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=env)
    assert proc.returncode == 0, f"stdout={proc.stdout}\nstderr={proc.stderr}"
    assert "BROKEN_TRITON_OK" in proc.stdout
