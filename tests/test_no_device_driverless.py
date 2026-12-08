"""Regression test for driverless host detection in tests/_no_device.py.

On a Linux host with the CUDA runtime wheel installed and no NVIDIA driver
(such as a card-less CI runner), nbxtensor.device.count() raises
nbxtensor.errors.DeviceQueryFailed. The card-less gate must catch it from
nbxtensor.errors rather than failing with AttributeError on nbxtensor.device.
"""

from __future__ import annotations

import sys
from pathlib import Path

TESTS_DIR = Path(__file__).resolve().parent
if str(TESTS_DIR) not in sys.path:
    sys.path.insert(0, str(TESTS_DIR))

import _no_device
from nbxtensor import device
from nbxtensor.errors import DeviceQueryFailed


def test_state_catches_device_query_failed_on_driverless_host(monkeypatch):
    def _raise_driver_refusal():
        raise DeviceQueryFailed(
            "cudaGetDeviceCount failed with error 35 on cuda: the runtime is there and refuses "
            "to count its devices (a driver older than the runtime, or a broken install)"
        )

    _no_device._state.cache_clear()
    try:
        monkeypatch.setattr(device, "count", _raise_driver_refusal)
        monkeypatch.setattr(_no_device, "_loads", lambda _lib: False)
        reason, marks = _no_device._state()
        assert reason is not None
        assert "driver error 35" in reason
        assert any(m.search("error 35") for m in marks)
    finally:
        _no_device._state.cache_clear()


def test_names_the_refusal_recognises_missing_driver_library(monkeypatch):
    def _raise_driver_refusal():
        raise DeviceQueryFailed(
            "cudaGetDeviceCount failed with error 35 on cuda: the runtime is there and refuses "
            "to count its devices (a driver older than the runtime, or a broken install)"
        )

    _no_device._state.cache_clear()
    try:
        monkeypatch.setattr(device, "count", _raise_driver_refusal)
        monkeypatch.setattr(_no_device, "_loads", lambda _lib: False)
        msg = (
            "DeviceFactUnreadable: ZERO FALLBACK: the cuda device fact 'unified_memory' cannot be read: "
            "RuntimeError: NeuroBrix launcher: the CUDA driver library not found (tried ['libcuda.so.1', 'libcuda.so'])"
        )
        assert _no_device._names_the_refusal(msg)
    finally:
        _no_device._state.cache_clear()
