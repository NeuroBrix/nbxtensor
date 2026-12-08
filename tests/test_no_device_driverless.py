"""Regression tests for driverless host detection in tests/_no_device.py.

On a Linux host with the CUDA runtime wheel installed and no NVIDIA driver
(such as a card-less CI runner), nbxtensor.device.count() raises
nbxtensor.errors.DeviceQueryFailed. The card-less gate must catch it from
nbxtensor.errors, recognise missing-driver-library refusals, and still fail
(return (None, ()) / False) for real device faults or unrelated errors.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

pytestmark = pytest.mark.cardless

TESTS_DIR = Path(__file__).resolve().parent
if str(TESTS_DIR) not in sys.path:
    sys.path.insert(0, str(TESTS_DIR))

import _no_device
from nbxtensor import device
from nbxtensor.backend import runtime
from nbxtensor.errors import DeviceQueryFailed

_ERR35 = (
    "cudaGetDeviceCount failed with error 35 on cuda: the runtime is there and refuses "
    "to count its devices (a driver older than the runtime, or a broken install)"
)


def _stub_driverless(monkeypatch, *, message=_ERR35, driver_loads=False):
    def _raise_refusal():
        raise DeviceQueryFailed(message)

    monkeypatch.setattr(device, "count", _raise_refusal)
    monkeypatch.setattr(runtime, "backend_table", lambda: {"driver_libs": ["libcuda.so.1"]})
    monkeypatch.setattr(runtime, "gpu_backend", lambda: "cuda")
    monkeypatch.setattr(_no_device, "_loads", lambda _lib: driver_loads)


def test_state_catches_device_query_failed_on_driverless_host(monkeypatch):
    _no_device._state.cache_clear()
    try:
        _stub_driverless(monkeypatch, message=_ERR35, driver_loads=False)
        reason, marks = _no_device._state()
        assert reason is not None
        assert "driver error 35" in reason
        assert any(m.search("error 35") for m in marks)
    finally:
        _no_device._state.cache_clear()


def test_names_the_refusal_recognises_missing_driver_library(monkeypatch):
    _no_device._state.cache_clear()
    try:
        _stub_driverless(monkeypatch, message=_ERR35, driver_loads=False)
        msg = (
            "DeviceFactUnreadable: ZERO FALLBACK: the cuda device fact 'unified_memory' cannot be read: "
            "RuntimeError: NeuroBrix launcher: the CUDA driver library not found (tried ['libcuda.so.1', 'libcuda.so'])"
        )
        assert _no_device._names_the_refusal(msg)
    finally:
        _no_device._state.cache_clear()


def test_state_does_not_skip_when_driver_library_loads(monkeypatch):
    _no_device._state.cache_clear()
    try:
        _stub_driverless(monkeypatch, message=_ERR35, driver_loads=True)
        assert _no_device._state() == (None, ())
    finally:
        _no_device._state.cache_clear()


def test_state_does_not_skip_when_device_query_failed_has_no_error_code(monkeypatch):
    _no_device._state.cache_clear()
    try:
        _stub_driverless(monkeypatch, message="cudaGetDeviceCount refused without a numeric code", driver_loads=False)
        assert _no_device._state() == (None, ())
    finally:
        _no_device._state.cache_clear()


def test_names_the_refusal_rejects_unrelated_error(monkeypatch):
    _no_device._state.cache_clear()
    try:
        _stub_driverless(monkeypatch, message=_ERR35, driver_loads=False)
        assert not _no_device._names_the_refusal("RuntimeError: unexpected kernel failure")
    finally:
        _no_device._state.cache_clear()
