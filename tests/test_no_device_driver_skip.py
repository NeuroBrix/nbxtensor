"""Verify tests/_no_device.py recognizes CUDA driver-API no-device refusals (cuInit 100)."""

from __future__ import annotations

import _no_device


def test_names_the_refusal_matches_driver_cuinit_no_device(monkeypatch) -> None:
    """Driver-API 'cuInit failed (100: ...)' matches the single no_device regex without a second vendor string."""
    from nbxtensor import device
    from nbxtensor.backend import runtime

    _no_device._state.cache_clear()
    monkeypatch.setattr(device, "count", lambda: 0)
    monkeypatch.setattr(runtime, "backend_table", lambda: {"no_device_rc": 100})
    try:
        assert _no_device._names_the_refusal(
            "DeviceFactUnreadable: ZERO FALLBACK: the cuda device fact 'unified_memory' cannot be read: "
            "DeviceStatusError: nbxtensor launcher: cuInit failed (100: no CUDA-capable device is detected)"
        )
        assert _no_device._names_the_refusal("cudaGetDeviceCount failed (error 100)")
        assert not _no_device._names_the_refusal("cuInit failed (999: unknown error)")
    finally:
        _no_device._state.cache_clear()
