"""Tests for nbxtensor.errors consolidated public contract exceptions."""

from __future__ import annotations

import subprocess
import sys

import nbxtensor.errors as errors


def test_errors_exports_all_named_classes_without_error_suffix() -> None:
    expected = {
        "OutOfDeviceMemory",
        "DeviceQueryFailed",
        "DeviceUnreadable",
        "BackendUnavailable",
        "TiedWeightsRefused",
        "ExtentImpossible",
        "LaunchTooWide",
        "DeviceNotNamed",
        "TargetNotDeclarable",
        "NoGpuRuntime",
        "ShardsRefused",
        "ReadRefused",
        "UnusableDistribution",
        "KeyTooLargeForClass",
        "UnreadableKey",
        "KeyNotCertified",
        "TileUnproven",
        "NotSynthesisable",
        "WideNotProvable",
        "ProofCouldNotRun",
        "DeviceFault",
        "ShapeRefused",
        "DTypeRefused",
        "DeviceRefused",
        "NotOnThisBackend",
        "ClosedEventRefused",
        "HostViewRefused",
    }
    assert set(errors.__all__) == expected
    for name in expected:
        assert not name.endswith("Error"), f"{name} must not carry Error suffix"
        cls = getattr(errors, name)
        assert isinstance(cls, type) and issubclass(cls, Exception)
        assert cls.__doc__ and cls.__doc__.strip()


def test_out_of_device_memory_carries_shortfall() -> None:
    exc = errors.OutOfDeviceMemory("oom", requested=1024, driver_free=256)
    assert exc.shortfall == 768
    assert errors.OutOfDeviceMemory("oom").shortfall is None


def test_importing_errors_opens_no_runtime() -> None:
    code = (
        "import sys, nbxtensor.errors; "
        "print(sorted(m for m in sys.modules if m.startswith(('nbxtensor.memory', 'nbxtensor.backend.runtime', 'triton'))))"
    )
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True).stdout.strip()
    assert out == "[]", out
