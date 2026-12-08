"""Tests for nbxtensor.errors named public contract exceptions (#1959 D2 rule 9)."""

from __future__ import annotations

import subprocess
import sys

import nbxtensor.errors as errors


def test_errors_exports_all_named_classes_with_docstrings() -> None:
    expected = {
        "ShapeRefused",
        "DTypeRefused",
        "DeviceRefused",
        "OutOfDeviceMemory",
        "NotOnThisBackend",
    }
    assert set(errors.__all__) == expected
    for name in expected:
        cls = getattr(errors, name)
        assert isinstance(cls, type) and issubclass(cls, Exception)
        assert cls.__doc__ and cls.__doc__.strip()


def test_importing_errors_opens_no_runtime() -> None:
    code = (
        "import sys, nbxtensor.errors; "
        "print(sorted(m for m in sys.modules if m.startswith(('nbxtensor.memory', 'nbxtensor.backend.runtime', 'triton'))))"
    )
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True).stdout.strip()
    assert out == "[]", out
