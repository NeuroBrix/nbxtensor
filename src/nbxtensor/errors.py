"""Named public error classes for nbxtensor contracts (#1959 D2 rule 9).

Every public error names the refused contract condition and carries a message stating the remedy.
Importing this module opens no GPU runtime and loads no backend driver.
"""

from __future__ import annotations

__all__ = [
    "ShapeRefused",
    "DTypeRefused",
    "DeviceRefused",
    "OutOfDeviceMemory",
    "NotOnThisBackend",
]


class ShapeRefused(ValueError):
    """An operand shape or axis violates an operation's shape contract; message names the expected shape."""


class DTypeRefused(ValueError):
    """An operand dtype violates an operation's dtype contract; message names the supported dtypes."""


class DeviceRefused(RuntimeError):
    """A requested device is invalid, unavailable, or mismatched across operands; message names the remedy."""


class OutOfDeviceMemory(RuntimeError):
    """A device allocation exceeds available device memory; message names requested and free bytes."""


class NotOnThisBackend(RuntimeError):
    """An operation or feature is unsupported on the active backend; message names the backend and alternative."""
