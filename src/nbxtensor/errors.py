"""Named public error classes for nbxtensor contracts.

Consolidated public exceptions live here, defined once without an `Error` suffix, while
domain-specific exceptions still living in their own modules migrate incrementally. Importing this
module opens no GPU runtime and loads no backend driver.
"""
from __future__ import annotations

from typing import Optional

__all__ = [
    "OutOfDeviceMemory",
    "DeviceQueryFailed",
    "DeviceUnreadable",
    "BackendUnavailable",
    "TiedWeightsRefused",
    "ExtentImpossible",
    "DeviceNotNamed",
    "TargetNotDeclarable",
    "NoGpuRuntime",
    "ShardsRefused",
    "UnusableDistribution",
]


class OutOfDeviceMemory(RuntimeError):
    """The device allocator could not honor a request after deferred-free drain and single retry.

    Carries requested / live / pool-cached / driver-free byte counts (None when unreadable).
    """

    def __init__(
        self,
        message: str,
        *,
        requested: Optional[int] = None,
        device_idx: Optional[int] = None,
        live: Optional[int] = None,
        pool_cached: Optional[int] = None,
        pool_blocks: Optional[int] = None,
        driver_free: Optional[int] = None,
        driver_total: Optional[int] = None,
    ):
        super().__init__(message)
        self.requested = requested
        self.device_idx = device_idx
        self.live = live
        self.pool_cached = pool_cached
        self.pool_blocks = pool_blocks
        self.driver_free = driver_free
        self.driver_total = driver_total

    @property
    def shortfall(self) -> Optional[int]:
        """Bytes the request was short by, or None if the driver did not report free bytes."""
        if self.requested is None or self.driver_free is None:
            return None
        return max(0, self.requested - self.driver_free)


class DeviceQueryFailed(RuntimeError):
    """A device question the runtime refused: the call, the device it was about, and the runtime's own code."""


class DeviceUnreadable(DeviceQueryFailed):
    """A failed allocation whose driver memory read returned 0/0 (device unreadable / no context), never an OOM."""


class BackendUnavailable(RuntimeError):
    """A requested backend or its Python bindings are not usable on this machine."""

    def __init__(self, message: str, *, kind: Optional[str] = None):
        super().__init__(message)
        self.kind = kind


class TiedWeightsRefused(ValueError):
    """A tied-weight binding or restore cannot be made; the message names the entry and why."""


class ExtentImpossible(RuntimeError):
    """An op would produce a tensor with an impossible extent (<= 0 length or invalid rank)."""


class DeviceNotNamed(ValueError):
    """What was given names no device of the library (invalid kind, negative index, or multi-device placement)."""


class TargetNotDeclarable(ValueError):
    """`declare_target` was given an unsupported maker or invalid capability string."""


class NoGpuRuntime(RuntimeError):
    """No GPU runtime on this host: no vendor runtime library loads and no device probe answers."""


class ShardsRefused(ValueError):
    """A shard declaration the library will not build; the message names the sources involved."""


class UnusableDistribution(ValueError):
    """A draw was asked of logits it cannot sample (NaN, +inf, or all -inf); no draw is consumed."""
