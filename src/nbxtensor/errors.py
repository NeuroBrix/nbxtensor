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


class LaunchTooWide(RuntimeError):
    """A launch whose grid does not fit the counters its backend's dispatch carries: a group count, or a work-item
    position along one axis, past the width of its type, or more blocks along an axis than the driver launches
    (`Driver.grid_axis_limits`; both judged by `launcher.grid_refusal`). Refused by name before anything is encoded: the
    dispatch would wrap the count and run a fraction of the grid, returning a wrong result in silence. The
    autotuner scores such a candidate out of its sweep (`ops.autotune_refusals`), and names the key when every
    candidate is refused."""


class DeviceNotNamed(ValueError):
    """What was given names no device of the library (invalid kind, negative index, or multi-device placement)."""


class TargetNotDeclarable(ValueError):
    """`declare_target` was given an unsupported maker or invalid capability string."""


class NoGpuRuntime(RuntimeError):
    """No GPU runtime on this host: no vendor runtime library loads and no device probe answers."""


class ShardsRefused(ValueError):
    """A shard declaration the library will not build; the message names the sources involved."""


class ReadRefused(ValueError):
    """A safetensors file, or a read of it, the direct reader will not make (`nbxtensor.io.direct`); the message names
    the file, the tensor and what is wrong: a range outside the payload or not its shape's size, an overlap, a dtype
    code the format table lacks, a truncated file, a read size or ring depth that is not a positive integer, a held
    dtype that is not a DType or that the stored one has no conversion to."""


class UnusableDistribution(ValueError):
    """A draw was asked of logits it cannot sample (NaN, +inf, or all -inf); no draw is consumed."""


# The refusals of certification and of the element-wise proof (`nbxtensor.ops`): defined here once, raised there.
class KeyTooLargeForClass(RuntimeError):
    """The key's operands and output exceed the capacity the caller certifies against: refused BEFORE a value is
    drawn. `usable` is that capacity (the card's whole bytes when not given)."""

    def __init__(self, asked: int, card: int, what: str, usable: Optional[int] = None):
        self.asked, self.card = int(asked), int(card)
        self.usable = int(usable) if usable is not None else self.card
        super().__init__(f"the key's operands and output ask {self.asked} bytes of the {self.usable} bytes a "
                         f"{self.card}-byte card plans against ({what})")
        self._what = what

    def __reduce__(self):
        """Rebuilt from its own arguments: a certification's worker process hands the refusal to its parent, and the
        default rebuilds an exception from its message alone."""
        return type(self), (self.asked, self.card, self._what, self.usable)


class UnreadableKey(RuntimeError):
    """A key carrying a string that is no dtype this library knows: the directory cannot be read at it."""


class KeyNotCertified(RuntimeError):
    """A key a confirmation run met that the certified directory does not serve."""


class TileUnproven(RuntimeError):
    """A variant of the element-wise class whose tile cannot be proven."""


class NotSynthesisable(RuntimeError):
    """A variant no synthetic launch can be made for (by name): no recipe, a 64-bit count, a recipe that does not
    specialise as the variant."""


class WideNotProvable(NotSynthesisable):
    """A variant whose i64 scalar (a value past 2^31) the kernel dereferences: its wide form cannot be proven on small
    synthetic buffers, refused by name (`synthesise`)."""


class ProofCouldNotRun(RuntimeError):
    """The proof's worker did not reach a verdict on a candidate: an exception that is no device fault (a refusal of
    the launcher, a recipe error, anything raised before the launch), a signal, a timeout, an unexplained exit. The
    variant is refused by name; nothing is recorded of the candidate."""


class DeviceFault(RuntimeError):
    """In the worker: a device fault of the candidate running (a kernel fault status at its launch or at the
    synchronize after it, or a shader-validation report on Metal) - the one outcome recorded as a tile's fault."""


class ShapeRefused(ValueError):
    """Operand shapes or extents cannot satisfy the operation's shape contract."""


class DTypeRefused(TypeError):
    """Operand or target dtype is unsupported or incompatible for this operation."""


class DeviceRefused(ValueError):
    """Target or operand device placement violates the operation's device contract."""


class NotOnThisBackend(NotImplementedError):
    """The active backend does not implement the requested operation or dtype."""


class HostViewRefused(ValueError):
    """A host view (`Tensor.host_view`) asked of a tensor the host cannot read in place: on a backend whose device
    addresses are not host addresses, or a strided tensor (its elements are not one run). `numpy()` copies instead."""


class ClosedEventRefused(ValueError):
    """An event handle 0 (an event closed or never created) handed to record, wait or synchronize: waiting on it would
    order nothing, so the host could read bytes the device has not written yet. A caller bug, refused by name."""
