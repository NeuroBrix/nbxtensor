"""A tensor parked in host memory between two runs, and brought back to its device once.

A run's output that the next run reads only from some later op on (a streamed component's state, carried from one
chunk to the next) need not hold device memory in between: it waits in pinned host memory and is uploaded right
before the op that reads it. Which outputs park and when they come back are the caller's decisions; this module is the
move.
"""
from __future__ import annotations

from typing import Any, Optional, Tuple

__all__ = ["ParkedTensor", "AlreadyUploaded"]


class AlreadyUploaded(RuntimeError):
    """A parked tensor comes back to its device once; this one already did."""


class ParkedTensor:
    """A Tensor parked in host memory: pinned when it came from a device, so its upload is a direct copy.

    It carries the `shape` and `dtype` a symbol binding reads while the tensor is away, and reports no device bytes
    (`nbytes()` is 0: a batch of deferred frees that retires its slot frees nothing on the device for it). `upload()`
    returns the tensor on the device it came from (a host tensor comes back as it is), ONCE: a second upload is
    refused by name, never a stale copy."""

    __slots__ = ("_host", "shape", "dtype", "nbx_dtype", "_device")
    #: the device bytes it holds: none
    _nbytes = 0

    def __init__(self, t: Any):
        on_device = t._device == "cuda"
        self._host = t.to_host(pinned=on_device)
        self._device: Optional[int] = getattr(t, "_device_idx", 0) if on_device else None
        self.shape: Tuple[int, ...] = tuple(t.shape)
        self.dtype = t.dtype
        self.nbx_dtype = t.nbx_dtype

    def nbytes(self) -> int:
        """The device bytes it holds: none."""
        return self._nbytes

    def upload(self) -> Any:
        """The tensor back on its device (or the host tensor, when it came from the host); refused the second time."""
        h, self._host = self._host, None
        if h is None:
            raise AlreadyUploaded("a parked tensor is uploaded once; this one already was")
        return h if self._device is None else h.to_device(self._device)
