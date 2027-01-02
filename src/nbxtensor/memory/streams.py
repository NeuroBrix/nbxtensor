"""Generic async DMA copy stream, event, and tensor copy primitives.

Own-nomenclature `Stream`, `Event`, and `copy_async` primitives over
`DeviceAllocator` stream/event/memcpy_async APIs. Zero serving, scheduling, or
model logic; 100% Torch-free.
"""
from __future__ import annotations

import sys
from typing import Any, Optional, Union

_is_finalizing = getattr(sys, "is_finalizing", lambda: False)


def _default_ops():
    from nbxtensor.memory.allocator import DeviceAllocator
    return DeviceAllocator


def _stream_handle(stream: Optional[Union["Stream", int]]) -> int:
    if stream is None:
        return 0
    return int(stream)


def _event_handle(event: Union["Event", int]) -> int:
    return int(event)


class Event:
    """Generic GPU ordering/timing event (equivalent to ``torch.cuda.Event``).

    Defaults to ``enable_timing=False`` to avoid timing-event overhead when only
    cross-stream ordering is needed.
    """

    __slots__ = ("_handle", "_enable_timing", "_owns", "_ops", "_closed")

    def __init__(
        self,
        *,
        enable_timing: bool = False,
        handle: Optional[int] = None,
        _ops: Any = None,
    ) -> None:
        ops = _ops if _ops is not None else _default_ops()
        self._ops = ops
        self._enable_timing = bool(enable_timing)
        self._closed = False
        if handle is None:
            self._handle = int(ops.create_event(timing=self._enable_timing))
            self._owns = True
        else:
            self._handle = int(handle)
            self._owns = False

    @property
    def handle(self) -> int:
        return self._handle

    @property
    def enable_timing(self) -> bool:
        return self._enable_timing

    def __int__(self) -> int:
        return self._handle

    def record(self, stream: Optional[Union["Stream", int]] = None) -> None:
        """Record this event on ``stream`` (default stream 0 if omitted)."""
        self._ops.record_event(self._handle, _stream_handle(stream))

    def synchronize(self) -> None:
        """Block the host thread until this event completes."""
        self._ops.event_synchronize(self._handle)

    def ms_since(self, start_event: "Event") -> float:
        """Return elapsed milliseconds from `start_event` to `self`."""
        if not self._enable_timing or not getattr(start_event, "_enable_timing", True):
            raise RuntimeError(
                "ms_since requires both Events to be created with enable_timing=True"
            )
        return float(self._ops.event_elapsed_ms(_event_handle(start_event), self._handle))

    def close(self) -> None:
        """Destroy the underlying event handle if owned (idempotent)."""
        if self._closed:
            return
        self._closed = True
        if self._owns and self._handle:
            self._ops.destroy_event(self._handle)
            self._handle = 0

    def __del__(self) -> None:
        if _is_finalizing():
            return
        try:
            self.close()
        except Exception:
            pass


class Stream:
    """Generic GPU execution and copy stream."""

    __slots__ = ("_handle", "_device_idx", "_owns", "_ops", "_closed")

    def __init__(
        self,
        device_idx: Optional[int] = None,
        *,
        handle: Optional[int] = None,
        _ops: Any = None,
    ) -> None:
        ops = _ops if _ops is not None else _default_ops()
        self._ops = ops
        self._device_idx = device_idx
        self._closed = False
        if handle is None:
            prev = None
            if device_idx is not None:
                prev = ops.get_device()
                if prev != device_idx:
                    ops.set_device(device_idx)
            try:
                self._handle = int(ops.create_stream())
            finally:
                if prev is not None and prev != device_idx:
                    ops.restore_device(prev)
            self._owns = True
        else:
            self._handle = int(handle)
            self._owns = False

    @property
    def handle(self) -> int:
        return self._handle

    @property
    def device_idx(self) -> Optional[int]:
        return self._device_idx

    def __int__(self) -> int:
        return self._handle

    def synchronize(self) -> None:
        """Block the host thread until all enqueued work on this stream finishes."""
        self._ops.stream_synchronize(self._handle)

    def mark(self, event: Optional[Event] = None) -> Event:
        """Record `event` (or a newly created ordering event) on this stream."""
        if event is None:
            event = Event(enable_timing=False, _ops=self._ops)
        event.record(self)
        return event

    def after(self, event_or_stream: Union[Event, "Stream", int]) -> None:
        """Order future work on this stream after `event_or_stream` without blocking the host."""
        if isinstance(event_or_stream, Stream):
            ev = event_or_stream.mark()
            try:
                self._ops.stream_wait_event(self._handle, _event_handle(ev))
            finally:
                ev.close()
            return
        self._ops.stream_wait_event(self._handle, _event_handle(event_or_stream))

    def close(self) -> None:
        """Destroy the underlying stream handle if owned (idempotent)."""
        if self._closed:
            return
        self._closed = True
        if self._owns and self._handle:
            self._ops.destroy_stream(self._handle)
            self._handle = 0

    def __enter__(self) -> "Stream":
        return self

    def __exit__(self, exc_type, exc, tb) -> bool:
        return False

    def __del__(self) -> None:
        if _is_finalizing():
            return
        try:
            self.close()
        except Exception:
            pass


def copy_async(
    src,
    dst,
    *,
    stream: Optional[Union[Stream, int]] = None,
    non_blocking: bool = True,
    _ops: Any = None,
):
    """Copy raw bytes between two ``Tensor`` instances (H2D, D2H, D2D, or H2H).

    Enqueues an asynchronous DMA transfer on ``stream`` when ``non_blocking=True``
    or ``stream`` is provided; otherwise runs a synchronous ``memcpy``.

    ``dst`` is contiguous, or laid out exactly as ``src`` (same shape and strides). A ``src`` laid out otherwise is
    made contiguous first, and its copy is finished before this returns: the temporary dies here.

    Returns ``dst``.
    """
    if src._nbytes != dst._nbytes:
        raise ValueError(
            f"copy_async byte-size mismatch: src has {src._nbytes} bytes "
            f"(shape={src._shape}, dtype={src._dtype}), dst has {dst._nbytes} bytes "
            f"(shape={dst._shape}, dtype={dst._dtype})"
        )
    if not dst.spans_densely():
        raise ValueError("copy_async destination tensor must span a single dense memory window")

    alike = src._shape == dst._shape and src._strides == dst._strides
    if not (alike or dst.is_contiguous()):
        raise ValueError(f"copy_async destination tensor of shape {dst._shape} and strides {dst._strides} must be "
                         f"contiguous, or laid out as its source of shape {src._shape} and strides {src._strides}")

    src_dense = src if alike or src.is_contiguous() else src.contiguous()
    if src_dense._nbytes == 0:
        return dst

    src_dev = getattr(src_dense, "_device", "cuda")
    dst_dev = getattr(dst, "_device", "cuda")
    if src_dev == "cpu" and dst_dev == "cpu":
        kind = 0  # H2H
    elif src_dev == "cpu":
        kind = 1  # H2D
    elif dst_dev == "cpu":
        kind = 2  # D2H
    else:
        kind = 3  # D2D

    ops = _ops if _ops is not None else _default_ops()
    if non_blocking or stream is not None:
        handle = _stream_handle(stream)
        if src_dense is not src and handle:
            ops.stream_synchronize(0)     # the kernel that made it contiguous runs on the default stream
        ops.memcpy_async(
            dst.data_ptr(),
            src_dense.data_ptr(),
            src_dense._nbytes,
            kind=kind,
            stream=handle,
        )
        if src_dense is not src:
            ops.stream_synchronize(handle)
    else:
        ops.memcpy(
            dst.data_ptr(),
            src_dense.data_ptr(),
            src_dense._nbytes,
            kind=kind,
        )
    return dst

__all__ = [
    "Event",
    "Stream",
    "copy_async",
]
