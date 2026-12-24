"""A stream held while the host submits work to it, so that a time read between two events is the device's, not the host's.

Two events around a launch time the launch only if the device reaches the first one after the host has submitted all of
them. It did not: the start event was done before the kernel was submitted in every measure of a V100, and on Metal before
it was encoded. A 7.7 us `baddbmm` read 48 us on the V100, an 18 us `sum` read 0.13 ms on an M4 Pro, and a sweep chose
between its candidates by the host's own noise (2026-12-23: up to 68 % slower than the best).

Contract.
  * `held(stream, bound)`: a context. What is submitted to `stream` inside it starts only when the context ends.
  * The hold opens by itself after `bound` seconds and says so (`Hold.expired`): work that waits for the device while it is
    submitted would otherwise wait for ever. A time taken under an expired hold holds the host's time: refused by the caller.
    Where the wait is the library's own (Metal), it says so before it waits (`host_waits`) and the hold opens at once: Apple's
    driver ends a buffer kept waiting for some seconds with an error, and ignores the process's work from then on.
  * On Metal what is submitted under a hold is one command buffer: a queue holds a finite number of committed ones, and the
    next waits for the oldest, which waits for the hold.
How each device holds, read from its backend table:
  * `stream_host_func` (CUDA, HIP: `LaunchHostFunc`): a host function in the stream, waiting for the end of the context;
  * `stream_hold` / `stream_release` (Metal, Level Zero): a wait on an event that the host itself signals.
"""
from __future__ import annotations

import contextlib
import ctypes
import logging
import os
import threading
from typing import Dict, List, Optional, Set

__all__ = [
    "Hold", "host_waits", "held",
]


class Hold:
    """One hold of one stream: `expired` is True when the bound opened it."""

    def __init__(self, bound: Optional[float]):
        self.bound, self.expired, self._over = bound, False, threading.Event()

    def wait(self) -> None:
        if not self._over.wait(self.bound):
            self.expired = True

    def end(self) -> None:
        self._over.set()

    def open_early(self) -> None:
        if not self._over.is_set():
            self.expired = True
            self._over.set()


_log = logging.getLogger("nbxtensor")
#: the driver's own switch that makes a launch return only when it has run: under it a held stream would never be filled
_BLOCKING = {"cuda": "CUDA_LAUNCH_BLOCKING", "hip": "HIP_LAUNCH_BLOCKING"}
_SAID: Set[str] = set()
_HELD: Dict[int, Hold] = {}
#: the holds a wait on an event keeps, open or about to: what `host_waits` opens
_ON_EVENTS: List[Hold] = []


def host_waits() -> None:
    """The host is about to wait for the device: every hold still closed opens, and says it did not last."""
    for hold in list(_ON_EVENTS):
        hold.open_early()


def _wait_in_stream(key) -> None:
    hold = _HELD.pop(int(key or 0), None)
    if hold is not None:
        hold.wait()


#: the one C function every hold launches in its stream; kept for the life of the process, the driver holds its address
_WAIT = ctypes.CFUNCTYPE(None, ctypes.c_void_p)(_wait_in_stream)


@contextlib.contextmanager
def held(stream: int, bound: Optional[float]):
    """`stream` held until the context ends, or for `bound` seconds; yields the `Hold`."""
    from nbxtensor.backend import runtime as _rt
    from nbxtensor.memory.allocator import DeviceAllocator as DA
    hold = Hold(bound)
    switch = _BLOCKING.get(_rt.gpu_backend())
    if switch and os.environ.get(switch) == "1":
        if switch not in _SAID:
            _SAID.add(switch)
            _log.warning("%s", f"[TIMED_WITH_THE_HOST] {switch}=1: every launch waits for the device, so no stream can be held; "
                               f"the times read hold the host's and the settings kept may not be the fastest")
        yield hold
        return
    if _rt.backend_table().get("stream_host_func") is not None:
        _HELD[id(hold)] = hold
        try:
            DA._rt_call("hold_stream", "stream_host_func", ctypes.c_void_p(stream), _WAIT, ctypes.c_void_p(id(hold)))
        except BaseException:
            _HELD.pop(id(hold), None)
            raise
        try:
            yield hold
        finally:
            hold.end()
        return
    handle = ctypes.c_void_p()
    DA._rt_call("hold_stream", "stream_hold", ctypes.byref(handle), ctypes.c_void_p(stream))

    def _release():
        hold.wait()
        DA._rt_call("hold_stream", "stream_release", handle)
    guard = threading.Thread(target=_release, daemon=True, name="stream hold")
    guard.start()
    _ON_EVENTS.append(hold)
    try:
        with getattr(_rt.gpu_runtime(), "batch", contextlib.nullcontext)(stream):
            yield hold
    finally:
        hold.end()
        guard.join()
        _ON_EVENTS.remove(hold)
