"""A stream held while the host submits work to it, so that a time read between two events is the device's, not the host's.

Two events around a launch time the launch only if the device reaches the first one after the host has submitted all of
them. It did not: the start event was done before the kernel was submitted in every measure of a V100, and on Metal before
it was encoded. A 7.7 us `baddbmm` read 48 us on the V100, an 18 us `sum` read 0.13 ms on an M4 Pro, and a sweep chose
between its candidates by the host's own noise (2026-12-23: up to 68 % slower than the best).

Contract.
  * `held(stream, bound)`: a context. What is submitted to `stream` inside it starts only when the context ends.
  * The hold opens by itself after `bound` seconds and says so (`Hold.expired`): work that waits for the device while it is
    submitted would otherwise wait for ever. A time taken under an expired hold holds the host's time: refused by the caller.
How each device holds, read from its backend table:
  * `stream_host_func` (CUDA, HIP: `LaunchHostFunc`): a host function in the stream, waiting for the end of the context;
  * `stream_hold` / `stream_release` (Metal, Level Zero): a wait on an event that the host itself signals.
"""
from __future__ import annotations

import contextlib
import ctypes
import threading
from typing import Dict, Optional


class Hold:
    """One hold of one stream: `expired` is True when the bound opened it."""

    def __init__(self, bound: Optional[float]):
        self.bound, self.expired, self._over = bound, False, threading.Event()

    def wait(self) -> None:
        if not self._over.wait(self.bound):
            self.expired = True

    def end(self) -> None:
        self._over.set()


_HELD: Dict[int, Hold] = {}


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
    try:
        yield hold
    finally:
        hold.end()
        guard.join()
