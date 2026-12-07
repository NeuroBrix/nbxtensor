"""The most a device's driver held over a span, for a runtime that keeps no peak counter.

One responsibility: sample a reading of device bytes on a thread and keep its largest value. Some runtimes answer only
what their driver holds NOW (Apple's Metal driver, read through its allocation call) and nothing about the past; a
peak over a run is then the largest of readings taken through it. A runtime that keeps a counter is read directly,
never sampled (`memory.stats(device).peak`).

Contract
  PeakSampler(read, period_s, cache_read=None)   `read()` -> int, the bytes the driver holds now; `period_s` the time
                                                 between two readings, the caller's (its hardware profile's), never
                                                 chosen here; `cache_read()` -> int, an optional second reading (the
                                                 driver's cache), whose first value and largest are kept apart
  .start() -> self      reads once, then every period on a daemon thread
  .stop() -> int        stops the thread, reads once more, returns the largest reading (`peak`)
  .peak, .cache_start, .cache_peak   (the cache fields are None without `cache_read`)
Refused by exception: a period that is not positive (ValueError). Torch-free: the readings are the caller's callables.
"""
from __future__ import annotations

import threading
from typing import Callable, Optional

__all__ = ["PeakSampler"]


class PeakSampler:
    """The largest of a device-bytes reading between `start()` and `stop()`, sampled every `period_s` on a thread.

    Example::

        sampler = nbxtensor.memory.PeakSampler(driver_bytes, period_s=profile_period).start()
        run()
        peak = sampler.stop()                 # the most the driver held during the run
    """

    def __init__(self, read: Callable[[], int], period_s: float, cache_read: Optional[Callable[[], int]] = None):
        if not float(period_s) > 0:
            raise ValueError(f"PeakSampler: period_s must be positive, got {period_s!r} (the caller's profile value)")
        self._read, self._period, self._cache_read = read, float(period_s), cache_read
        self.peak = 0
        self.cache_start: Optional[int] = None
        self.cache_peak: Optional[int] = None
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._loop, name="nbx-device-peak", daemon=True)

    def _loop(self) -> None:
        while not self._stop.is_set():
            self.peak = max(self.peak, int(self._read()))
            self.cache_peak = max(self.cache_peak, int(self._cache_read())) if self._cache_read else None
            self._stop.wait(self._period)

    def start(self) -> "PeakSampler":
        """Read once and start the sampling thread; returns the sampler."""
        self.peak = int(self._read())
        self.cache_start = self.cache_peak = int(self._cache_read()) if self._cache_read else None
        self._thread.start()
        return self

    def stop(self) -> int:
        """Stop the thread, read once more, and return the largest reading."""
        self._stop.set()
        self._thread.join()
        self.peak = max(self.peak, int(self._read()))
        return self.peak
