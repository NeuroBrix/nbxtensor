"""The weight reader: parallel reads that measure THEMSELVES on the load they serve (the launch-time cure, 2026-11-19).

A load used to read with a worker count measured ahead of it (`read_rate.workers_for`: trials over the cache, 130 s on
a quiet store, 367 s beside three other loads) and kept in the hardware profile; a busy store gave no stable trial,
nothing was kept, and every later launch paid the trials again. Here nothing is measured ahead and nothing is kept: the
reads of the model's own weights start at ONE in flight and the width doubles while the rate it measures on those very
reads rises; at the first width that does not read faster than the best one before it, the reader settles on the best.
The bytes read are the load's own, read once.

Two shapes of load use it:

* `map(fn, items, nbytes)`: whole pieces (a shard file each) read by `fn` in parallel, `width` in flight; a width is
  judged on one round (as many pieces completed as the width), its rate the bytes they hold over the round's seconds.
* `read_bytes(fd, offset, n)` and `io`: one tensor's bytes split into page-aligned spans across `width` threads
  (`safetensors.read_bytes`), and the threads a host conversion shares (`safetensors.convert_into`); a width is judged
  on a round of as many reads as the width, each large enough for the split at the ceiling (a smaller tensor is its
  latency, not the width's rate, and only counts).

The width never passes `ceiling`, which the caller decides (the reads a plan prices host memory for): the reader holds
no default. `measured()` says what the load measured - the width reached, the rate at each width, bytes, seconds - for
the caller's launch line. Torch-free."""
from __future__ import annotations

import threading
import time
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from typing import Callable, Dict, Iterable, Iterator, List, Optional, Sequence, TypeVar

__all__ = ["Growth", "Reader"]

_END = object()
_T = TypeVar("_T")
_R = TypeVar("_R")


class Growth:
    """The width rule, alone: one in flight first; after a width's measure, twice the width (never past `ceiling`)
    while that measure is the best so far; else settled on the best width measured. A measure of a width other than
    the current one (a piece started before the width moved) is not a measure of it and is ignored."""

    def __init__(self, ceiling: int, start: Optional[int] = None):
        if not isinstance(ceiling, int) or ceiling < 1:
            raise ValueError(f"ZERO FALLBACK: a reader's ceiling is a count of reads >= 1 the caller decides, not "
                             f"{ceiling!r}")
        if start is not None and (not isinstance(start, int) or start < 1):
            raise ValueError(f"a reader's start is a width >= 1 an earlier load measured, not {start!r}")
        self.ceiling = ceiling
        self.start = None if start is None else min(start, ceiling)
        self.width = self.start or 1
        self.rates: Dict[int, float] = {}
        #: every measure of every width (bytes/s), the settled width's included: its spread
        self.draws: Dict[int, List[float]] = {}
        self.settled = start is not None          # a width an earlier load settled on is not searched again

    def note(self, width: int, nbytes: int, seconds: float) -> None:
        if width != self.width or seconds <= 0 or nbytes <= 0:
            return
        rate = nbytes / seconds
        self.draws.setdefault(width, []).append(rate)
        if self.settled:
            return
        best_before = max((r for w, r in self.rates.items() if w != width), default=None)
        self.rates[width] = rate
        if best_before is not None and rate <= best_before:
            self.settled, self.width = True, max(self.rates, key=self.rates.get)
        elif width >= self.ceiling:
            self.settled = True
        else:
            self.width = min(2 * width, self.ceiling)


def _inside(start: float, end: float, opens: float, closes: float) -> float:
    """The part of a read's life [start, end] inside the window [opens, closes]."""
    if end <= start:
        return 1.0 if opens <= end <= closes else 0.0
    return max(0.0, min(end, closes) - max(start, opens)) / (end - start)


class Reader:
    """Parallel reads of one process's weight loads, their width grown by their own measure (`Growth`) up to
    `ceiling`. One reader serves every load of a process: what it settled on holds for the process's later loads (a
    streamed plan's reloads). `start`: the width an earlier load settled on, as the CALLER kept it (the library keeps
    nothing): the reader starts there, settled, and goes on measuring it - its draws give the figure's spread.
    Storing and reusing is the engine's decision (the maintainer, row 167: a measured fact is kept and never paid
    twice; the measuring primitive is the library's)."""

    def __init__(self, ceiling: int, start: Optional[int] = None):
        self._growth = Growth(ceiling, start)
        self._pool = ThreadPoolExecutor(max_workers=ceiling, thread_name_prefix="nbx-read")
        self._lock = threading.Lock()
        self._round = [1, 0, 0, 0.0]          # read_bytes' round: [width, reads, bytes, seconds]
        self.bytes = 0
        self.seconds = 0.0

    @property
    def ceiling(self) -> int:
        return self._growth.ceiling

    @property
    def width(self) -> int:
        return self._growth.width

    @property
    def io(self):
        """(width, executor): the split `safetensors.read_bytes` / `convert_into` / `split_across_workers`
        take, at the width the reader stands at now."""
        return self._growth.width, self._pool

    def _note(self, width: int, nbytes: int, seconds: float, judged: bool) -> None:
        with self._lock:
            self.bytes += nbytes
            self.seconds += seconds
            if judged:
                self._growth.note(width, nbytes, seconds)

    def read_bytes(self, fd: int, offset: int, nbytes: int, out=None):
        """`nbytes` of the file at `offset`, read across the current width (`safetensors.read_bytes`), timed, into
        `out` when given (a writable contiguous uint8 array of `nbytes`: a staging slot, a tensor's own bytes). A width
        is judged on a round of reads, as `map` judges it: as many reads as the width, each one the library's split
        would cut at the ceiling (`safetensors.spans`: at least a page per read at the most this reader may use) and
        that did run at the width (`safetensors._read_width`: a read too small for it runs on fewer threads) - a
        smaller read is its latency, not the width's rate, and only counts (the first smoke on Kokoro-82M judged
        width 1 on a 4 KB norm at 0.001 GB/s, 2026-11-19)."""
        from nbxtensor.io import safetensors as _sf
        width = self._growth.width
        t0 = time.perf_counter()
        buf = _sf.read_bytes(fd, offset, nbytes, (width, self._pool), out)
        dt = time.perf_counter() - t0
        eligible = _sf._read_width(nbytes, width) == width and (
            len(_sf.spans(nbytes, 1, _sf.PAGE, self.ceiling)) == self.ceiling or self.ceiling == 1)
        with self._lock:
            self.bytes += nbytes
            self.seconds += dt
            if not eligible:
                return buf
            if self._round[0] != width:
                self._round = [width, 0, 0, 0.0]
            self._round[1] += 1
            self._round[2] += nbytes
            self._round[3] += dt
            if self._round[1] >= width:
                self._growth.note(width, self._round[2], self._round[3])
                self._round = [self._growth.width, 0, 0, 0.0]
        return buf

    def _judge(self, width: int, nbytes: float, seconds: float) -> None:
        with self._lock:
            self._growth.note(width, nbytes, seconds)

    def map(self, fn: Callable[[_T], _R], items: Iterable[_T], nbytes: Callable[[_T], int]) -> Iterator[_R]:
        """`fn(item)` for every item, `width` of them in flight, the results as they complete. A round is as many
        completions as the width it started at; its rate (the bytes `nbytes` gives the items completed in it, over its
        seconds) judges that width, and the next round runs at the width the rule gives. A width is judged on a WINDOW: it
        opens once the reads started before the width moved have ended (from then every read in flight was started at
        this width), closes when `width` reads have ended inside it, and is judged once every read that overlapped it
        has ended: each read gives the window its bytes pro rata to the part of its life inside it, over the window's
        seconds. Counting whole reads by their completion overrated a wider width with the reads carried into it (1196)
        and, counting only the reads started in a round, underrated every width by the reads in flight at its end
        (1197; qa, 2026-11-19 and 21). A window the end of the items reaches before it is judged is not judged and only
        counts in the bytes: open, fewer than `width` reads are in flight from then (the load's tail, not the width),
        which settled a short load a doubling or two low (qa on 1200); closed, the reads straddling its close then run
        faster and their share inside it, pro rata to their life, credits it with bytes moved after it, up to +10 %
        (qa on 1204). The reads a wait hands back together are taken in the
        order they ended. Each read's end is taken in its own thread, not when the caller sees it. `fn` reads by its own
        means and must not use this reader's `io` (its threads are this call's own)."""
        todo = list(items)
        if not todo:
            return
        it = iter(todo)
        pending: Dict = {}                   # future -> (item, the second it was started)
        clock = time.perf_counter

        def timed(item):
            return fn(item), clock()          # its end, in the thread that read it

        with ThreadPoolExecutor(max_workers=self.ceiling, thread_name_prefix="nbx-read-map") as pool:
            def fill():
                """Fills the width; True when the items ran out short of it (the in-flight count falls from now)."""
                while len(pending) < self._growth.width:
                    item = next(it, _END)
                    if item is _END:
                        return True
                    pending[pool.submit(timed, item)] = (item, clock())
                return False
            begun = clock()
            width, carried, opens, closes, ended, lives = self._growth.width, set(), begun, None, 0, []
            carried_end = begun                  # the latest end of the reads carried into this width
            drained = fill()                     # the end of the items reached this window before it closed
            try:
                while pending:
                    finished, _ = wait(list(pending), return_when=FIRST_COMPLETED)
                    done = []
                    for f in finished:
                        item, start = pending.pop(f)
                        done.append((f, item, start) + tuple(f.result()))
                    for f, item, start, result, end in sorted(done, key=lambda d: d[4]):
                        n = int(nbytes(item))
                        self._note(width, n, 0.0, False)
                        if opens is None:
                            if f in carried:
                                carried.discard(f)
                                carried_end = max(carried_end, end)
                            if not carried:
                                opens = carried_end
                        else:
                            lives.append((n, start, end))
                            if closes is None and end >= opens:
                                ended += 1
                                closes = end if ended >= width else None
                        yield result
                    if closes is not None and all(s >= closes for _, s in pending.values()):
                        was = width
                        if not drained:
                            self._judge(width, sum(n * _inside(s, e, opens, closes) for n, s, e in lives),
                                        closes - opens)
                        width, closes, ended, lives, drained = self._growth.width, None, 0, [], False
                        carried = set(pending) if width != was else set()
                        carried_end = float("-inf")
                        opens = None if carried else clock()
                    if fill():                   # the end of the items before the judgment: an open window then
                        drained = True           # measures the tail, a closed one its straddling reads sped up
            finally:
                self._note(width, 0, clock() - begun, False)
                for f in pending:
                    f.cancel()

    def close(self) -> None:
        """Ends the threads of `read_bytes` (`io`). The reader's maker owns its life: one reader serves every load of a
        process, so the loader that made it closes it once it loads no more. `map` runs threads of its own call."""
        self._pool.shutdown(wait=True)

    def measured(self) -> Dict[str, object]:
        """What the loads measured: the width settled on, or, when the loads did not conclude (`settled` False), the
        best width they measured, never the next one to try (None when no width was measured); its draws' spread; the
        rate at each width (bytes/s), the bytes read and their seconds, the ceiling. Keeping it is the caller's."""
        g = self._growth
        best = g.width if g.settled else (max(g.rates, key=g.rates.get) if g.rates else None)
        at = g.draws.get(best) or []
        return {"workers": best, "settled": g.settled, "rates": dict(g.rates), "bytes": self.bytes,
                "seconds": self.seconds, "ceiling": g.ceiling, "start": g.start,
                "draws": {w: list(v) for w, v in g.draws.items()},
                "spread": (min(at), max(at)) if at else None}

    def said(self) -> str:
        """The launch line's words for `measured()`."""
        m = self.measured()
        gbps = (m["bytes"] / m["seconds"] / 1e9) if m["seconds"] else 0.0
        steps = ", ".join(f"{w}: {r / 1e9:.2f}" for w, r in sorted(m["rates"].items()))
        spread = (f", {m['spread'][0] / 1e9:.2f}-{m['spread'][1] / 1e9:.2f} GB/s over {len(m['draws'][m['workers']])} "
                  f"round(s) at that width") if m["spread"] else ""
        began = f", started at {m['start']} (an earlier load's)" if m["start"] else ""
        width = ("no width measured" if m["workers"] is None else
                 f"{m['workers']} parallel read(s){'' if m['settled'] else ' (the best measured, not settled)'}")
        return (f"read {m['bytes'] / 1e9:.2f} GB in {m['seconds']:.1f} s ({gbps:.2f} GB/s), {width} of at most "
                f"{m['ceiling']}{began}{spread}"
                + (f"; GB/s by width {steps}" if steps else ""))
