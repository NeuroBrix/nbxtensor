"""Allocator pool default-on gate pins (P-PREFILL-TRITON lever 1, 2026-09-02).

The free-list pool in `DeviceAllocator` cut the cold xlong triton prefill
by 41 % (one cudaMalloc + one cudaFree per op output, 82 s of host API
time on a 172 s run). Turning it on by default needed two more bricks,
found by the re-attribution run itself: the pool parked the LOAD phase's
temporaries, and the first attention chunk's autotune benchmark (its cache-flush scratch,
then 256 MiB on every call, now sized from the device file's last-level
cache and taken once per device) found 121 MiB free on a 32 GB card.

Pins (CPU-only - no device, no driver):
  1. Default semantics: the pool is on unless NBX_ALLOC_POOL=0.
  2. Observability: the free-list push / exact-hit / smallest-fit
     accounting (`_pool_cached_bytes`, peak, slack) matches the bytes
     moved, so NBX_ALLOC_STATS reads the pool's true contribution to the
     driver watermark.
  3. The autotune headroom guard retries a launch ONCE after an
     out-of-memory failure (pool flushed, reclaimers drained), re-raises
     any other error untouched, and gives up after a second OOM.
  4. The parked-bytes cap: a push that would cross the cap evicts the
     largest parked blocks first (driver free, live bytes decremented);
     a block larger than the whole cap is never parked.

Runnable two ways:
  - pytest:  PYTHONPATH=src python3 -m pytest tests/test_alloc_pool_gate.py -v
  - script:  PYTHONPATH=src python3 tests/test_alloc_pool_gate.py
"""
from __future__ import annotations

import os

try:
    import pytest
except ModuleNotFoundError:  # script-mode under the pytest-less GPU venv
    class _NoPytest:
        @staticmethod
        def raises(exc):
            class _Ctx:
                def __enter__(self):
                    return self

                def __exit__(self, et, ev, tb):
                    assert et is not None and issubclass(et, exc), f"expected {exc}"
                    return True
            return _Ctx()

    pytest = _NoPytest()  # type: ignore

from nbxtensor.memory.allocator import DeviceAllocator


class _PoolState:
    """Snapshot / restore of the class-level pool state around a test."""

    FIELDS = ("_POOL", "_pool_enabled", "_cuda_ptr_size", "_cuda_ptr_device",
              "_cuda_live_bytes", "_cuda_peak_bytes", "_pool_cap_bytes",
              "_range_size", "_range_bases", "_cuda_ptr_epoch",
              "_VMM")    # a card test before this one leaves its expandable range here (2026-11-04: 3 red in order)

    def __enter__(self):
        self.saved = {f: getattr(DeviceAllocator, f) for f in self.FIELDS}
        self.init = getattr(DeviceAllocator, "_pool_enabled_init", None)
        self.env = os.environ.get("NBX_ALLOC_POOL")
        for f in self.FIELDS:
            v = self.saved[f]
            setattr(DeviceAllocator, f, type(v)() if isinstance(v, (dict, list)) else v)
        from nbxtensor.memory.pool import SegmentPool
        DeviceAllocator._POOL = SegmentPool(on_block=DeviceAllocator._block_reported)   # a fresh pool, its stats at 0
        return self

    def __exit__(self, *a):
        for f in self.FIELDS:
            setattr(DeviceAllocator, f, self.saved[f])
        DeviceAllocator._pool_enabled_init = False if self.init is None else self.init
        if self.env is None:
            os.environ.pop("NBX_ALLOC_POOL", None)
        else:
            os.environ["NBX_ALLOC_POOL"] = self.env
        return False


def _reinit(env_value):
    DeviceAllocator._pool_enabled_init = False
    if env_value is None:
        os.environ.pop("NBX_ALLOC_POOL", None)
    else:
        os.environ["NBX_ALLOC_POOL"] = env_value
    DeviceAllocator._maybe_init_pool()
    return DeviceAllocator._pool_enabled


def test_pool_is_on_by_default_and_zero_disables_it():
    with _PoolState():
        assert _reinit(None) is True
        assert _reinit("1") is True
        assert _reinit("0") is False


MiB = 1 << 20


class _FakeDriver:
    """Disjoint ranges handed out and taken back, so the pool's segments are real ones (S4a, 2026-10-27: blocks are
    slices of driver segments; a pointer the driver never issued is refused)."""
    def __init__(self):
        self.next, self.live, self.freed, self.refuse_once = 1 << 32, {}, [], False
        self.refusals, self.asked = 0, []      # refusals: how many calls in a row the card refuses; asked: every size

    def cudaMalloc(self, out, size):
        self.asked.append(size.value)
        if self.refuse_once:                 # one refusal (cudaErrorMemoryAllocation), as a full card gives
            self.refuse_once = False
            return 2
        if self.refusals:
            self.refusals -= 1
            return 2
        p = self.next
        self.next += size.value + (2 * MiB)
        self.live[p] = size.value
        out._obj.value = p
        return 0

    def cudaFree(self, ptr):
        assert ptr.value in self.live, f"the driver never issued {ptr.value:#x}"
        self.freed.append(self.live.pop(ptr.value))
        return 0


def _with_driver(monkeypatch):
    import nbxtensor.tensor as nt
    import nbxtensor.backend.runtime as _nbx_runtime
    drv = _FakeDriver()
    monkeypatch.setattr(_nbx_runtime, "gpu_runtime", lambda: drv)
    monkeypatch.setattr(_nbx_runtime, "backend_table", lambda: {"malloc": "cudaMalloc", "free": "cudaFree"})
    # the fake driver's ABI is CUDA's: a host with no card (no backend to name) reads it as one, never skips
    monkeypatch.setattr(_nbx_runtime, "gpu_backend", lambda: "cuda")
    monkeypatch.setattr(DeviceAllocator, "get_device", staticmethod(lambda: 0))
    monkeypatch.setattr(DeviceAllocator, "_rung_limit_bytes", {0: None})
    return drv


def test_free_list_accounting_tracks_bytes_hits_and_splits(monkeypatch):
    with _PoolState():
        _reinit(None)
        drv = _with_driver(monkeypatch)
        dev = 0
        DeviceAllocator._pool_cap_bytes[dev] = 1 << 40
        # three large-class blocks (a 1 MiB request would carve a 2 MiB small segment of its own, 2026-11-01)
        ptrs = [DeviceAllocator.alloc_device(n) for n in (3 * MiB, 4 * MiB, 6 * MiB)]
        for p in ptrs:
            DeviceAllocator.free_device(p)
        assert DeviceAllocator._POOL.cached[dev] == 13 * MiB
        assert DeviceAllocator._POOL.cached_peak[dev] == 13 * MiB
        st = DeviceAllocator._POOL.stats
        exact0, fit0 = st["exact"], st["fit"]     # a growth is taken from its new segment: an exact hit each (2026-11-01)
        # Exact hit.
        assert DeviceAllocator._POOL.take(dev, 4 * MiB) == ptrs[1]
        assert st["exact"] == exact0 + 1 and DeviceAllocator._POOL.cached[dev] == 9 * MiB
        # Smallest block that holds it, split: 5 MiB from the 6 MiB segment, 1 MiB left free beside it.
        assert DeviceAllocator._POOL.take(dev, 5 * MiB) == ptrs[2]
        assert st["fit"] == fit0 + 1 and st["slack_total"] == 0
        assert DeviceAllocator._POOL.alloc_size[ptrs[2]] == 5 * MiB
        assert DeviceAllocator._POOL.cached[dev] == 4 * MiB
        # Miss: no free block holds 7 MiB.
        misses = st["miss"]
        assert DeviceAllocator._POOL.take(dev, 7 * MiB) is None
        assert st["miss"] == misses + 1
        # Peak unchanged by takes; nothing went back to the driver.
        assert DeviceAllocator._POOL.cached_peak[dev] == 13 * MiB and drv.freed == []


def test_autotune_headroom_guard_retries_once_then_gives_up():
    from nbxtensor._impl.ops import wrappers

    calls = {"launch": 0, "flush": 0, "hook": 0}
    saved = (DeviceAllocator.release_cached, DeviceAllocator.get_device,
             getattr(DeviceAllocator, "_oom_reclaim_hooks", None))
    try:
        DeviceAllocator.release_cached = staticmethod(lambda: calls.__setitem__("flush", calls["flush"] + 1) or 0)  # type: ignore
        DeviceAllocator.get_device = staticmethod(lambda: 0)  # type: ignore
        DeviceAllocator._oom_reclaim_hooks = [lambda dev, n: calls.__setitem__("hook", calls["hook"] + 1) or 0]

        def launch_oom_once(*a, **k):
            calls["launch"] += 1
            if calls["launch"] == 1:
                raise RuntimeError("CUDA out of memory. Tried to allocate 256.00 MiB.")
            return "ok"
        assert wrappers._autotune_headroom_guard(launch_oom_once)(1, x=2) == "ok"
        assert calls == {"launch": 2, "flush": 1, "hook": 1}

        def launch_other(*a, **k):
            raise RuntimeError("illegal memory access")
        with pytest.raises(RuntimeError):
            wrappers._autotune_headroom_guard(launch_other)()
        assert calls["flush"] == 1  # no flush, no retry for a non-OOM error

        def launch_oom_always(*a, **k):
            raise RuntimeError("CUDA out of memory. Tried to allocate 256.00 MiB.")
        with pytest.raises(RuntimeError):
            wrappers._autotune_headroom_guard(launch_oom_always)()
        assert calls["flush"] == 2  # one flush, one retry, then the raise
    finally:
        DeviceAllocator.release_cached, DeviceAllocator.get_device = saved[0], saved[1]  # type: ignore
        if saved[2] is None:
            delattr(DeviceAllocator, "_oom_reclaim_hooks")
        else:
            DeviceAllocator._oom_reclaim_hooks = saved[2]


def test_parked_cap_evicts_whole_segments_largest_first_and_never_parks_an_over_cap_block(monkeypatch):
    with _PoolState():
        _reinit(None)
        drv = _with_driver(monkeypatch)
        dev = 0
        DeviceAllocator._pool_cap_bytes[dev] = 10 * MiB
        a, b, c = (DeviceAllocator.alloc_device(6 * MiB), DeviceAllocator.alloc_device(3 * MiB),
                   DeviceAllocator.alloc_device(2 * MiB))
        DeviceAllocator.free_device(a)
        DeviceAllocator.free_device(b)
        assert DeviceAllocator._POOL.cached[dev] == 9 * MiB and drv.freed == []
        # The 2 MiB segment freed would park 11 MiB > cap: the largest wholly free segment (6 MiB) leaves first.
        DeviceAllocator.free_device(c)
        assert drv.freed == [6 * MiB]
        assert DeviceAllocator._POOL.cached[dev] == 5 * MiB
        assert DeviceAllocator._POOL.stats["evictions"] == 1
        assert DeviceAllocator._POOL.stats["evicted_bytes"] == 6 * MiB
        assert DeviceAllocator._cuda_live_bytes[dev] == 5 * MiB     # the evicted segment left the driver
        # A segment larger than the whole cap is never parked: straight back to the driver, the parked 3 + 2 MiB
        # untouched (a parked segment survives a device growth, 2026-11-01: it is the next request of its size's block).
        DeviceAllocator.free_device(DeviceAllocator.alloc_device(20 * MiB))
        assert drv.freed == [6 * MiB, 20 * MiB]
        assert DeviceAllocator._POOL.cached[dev] == 5 * MiB


def test_a_parked_segment_survives_a_growth_and_leaves_at_a_refusal(monkeypatch):
    """A malloc the pool cannot serve grows the device and the parked segments stay (the next request of their size
    takes them whole: 164e89dc's flush before every growth emptied the small free segments and the scalars then carved
    large blocks - Allegro triton 16g, gate 2026-11-01); a malloc the driver refuses sends them back and is retried."""
    with _PoolState():
        _reinit(None)
        drv = _with_driver(monkeypatch)
        dev = 0
        DeviceAllocator._pool_cap_bytes[dev] = 1 << 40
        a = DeviceAllocator.alloc_device(4 * MiB)
        DeviceAllocator.free_device(a)
        assert DeviceAllocator._POOL.cached[dev] == 4 * MiB and drv.freed == []
        DeviceAllocator.alloc_device(8 * MiB)                  # the pool cannot serve it: the device grows
        assert drv.freed == [] and DeviceAllocator._POOL.cached[dev] == 4 * MiB
        assert DeviceAllocator.alloc_device(4 * MiB) == a      # the parked segment is this request's block
        DeviceAllocator.free_device(a)
        drv.refuse_once = True                                # the card is full: the refusal flushes the parked 4 MiB
        DeviceAllocator.alloc_device(12 * MiB)
        assert drv.freed == [4 * MiB] and DeviceAllocator._POOL.cached[dev] == 0


def test_a_fit_hands_out_less_than_the_split_threshold_of_slack(monkeypatch):
    """HAT-S at 2048 px on a 16 GB V100 (2026-10-22): its 2 304 MB conv output took the freed 4 096 MB mask's
    parked block whole, 1 792 MB held that no plan priced. Since S4a a block is split whenever what is left reaches
    `_POOL_SPLIT_MIN`, so a fit hands out less than that: the remainder stays free for the next request."""
    with _PoolState():
        _reinit(None)
        _with_driver(monkeypatch)
        dev = 0
        DeviceAllocator._pool_cap_bytes[dev] = 1 << 40
        big = DeviceAllocator.alloc_device(4 * MiB)
        DeviceAllocator.free_device(big)
        got = DeviceAllocator._POOL.take(dev, 2304 * 1024)               # 2.25 MiB of 4: 1.75 MiB split off
        assert got == big and DeviceAllocator._POOL.alloc_size[got] == 2304 * 1024
        assert DeviceAllocator._POOL.cached[dev] == 4 * MiB - 2304 * 1024
        small = DeviceAllocator.alloc_device(2560 * 1024)
        DeviceAllocator.free_device(small)
        got = DeviceAllocator._POOL.take(dev, 2 * MiB)                   # 0.5 MiB left: under the threshold
        assert DeviceAllocator._POOL.stats["slack_max"] < DeviceAllocator._POOL.split_min, DeviceAllocator._POOL.stats


if __name__ == "__main__":
    test_pool_is_on_by_default_and_zero_disables_it()
    test_autotune_headroom_guard_retries_once_then_gives_up()
    print("OK 4/4")


def test_a_refused_growth_is_retried_at_the_size_the_pool_records(monkeypatch):
    """A small request grows the device by a small SEGMENT (`grow_size`: 2 MiB for a 1 KiB request); when the driver
    refuses and the flushed pool lets the retry through, the retry must ask the driver for that segment too - the pool
    records the segment's size and carves later small blocks from it. Before (54aab11a .. 2026-11-02): the retries
    asked for the REQUEST's bytes, so the pool carved 2 MiB of blocks out of a 1 KiB driver allocation.
    What this test would do if the code were wrong: the driver's allocation smaller than the pool's segment - RED."""
    with _PoolState():
        _reinit(None)
        drv = _with_driver(monkeypatch)
        dev = 0
        DeviceAllocator._pool_cap_bytes[dev] = 1 << 40
        a = DeviceAllocator.alloc_device(8 * MiB)
        DeviceAllocator.free_device(a)                         # a wholly free segment the refusal can flush
        drv.refuse_once = True
        p = DeviceAllocator.alloc_device(1024)                # small: a 2 MiB segment, refused once, retried
        size_in_driver = drv.live[p]
        assert size_in_driver == DeviceAllocator._POOL.grow_size(1024), (size_in_driver, DeviceAllocator._POOL.grow_size(1024))


def _idle_holding(ptrs, then=None):
    """A reclaimer that holds `ptrs` idle (a replay plan's slab between two runs) and frees them all at the first ask,
    `then` called after."""
    held = list(ptrs)

    def reclaim(dev):
        n = 0
        while held:
            p = held.pop()
            n += DeviceAllocator._cuda_ptr_size[p]
            DeviceAllocator.free_device(p)
        if then is not None:
            then()
        return n
    return reclaim


class _OnlyReclaimer:
    """The idle reclaimers replaced by one for the test, the process's own put back after it."""

    def __init__(self, reclaim):
        self.reclaim = reclaim

    def __enter__(self):
        self.saved = DeviceAllocator._idle_reclaimers
        DeviceAllocator._idle_reclaimers = []
        DeviceAllocator.register_idle_reclaimer(self.reclaim)
        return self

    def __exit__(self, *a):
        DeviceAllocator._idle_reclaimers = self.saved
        return False


def test_a_small_block_an_idle_reclaim_frees_in_a_partial_segment_is_served_without_the_driver(monkeypatch):
    """MiniCPM-o-4_5 duplex triton (2026-12-31, hift_stream): a refused small request, the idle reclaim parks a block of
    a 2 MiB segment its neighbours still hold; the old path flushed, grew a new small segment and the pool's take
    preferred the parked block to it, `assert taken == p` raised. The block is now served at once: no new driver
    segment, its size, device, epoch and trace recorded as for any pool hit."""
    import nbxtensor.memory.allocator as al
    with _PoolState():
        _reinit(None)
        drv = _with_driver(monkeypatch)
        dev = 0
        DeviceAllocator._pool_cap_bytes[dev] = 1 << 40
        half = 512 * 1024
        a, b, c = (DeviceAllocator.alloc_device(half) for _ in range(3))   # one 2 MiB segment, c its 1 MiB tail
        assert drv.asked == [2 * MiB] and {a, b, c} <= set(DeviceAllocator._cuda_ptr_size)
        DeviceAllocator.free_device(DeviceAllocator.alloc_device(8 * MiB))  # a wholly free segment the first rung flushes
        sites = []
        monkeypatch.setattr(al, "_MALLOC_TRACE_FILE", "trace")
        monkeypatch.setattr(al, "_record_malloc_site", lambda ptr, n, d, pooled=True: sites.append((ptr, n, d)))
        asked = len(drv.asked)
        drv.refusals = 2                                   # the first call and the retry after the flush

        def next_epoch():                                  # b handed out again must carry the epoch it is served in
            monkeypatch.setattr(DeviceAllocator, "_alloc_epoch", DeviceAllocator._alloc_epoch + 1)   # put back after
        with _OnlyReclaimer(_idle_holding([c, b], then=next_epoch)):   # b and c merge: 1.5 MiB beside the live a
            got = DeviceAllocator.alloc_device(MiB)        # a smallest fit too small to split: the whole 1.5 MiB served
        assert got == b, (hex(got), hex(b))
        assert drv.asked[asked:] == [2 * MiB, 2 * MiB], drv.asked[asked:]   # no third call: no new segment
        assert drv.freed == [8 * MiB] and set(drv.live) == {a}       # only the small segment a opened
        assert DeviceAllocator._cuda_ptr_size[b] == 3 * half       # what was served, not what was asked
        assert DeviceAllocator._cuda_ptr_device[b] == dev
        assert DeviceAllocator._cuda_ptr_epoch[b] == DeviceAllocator._alloc_epoch
        assert sites == [(b, 3 * half, dev)]


def _two_large_segments_held(drv):
    """An 8 MiB segment cut in two 4 MiB blocks (`x` live, `y` idle) and a 6 MiB segment `z` idle."""
    x = DeviceAllocator.alloc_device(8 * MiB)
    DeviceAllocator.free_device(x)
    assert DeviceAllocator.alloc_device(4 * MiB) == x
    y = DeviceAllocator.alloc_device(4 * MiB)
    assert y == x + 4 * MiB
    z = DeviceAllocator.alloc_device(6 * MiB)
    assert drv.asked == [8 * MiB, 6 * MiB]
    return x, y, z


def test_a_large_block_an_idle_reclaim_frees_in_a_partial_segment_is_served_without_the_driver(monkeypatch):
    """The large class without an expandable range: the reclaim parks `y` (4 MiB, its segment pinned by `x`) and the
    whole `z`; a 3 MiB request fits `y` under the half rule and is served from it, no driver call, `z` kept parked."""
    with _PoolState():
        _reinit(None)
        drv = _with_driver(monkeypatch)
        dev = 0
        DeviceAllocator._pool_cap_bytes[dev] = 1 << 40
        x, y, z = _two_large_segments_held(drv)
        drv.refusals = 1
        with _OnlyReclaimer(_idle_holding([y, z])):
            got = DeviceAllocator.alloc_device(3 * MiB)
        assert got == y
        assert drv.asked == [8 * MiB, 6 * MiB, 3 * MiB] and drv.freed == []
        assert DeviceAllocator._cuda_ptr_size[y] == 3 * MiB
        assert DeviceAllocator._POOL.cached[dev] == 1 * MiB + 6 * MiB


def test_a_large_request_the_half_rule_keeps_off_the_reclaimed_blocks_grows_a_segment_of_its_own(monkeypatch):
    """The same reclaim, a 1.5 MiB request: the half rule keeps it off `y` (2.5 MiB would stay pinned) and off `z`, so
    the wholly free `z` is flushed, the driver gives 1.5 MiB and the pool hands back that very segment."""
    with _PoolState():
        _reinit(None)
        drv = _with_driver(monkeypatch)
        dev = 0
        DeviceAllocator._pool_cap_bytes[dev] = 1 << 40
        x, y, z = _two_large_segments_held(drv)
        drv.refusals = 1
        want = 3 * MiB // 2
        with _OnlyReclaimer(_idle_holding([y, z])):
            got = DeviceAllocator.alloc_device(want)
        assert drv.asked == [8 * MiB, 6 * MiB, want, want] and drv.freed == [6 * MiB]
        assert drv.live[got] == want and got not in (x, y, z)
        assert DeviceAllocator._cuda_ptr_size[got] == want
        assert DeviceAllocator._POOL.cached[dev] == 4 * MiB        # y parked, z gone back to the driver


def test_an_unpooled_request_after_an_idle_reclaim_still_goes_to_the_driver(monkeypatch):
    """`pooled=False` (a weight arena) never takes a pool block, after a reclaim neither: the parked `y` stays parked
    and the driver gives the arena its own allocation."""
    with _PoolState():
        _reinit(None)
        drv = _with_driver(monkeypatch)
        dev = 0
        DeviceAllocator._pool_cap_bytes[dev] = 1 << 40
        x, y, z = _two_large_segments_held(drv)
        drv.refusals = 1
        with _OnlyReclaimer(_idle_holding([y, z])):
            got = DeviceAllocator.alloc_device(4 * MiB, pooled=False)
        assert got not in (x, y, z) and drv.live[got] == 4 * MiB
        assert drv.asked == [8 * MiB, 6 * MiB, 4 * MiB, 4 * MiB] and drv.freed == [6 * MiB]
        assert DeviceAllocator._POOL.cached[dev] == 4 * MiB
        DeviceAllocator.free_device(got)
        assert drv.freed == [6 * MiB, 4 * MiB]          # handed straight back to the driver


# Card-less range: the driver and the VMM are the expandable-range suite's fakes, the card the imposed rung.
from test_the_large_class_grows_in_an_expandable_range import card  # noqa: E402,F401  (fixture)


@pytest.mark.parametrize("nbytes, pooled", [(MiB // 2, True), (10 * MiB, False)], ids=["small", "unpooled"])
def test_a_range_block_an_idle_reclaim_frees_gives_its_chunks_back_before_the_driver_is_asked_again(card, nbytes, pooled,
                                                                                                      monkeypatch):
    """On a 20 MiB card an idle holder keeps a 20 MiB block of the range: a small request (its own 2 MiB segment) and
    a weight arena (`pooled=False`) are refused, the reclaim frees the block and its chunks, still mapped, are given
    back before the driver is asked again. Red before: the free block kept its 10 chunks mapped and the second malloc
    was refused under the rung."""
    import nbxtensor.backend.runtime as _nbx_runtime
    monkeypatch.setattr(_nbx_runtime, "gpu_backend", lambda: "cuda")   # the fakes' ABI, on a host with no card too
    DeviceAllocator._rung_limit_bytes[0] = 20 * MiB
    x = DeviceAllocator.alloc_device(20 * MiB)
    assert DeviceAllocator._POOL.ranges.get(0) and len(card.mapped) == 10
    with _OnlyReclaimer(_idle_holding([x])):
        got = DeviceAllocator.alloc_device(nbytes, pooled=pooled)
    assert got is not None and got != x
    assert DeviceAllocator._cuda_live_bytes[0] <= 20 * MiB
    assert len(card.mapped) < 10, "the freed range block kept its chunks mapped"
