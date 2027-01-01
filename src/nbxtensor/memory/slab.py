"""Slab allocators: a run's device allocations carved out of one block per device, and the interceptor that serves
them (moved from the engine's frozen-plan replayer, M2).

A replay recording (the engine's `triton/replay.py`) runs a step once with every allocation it makes served from a slab,
so that the addresses its launches recorded stay valid when they are replayed: the replay issues the same launches in
the same order, so every reuse the recorded run made is safe at replay. `SlabInterceptor` stands in front of the
allocator (`DeviceAllocator.install_interceptor`) and routes: while recording, to the slab of the requested device;
between recordings, to the recycled per-step slab when one is in force; else to the allocator itself, measuring the
watermark a slab will be sized from. Torch-free.
"""
from __future__ import annotations

import contextlib
from typing import Dict, List, Optional, Tuple

from nbxtensor.memory.allocator import AllocatorInterceptor, DeviceAllocator

ALIGN = 512       # matches typical device allocation granularity

# Slabs with outstanding carved allocations - the free path consults this PERMANENTLY (not only while recording): a
# slab-carved tensor may die on any later run when its arena slot is overwritten, and its finalizer must return the
# range to the slab, never free a slab-interior pointer to the driver.
ACTIVE_SLABS: List["SlabAllocator"] = []


def forget_device(dev: int) -> None:
    """The slabs of `dev`'s context leave `ACTIVE_SLABS` once the device was given back (`release_device_context`): their
    memory went with the context, their carved tensors' frees are no-ops (`DeviceAllocator.free_device`'s generation
    rule), and a slab left there would claim the free of a new tensor the new context put at the same address."""
    ACTIVE_SLABS[:] = [s for s in ACTIVE_SLABS if s.device != dev or s.generation == DeviceAllocator.generation(dev)]


def _carve(free_list: List[Tuple[int, int]], need: int) -> Optional[int]:
    """First fit: the offset of the first free range holding `need` aligned bytes, the range shrunk; None if none."""
    for i, (off, sz) in enumerate(free_list):
        if sz >= need:
            if sz == need:
                free_list.pop(i)
            else:
                free_list[i] = (off + need, sz - need)
            return off
    return None


def _give_back(free_list: List[Tuple[int, int]], off: int, sz: int) -> List[Tuple[int, int]]:
    """The free list with [off, off + sz) returned, sorted and its neighbours merged."""
    free_list.append((off, sz))
    free_list.sort()
    merged: List[Tuple[int, int]] = []
    for o, s_ in free_list:
        if merged and merged[-1][0] + merged[-1][1] == o:
            merged[-1] = (merged[-1][0], merged[-1][1] + s_)
        else:
            merged.append((o, s_))
    return merged


def first_fit_extent(events: List[Tuple[int, int, int]]) -> int:
    """The slab a run needs: the highest offset `SlabAllocator`'s first fit reaches when it serves `events` - the run's
    pooled allocations and frees in order, (+1, key, aligned bytes) and (-1, key, 0) - from a slab without end. It is
    at least the live peak and at most the sum: a first fit leaves holes a later, larger block cannot use. Sized from
    the live peak alone, Allegro-TI2V's encoder tile (9.0 GB live) was short by 22.6 GB at its recording, the retry
    then took 31.7 GB of a 32 GB card for a run that never holds more than 8.6 GB (2026-11-04)."""
    end = 1 << 62
    free_list: List[Tuple[int, int]] = [(0, end)]
    at: Dict[int, Tuple[int, int]] = {}
    top = 0
    for sign, key, need in events:
        if sign > 0:
            off = _carve(free_list, need)
            at[key] = (off, need)
            top = max(top, off + need)
        elif key in at:
            free_list = _give_back(free_list, *at.pop(key))
    return top


class SlabAllocator:
    """First-fit free-list allocator over ONE device slab.

    The recording run's malloc/free sequence drives carving/reuse; the
    replay issues the same launches in the same order, so every reuse
    the recorded run performed is serialization-safe at replay.
    """

    def __init__(self, nbytes: int, dev_idx: Optional[int]) -> None:
        self.size = int(nbytes)
        self.dev_idx = dev_idx
        # the device and its context's generation the slab is made in: its release frees with them (a no-op once the
        # device is given back, `DeviceAllocator.free_device`)
        self.device = dev_idx if dev_idx is not None else DeviceAllocator.get_device()
        self.generation = DeviceAllocator.generation(self.device)
        self.base = DeviceAllocator.malloc_direct(self.size, self.device)
        self.free_list: List[Tuple[int, int]] = [(0, self.size)]
        self.allocs: Dict[int, Tuple[int, int]] = {}  # ptr -> (off, sz)
        self.shortfall = 0  # aligned bytes we could not serve
        # A retired slab (failed recording attempt / invalidated plan)
        # must NOT cudaFree while tensors carved from it are alive:
        # their finalizers free slab-interior pointers, which the seam
        # routes back here. Actual release happens when the last
        # outstanding alloc returns. Probe 2 proved the hazard: an
        # eager release left the text-encoder outputs dangling
        # ("Pointer argument cannot be accessed" + invalid cudaFree of
        # a slab-interior pointer).
        self.retired = False
        ACTIVE_SLABS.append(self)

    def malloc(self, nbytes: int) -> int:
        need = (int(nbytes) + ALIGN - 1) // ALIGN * ALIGN
        off = _carve(self.free_list, need)
        if off is not None:
            ptr = self.base + off
            self.allocs[ptr] = (off, need)
            return ptr
        self.shortfall += need
        return 0

    def free(self, ptr: int) -> bool:
        entry = self.allocs.pop(ptr, None)
        if entry is None:
            return False
        self.free_list = _give_back(self.free_list, *entry)
        if self.retired and not self.allocs:
            self._release_now()
        return True

    def retire(self) -> None:
        """Deferred release: cudaFree only after the last outstanding
        carved allocation has been returned by its owner's finalizer."""
        self.retired = True
        if not self.allocs:
            self._release_now()

    def _release_now(self) -> None:
        if self.base:
            DeviceAllocator.free_direct(self.base, self.device, self.generation)
            self.base = 0
        if self in ACTIVE_SLABS:
            ACTIVE_SLABS.remove(self)


class StepSlab(SlabAllocator):
    """Per-sequence slab RECYCLED at every decode step (P-REPLAY-KV-
    DECODE B1). reset() returns the whole range to the free list so
    the next step's allocations carve IDENTICAL addresses (the decode
    graph's allocation order is structurally constant - census-
    proven); allocations from previous steps become 'stale' and their
    later finalizer frees are absorbed silently (the range is already
    recycled - safe because each step's consumers run before the next
    step begins in the synchronous decode timeline)."""

    #: what a step slab adds to the bytes a measured step carved: a quarter more, and 64 MiB (the decode stabilizer's
    #: own margin since its introduction - a measured step's carve sequence may vary by a few allocations)
    MARGIN_RATIO, MARGIN_BYTES = 1.25, 64 << 20

    def __init__(self, nbytes: int, dev_idx: Optional[int]) -> None:
        super().__init__(nbytes, dev_idx)
        self.stale: set = set()
        self.carve_sizes: List[int] = []   # diagnosis: per-step size seq
        self.prev_carve: Optional[List[int]] = None

    @classmethod
    def for_carved(cls, carved_bytes: int, dev_idx: Optional[int]) -> "StepSlab":
        """The step slab for a step that carved `carved_bytes` in total (pure bump: no reuse inside a step)."""
        return cls(int(carved_bytes * cls.MARGIN_RATIO) + cls.MARGIN_BYTES, dev_idx)

    def malloc(self, nbytes: int) -> int:
        """PURE BUMP carving - mid-step frees are absorbed without
        recycling (see free below), so placement is a pure function of
        the allocation-size sequence (measured identical step-to-step)
        and IMMUNE to free-timing nondeterminism (GC-cycle finalizers
        fire at variable points; first-fit reuse turned that into
        per-step placement churn - measured: identical size sequences,
        differing offsets)."""
        self.carve_sizes.append(int(nbytes))
        need = (int(nbytes) + ALIGN - 1) // ALIGN * ALIGN
        off, sz = self.free_list[0]
        if sz < need:
            self.shortfall += need
            return 0
        self.free_list[0] = (off + need, sz - need)
        ptr = self.base + off
        self.allocs[ptr] = (off, need)
        return ptr

    def reset(self) -> None:
        self.prev_carve = self.carve_sizes
        self.carve_sizes = []
        self.stale.update(self.allocs.keys())
        self.allocs.clear()
        self.free_list = [(0, self.size)]

    def free(self, ptr: int) -> bool:
        """Absorb without recycling: the range stays consumed until the
        next reset (bump purity beats intra-step reuse)."""
        if ptr in self.stale:
            self.stale.discard(ptr)
            return True
        if ptr in self.allocs:
            self.allocs.pop(ptr)
            return True
        return False


class SlabInterceptor(AllocatorInterceptor):
    """The allocator's interceptor for slab-served runs. Its state is read and set by the replayer that owns it:

    * `recording` with `slabs` (one per device) or `slab`: every pooled allocation is carved from the slab of the
      REQUESTED device (serving a device-1 tensor from device 0's slab yields a pointer into the wrong card's memory -
      a wrong result or an illegal access, never a clear error); a slab that cannot serve it, or a device without
      one, refuses the recording through `slab_refused(reason)` and the allocator serves it.
    * `stab_slab`: the recycled per-step slab in force; an allocation over it is served by the allocator (address
      stability degrades for that tensor only).
    * `measuring`: the allocator serves, and the aligned bytes are counted per pointer and device (`live`,
      `high_water`, `live_by_dev`, `high_water_by_dev`, `total_measured`) - what a slab is sized from. An allocation
      made inside `unmeasured()` (a runtime sweep) is served and not counted; a counted pointer freed there still
      leaves the count.

    A block outside the pool (`pooled=False`, a weight arena) is never a slab's. A free returns to the slab that
    carved the pointer, if any, before the allocator sees it."""

    def __init__(self) -> None:
        self.measuring = False
        self.recording = False
        self.slab: Optional[SlabAllocator] = None
        self.slabs: Dict[int, SlabAllocator] = {}
        self.stab_slab: Optional["StepSlab"] = None
        # Per-device measurement: one high-water mark cannot size slabs for a run allocating on several cards without
        # sizing each to the SUM.
        self.live_by_dev: Dict[int, int] = {}
        self.high_water_by_dev: Dict[int, int] = {}
        self.driver_base_by_dev: Dict[int, int] = {}
        self.driver_high_water_by_dev: Dict[int, int] = {}
        self.measured_dev: Dict[int, int] = {}
        # measuring counters (aligned bytes)
        self.live = 0
        self.high_water = 0
        self.measured: Dict[int, int] = {}  # ptr -> aligned size
        self.total_measured = 0             # cumulative (never decremented)
        # the run's pooled allocations and frees in order, per device (`first_fit_extent`: the slab they need)
        self.events_by_dev: Dict[int, List[Tuple[int, int, int]]] = {}
        self._seq = 0
        self._key_of_ptr: Dict[int, int] = {}

    def slab_refused(self, reason: str) -> None:
        """A recording the slabs cannot serve: the owner decides (a replayer abandons the plan, by name)."""
        raise NotImplementedError(f"{type(self).__qualname__} does not say what a refused slab does: {reason}")

    def malloc(self, direct, nbytes, dev_idx, pooled):
        if not pooled:
            return direct(nbytes, dev_idx, False)
        if self.recording and (self.slab is not None or self.slabs):
            _dev = dev_idx if dev_idx is not None else DeviceAllocator.get_device()
            _slab = self.slabs.get(_dev, self.slab)
            if _slab is not None:
                ptr = _slab.malloc(nbytes)
                if ptr:
                    return ptr
                self.slab_refused(f"slab exhausted on device {_dev} (short {_slab.shortfall} B)")
            else:
                self.slab_refused(f"no slab recorded for device {_dev}")
            return direct(nbytes, dev_idx, True)
        if self.stab_slab is not None and not self.unmeasured:       # a sweep's scratch is not the step's
            ptr = self.stab_slab.malloc(nbytes)
            if ptr:
                return ptr
        if self.measuring:
            _d0 = dev_idx if dev_idx is not None else DeviceAllocator.get_device()
            _pre_live = DeviceAllocator._cuda_live_bytes.get(_d0, 0)
            if not self.unmeasured:
                self.driver_base_by_dev.setdefault(_d0, _pre_live)
        ptr = direct(nbytes, dev_idx, True)
        if self.measuring and ptr:
            _d = dev_idx if dev_idx is not None else DeviceAllocator.get_device()
            _post_live = DeviceAllocator._cuda_live_bytes.get(_d, 0)
            if self.unmeasured:
                _unmeasured_delta = _post_live - _pre_live
                if _unmeasured_delta > 0 and _d in self.driver_base_by_dev:
                    self.driver_base_by_dev[_d] += _unmeasured_delta
            else:
                need = (int(nbytes) + ALIGN - 1) // ALIGN * ALIGN
                self.measured[ptr] = need
                self.total_measured += need
                self.live += need
                if self.live > self.high_water:
                    self.high_water = self.live
                self.measured_dev[ptr] = _d
                self._seq += 1                    # a key per allocation: a pointer the allocator reuses is a new block
                self._key_of_ptr[ptr] = self._seq
                self.events_by_dev.setdefault(_d, []).append((1, self._seq, need))
                self.live_by_dev[_d] = self.live_by_dev.get(_d, 0) + need
                if self.live_by_dev[_d] > self.high_water_by_dev.get(_d, 0):
                    self.high_water_by_dev[_d] = self.live_by_dev[_d]
                held_delta = _post_live - self.driver_base_by_dev[_d]
                if held_delta > self.driver_high_water_by_dev.get(_d, 0):
                    self.driver_high_water_by_dev[_d] = held_delta
        return ptr

    def free(self, direct, ptr):
        for slab in ACTIVE_SLABS:
            if slab.free(ptr):
                return  # returned to its slab (maybe releasing it)
        if self.measuring:
            need = self.measured.pop(ptr, 0)
            self.live -= need
            _d = self.measured_dev.pop(ptr, None)
            if _d is not None:
                self.live_by_dev[_d] = self.live_by_dev.get(_d, 0) - need
                _k = self._key_of_ptr.pop(ptr, None)
                if _k is not None:
                    self.events_by_dev.setdefault(_d, []).append((-1, _k, 0))
        return direct(ptr)


@contextlib.contextmanager
def unmeasured():
    """Allocations made inside are not the measured run's: a runtime sweep (`ops._configs.run_with_notice`) allocates
    its candidates, its screening copies and `do_bench`'s flush scratch, and gives them all back to the driver before it
    returns. Counted, they sized every replay slab measured over a sweep and stayed held for the plan's life (a 1 MB
    lm_head plan measured 269 MB). A counted pointer freed inside still leaves the count, and what the driver holds for
    the run is counted again from what is left when the scope ends. Any interceptor in force reads the scope in its
    `unmeasured` (`AllocatorInterceptor`); without one, nothing changes."""
    i = DeviceAllocator._interceptor
    if i is None:
        yield
        return
    base = dict(i.driver_base_by_dev) if isinstance(i, SlabInterceptor) else {}
    held = {d: DeviceAllocator._cuda_live_bytes.get(d, 0) for d in base}
    i.unmeasured = getattr(i, "unmeasured", 0) + 1          # an interceptor need not derive from the class
    try:
        yield
    finally:
        i.unmeasured -= 1
        for d in base:                   # only what the scope leaves held is not the run's, not all it took meanwhile
            i.driver_base_by_dev[d] = base[d] + max(0, DeviceAllocator._cuda_live_bytes.get(d, 0) - held[d])

__all__ = [
    "ALIGN",
    "ACTIVE_SLABS",
    "forget_device",
    "first_fit_extent",
    "SlabAllocator",
    "StepSlab",
    "SlabInterceptor",
    "unmeasured",
]
