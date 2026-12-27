"""Tensors a run has stopped using, kept until the device work that may still read them is done.

A kernel runs on its device after the call that launched it returns: a tensor dropped the moment its last reader is
launched would be freed under that reader. A run keeps what it drops in a `DeferredFrees` and releases it in batches -
when the batch reaches a byte cliff or a tensor count; earlier when a throttled reading of the device's free memory
shows the device within a reserve of its end (with the pool off only: under the pool a freed block stays parked and no
memory comes back to the device); at the end of the run (`finish`: synchronised first where a mid-run release is). While it
lives, a batch is also the allocator's out-of-memory reclaimer (`DeviceAllocator.register_oom_reclaim_hook`).

The thresholds are the caller's policy, handed in; the queue and the order of its frees are the library's.
"""
from __future__ import annotations

import weakref
from typing import Iterable, NamedTuple, Optional

from nbxtensor.errors import DeviceNotNamed
from nbxtensor.memory.allocator import DeviceAllocator


def cards_of(values: Iterable) -> set:
    """The indices of the cards whose memory `values` hold: a Tensor, a QuantizedTensor or a fused op's proxy answers by
    its `_device` ("cpu": the host, no card) and `_device_idx`, and a QuantizedWeight by its `data` and `scale`; a list
    or a tuple by its elements; a value without memory (None, an integer, a chain's sentinel) has none. `DeviceNotNamed`
    for a value placed on a card without its index, or holding bytes without a placement: skipped, its memory would be
    freed under a kernel that reads it."""
    import sys
    qw_mod = sys.modules.get("nbxtensor.weight_quant")
    qw_cls = getattr(qw_mod, "QuantizedWeight", None) if qw_mod is not None else None
    cards = set()
    for value in values:
        if isinstance(value, (list, tuple)):
            cards |= cards_of(value)
            continue
        if qw_cls is not None and isinstance(value, qw_cls):
            cards |= cards_of((value.data, value.scale))
            continue
        placement = getattr(value, "_device", None)
        if placement == "cpu":
            continue
        if isinstance(placement, str):
            index = getattr(value, "_device_idx", None)
            if index is None:
                raise DeviceNotNamed(f"a {type(value).__name__} is placed on '{placement}' and carries no card index "
                                     f"(_device_idx): the card to synchronise before its memory is freed is unknown")
            cards.add(int(index))
            continue
        nbytes = getattr(value, "nbytes", None)
        held = nbytes() if callable(nbytes) else 0
        if held > 0:
            raise DeviceNotNamed(f"a {type(value).__name__} holds {held} bytes and names no device (_device): the card "
                                 f"to synchronise before its memory is freed is unknown")
    return cards


def sync_devices_of(tensors: Iterable) -> None:
    """Synchronise every card that owns one of `tensors`, each once, the current one restored; none for a batch without
    a card's memory (`cards_of`). Freeing a pointer of device N while N's queue still reads it is the multi-card
    illegal-access class: the current device's synchronisation alone does not cover a batch holding pointers of several
    cards."""
    cards = sorted(cards_of(tensors))
    if not cards:
        return
    current = previous = DeviceAllocator.get_device()
    try:
        for card in cards:
            if card != current:
                DeviceAllocator.set_device(card)
                current = card
            DeviceAllocator.sync_device()
    finally:
        if current != previous:
            DeviceAllocator.restore_device(previous)


class Drain(NamedTuple):
    """One batch released by `DeferredFrees.step`: why ("cliff": the bytes or the count; "pressure": the device near its
    end), how many tensors and how many bytes."""
    reason: str
    tensors: int
    nbytes: int


class DeferredFrees:
    """The tensors a run dropped and has not yet freed (`add`), released by batch (`step`, `release`).

    `cliff` bytes or `count` tensors release the batch. With `reserve` > 0 and the allocator's pool off, a batch of at
    least `floor` bytes is also released when the device's free bytes, read at most once every `interval` steps, fall
    under `reserve`. `one_device`: every tensor of the run is on one device, whose queue runs in order - under the pool
    a block handed back is reissued only to work queued after its readers, so a mid-run release needs no
    synchronisation; across devices it always synchronises them. The final `release()` always does. Measured on an
    int4 prefill (2026-09-02, 22.7 s): 397 mid-run synchronisations held the host 15.5 s, and 401 free-memory readings
    cost 1.8 s under the pool, where they have no object."""

    def __init__(self, cliff: int, count: int, floor: Optional[int] = None, reserve: int = 0, interval: int = 1,
                 one_device: bool = True):
        self._held: list = []
        self.nbytes = 0
        self._cliff, self._count = int(cliff), int(count)
        self._floor = int(cliff if floor is None else floor)
        self._reserve, self._interval = int(reserve), int(interval)
        pooled = DeviceAllocator.pool_enabled()
        self._pressure_gate = self._reserve > 0 and not pooled
        self._sync_mid_run = not (one_device and pooled)
        self._last_check = -(1 << 30)
        ref = weakref.ref(self)

        def reclaim(dev_idx, nbytes_requested):          # the allocator's hook: what a held batch frees
            frees = ref()
            return 0 if frees is None else frees.release()

        DeviceAllocator.register_oom_reclaim_hook(reclaim)
        weakref.finalize(self, DeviceAllocator.unregister_oom_reclaim_hook, reclaim)

    def __len__(self) -> int:
        return len(self._held)

    def add(self, t) -> None:
        """Keep `t` (None: nothing) until the batch is released."""
        if t is not None:
            self._held.append(t)
            self.nbytes += t.nbytes()

    def step(self, at: int) -> Optional[Drain]:
        """After step `at` of the run: release the batch when a threshold is reached; what was released, or None."""
        tensors, nbytes = len(self._held), self.nbytes
        if nbytes >= self._cliff or tensors >= self._count:
            reason = "cliff"
        elif self._pressure_gate and nbytes >= self._floor and at - self._last_check >= self._interval:
            self._last_check = at
            if not DeviceAllocator.device_free_bytes() < self._reserve:     # a refused read rises (review 2026-11-13)
                return None
            reason = "pressure"
        else:
            return None
        self.release(sync=self._sync_mid_run)
        return Drain(reason, tensors, nbytes)

    def finish(self) -> int:
        """The run's end: the batch freed, synchronising first only where a mid-run release would (several devices, or
        the pool off). On one device under the pool a block handed back is parked and reissued only to work queued
        after its readers, and a block that leaves the pool for the driver is freed by a call that waits for it itself
        (Metal's free flushes its queue; cudaFree synchronises): the end of a run needs no wait of its own. A replayed
        decode step recorded this one as a device synchronisation at every token (2 a token on TinyLlama, Metal
        2026-11-13). The bytes freed."""
        return self.release(sync=self._sync_mid_run)

    def release(self, sync: bool = True) -> int:
        """Free the batch now, after synchronising every device owning one of its tensors (`sync`); the bytes freed."""
        if not self._held:
            return 0
        if sync:
            sync_devices_of(self._held)
        freed, self.nbytes = self.nbytes, 0
        self._held.clear()
        return freed

__all__ = [
    "cards_of",
    "sync_devices_of",
    "Drain",
    "DeferredFrees",
]
