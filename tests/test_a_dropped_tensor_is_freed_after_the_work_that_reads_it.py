"""`nbxtensor.memory.deferred_frees`: the tensors a run drops wait in a `DeferredFrees` until a threshold releases
them - the bytes cliff or the count; earlier, with the pool off, when the device's free memory falls under a reserve -
every device owning one of them synchronised first, and the batch answers the allocator's out-of-memory reclaim while
it lives. The NeuroBrix engine's two hot loops held this queue themselves until 2026-11-12.

What this test would do if the code were wrong: a batch released under its cliff and count, one kept past them, the
pressure reading taken under the pool or more often than its interval, a release freeing before the devices
synchronised, a multi-device release mid-run without a synchronisation, a card owning a tensor of the batch not
synchronised (or one owning none), memory of an unknown card freed in silence, a reclaimer left registered once the
batch is gone, the bytes counted wrong - RED."""
import gc

import numpy as np
import pytest

from nbxtensor._impl.ops.fused_upsample_conv import BroadcastClonePyroxy, FusionUpsampleProxy
from nbxtensor._impl.ops.residual_chain import ChainSentinel
from nbxtensor.errors import DeviceNotNamed
from nbxtensor.memory import deferred_frees as D
from nbxtensor.memory.allocator import DeviceAllocator as DA
from nbxtensor.memory.arena import Arena
from nbxtensor.quant.quantized_tensor import QuantizedTensor
from nbxtensor.tensor import DType, Tensor


def _accelerator():
    if DA.device_count() == 0:          # only a machine without an accelerator skips; any other error fails
        pytest.skip("no accelerator on this machine")


def _t(n):
    return Tensor.from_numpy(np.zeros(n, np.float32))


@pytest.fixture
def synced(monkeypatch):
    seen = []
    monkeypatch.setattr(D, "sync_devices_of", lambda ts: seen.append(len(list(ts))))
    return seen


def test_the_cliff_and_the_count_release_the_batch(synced, monkeypatch):
    _accelerator()
    monkeypatch.setattr(DA, "pool_enabled", classmethod(lambda cls: True))
    frees = D.DeferredFrees(cliff=100, count=3)
    frees.add(_t(10))                                   # 40 bytes
    frees.add(None)
    assert (len(frees), frees.nbytes) == (1, 40) and frees.step(0) is None
    frees.add(_t(15))                                   # 100 bytes: the cliff
    assert frees.step(1) == D.Drain("cliff", 2, 100) and (len(frees), frees.nbytes) == (0, 0)
    assert synced == [], "one device under the pool: a mid-run release synchronises nothing"
    for _ in range(3):
        frees.add(_t(1))
    assert frees.step(2) == D.Drain("cliff", 3, 12)
    frees.add(_t(1))
    assert frees.release() == 4 and synced == [1], "the final release synchronises first"
    assert frees.release() == 0 and synced == [1], "an empty batch synchronises nothing"


def test_several_devices_or_no_pool_synchronise_every_mid_run_release(synced, monkeypatch):
    _accelerator()
    monkeypatch.setattr(DA, "pool_enabled", classmethod(lambda cls: True))
    frees = D.DeferredFrees(cliff=4, count=99, one_device=False)
    frees.add(_t(1))
    assert frees.step(0).reason == "cliff" and synced == [1]
    monkeypatch.setattr(DA, "pool_enabled", classmethod(lambda cls: False))
    frees = D.DeferredFrees(cliff=4, count=99)
    frees.add(_t(1))
    frees.step(0)
    assert synced == [1, 1]


def test_the_pressure_reading_is_throttled_and_never_taken_under_the_pool(synced, monkeypatch):
    _accelerator()
    reads = []
    free = {"bytes": 10_000}
    monkeypatch.setattr(DA, "device_free_bytes", staticmethod(lambda *a: reads.append(1) or free["bytes"]))
    monkeypatch.setattr(DA, "pool_enabled", classmethod(lambda cls: True))
    pooled = D.DeferredFrees(cliff=1 << 20, count=99, floor=4, reserve=1 << 30, interval=1)
    pooled.add(_t(4))
    assert pooled.step(0) is None and reads == []
    monkeypatch.setattr(DA, "pool_enabled", classmethod(lambda cls: False))
    frees = D.DeferredFrees(cliff=1 << 20, count=99, floor=32, reserve=5_000, interval=3)
    frees.add(_t(4))                                    # 16 bytes: under the floor
    assert frees.step(0) is None and reads == []
    frees.add(_t(4))                                    # 32 bytes: the floor; 10 000 free is over the reserve
    assert frees.step(1) is None and reads == [1]
    free["bytes"] = 100
    assert frees.step(2) is None and reads == [1], "read again before its interval"
    assert frees.step(4) == D.Drain("pressure", 2, 32) and reads == [1, 1] and synced == [2]


def test_a_live_batch_is_the_allocator_s_reclaimer_and_leaves_with_it(synced):
    _accelerator()
    gc.collect()                                        # the batches of the tests before leave first
    before = len(DA._oom_reclaim_hooks)
    frees = D.DeferredFrees(cliff=1 << 30, count=99)
    frees.add(_t(8))
    assert len(DA._oom_reclaim_hooks) == before + 1
    assert DA._oom_reclaim_hooks[-1](DA.get_device(), 0) == 32 and len(frees) == 0 and synced == [1]
    del frees
    gc.collect()
    assert len(DA._oom_reclaim_hooks) == before


# -- which cards are synchronised: real tensors on several cards, the driver's calls replaced -------------------------

class Cards:
    """The driver of a process that has used cards 0, 1 and 2, card 1 current: what is asked of it, in order."""
    def __init__(self):
        self.current, self.calls = 1, []

    def select(self, card):
        self.current = card

    def sync(self):
        self.calls.append(self.current)


@pytest.fixture
def cards(monkeypatch):
    from nbxtensor.backend import runtime
    from nbxtensor.memory import device_memory
    cards = Cards()
    monkeypatch.setattr(runtime, "gpu_backend", lambda: "cuda")          # a proxy keeps the `device` of what it holds
    monkeypatch.setattr(device_memory, "SELECTED", {0, 1, 2})
    monkeypatch.setattr(DA, "get_device", staticmethod(lambda: cards.current))
    monkeypatch.setattr(DA, "set_device", staticmethod(cards.select))
    monkeypatch.setattr(DA, "sync_device", staticmethod(cards.sync))
    return cards


def _on(card, device="cuda"):
    return Tensor(0x1000, (4,), (1,), DType.float32, device=device, device_idx=card)     # a view of memory not its own


def _quantized(card):
    q = QuantizedTensor.__new__(QuantizedTensor)
    q.qweight = _on(card)
    return q


@pytest.mark.cardless
@pytest.mark.parametrize("batch, synchronised", [
    (lambda: [_on(2), _on(0), _on(2)], [0, 2]),
    (lambda: [_on(1), _on(1)], [1]),
    (lambda: [_on(2)], [2]),
    (lambda: [_on(0, "cpu"), _on(0, "cpu")], []),
    (lambda: [_on(0, "cpu"), _on(1)], [1]),
    (lambda: [], []),
    (lambda: [_on(1).reshape(2, 2), _on(2).select(0, 1)], [1, 2]),
    (lambda: [_quantized(2)], [2]),
    (lambda: [[_on(0), None], (_on(2), 3)], [0, 2]),
    (lambda: [FusionUpsampleProxy(_on(2), 2, 2, (1, 1, 4, 4))], [2]),
    (lambda: [BroadcastClonePyroxy(_on(0), 0, 2, (2, 4), (8,))], [0]),
    (lambda: [None, 3, "a", np.zeros(4), ChainSentinel(1, (4,), None, None)], []),
], ids=["two cards", "the current card", "another card", "host", "host and card", "empty", "views", "quantized",
        "lists", "upsample proxy", "broadcast proxy", "no memory"])
def test_each_card_that_owns_a_tensor_is_synchronised_once_and_the_current_one_restored(cards, batch, synchronised):
    D.sync_devices_of(iter(batch()))
    assert cards.calls == synchronised and cards.current == 1


@pytest.mark.cardless
def test_a_batch_of_the_current_card_selects_nothing(cards, monkeypatch):
    monkeypatch.setattr(DA, "set_device", staticmethod(lambda card: pytest.fail(f"card {card} selected")))
    D.sync_devices_of([_on(1), _on(1)])
    assert cards.calls == [1]


@pytest.mark.cardless
def test_the_current_card_is_restored_when_a_synchronisation_fails(cards, monkeypatch):
    def refused():
        raise RuntimeError("sticky")

    monkeypatch.setattr(DA, "sync_device", staticmethod(refused))
    with pytest.raises(RuntimeError, match="sticky"):
        D.sync_devices_of([_on(2)])
    assert cards.current == 1


@pytest.mark.cardless
def test_memory_whose_card_is_unknown_is_an_error_that_names_it_and_nothing_is_freed(cards):
    class Nameless:                                              # not a Tensor, whose own fields refuse an absent index
        def nbytes(self):
            return 16

    class Unnumbered(Nameless):
        _device = "cuda"

    with pytest.raises(DeviceNotNamed, match="Unnumbered is placed on 'cuda' and carries no card index"):
        D.sync_devices_of([_on(0), Unnumbered()])
    frees = D.DeferredFrees(cliff=1 << 30, count=99)
    frees.add(Nameless())
    with pytest.raises(DeviceNotNamed, match="Nameless holds 16 bytes and names no device"):
        frees.release()
    assert cards.calls == [] and (len(frees), frees.nbytes) == (1, 16)


@pytest.mark.cardless
def test_a_batch_and_a_slot_store_wait_for_every_card_before_they_drop_anything(cards, monkeypatch):
    frees = D.DeferredFrees(cliff=1 << 30, count=99, one_device=False)
    for card in (2, 0, 2):
        frees.add(_on(card))
    held = []
    monkeypatch.setattr(DA, "sync_device", staticmethod(lambda: (cards.sync(), held.append(len(frees)))))
    assert frees.release() == 48 and cards.calls == [0, 2] and held == [3, 3]
    cards.calls.clear()
    store = Arena(3, num_weights=1)
    store[0], store[2] = _on(1), _on(0)
    store.views["w"] = (_on(1), _on(2))                          # a view a bind derived from a weight
    store.release()
    assert cards.calls == [0, 1, 2] and store.slots == [None] * 3 and store.views == {}


def test_the_queue_takes_every_slot_value_the_hot_loop_drops_lazy_proxies_included():
    """The hot loop drops whatever a slot held: a Tensor, a QuantizedTensor or a fused op's lazy proxy (a broadcast
    clone, a residual chain). The queue sizes each by `nbytes()`; a broadcast-clone proxy had only `_nbytes` and the run
    failed on CUDA (Sana 512 --triton, 2026-11-12). Every one now answers `nbytes()`."""
    from nbxtensor._impl.ops import fused_upsample_conv as F, residual_chain as R
    from nbxtensor.quant.quantized_tensor import QuantizedTensor
    lazy = [c for m in (F, R) for c in vars(m).values() if isinstance(c, type) and "_nbytes" in vars(c)]
    for cls in lazy + [QuantizedTensor]:
        assert callable(getattr(cls, "nbytes", None)), f"{cls.__name__} has _nbytes but no nbytes()"
    proxy = F.BroadcastClonePyroxy.__new__(F.BroadcastClonePyroxy)
    for name in F.BroadcastClonePyroxy.__slots__:
        object.__setattr__(proxy, name, None)
    frees = D.DeferredFrees(cliff=10 ** 12, count=10 ** 6)
    frees.add(proxy)                                            # its _nbytes is 0 by design: it owns no storage
    assert frees.nbytes == proxy._nbytes
