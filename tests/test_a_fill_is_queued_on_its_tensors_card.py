"""`zeros`, a fill with 0, the mark an index selection leaves and the reads of a device tensor by the host (`to_host`,
`numpy`, `item`, `copy_` into a host tensor): each goes in the queue of the tensor's card, whichever card is current, and
the card that was current is current again after it. A fill returns to the host before it has run and nothing orders two
cards' queues: in another card's, it lands after the write that follows it and erases it.

What this test would do if the code were wrong: the card current when the runtime is asked would not be the tensor's (no
card needed), the frozen plan would replay the fill on the card that was current, and with the queue of one card held the
value written after the fill would be lost, or the value read would be the one before the write (two cards) - RED."""
import ctypes
from types import SimpleNamespace

import numpy as np
import pytest

import nbxtensor
from nbxtensor import DType, tensor as tensor_module
from nbxtensor.backend import frozen_plan, runtime
from nbxtensor.memory.allocator import DeviceAllocator
from nbxtensor.tensor import Tensor

N = 1 << 20
#: seconds after which a hold opens by itself; a read that waits for its card's work, as it must, waits that long
BOUND, READ_BOUND = 5.0, 0.5


@pytest.fixture
def two_host_cards(monkeypatch):
    """Two cards made of host memory, card 0 current: `asked` is what the runtime is asked, each with the card current
    then. The pool is off: a block an earlier test parked is a real device address."""
    blocks, asked, current = {}, [], {"card": 0}

    def malloc(nbytes, dev_idx=None, pooled=True):
        buf = ctypes.create_string_buffer(b"\xa5" * int(nbytes), int(nbytes))
        blocks[ctypes.addressof(buf)] = buf
        return ctypes.addressof(buf)

    def door(name, act):
        return staticmethod(lambda *a: (asked.append((name, current["card"])), act(*a))[1])

    select = staticmethod(lambda card: current.__setitem__("card", int(card)))
    monkeypatch.setattr(DeviceAllocator, "_pool_enabled", False)
    monkeypatch.setattr(DeviceAllocator, "_interceptor", None)
    monkeypatch.setattr(DeviceAllocator, "malloc_direct", staticmethod(malloc))
    monkeypatch.setattr(DeviceAllocator, "free_direct", staticmethod(lambda ptr, *owner: blocks.pop(ptr, None)))
    monkeypatch.setattr(DeviceAllocator, "memset_direct", door("fill", ctypes.memset))
    monkeypatch.setattr(DeviceAllocator, "memcpy_direct", door("copy", lambda d, s, n, kind=3: ctypes.memmove(d, s, n)))
    monkeypatch.setattr(DeviceAllocator, "sync_direct", staticmethod(lambda: None))
    monkeypatch.setattr(DeviceAllocator, "get_device", staticmethod(lambda: current["card"]))
    monkeypatch.setattr(DeviceAllocator, "set_device", select)
    monkeypatch.setattr(DeviceAllocator, "restore_device", select)
    monkeypatch.setattr(tensor_module._faults, "check_device_faults", lambda *a, **k: None)
    monkeypatch.setattr(runtime, "gpu_backend", lambda: "cuda")
    monkeypatch.setattr(runtime._DEVICE_CACHE, "idx", None, raising=False)
    return SimpleNamespace(asked=asked, current=current)


def _into_host(t):
    return nbxtensor.empty(tuple(t.shape), dtype=t.dtype, device="cpu").copy_(t)


FILLS = {"fill_": lambda t: t.fill_(0), "setitem": lambda t: t.__setitem__(slice(None), 0),
         "mark": lambda t: tensor_module._fill_bytes(t, 0)}
READS = {"to_host": lambda t: t.to_host().numpy(), "numpy": lambda t: t.numpy(), "copy_": lambda t: _into_host(t).numpy(),
         "item": lambda t: np.asarray(t.item())}


@pytest.mark.parametrize("card", [0, 1])
@pytest.mark.parametrize("name", ["zeros", *sorted(FILLS)])
def test_a_fill_is_asked_with_its_tensors_card_current_and_the_other_card_comes_back(two_host_cards, name, card):
    if name == "zeros":
        t = nbxtensor.zeros((4,), dtype=DType.float32, device=card)
    else:
        t = nbxtensor.empty((4,), dtype=DType.float32, device=card)
        FILLS[name](t)
    assert t._device_idx == card and two_host_cards.asked == [("fill", card)]
    assert two_host_cards.current["card"] == 0
    assert ctypes.string_at(t.data_ptr(), 16) == bytes(16)


@pytest.mark.parametrize("card", [0, 1])
@pytest.mark.parametrize("name", sorted(READS))
def test_a_read_is_asked_with_its_tensors_card_current_and_the_other_card_comes_back(two_host_cards, name, card):
    t = nbxtensor.zeros((1,), dtype=DType.float32, device=card)
    two_host_cards.asked.clear()
    assert READS[name](t) == 0.0
    assert [a for a in two_host_cards.asked if a[0] == "copy"][0] == ("copy", card)
    assert two_host_cards.current["card"] == 0


def test_the_other_card_comes_back_when_the_fill_is_refused(two_host_cards, monkeypatch):
    t = nbxtensor.empty((4,), dtype=DType.float32, device=1)

    def refuse(*a):
        raise RuntimeError("refused")
    monkeypatch.setattr(DeviceAllocator, "memset_direct", staticmethod(refuse))
    with pytest.raises(RuntimeError, match="refused"):
        t.fill_(0)
    assert two_host_cards.current["card"] == 0


def test_a_frozen_plan_records_the_tensors_card_before_its_fill(two_host_cards, monkeypatch):
    """The plan's own recorder behind the allocator: each fill is replayed on its tensor's card, and the one after it on
    the card that was current."""
    state = frozen_plan.STATE
    second = nbxtensor.empty((4,), dtype=DType.float32, device=1)
    first = nbxtensor.empty((4,), dtype=DType.float32, device=0)
    monkeypatch.setattr(DeviceAllocator, "_interceptor", state)
    monkeypatch.setattr(frozen_plan, "arm_launch_recorder", lambda on: None)
    monkeypatch.setattr(state, "rec_dev", None)

    def run():
        second.fill_(0)
        first.fill_(0)

    records, failed, broken = frozen_plan.record(run, None, {})
    assert failed is None and broken is None
    assert records == [(frozen_plan.SETDEV, (1,)), (frozen_plan.MEMSET, (second.data_ptr(), 0, 16)),
                       (frozen_plan.SETDEV, (0,)), (frozen_plan.MEMSET, (first.data_ptr(), 0, 16))]


def _two_cards():
    """Two real cards that read each other's memory, as the first copy between them leaves them: before it, the driver
    orders a fill asked of the other card and the fault does not show."""
    if DeviceAllocator.device_count() < 2:
        pytest.skip("two cards")
    if not (DeviceAllocator.ensure_peer_access(1, 0) and DeviceAllocator.ensure_peer_access(0, 1)):
        pytest.skip("two cards that reach each other")


def _finish_both():
    for card in (1, 0):
        DeviceAllocator.ensure_launch_device(card)
        DeviceAllocator.sync_device()


@pytest.mark.parametrize("name", ["zeros", *sorted(FILLS)])
def test_what_is_written_after_a_fill_on_the_second_card_stays(name):
    """The queue of card 0, the current one, is held: a fill put there lands after the write that follows it."""
    _two_cards()

    def filled(t):
        if name == "zeros":
            return nbxtensor.zeros((N,), dtype=DType.float32, device=1)
        FILLS[name](t)
        return t

    t = Tensor.from_numpy(np.full(N, 7.0, np.float32), device=1)
    filled(t).fill_(1.0)                                 # the kernel compiled, the block in the pool, before the hold
    _finish_both()
    with DeviceAllocator.hold_stream(0, BOUND) as hold:
        t = filled(t)
        assert DeviceAllocator.get_device() == 0
        t.fill_(1.0)
        DeviceAllocator.ensure_launch_device(1)
        DeviceAllocator.sync_device()
        assert not hold.expired, "the hold opened before the write was done: nothing is proved"
    _finish_both()
    got = t.numpy()
    assert (got == 1.0).all(), f"read {np.unique(got)[:4]}"


@pytest.mark.parametrize("name", sorted(READS))
def test_a_read_of_the_second_card_waits_for_the_write_before_it(name):
    """The queue of card 1 is held with the write in it, card 0 is current. On two V100 the driver waits for that write
    even when the read is asked of card 0: this cell keeps the values right, the order of the calls above is the rule."""
    _two_cards()
    size = 1 if name == "item" else N
    t = Tensor.from_numpy(np.full(size, 0.0, np.float32), device=1)
    t.fill_(1.0)
    READS[name](t)
    t.fill_(2.0)
    _finish_both()
    DeviceAllocator.ensure_launch_device(1)
    with DeviceAllocator.hold_stream(0, READ_BOUND):
        t.fill_(1.0)
        DeviceAllocator.ensure_launch_device(0)
        got = READS[name](t)
    _finish_both()
    assert (got == 1.0).all(), f"read {np.unique(got)[:4]}"


def test_the_mark_of_an_index_selection_on_the_second_card_never_covers_its_result(monkeypatch):
    _two_cards()
    monkeypatch.setenv("NBX_INDEX_SELECT_SENTINEL", "1")
    x = Tensor.from_numpy(np.ones((4, 1024), np.uint8), device=1)
    index = Tensor.from_numpy(np.arange(1024, dtype=np.int64), device=1)
    nbxtensor.index_select(x, 1, index)
    _finish_both()
    with DeviceAllocator.hold_stream(0, BOUND) as hold:
        out = nbxtensor.index_select(x, 1, index)
        DeviceAllocator.ensure_launch_device(1)
        DeviceAllocator.sync_device()
        assert not hold.expired, "the hold opened before the selection was done: nothing is proved"
    _finish_both()
    got = out.numpy()
    assert (got == 1).all(), f"read {np.unique(got)[:4]}"
