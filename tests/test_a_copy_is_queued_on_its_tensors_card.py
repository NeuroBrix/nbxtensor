"""`Tensor.clone`, `copy_` and `__setitem__` between two contiguous tensors of one card: the copy goes on that card's queue,
whichever card is current. A device-to-device copy returns to the host before it has run and waits only for the queue it
joined: on another card's, nothing orders it with the kernels that write its source.

What this test would do if the code were wrong: the card current when the copy is asked would not be the tensors' (one
card), and with the queue of one card held the copy would read its source before the kernel launched ahead of it, or
after the one launched behind it (two cards) - RED."""
import numpy as np
import pytest

from nbxtensor.backend import runtime
from nbxtensor.memory.allocator import DeviceAllocator
from nbxtensor.tensor import Tensor

N = 1 << 20
#: seconds after which a hold opens by itself: a copy the driver makes wait for it ends too
BOUND = 5.0


def _clone(dst, src):
    return src.clone()


def _copy(dst, src):
    return dst.copy_(src)


def _setitem(dst, src):
    dst[:] = src
    return dst


COPIES = {"clone": _clone, "copy_": _copy, "setitem": _setitem}


def _full(value, card):
    return Tensor.from_numpy(np.full(N, value, np.float32), device=card)


@pytest.mark.parametrize("name", sorted(COPIES))
def test_the_tensors_card_is_current_when_the_copy_is_asked(name, monkeypatch):
    if DeviceAllocator.device_count() == 0:
        pytest.skip("no accelerator on this machine")
    src, dst = _full(1.0, 0), _full(0.0, 0)
    calls, set_device, memcpy = [], runtime.set_device, DeviceAllocator.memcpy
    monkeypatch.setattr(runtime, "set_device", lambda t: (calls.append(t._device_idx), set_device(t))[1])
    monkeypatch.setattr(DeviceAllocator, "memcpy", staticmethod(lambda *a, **k: (calls.append("copy"), memcpy(*a, **k))[1]))
    out = COPIES[name](dst, src)
    assert calls[-2:] == [0, "copy"]
    monkeypatch.undo()
    assert (out.numpy() == 1.0).all()


@pytest.mark.parametrize("written", ["before", "after"])
@pytest.mark.parametrize("name", sorted(COPIES))
def test_a_copy_on_the_second_card_keeps_its_place_while_the_first_is_current(name, written):
    """The source holds 1 when the copy is asked: written by a kernel still queued on its card ("before"), or about to be
    overwritten by the next one ("after"). The queue held is the one that makes a misplaced copy read the other value."""
    if DeviceAllocator.device_count() < 2:
        pytest.skip("two cards")
    copy = COPIES[name]
    src, dst = _full(0.0, 1), _full(7.0, 1)
    src.fill_(1.0)                                       # the kernel is compiled before a queue is held
    copy(dst, src)
    src.fill_(0.0 if written == "before" else 1.0)
    for card in (0, 1):
        DeviceAllocator.ensure_launch_device(card)
        DeviceAllocator.sync_device()
    DeviceAllocator.ensure_launch_device(1 if written == "before" else 0)
    with DeviceAllocator.hold_stream(0, BOUND) as hold:
        if written == "before":
            src.fill_(1.0)
        DeviceAllocator.ensure_launch_device(0)
        out = copy(dst, src)
        if written == "after":
            src.fill_(-1.0)
            DeviceAllocator.ensure_launch_device(1)
            DeviceAllocator.sync_device()
    for card in (0, 1):
        DeviceAllocator.ensure_launch_device(card)
        DeviceAllocator.sync_device()
    got = out.numpy()
    assert (got == 1.0).all(), f"read {np.unique(got)[:4]} (the hold {'expired' if hold.expired else 'lasted'})"
