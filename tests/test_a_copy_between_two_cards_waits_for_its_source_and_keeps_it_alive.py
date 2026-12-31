"""A copy between two cards reads a finished source, and its source lives until the copy is over.

The copy is posted on the arrival card's queue. Nothing orders that queue with the source card's, and the host waits for
neither: a copy posted while a kernel still writes the source carries half-written values, and a source dropped right
after the call gives its block back to the pool of its card, where the next kernel writes over what the copy still
reads. A model placed on two cards then answers wrong, with no error raised.

What this test does if the code is wrong:
1. `Tensor.to_device` or `transfer_tensor` posts the copy without waiting for the source card before it, or returns
   without waiting for the arrival card after it;
2. a view that is not dense is laid out contiguous while another card is current, or its contiguous copy dies before the
   copy between the cards is over;
3. the link between the two cards is not asked for before the copy;
4. a copy from the host, or on one card, waits more than it did.
No device is needed: the allocator's doors are replaced by a recorder.

Run: python -m pytest tests/test_a_copy_between_two_cards_waits_for_its_source_and_keeps_it_alive.py
"""
import weakref

import pytest

from nbxtensor.dtype.nbx_dtype import DType
from nbxtensor.memory.device_transfer import transfer_tensor
from nbxtensor.memory.allocator import DeviceAllocator
from nbxtensor.tensor import Tensor

SOURCE, ARRIVAL, ELSEWHERE = 0, 1, 2
DOORS = {"to_device": lambda t, card: t.to_device(card), "transfer_tensor": transfer_tensor}
ADDRESS, DENSE_COPY, NEW = 0x10000, 0x20000, 0x30000


class Witness:
    """An object a weak reference can follow."""


class Recorder:
    """The allocator's doors, written down in order with the card current at each one."""

    def __init__(self, monkeypatch):
        self.current, self.calls, self.read, self.alive = ELSEWHERE, [], None, []
        doors = {"set_device": self.set_device, "restore_device": self.set_device, "get_device": lambda: self.current,
                 "sync_device": self.sync, "alloc_device": self.alloc, "memcpy": self.memcpy,
                 "ensure_peer_access": lambda a, b: self.calls.append(("peer", a, b)), "free_device": lambda *a, **k: None}
        for name, door in doors.items():
            monkeypatch.setattr(DeviceAllocator, name, staticmethod(door))
        monkeypatch.setattr(Tensor, "contiguous", self.contiguous_of())

    def contiguous_of(self):
        """`Tensor.contiguous`, which launches a kernel on the current card and returns a tensor nobody else holds."""
        def contiguous(tensor):
            self.calls.append(("contiguous", self.current))
            out = card_tensor(DENSE_COPY, tensor._shape, tensor._device_idx)
            out._base = Witness()        # dies with the tensor, which takes no weak reference itself
            self.read = weakref.ref(out._base)
            return out
        return contiguous

    def set_device(self, card):
        self.current = card

    def sync(self, *_args, **_kwargs):
        self.calls.append(("sync", self.current))
        self.alive.append(self.read is None or self.read() is not None)

    def alloc(self, nbytes, *_args, **_kwargs):
        self.calls.append(("alloc", self.current, nbytes))
        return NEW

    def memcpy(self, dst, src, nbytes, kind=None, **_kwargs):
        self.calls.append(("memcpy", self.current, dst, src, nbytes, kind))


def card_tensor(address, shape, card, strides=None):
    """A float32 tensor of card `card` at `address`, which owns nothing."""
    if strides is None:
        strides, step = [], 1
        for extent in reversed(shape):
            strides.insert(0, step)
            step *= extent
    return Tensor(address, tuple(shape), tuple(strides), DType.float32, "cuda", device_idx=card)


def copied(door, tensor, card):
    """The tensor `door` returns, which no longer owns its address: that address is no block of a real pool."""
    out = DOORS[door](tensor, card)
    out._owns_data = False
    return out


@pytest.fixture
def recorder(monkeypatch):
    return Recorder(monkeypatch)


@pytest.mark.parametrize("door", DOORS)
def test_a_dense_source_is_finished_before_the_copy_and_the_copy_before_the_return(recorder, door):
    out = copied(door, card_tensor(ADDRESS, (2, 3), SOURCE), ARRIVAL)
    assert recorder.calls == [("peer", SOURCE, ARRIVAL), ("sync", SOURCE), ("alloc", ARRIVAL, 24),
                              ("memcpy", ARRIVAL, NEW, ADDRESS, 24, 3), ("sync", ARRIVAL)]
    assert (out._device_idx, out._shape, out._strides, out.data_ptr()) == (ARRIVAL, (2, 3), (3, 1), NEW)
    assert recorder.current == ARRIVAL, "the arrival card is the current one on return, as it always was"


@pytest.mark.parametrize("door", DOORS)
def test_a_view_that_is_not_dense_is_laid_out_on_its_own_card_and_lives_until_the_copy_is_over(recorder, door):
    view = card_tensor(ADDRESS, (2, 3), SOURCE, strides=(8, 1))
    assert not view.spans_densely()
    copied(door, view, ARRIVAL)
    assert recorder.calls == [("contiguous", SOURCE), ("peer", SOURCE, ARRIVAL), ("sync", SOURCE),
                              ("alloc", ARRIVAL, 24), ("memcpy", ARRIVAL, NEW, DENSE_COPY, 24, 3), ("sync", ARRIVAL)]
    assert recorder.alive == [True, True], "the contiguous copy died while the arrival card could still read it"


@pytest.mark.parametrize("door", DOORS)
def test_a_dense_permuted_source_keeps_its_strides(recorder, door):
    out = copied(door, card_tensor(ADDRESS, (3, 2), SOURCE, strides=(1, 3)), ARRIVAL)
    assert out._strides == (1, 3)
    assert ("memcpy", ARRIVAL, NEW, ADDRESS, 24, 3) in recorder.calls


@pytest.mark.parametrize("door", DOORS)
def test_an_empty_source_copies_nothing(recorder, door):
    out = copied(door, card_tensor(ADDRESS, (0, 3), SOURCE), ARRIVAL)
    assert recorder.calls == []
    assert (out._device_idx, out._shape) == (ARRIVAL, (0, 3))


@pytest.mark.parametrize("door", DOORS)
def test_a_copy_from_the_host_waits_for_nothing(recorder, door):
    host = Tensor.empty_host((2, 3), DType.float32)
    copied(door, host, ARRIVAL)
    assert recorder.calls == [("alloc", ARRIVAL, 24), ("memcpy", ARRIVAL, NEW, host.data_ptr(), 24, 1)]


def test_to_device_on_the_same_card_is_the_tensor_itself(recorder):
    tensor = card_tensor(ADDRESS, (2, 3), SOURCE)
    assert tensor.to_device(SOURCE) is tensor
    assert recorder.calls == []


def test_a_transfer_on_the_same_card_keeps_its_one_wait(recorder):
    copied("transfer_tensor", card_tensor(ADDRESS, (2, 3), SOURCE), SOURCE)
    waits_and_copy = [call for call in recorder.calls if call[0] != "peer"]
    assert waits_and_copy == [("sync", SOURCE), ("alloc", SOURCE, 24), ("memcpy", SOURCE, NEW, ADDRESS, 24, 3)]
