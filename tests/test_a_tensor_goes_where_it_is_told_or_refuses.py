"""`Tensor.to(<device>)` brings the tensor to the device it names, or refuses that name; it never answers with the tensor
left where it was. The copies it, `copy_` and `__setitem__` ask for are on the tensor's own card, in order.

What this test does if the code is wrong: a place asked and not reached, a card this process does not see or another
backend's answered as if it were there, a dtype asked beside a place dropped, a copy to the host posted on the queue of
another card, a host value written into a card tensor by its host address - RED.
No device is needed: two cards are simulated, their memory the process's own, every door of the allocator recorded."""
import ctypes

import numpy as np
import pytest

from nbxtensor import tensor as tensor_module
from nbxtensor.backend import runtime
from nbxtensor.device import Device
from nbxtensor.dtype import DType
from nbxtensor.errors import DeviceNotNamed
from nbxtensor.memory.allocator import DeviceAllocator
from nbxtensor.tensor import Tensor

BACKENDS = ["cuda", "hip", "metal"]


class Cards:
    """Two cards whose memory is host memory: the copies are real, and what each door was asked is written down."""

    def __init__(self, monkeypatch, backend="cuda", count=2):
        self.current, self.calls, self.blocks = 0, [], {}
        monkeypatch.setattr(runtime, "gpu_backend", lambda: backend)
        monkeypatch.setattr(runtime, "_cached_device_idx", lambda: None)
        monkeypatch.setattr(runtime, "set_device", lambda t: self.select(t._device_idx))
        monkeypatch.setattr(tensor_module._faults, "check_device_faults", lambda: None)
        doors = {"device_count": lambda: count, "get_device": lambda: self.current, "set_device": self.select,
                 "restore_device": self.select, "ensure_launch_device": self.select, "alloc_device": self.alloc,
                 "memcpy": self.memcpy, "memcpy_async": self.memcpy_async, "free_device": lambda *a, **k: None,
                 "ensure_peer_access": lambda a, b: None,
                 "malloc_host_pinned": self.alloc, "free_host_pinned": lambda *a, **k: None,
                 "sync_device": lambda: self.calls.append(("sync", self.current))}
        for name, door in doors.items():
            monkeypatch.setattr(DeviceAllocator, name, staticmethod(door))

    def select(self, card):
        self.current = card

    def alloc(self, nbytes, *_a, **_k):
        block = (ctypes.c_uint8 * max(nbytes, 1))()
        self.blocks[ctypes.addressof(block)] = block
        return ctypes.addressof(block)

    def memcpy(self, dst, src, nbytes, kind=3):
        self.calls.append(("memcpy", kind, self.current))
        ctypes.memmove(dst, src, nbytes)

    def memcpy_async(self, dst, src, nbytes, kind=1, stream=0):
        self.calls.append(("memcpy_async", kind, self.current, stream))
        ctypes.memmove(dst, src, nbytes)


@pytest.fixture
def cards(monkeypatch):
    return Cards(monkeypatch)


def _values(shape=(2, 3)):
    return np.arange(np.prod(shape), dtype=np.float32).reshape(shape)


def _on(place, values=None):
    host = Tensor.from_numpy(_values() if values is None else values, device="cpu")
    return host if place == "cpu" else host.to_device(place)


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("ask", [lambda t, d: t.to(d), lambda t, d: t.to(str(d)), lambda t, d: t.to(device=d)])
@pytest.mark.parametrize("start, end", [("cpu", 0), ("cpu", 1), (1, "cpu"), (0, 1), (1, 0)])
def test_the_tensor_is_where_it_was_told_with_its_values(monkeypatch, backend, ask, start, end):
    Cards(monkeypatch, backend)
    t, current = _on(start), DeviceAllocator.get_device()
    out = ask(t, Device("cpu", 0) if end == "cpu" else Device(backend, end))
    assert DeviceAllocator.get_device() == current                  # what is allocated next stays where it was
    assert out.device == (Device("cpu", 0) if end == "cpu" else Device(backend, end))
    assert np.array_equal(out.to_host().numpy(), _values())


@pytest.mark.parametrize("start", ["cpu", 0, 1])
def test_a_tensor_already_there_is_itself_and_no_door_is_asked(cards, start):
    t = _on(start)
    cards.calls.clear()
    assert t.to(t.device) is t and t.to(str(t.device)) is t and t.to(device=t.device, dtype=DType.float32) is t
    assert t.to(None) is t and t.to(device=None) is t and t.to(None, DType.float32) is t
    assert cards.calls == []


def test_a_host_tensor_told_the_host_asks_no_runtime(monkeypatch):
    def none():
        raise AssertionError("a runtime was asked")
    monkeypatch.setattr(runtime, "gpu_backend", none)
    t = _on("cpu")
    assert t.to("cpu") is t and t.to("cpu:0") is t and t.to("cpu", DType.float16).nbx_dtype == DType.float16


def test_a_kind_alone_is_the_current_card(cards):
    host = _on("cpu")
    cards.select(1)
    assert host.to("cuda").device == Device("cuda", 1)


@pytest.mark.parametrize("name", ["cuda:2", "cuda:7", "metal:0", "hip:1", "nowhere:0", "cuda:x", "fgp:cuda:0,cuda:1"])
@pytest.mark.parametrize("start", ["cpu", 0])
def test_a_place_that_is_not_reached_is_refused_by_name(cards, name, start):
    t = _on(start)
    for ask in (lambda: t.to(device=name), lambda: t.to(name), lambda: t.to(name, non_blocking=True)):
        with pytest.raises(DeviceNotNamed, match=name.split(":")[0]):
            ask()


def test_the_makers_other_names_are_the_library_s(monkeypatch):
    Cards(monkeypatch, "metal", count=1)
    assert _on("cpu").to("mps").device == _on("cpu").to("mps:0").device == Device("metal", 0)


class _Theirs:
    """A device object of another library."""

    def __init__(self, kind, index=None):
        self.type, self.index = kind, index

    def __str__(self):
        return self.type if self.index is None else f"{self.type}:{self.index}"


def test_another_library_s_device_object_is_read(cards):
    assert _on("cpu").to(_Theirs("cuda", 1)).device == Device("cuda", 1)
    assert _on(1).to(_Theirs("cpu")).device == Device("cpu", 0)
    cards.select(0)
    assert _on("cpu").to(device=_Theirs("cuda")).device == Device("cuda", 0)


@pytest.mark.parametrize("start, end", [("cpu", "cuda:1"), (0, "cpu")])
def test_a_dtype_beside_a_place_is_obeyed_too(cards, start, end):
    values = np.array([[0.1, 70000.0], [-2.0, np.inf]], np.float32)
    for out in (_on(start, values).to(end, DType.float16), _on(start, values).to(device=end, dtype="float16")):
        assert str(out.device) == (end if end != "cpu" else "cpu:0") and out.nbx_dtype == DType.float16
        assert np.array_equal(out.to_host().numpy(), np.array([[0.1, 65504.0], [-2.0, np.inf]], np.float16))


def test_a_queued_copy_is_on_the_tensor_s_card_and_the_caller_s_stream(cards):
    t = _on(1)
    cards.select(0)
    cards.calls.clear()
    out = t.to("cpu", non_blocking=True)
    assert cards.calls == [("memcpy_async", 2, 1, 0)] and cards.current == 0
    assert out.is_pinned and out.device.kind == "cpu"
    cards.calls.clear()
    t.to("cpu", non_blocking=True, stream=77)
    assert cards.calls == [("memcpy_async", 2, 0, 77)]              # the caller's stream says the card
    cards.calls.clear()
    t.to("cuda:0", non_blocking=True)
    assert cards.calls == [("sync", 1), ("memcpy_async", 3, 0, 0)]  # the source card finishes before the copy is posted


def test_a_queued_copy_asked_for_a_dtype_is_over_when_it_returns(cards):
    out = _on(1).to("cpu", DType.float16, non_blocking=True)
    assert out.nbx_dtype == DType.float16 and np.array_equal(out.numpy(), _values().astype(np.float16))
    assert "memcpy_async" not in [c[0] for c in cards.calls]


# the copy rules of `copy_`, `__setitem__` and `clone`

def _copy(dst, src):
    dst.copy_(src)


def _setitem(dst, src):
    dst[:] = src


@pytest.mark.parametrize("write", [_copy, _setitem])
@pytest.mark.parametrize("case", ["whole", "strided", "dtype", "broadcast"])
def test_a_card_value_is_written_into_a_host_tensor(cards, write, case):
    values = _values((3, 4))
    src = _on(1, values[0] if case == "broadcast" else values)
    held = Tensor.empty_host((3, 8) if case == "strided" else (3, 4),
                             DType.float16 if case == "dtype" else DType.float32)
    held.fill_(9.0)
    dst = held[:, 2:6] if case == "strided" else held
    cards.calls.clear()
    write(dst, src)
    assert cards.calls == [("memcpy", 2, 1)]                        # one copy, on the source's card
    assert np.array_equal(dst.numpy(), np.broadcast_to(values[0] if case == "broadcast" else values, (3, 4)))
    if case == "strided":
        assert (held[:, :2].numpy() == 9.0).all() and (held[:, 6:].numpy() == 9.0).all()    # the columns beside


@pytest.mark.parametrize("write", [_copy, _setitem])
def test_a_value_wider_than_the_host_tensor_is_refused(cards, write):
    with pytest.raises(Exception):
        write(Tensor.empty_host((3, 4), DType.float32), _on(0, _values((2, 4))))


@pytest.mark.cardless
@pytest.mark.parametrize("write", [_copy, _setitem])
@pytest.mark.parametrize("shape", [(4, 3), (2, 6), (12,), (3, 4, 1)])
def test_a_card_value_of_a_shape_that_does_not_broadcast_moves_nothing(cards, write, shape):
    """As many elements as the host tensor has, in another shape: laid out one after the other they would fit, and
    land in the wrong places. Refused before any door is asked, the host tensor as it was."""
    src = _on(0, _values(shape))
    dst = Tensor.empty_host((3, 4), DType.float32)
    dst.fill_(9.0)
    cards.calls.clear()
    with pytest.raises((ValueError, RuntimeError)):
        write(dst, src)
    assert cards.calls == [] and (dst.numpy() == 9.0).all()


@pytest.mark.cardless
@pytest.mark.parametrize("target, numpy_type", [(DType.complex64, np.complex64), (DType.complex128, np.complex128)])
@pytest.mark.parametrize("source", [DType.float32, DType.float16, DType.int32])
def test_a_real_host_tensor_becomes_complex_with_no_imaginary_part(source, target, numpy_type):
    """A real element is the pair (itself, 0): the reals laid one after the other would be read two by two."""
    values = _values()
    out = Tensor.from_numpy(values, device="cpu").to(source).to(target)
    assert out.nbx_dtype == target and out.device.kind == "cpu" and tuple(out.shape) == values.shape
    got = out.numpy()
    assert got.dtype == numpy_type and np.array_equal(got, values.astype(numpy_type)) and not got.imag.any()


@pytest.mark.parametrize("write", [_copy, _setitem])
def test_a_copy_on_one_card_is_asked_with_that_card_current(cards, write):
    src, dst = _on(1), _on(1, np.zeros((2, 3), np.float32))
    cards.select(0)
    cards.calls.clear()
    write(dst, src)
    assert cards.calls == [("memcpy", 3, 1)] and np.array_equal(dst.to_host().numpy(), _values())


@pytest.mark.parametrize("write", [_copy, _setitem])
@pytest.mark.parametrize("card", [0, 1])
def test_a_host_value_is_brought_up_into_a_card_tensor(cards, write, card):
    """Written by `__setitem__`, a host value whose index is 0 was read by card 0 at its host address."""
    dst = _on(card, np.zeros((2, 3), np.float32))
    cards.calls.clear()
    write(dst, _on("cpu"))
    assert cards.calls == [("memcpy", 1, card)] and np.array_equal(dst.to_host().numpy(), _values())


# on a card

def test_a_real_tensor_becomes_complex_with_no_imaginary_part(needs_device):
    values = _values()
    for dtype in (DType.float32, DType.float16, DType.int32):
        t = Tensor.from_numpy(values).to(dtype)
        assert np.array_equal(t.to(DType.complex64).numpy(), values.astype(np.complex64))
    assert np.array_equal(Tensor.from_numpy(values, device="cpu").to(DType.complex64).numpy(), values.astype(np.complex64))
