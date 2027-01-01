"""`copy_` and `__setitem__` from a device into host memory: right on any layout, in one copy into the buffer itself.

A copy that did not cross read a device address from the processor: a fault on a card, on Metal the bytes of a kernel
still running."""
import numpy as np
import pytest

from nbxtensor.dtype import DType
from nbxtensor.memory.allocator import DeviceAllocator
from nbxtensor.tensor import Tensor


def _cards():
    try:
        return DeviceAllocator.device_count()
    except Exception:
        return 0


pytestmark = pytest.mark.skipif(not _cards(), reason="no device")

SOURCE = np.arange(1, 25, dtype=np.float32).reshape(4, 6) / 4


def _card(a, device=0):
    return Tensor.from_numpy(np.ascontiguousarray(a)).to_device(device)         # `from_numpy` places on card 0


def _host(shape, dtype=DType.float32, pinned=False):
    h = Tensor.empty_host(shape, dtype, pinned=pinned)
    h.fill_(0)
    return h


def _by_copy(dst, src):
    dst.copy_(src)


def _by_setitem(dst, src):
    dst[...] = src


WAYS = pytest.mark.parametrize("write", [_by_copy, _by_setitem], ids=["copy_", "setitem"])


@WAYS
@pytest.mark.parametrize("pinned", [False, True], ids=["pageable", "pinned"])
@pytest.mark.parametrize("dtype", ["float32", "float16", "bool_", "int32", "float64"])
@pytest.mark.parametrize("dst_view", ["rows", "columns"])
@pytest.mark.parametrize("src_view", ["dense", "transposed", "inner"])
def test_a_slice_lands_where_torch_puts_it(write, pinned, dtype, dst_view, src_view):
    """Contiguous or not on either side, same dtype or not: the buffer holds the exact cast bytes, other rows untouched."""
    make = {"dense": lambda a: a, "transposed": lambda a: a.T, "inner": lambda a: np.pad(a, ((0, 0), (1, 2)))}[src_view]
    back = {"dense": lambda t: t, "transposed": lambda t: t.transpose(0, 1),
            "inner": lambda t: t.narrow(1, 1, 6)}[src_view]
    src = back(_card(make(SOURCE)))
    shape, at = ((9, 6), (slice(3, 7),)) if dst_view == "rows" else ((4, 9), (slice(None), slice(2, 8)))
    buffer = _host(shape, getattr(DType, dtype), pinned)
    write(buffer[at], src)
    np_dt = np.dtype(dtype.rstrip("_"))
    expected = np.zeros(shape, dtype=np_dt)
    expected[at] = SOURCE.astype(np_dt)
    np.testing.assert_array_equal(buffer.numpy(), expected)


@WAYS
def test_the_copy_waits_for_the_kernels_that_write_its_source(write):
    """Each copy holds the value its kernel had just been launched to write."""
    x = _card(np.zeros((2048, 2048), np.float32))
    buffer = _host((2048, 2048))
    for i in range(1, 9):
        x = x + 1.0
        write(buffer, x)
        assert (buffer.numpy() == i).all()


@pytest.fixture
def host_allocations(monkeypatch):
    """The host buffers `Tensor.empty_host` hands out, as (shape, pinned)."""
    made, real = [], Tensor.empty_host
    monkeypatch.setattr(Tensor, "empty_host", staticmethod(
        lambda shape, dtype=None, pinned=False: made.append((tuple(shape), pinned)) or real(shape, dtype, pinned)))
    return made


@pytest.fixture
def copies(monkeypatch):
    """The (destination address, bytes, kind) of every `DeviceAllocator.memcpy`."""
    seen, real = [], DeviceAllocator.memcpy

    def memcpy(dst, src, nbytes, *args, **kwargs):
        seen.append((dst, nbytes, args[0] if args else kwargs.get("kind")))
        return real(dst, src, nbytes, *args, **kwargs)
    monkeypatch.setattr(DeviceAllocator, "memcpy", staticmethod(memcpy))
    return seen


@WAYS
@pytest.mark.parametrize("transposed", [False, True])
def test_a_contiguous_slice_is_one_copy_and_no_host_buffer(write, transposed, host_allocations, copies):
    src = _card(SOURCE.T if transposed else SOURCE)
    src = src.transpose(0, 1) if transposed else src
    buffer = _host((9, 6), pinned=True)
    rows = buffer[3:7]
    host_allocations.clear(), copies.clear()
    write(rows, src)
    assert host_allocations == []
    assert copies == [(rows.data_ptr(), 4 * 6 * 4, 2)]


@WAYS
@pytest.mark.parametrize("pinned", [False, True])
def test_a_strided_slice_goes_through_one_buffer_pinned_as_it_is(write, pinned, host_allocations):
    buffer = _host((4, 9), pinned=pinned)
    src = _card(SOURCE)
    host_allocations.clear()
    write(buffer[:, 2:8], src)
    assert host_allocations == [((4, 6), pinned)]


@pytest.mark.parametrize("pinned", [False, True])
def test_the_staging_of_a_host_source_keeps_its_pinning(pinned, host_allocations):
    """Host to card, the source strided: one buffer lays it out, pinned when the source is."""
    src = _card(SOURCE.T).to_host(pinned=pinned).transpose(0, 1)
    dst = _card(np.zeros((4, 6), np.float32))
    host_allocations.clear()
    dst.copy_(src)
    assert host_allocations == [((4, 6), pinned)]
    np.testing.assert_array_equal(dst.numpy(), SOURCE)


def test_a_host_source_reaches_a_strided_view_of_the_card(copies):
    """The bytes cross to the card before the kernel that scatters them reads them."""
    whole = _card(np.zeros((4, 9), np.float32))
    source = _card(SOURCE).to_host()
    copies.clear()
    whole[:, 2:8].copy_(source)
    assert [kind for _, nbytes, kind in copies if nbytes == SOURCE.nbytes] == [1]      # the others are the strides
    expected = np.zeros((4, 9), np.float32)
    expected[:, 2:8] = SOURCE
    np.testing.assert_array_equal(whole.numpy(), expected)


SHAPES = [((4, 6), (6,)), ((4, 6), (4, 1)), ((4, 6), ()), ((4, 6), (1, 1)), ((0, 6), (1, 6)), ((0, 6), (0, 6)),
          ((4, 0), (4, 1)), ((4, 6), (3, 6)), ((0, 6), (2, 6)), ((6,), (4, 6)), ((4, 6), (0, 6))]


@pytest.mark.parametrize("dst_shape,src_shape", SHAPES, ids=lambda s: "x".join(map(str, s)) or "scalar")
def test_a_shape_is_broadcast_or_refused_as_torch_does(dst_shape, src_shape):
    """Empty tensors included: a shape that cannot broadcast into dst_shape is refused, leaving the buffer unchanged."""
    a = (np.arange(int(np.prod(src_shape)), dtype=np.float32) + 1).reshape(src_shape)
    expected, buffer, refused = np.zeros(dst_shape, dtype=np.float32), _host(dst_shape), False
    try:
        if len(src_shape) > len(dst_shape) or np.broadcast_shapes(dst_shape, src_shape) != dst_shape:
            refused = True
        else:
            expected = np.broadcast_to(a, dst_shape).copy()
    except ValueError:
        refused = True
    source = _card(a)
    if refused:
        with pytest.raises((RuntimeError, ValueError)):
            buffer.copy_(source)
    else:
        buffer.copy_(source)
    np.testing.assert_array_equal(buffer.numpy(), expected)


def test_a_bfloat16_and_a_complex_slice_cross_whole():
    """A dtype numpy has not, and one whose element is a pair of floats: the same dtype on both sides."""
    half = _card(SOURCE).to(DType.bfloat16)
    buffer = Tensor.empty_host((9, 6), DType.bfloat16, pinned=True)
    buffer[3:7].copy_(half)
    assert buffer[3:7].to_device(0).same_bits(half)
    pairs = SOURCE + 1j * SOURCE[::-1]
    buffer = Tensor.empty_host((9, 6), DType.complex64, pinned=True)
    buffer[3:7].copy_(_card(pairs))
    np.testing.assert_array_equal(buffer[3:7].numpy(), pairs)


@pytest.mark.skipif(_cards() < 2, reason="one card")
@pytest.mark.parametrize("strided", [False, True])
def test_a_source_on_another_card_crosses(strided):
    src = _card(SOURCE, 1)
    whole = _card(np.zeros((4, 9) if strided else (4, 6), np.float32))
    (whole[:, 2:8] if strided else whole).copy_(src)
    np.testing.assert_array_equal((whole[:, 2:8] if strided else whole).numpy(), SOURCE)
