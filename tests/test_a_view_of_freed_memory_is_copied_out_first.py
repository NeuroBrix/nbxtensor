"""`nbxtensor.memory.memory_pool.break_aliases`: before tensors are freed, every other entry of the same list or dict
that views one of their allocations is replaced by a copy in an allocation of its own, whether the view is contiguous
or not; the library's weight eviction (zero3) calls it over its arena or its store. It lived in the library twice (triton/sequence.py and triton/sequential.py) until
2026-11-12.

What this test would do if the code were wrong: a view of a freed weight, strided or contiguous, left in place (it
would read freed memory), a view of a kept tensor copied for nothing, a freed entry itself replaced, a None or a non-tensor entry
touched - RED."""
import numpy as np
import pytest

from nbxtensor.dtype import DType
from nbxtensor.memory.memory_pool import break_aliases
from nbxtensor.tensor import Tensor


def _accelerator():
    from nbxtensor.memory.allocator import DeviceAllocator
    if DeviceAllocator.device_count() == 0:          # only a machine without an accelerator skips; any other error fails
        pytest.skip("no accelerator on this machine")


def _weights():
    return (Tensor.from_numpy(np.arange(12, dtype=np.float32).reshape(3, 4)),
            Tensor.from_numpy(np.ones((2, 2), np.float32)))


def test_a_list_entry_viewing_a_freed_weight_is_copied_and_the_rest_is_left():
    _accelerator()
    w, kept = _weights()
    view_of_w, view_of_kept = w.t(), kept.t()
    arena = [w, kept, view_of_w, view_of_kept, None, 7]
    assert break_aliases(arena, [0]) == 1
    assert arena[0] is w and arena[1] is kept and arena[3] is view_of_kept and arena[4] is None and arena[5] == 7
    assert arena[2] is not view_of_w and arena[2].storage_root() is arena[2]          # its own allocation now
    assert np.array_equal(arena[2].numpy(), np.arange(12, dtype=np.float32).reshape(3, 4).T)


def test_a_dict_store_is_answered_the_same_and_nothing_freed_copies_nothing():
    _accelerator()
    w, _ = _weights()
    store = {"param::w": w, "act": w.t(), "gone": None}
    assert break_aliases(store, ["param::missing"]) == 0
    assert break_aliases(store, ["param::w"]) == 1
    assert store["act"].storage_root() is store["act"] and store["param::w"] is w


VIEWS = {
    "unsqueeze": (lambda w: w.unsqueeze(0), lambda a: a[None]),
    "reshape": (lambda w: w.reshape(4, 3), lambda a: a.reshape(4, 3)),
    "rows": (lambda w: w[1:3], lambda a: a[1:3]),                                      # contiguous, at an offset
    "transpose": (lambda w: w.t(), lambda a: a.T),
    "columns": (lambda w: w[:, 1:3], lambda a: a[:, 1:3]),
    "expand": (lambda w: w.unsqueeze(0).expand(2, 3, 4), lambda a: np.broadcast_to(a, (2, 3, 4))),
}
CONTIGUOUS = {"unsqueeze", "reshape", "rows"}


def _survives(w, kind):
    """The entry viewing `w` by `kind`, after `w` was freed and its memory written over: its own, its values exact."""
    view_of, expected_of = VIEWS[kind]
    expected = np.array(expected_of(w.numpy()))
    store = {"w": w, "act": view_of(w)}
    assert store["act"].is_contiguous() is (kind in CONTIGUOUS) and store["act"].storage_root() is w
    assert break_aliases(store, ["w"]) == 1
    out = store["act"]
    assert out.storage_root() is out and not out.shares_storage(w)
    w.fill_(-1.0)                                                                      # the memory written over, then freed
    shape, device = tuple(w.shape), w.device
    del store["w"], w
    if device.kind != "cpu":
        Tensor.from_numpy(np.full(shape, -2.0, np.float32), device=device.index)       # and handed to another tensor
    assert np.array_equal(out.numpy(), expected)
    return out


@pytest.mark.parametrize("kind", sorted(VIEWS))
def test_a_view_contiguous_or_not_keeps_its_values_once_the_weight_is_freed_and_written_over(kind):
    _accelerator()
    _survives(Tensor.from_numpy(np.arange(12, dtype=np.float32).reshape(3, 4), device=0), kind)


@pytest.mark.parametrize("kind", ["unsqueeze", "transpose"])
def test_a_pinned_host_view_is_copied_out_too_and_stays_pinned(kind):
    """Pinned host memory is the runtime's: it goes with its tensor, as a card's does. (A plain host view keeps its numpy
    array alive by itself: it is its own `storage_root()`, and nothing is copied.)"""
    _accelerator()
    w = Tensor.empty_host((3, 4), DType.float32, pinned=True)
    w.copy_(Tensor.from_numpy(np.arange(12, dtype=np.float32).reshape(3, 4), device="cpu"))
    assert _survives(w, kind).is_pinned


def test_a_pinned_mask_copied_out_is_still_a_mask():
    _accelerator()
    mask = np.array([[True, False], [False, True]])
    w = Tensor.empty_host((2, 2), DType.bool_, pinned=True)
    w.copy_(Tensor.from_numpy(mask, device="cpu"))
    store = {"w": w, "act": w.unsqueeze(0)}
    assert break_aliases(store, ["w"]) == 1
    assert store["act"].nbx_dtype == DType.bool_ and np.array_equal(store["act"].numpy(), mask[None])


def test_a_view_on_the_second_card_is_copied_on_that_card():
    from nbxtensor.memory.allocator import DeviceAllocator
    if DeviceAllocator.device_count() < 2:
        pytest.skip("two cards")
    DeviceAllocator.ensure_launch_device(0)
    w = Tensor.from_numpy(np.arange(12, dtype=np.float32).reshape(3, 4), device=1)
    DeviceAllocator.ensure_launch_device(0)
    assert _survives(w, "unsqueeze").device.index == 1
