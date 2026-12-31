"""`nbxtensor.memory.memory_pool.break_aliases`: before tensors are freed, every other entry of the same list or dict
that views one of their allocations is replaced by a copy in an allocation of its own, whether the view is contiguous
or not; the library's weight eviction (zero3) calls it over its arena or its store. It lived in the library twice
(triton/sequence.py and triton/sequential.py) until 2026-11-12.

What this test would do if the code were wrong: a view of a freed weight, strided or contiguous, left in place (it
would read freed memory), a view of a weight loaded into an arena missed, a view of a kept tensor or a neighbour of
the same arena copied for nothing, a freed entry itself replaced, a None or a non-tensor entry touched - RED."""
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
    """Pinned host memory is the runtime's: it goes with its tensor, as a card's does."""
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


class _Arena:
    """What a loaded weight keeps alive in place of a Tensor: the owner of a block that several weights share."""

    def __init__(self, block):
        self.block = block

    def weight(self, row):
        """The block's row `row` as a loader places a weight: its own address, this object as its base."""
        b, n = self.block, self.block.shape[1]
        on_host = b.device.kind == "cpu"
        return Tensor(b.data_ptr() + row * n * b.element_size(), (3, 4), (4, 1), b.nbx_dtype,
                      "cpu" if on_host else "cuda", owns_data=False, device_idx=0 if on_host else b.device.index,
                      base=self)


@pytest.mark.parametrize("kind", sorted(VIEWS))
def test_a_view_of_a_weight_loaded_into_an_arena_is_copied_and_its_neighbour_is_not(kind):
    _accelerator()
    values = np.arange(24, dtype=np.float32).reshape(2, 12)
    arena = _Arena(Tensor.from_numpy(values, device=0))
    w, neighbour = arena.weight(0), arena.weight(1)
    view_of, expected_of = VIEWS[kind]
    beside = view_of(neighbour)
    store = {"w": w, "act": view_of(w), "neighbour": neighbour, "beside": beside}
    assert store["act"].storage_root() is store["act"]                                 # its root says nothing of `w`
    assert break_aliases(store, ["w"]) == 1
    assert store["w"] is w and store["neighbour"] is neighbour and store["beside"] is beside
    arena.block.fill_(-1.0)
    assert np.array_equal(store["act"].numpy(), expected_of(values[0].reshape(3, 4)))


def test_a_weight_held_at_a_second_key_stays_shared():
    _accelerator()
    w, _ = _weights()
    for held in (w, _Arena(Tensor.from_numpy(np.zeros((1, 12), np.float32), device=0)).weight(0)):
        store = [held, held]
        assert break_aliases(store, [0]) == 0 and store[1] is held


def _a_tied_weight_stays_and_a_view_beside_it_is_copied(place):
    """A tie is a second Tensor the loader made over one weight: the weight held again. Copying it would spend the
    weight's memory a second time; the view of the freed weight beside it is still copied out."""
    values = np.arange(24, dtype=np.float32).reshape(2, 12)
    arena = _Arena(Tensor.from_numpy(values, device=place))
    w, tie = arena.weight(0), arena.weight(0)
    assert tie is not w and tie.storage_address() == w.storage_address() and tie.storage_root() is tie
    pair = [w, tie]
    assert break_aliases(pair, [0]) == 0 and pair[1] is tie
    other, act = arena.weight(1), w.unsqueeze(0)
    store = {"w": w, "tie": tie, "act": act, "other": other}
    assert break_aliases(store, ["w"]) == 1
    assert store["w"] is w and store["tie"] is tie and store["other"] is other
    assert store["act"] is not act and not store["act"].shares_storage(w)
    assert np.array_equal(store["act"].numpy(), values[0].reshape(1, 3, 4))


@pytest.mark.cardless
def test_a_tied_weight_on_the_host_is_the_weight_held_again():
    _a_tied_weight_stays_and_a_view_beside_it_is_copied("cpu")


def test_a_tied_weight_on_a_card_is_the_weight_held_again():
    _accelerator()
    _a_tied_weight_stays_and_a_view_beside_it_is_copied(0)


@pytest.mark.cardless
@pytest.mark.parametrize("view_of", [lambda w: w.view(3, 4), lambda w: w.reshape(3, 4), lambda w: w[:]])
def test_a_view_laid_exactly_as_the_weight_is_a_view_and_is_copied(view_of):
    """Same owner, address, shape, strides and dtype as the freed weight: nothing read off the tensor tells this view
    from a tie. What made it does: a tensor operation, not the loader."""
    values = np.arange(24, dtype=np.float32).reshape(2, 12)
    arena = _Arena(Tensor.from_numpy(values, device="cpu"))
    w = arena.weight(0)
    act = view_of(w)
    assert act is not w and act.is_view() and not w.is_view() and act.storage_root() is act
    assert (act.storage_address(), tuple(act.shape)) == (w.storage_address(), tuple(w.shape))
    store = [w, act]
    assert break_aliases(store, [0]) == 1 and store[1] is not act and not store[1].shares_storage(w)
    assert not store[1].is_view() and np.array_equal(store[1].numpy(), values[0].reshape(3, 4))


@pytest.mark.cardless
def test_what_an_operation_opens_on_a_tensor_is_a_view_and_what_is_allocated_or_loaded_is_none():
    host = Tensor.from_numpy(np.arange(12, dtype=np.float32).reshape(3, 4), device="cpu")
    loaded = _Arena(Tensor.from_numpy(np.zeros((1, 12), np.float32), device="cpu")).weight(0)
    for root in (host, loaded):
        assert not root.is_view()
        for kind, (view_of, _) in VIEWS.items():
            assert view_of(root).is_view(), kind
        assert root.t().t().is_view() and root[1].is_view() and root.unsqueeze(0).squeeze(0).is_view()
    assert Tensor.from_raw(host.data_ptr(), (3, 4), host.nbx_dtype, "cpu", base=host, is_view=True).is_view()
    assert not Tensor.from_raw(host.data_ptr(), (3, 4), host.nbx_dtype, "cpu", base=host).is_view()   # laid, not opened
    assert not Tensor.empty_host((2, 2), DType.float32).is_view()


@pytest.mark.cardless
@pytest.mark.parametrize("kind", sorted(VIEWS))
def test_a_weight_laid_in_an_arena_that_is_a_tensor_frees_its_own_bytes_only(kind):
    """The experts' arena is one Tensor of bytes and each weight is laid in it at its offset: the arena is the root of
    every weight and of every view of one. Freeing a weight frees its bytes, not its neighbours'."""
    view_of, expected_of = VIEWS[kind]
    values = np.arange(24, dtype=np.float32).reshape(2, 3, 4)
    slab = Tensor.empty_host((96,), DType.uint8)
    laid = [Tensor.from_raw(slab.data_ptr() + 48 * row, (3, 4), DType.float32, "cpu", base=slab) for row in (0, 1, 0)]
    w0, w1, tie = laid
    for w, row in ((w0, 0), (w1, 1)):
        w.copy_(Tensor.from_numpy(values[row], device="cpu"))
    assert not any(w.is_view() for w in laid) and all(w.storage_root() is slab for w in laid)
    act, beside = view_of(w0), view_of(w1)
    assert act.is_view() and beside.is_view() and beside.storage_root() is slab
    store = {"w0": w0, "w1": w1, "tie": tie, "act": act, "beside": beside}
    assert break_aliases(store, ["w0"]) == 1
    assert store["w1"] is w1 and store["tie"] is tie and store["beside"] is beside and store["w0"] is w0
    assert store["act"] is not act and not store["act"].is_view()
    w0.copy_(Tensor.from_numpy(np.full((3, 4), -1.0, np.float32), device="cpu"))      # the freed bytes written over
    assert np.array_equal(store["act"].numpy(), expected_of(values[0]))
    assert np.array_equal(store["beside"].numpy(), expected_of(values[1]))


@pytest.mark.cardless
def test_the_whole_arena_freed_takes_every_view_in_it():
    slab = Tensor.from_numpy(np.arange(24, dtype=np.float32), device="cpu")
    w1 = Tensor.from_raw(slab.data_ptr() + 12 * slab.element_size(), (3, 4), DType.float32, "cpu", base=slab)
    store = {"slab": slab, "view": slab.reshape(2, 12), "w1": w1, "beside": w1.t()}
    assert break_aliases(store, ["slab"]) == 2                                         # the views; the laid weight is none
    assert store["w1"] is w1 and store["view"].storage_root() is store["view"]


@pytest.mark.parametrize("kind", ["unsqueeze", "transpose"])
def test_a_view_on_the_second_card_is_copied_on_that_card(kind):
    from nbxtensor.memory.allocator import DeviceAllocator
    if DeviceAllocator.device_count() < 2:
        pytest.skip("two cards")
    DeviceAllocator.ensure_launch_device(0)
    w = Tensor.from_numpy(np.arange(12, dtype=np.float32).reshape(3, 4), device=1)
    DeviceAllocator.ensure_launch_device(0)
    assert _survives(w, kind).device.index == 1
