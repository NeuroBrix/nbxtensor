"""`memory_pool.release_weights`, `memory_pool.join_weights` and `Arena.release`: a loaded weight set (Tensors, its
arenas under "_arenas") released after every device holding it synchronised, the library's caches that hold weights
dropped and the pool emptied; a second load's arenas joined to the first's so no weight points into a freed block;
an arena's slots dropped after their devices drain. The NeuroBrix engine did each of these itself until 2026-11-12.

What this test would do if the code were wrong: a device left unsynchronised before the references drop, another
library's weights cleared, the pool not emptied, a second load's arenas replacing the first's (or an empty one doing
so), an arena cleared before its devices synchronise - RED."""
import gc

import numpy as np
import pytest

from nbxtensor.errors import DeviceNotNamed
from nbxtensor.memory import deferred_frees, memory_pool
from nbxtensor.memory.allocator import DeviceAllocator as DA
from nbxtensor.memory.arena import Arena
from nbxtensor.quant.quantized_tensor import QuantizedTensor
from nbxtensor.tensor import DType, Tensor


class _Arena:
    freed = []

    def __init__(self, device_idx=0):
        self.device_idx = device_idx

    def __del__(self):
        _Arena.freed.append(id(self))


@pytest.fixture
def driver(monkeypatch):
    calls = []
    monkeypatch.setattr(DA, "device_synchronize", staticmethod(lambda d=None: calls.append(("sync", d))))
    monkeypatch.setattr(DA, "release_cached", staticmethod(lambda: calls.append(("empty",)) or 0))
    return calls


def test_the_library_s_weights_are_released_after_every_device_holding_them_drains(driver):
    if DA.device_count() == 0:          # only a machine without an accelerator skips; any other error fails
        pytest.skip("no accelerator on this machine")

    class Freed:
        def __init__(self, device_idx):
            self.device_idx = device_idx

        def __del__(self):
            driver.append(("freed", self.device_idx))

    w = Tensor.from_numpy(np.zeros(4, np.float32))
    weights = {"w": w, "_arenas": {"3": Freed(3), "3#1": _Arena(3)}}
    assert memory_pool.release_weights(weights) is True and weights == {}
    assert driver == [("sync", d) for d in sorted({3, w._device_idx})] + [("freed", 3), ("empty",)], driver


def _on(card, device="cuda"):
    return Tensor(0x1000, (4,), (1,), DType.float32, device=device, device_idx=card)


@pytest.mark.cardless
def test_the_cards_are_those_of_the_arenas_and_of_every_weight_the_host_s_and_a_quantized_one_included(driver):
    quantized = QuantizedTensor.__new__(QuantizedTensor)
    quantized.qweight = _on(4)
    weights = {"w": _on(1), "host": _on(0, "cpu"), "q": quantized, "_arenas": {"3": _Arena(3)}}
    assert memory_pool.release_weights(weights) is True and weights == {}
    assert driver == [("sync", 1), ("sync", 3), ("sync", 4), ("empty",)], "card 0 holds none of them"


@pytest.mark.cardless
def test_a_quantized_only_weight_set_is_released_and_its_cards_drained(driver):
    from nbxtensor.weight_quant import QuantizedWeight

    qt_dev = QuantizedTensor(_on(4), _on(4), _on(4), (4, 4))
    weights = {"q": qt_dev}
    assert memory_pool.release_weights(weights) is True and weights == {}
    assert driver == [("sync", 4), ("empty",)]

    driver.clear()
    qt_host = QuantizedTensor(_on(0, "cpu"), _on(0, "cpu"), _on(0, "cpu"), (4, 4))
    weights = {"q": qt_host}
    assert memory_pool.release_weights(weights) is True and weights == {}
    assert driver == []

    driver.clear()
    qw_dev = QuantizedWeight(mode="int8", data=_on(2), scale=_on(5), orig_shape=(4, 4), orig_dtype=DType.float16)
    weights = {"w": qw_dev}
    assert memory_pool.release_weights(weights) is True and weights == {}
    assert driver == [("sync", 2), ("sync", 5), ("empty",)]

    driver.clear()
    qw_noscale = QuantizedWeight(mode="none", data=_on(3), scale=None, orig_shape=(4, 4), orig_dtype=DType.float16)
    weights = {"w": qw_noscale}
    assert memory_pool.release_weights(weights) is True and weights == {}
    assert driver == [("sync", 3), ("empty",)]

    driver.clear()
    qw_host = QuantizedWeight(mode="int8", data=_on(0, "cpu"), scale=_on(0, "cpu"),
                              orig_shape=(4, 4), orig_dtype=DType.float16)
    weights = {"w": qw_host}
    assert memory_pool.release_weights(weights) is True and weights == {}
    assert driver == []


@pytest.mark.cardless
def test_an_arena_without_its_card_is_an_error_and_not_a_card_skipped(driver):
    class Nameless:
        pass

    with pytest.raises(AttributeError, match="device_idx"):
        memory_pool.release_weights({"w": _on(1), "_arenas": {"3": Nameless()}})
    assert driver == []


@pytest.mark.cardless
def test_a_refused_release_has_not_touched_the_tied_weights_record(driver, monkeypatch):
    """The cards are named before the table's ties are touched: after the error the set is whole and releases again."""
    from nbxtensor.memory import tied
    asked = []
    before_release = tied.before_release
    monkeypatch.setattr(tied, "before_release", lambda w: asked.append(1) or before_release(w))

    class Unnumbered:                                            # not a Tensor, whose own fields refuse an absent index
        _device = "cuda"

    weights = {"w": _on(1), "q": Unnumbered(), "_arenas": {"3": _Arena(3)}}
    with pytest.raises(DeviceNotNamed, match="carries no card index"):
        memory_pool.release_weights(weights)
    assert asked == [] and driver == [] and set(weights) == {"w", "q", "_arenas"}
    weights["q"]._device_idx = 4
    assert memory_pool.release_weights(weights) is True and asked == [1] and weights == {}


def test_another_library_s_weights_are_left_alone_and_an_empty_arena_set_drains_nothing(driver):
    torch_like = {"w": object()}
    assert memory_pool.release_weights(torch_like) is False and "w" in torch_like and driver == []
    empty = {"_arenas": {}}
    assert memory_pool.release_weights(empty) is True and empty == {} and driver == []


def test_a_second_load_joins_its_arenas_instead_of_replacing_the_first():
    _Arena.freed.clear()
    first, second = _Arena(), _Arena()
    held = {"w0": "t0", "_arenas": {2: first}}
    held.update(memory_pool.join_weights(held, {"w1": "t1", "_arenas": {2: second}}))
    first_id = id(first)
    del first, second
    gc.collect()
    assert first_id not in _Arena.freed and set(held) == {"w0", "w1", "_arenas"}
    assert sorted(map(str, held["_arenas"])) == ["2", "2#1"]
    assert memory_pool.join_weights(held, {"w2": "t2"}) == {"w2": "t2"}
    held.update(memory_pool.join_weights(held, {"w3": "t3", "_arenas": {}}))
    assert len(held["_arenas"]) == 2, "an empty arena set replaced the first load's"


def test_an_arena_is_cleared_after_its_devices_drain(monkeypatch):
    order = []
    monkeypatch.setattr(deferred_frees, "sync_devices_of", lambda ts: order.append(("sync", len(list(ts)))))
    arena = Arena(3, num_weights=1)
    arena[0], arena[2] = "w", "x"
    clear_all = arena.clear_all
    monkeypatch.setattr(Arena, "clear_all", lambda self: (order.append(("clear",)), clear_all()))
    epoch = arena.epoch
    arena.release()
    assert order == [("sync", 2), ("clear",)] and arena[0] is None and arena[2] is None and arena.epoch == epoch + 1


def test_the_application_s_door_answers_the_same(driver):
    import nbxtensor.memory as memory
    other = {"w": object()}
    assert memory.release_weights(other) is False and "w" in other
    first = _Arena()
    held = {"_arenas": {0: first}}
    assert memory.join_weights(held, {"_arenas": {0: _Arena()}})["_arenas"][0] is first
