"""A card's pointer table of a routed layer keeps the LAYER's length, each expert at its own number.

The grouped GEMM reads a table at the expert's number in the layer, and its launch's key carries the table's length
(`NUM_EXPERTS`). When a plan leaves one layer's experts on two cards, each card's table held its own experts alone,
packed: a read at another expert's entry, or past the table's end (Qwen3-Coder-30B-A3B on two V100-32GB, 2026-11-11),
and a key per split count that no certified store can hold.

What this test would do if the code were wrong: a packed table for experts {1, 3} of 4 has two entries - RED on the
length and on the entry read at number 3.

An int4 expert is three buffers (packed words, scales, minimums), each read through a table of its own: the cache knows
a table by the addresses of all three, the builder takes one stride pair per buffer, and on Metal the three are pinned.
"""
import numpy as np
import pytest

from nbxtensor.memory import pointer_tables as PT
from nbxtensor.memory.pointer_tables import _at_layer_numbers
from nbxtensor.quant.quantized_tensor import QuantizedTensor


def test_a_split_layers_table_is_read_at_the_experts_number():
    table = _at_layer_numbers(4, [1, 3], [0x1000, 0x3000])
    assert table.dtype == np.int64 and table.tolist() == [0, 0x1000, 0, 0x3000]


def test_a_layer_held_by_one_card_keeps_the_table_it_had():
    addresses = [0x10 * (e + 1) for e in range(6)]
    assert _at_layer_numbers(6, list(range(6)), addresses).tolist() == addresses


class _Leaf:
    """A buffer on paper: its address, shape and strides, no card."""
    _device_idx = 0

    def __init__(self, address, shape, strides):
        self.address, self.shape, self._strides = address, shape, strides

    def data_ptr(self):
        return self.address

    def stride(self, d):
        return self._strides[d]


def _paper_expert(number, **changed):
    """One int4 expert on paper, K=256 and N=8 in groups of 128; `changed` replaces a buffer by name."""
    at = 0x10000 * (number + 1)
    leaves = {"qweight": _Leaf(at, (32, 8), (8, 1)), "scales": _Leaf(at + 0x1000, (2, 8), (8, 1)),
              "qmins": _Leaf(at + 0x2000, (2, 8), (8, 1)), **changed}
    return QuantizedTensor(leaves["qweight"], leaves["scales"], leaves["qmins"], (8, 256))


@pytest.mark.parametrize("leaf", ["qweight", "scales", "qmins"])
def test_the_cache_knows_a_table_by_every_buffer_of_an_int4_expert(leaf):
    """With the packed words' address alone in the fingerprint, scales uploaded elsewhere met the former table."""
    experts = [_paper_expert(e) for e in range(3)]
    elsewhere = _Leaf(0x990000, getattr(experts[2], leaf).shape, (8, 1))
    moved = experts[:2] + [_paper_expert(2, **{leaf: elsewhere})]
    before = PT._ptr_cache_fingerprint(experts, experts, experts, 3)
    assert PT._ptr_cache_fingerprint(experts, experts, experts, 3) == before
    for lists in ((moved, experts, experts), (experts, moved, experts), (experts, experts, moved)):
        assert PT._ptr_cache_fingerprint(*lists, 3) != before


@pytest.mark.parametrize("projection", ["gate", "up", "down"])
@pytest.mark.parametrize("leaf", ["qweight", "scales", "qmins"])
@pytest.mark.parametrize("shape, strides", [((4, 8), (8, 1)), (None, (1, 32))], ids=["shape", "strides"])
def test_an_int4_expert_of_another_layout_is_refused_by_name(projection, leaf, shape, strides, monkeypatch):
    """The kernel reads every expert's buffer through the first one's strides."""
    def past_the_door(*_a, **_k):
        raise RuntimeError("past the door: the builder went on to the device")
    monkeypatch.setattr(PT.DeviceAllocator, "set_device", staticmethod(past_the_door))
    lists = {name: [_paper_expert(e) for e in range(3)] for name in ("gate", "up", "down")}
    lists[projection][2] = _paper_expert(2, **{leaf: _Leaf(0x990000, shape or getattr(lists[projection][0], leaf).shape,
                                                                     strides)})
    named = rf"ZERO FALLBACK: MoE '{projection}' expert 2 {leaf} has \(shape, strides\)"
    with pytest.raises(RuntimeError, match=named):
        PT.build_ptr_tables(lists["gate"], lists["up"], lists["down"])


def test_a_card_reads_int4_experts_through_three_tables(needs_device):
    """On a card: every projection has its packed words', scales' and minimums' tables, and on Metal a pin holds the
    addresses until the tables are released."""
    from nbxtensor.backend.runtime import gpu_backend
    from nbxtensor.memory.allocator import DeviceAllocator
    from nbxtensor.tensor import Tensor

    def expert(number):
        return QuantizedTensor(Tensor.from_numpy(np.full((32, 8), number, np.int32)),
                               Tensor.from_numpy(np.full((2, 8), 0.5, np.float16)),
                               Tensor.from_numpy(np.full((2, 8), -1.0, np.float16)), (8, 256))
    gates, ups, downs = ([expert(10 * p + e) for e in range(4)] for p in range(3))
    dev = gates[0]._device_idx
    DeviceAllocator.set_device(dev)
    PT.release_pinned_tables()
    tables = PT.tables_for_call(gates, ups, downs, 4, False, dev)
    try:
        assert tables.quantized and PT.tables_for_call(gates, ups, downs, 4, False, dev) is tables
        seen = set()
        for name in ("gate", "up", "down"):
            scales, mins, groups, columns = tables.q_tables[name][dev]
            assert (groups, columns) == (8, 1)
            assert (getattr(tables, f"{name}_stride_bk")[dev], getattr(tables, f"{name}_stride_bn")[dev]) == (8, 1)
            for table in (getattr(tables, f"{name}_ptrs")[dev], scales, mins):
                addresses = np.asarray(table.numpy()).tolist()
                assert len(addresses) == 4 and 0 not in addresses
                seen.update(addresses)
        assert len(seen) == 3 * 3 * 4, "two buffers share an address: one table was written for another"
        pinned = 1 if gpu_backend() == "metal" else 0
        assert len(tables.pins) == pinned and PT.release_pinned_tables() == pinned
        assert tables.pins == []
    finally:
        PT._drop_tables_on(dev)
