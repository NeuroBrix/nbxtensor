"""`memory.release_operation_caches`: between two requests, the masks and tables the operations keep, and the flush
scratch a bench left, go back to the driver, and nothing else does.

What this test does if the code is wrong: the mask's memory is still held after the call (its cache, or the launches
replayed for single operations, still hold it); the caller's tensor, a recorded plan or another card's entry is touched;
the same attention answers other bytes; a plan being recorded loses a table under it.

Run: python -m pytest tests/test_operation_caches_can_be_released.py
"""
import gc
from collections import OrderedDict
from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("triton")

import nbxtensor.nn.functional as F  # noqa: E402
from nbxtensor import memory  # noqa: E402
from nbxtensor._impl.ops import elementwise_wrappers as EW  # noqa: E402
from nbxtensor.backend import faults  # noqa: E402
from nbxtensor.backend import frozen_plan as FP  # noqa: E402
from nbxtensor.backend import launcher as L  # noqa: E402
from nbxtensor.device import Device, DeviceNotNamed  # noqa: E402
from nbxtensor.memory import pointer_tables as PT  # noqa: E402
from nbxtensor.memory.allocator import DeviceAllocator as DA  # noqa: E402
from nbxtensor.memory.arena import Arena  # noqa: E402
from nbxtensor.random import device_rng  # noqa: E402
from nbxtensor import tensor as T  # noqa: E402
from nbxtensor.tensor import Tensor  # noqa: E402

HEADS, TOKENS, WIDTH = 2, 2048, 32
MASK_BYTES = TOKENS * TOKENS * 2


@pytest.fixture
def books(monkeypatch):
    """Two cards on paper: 100 bytes live on each, each call of the allocator written down."""
    calls, live = [], {0: 100, 1: 100}
    monkeypatch.setattr(DA, "_cuda_live_bytes", live)
    monkeypatch.setattr(DA, "device_synchronize", staticmethod(lambda dev=None: calls.append(("sync", dev))))

    def back(cls, dev):
        calls.append(("driver", dev, len(EW._causal_bias_cache)))
        live[dev] -= 30
    monkeypatch.setattr(DA, "return_to_driver", classmethod(back))
    monkeypatch.setattr(L, "drop_op_plans", lambda: calls.append(("op plans",)))
    monkeypatch.setattr(L, "_BENCH_FLUSH", {0: "s0", 1: "s1"})
    monkeypatch.setattr(EW, "_zero_bias_cache", OrderedDict({(0, 4): "z0", (1, 4): "z1"}))
    monkeypatch.setattr(EW, "_causal_bias_cache", OrderedDict({(0, 4): "c0", (1, 4): "c1"}))
    monkeypatch.setattr(EW, "_ROPE_TABLES", {d: (SimpleNamespace(_device_idx=d),) * 2 for d in (0, 1)})
    monkeypatch.setattr(PT, "_ptr_cache", OrderedDict({d: _table(d) for d in (0, 1)}))
    monkeypatch.setattr(faults, "_FAULT_BUFFERS", {0: "word"})
    monkeypatch.setattr(T, "_INT64_ARRAY_CACHE", {((2,), 0): "shape"})
    monkeypatch.setattr(device_rng, "_DEVICE_STATES", {("cuda", 0): "state"})
    return calls


def _table(device, pins=()):
    tables = PT.PtrTables()
    tables.gate_ptrs, tables.up_ptrs, tables.down_ptrs = ({device: Tensor.from_numpy(np.zeros(3, np.int64), device="cpu")}
                                                          for _ in range(3))
    tables.pins = list(pins)
    return tables


def test_one_card_is_waited_for_then_emptied_then_returned_and_the_other_is_not_touched(books):
    assert memory.release_operation_caches(0) == 30
    assert books == [("sync", 0), ("op plans",), ("driver", 0, 1)], "the wait first, the driver last"
    assert list(EW._zero_bias_cache) == list(EW._causal_bias_cache) == [(1, 4)]
    assert list(EW._ROPE_TABLES) == list(PT._ptr_cache) == [1]
    assert L._BENCH_FLUSH == {1: "s1"}, "the bench's scratch of the card named, and no other"
    assert faults._FAULT_BUFFERS and T._INT64_ARRAY_CACHE and device_rng._DEVICE_STATES, "what a live context reads stays"


def test_no_card_named_means_every_card_this_process_holds_memory_on(books):
    DA._cuda_live_bytes[2] = 0
    assert memory.release_operation_caches() == 60
    assert [c[1] for c in books if c[0] == "driver"] == [0, 1], "a card never used is not opened"
    assert not EW._causal_bias_cache and not EW._ROPE_TABLES and not PT._ptr_cache and not L._BENCH_FLUSH


@pytest.mark.parametrize("device, left", [(0, {1: "s1"}), (1, {0: "s0"}), (7, {0: "s0", 1: "s1"}), (None, {})])
def test_the_bench_scratch_dropped_alone_leaves_the_kernels_and_the_op_plans(books, monkeypatch, device, left):
    native = {"kernel": "compiled"}
    monkeypatch.setattr(L, "_NATIVE", native)
    L.drop_bench_flush(device)
    assert L._BENCH_FLUSH == left
    assert L._NATIVE is native and native == {"kernel": "compiled"} and books == [], "no plan dropped, no card touched"


def test_the_host_is_refused_by_name(books):
    with pytest.raises(DeviceNotNamed, match=r"memory\.release_operation_caches\(cpu.*release_host_pinned"):
        memory.release_operation_caches(Device("cpu", 0))
    assert books == []


@pytest.mark.parametrize("why", ["recording", "a wait that fails"])
def test_a_refused_call_forgets_nothing(books, monkeypatch, why):
    if why == "recording":
        monkeypatch.setattr(L, "_RECORDER", SimpleNamespace())
    else:
        def fails(dev=None):
            if dev == 1:
                raise RuntimeError("frozen: sync failed")
        monkeypatch.setattr(DA, "device_synchronize", staticmethod(fails))
    with pytest.raises(RuntimeError, match="frozen"):
        memory.release_operation_caches()
    assert len(EW._causal_bias_cache) == len(EW._ROPE_TABLES) == len(PT._ptr_cache) == len(L._BENCH_FLUSH) == 2 and books == []


def test_a_pinned_table_stays_while_a_live_plan_reads_it(books, monkeypatch):
    """Metal: the plan keeps the table's memory, the entry keeps the experts it points at resident."""
    left = []

    class Pin:
        def __exit__(self, *_exc):
            left.append(self)
    PT._ptr_cache.update({5: _table(0, [Pin()]), 6: _table(0, [Pin()])})
    monkeypatch.setattr(L, "_persistent_tensors", lambda: list(PT._ptr_cache[5].gate_ptrs.values()))
    at = int(PT._ptr_cache[5].gate_ptrs[0]._data_ptr)
    plan = FP.FrozenPlan([(FP.KERNEL, (SimpleNamespace(kinds=("ptr",)), 1, 1, 1, 0, (at,)))],
                         SimpleNamespace(device=0, retire=lambda: None), [], ())
    memory.release_operation_caches(0)
    assert list(PT._ptr_cache) == [1, 5] and len(left) == 1
    FP.retire(plan)
    memory.release_operation_caches(0)
    assert list(PT._ptr_cache) == [1] and len(left) == 2


# --- on a card -------------------------------------------------------------------------------------------------------

def _has_gpu() -> bool:
    try:
        DA.set_device(0)
        return True
    except Exception:  # noqa: BLE001
        return False


card = pytest.mark.skipif(not _has_gpu(), reason="needs a device")


def _bytes(t):
    return t.to_host().numpy().tobytes()


def _up(seed, tokens=TOKENS):
    a = np.random.default_rng(seed).standard_normal((1, HEADS, tokens, WIDTH)).astype(np.float16)
    return Tensor.from_numpy(a).to_device(0)


@card
def test_a_long_masks_memory_goes_back_and_the_same_attention_gives_the_same_bytes():
    x = _up(3)
    before = _bytes(x)
    memory.release_operation_caches(0)
    gc.collect()
    low = memory.bytes_in_use(0)
    want = _bytes(F.scaled_dot_product_attention(x, x, x, is_causal=True))
    assert any(k[0] == 0 for k in EW._causal_bias_cache), "this attention keeps no mask: the case proves nothing"
    gc.collect()
    held = memory.bytes_in_use(0)
    assert held - low >= MASK_BYTES
    assert memory.release_operation_caches(0) >= MASK_BYTES
    assert memory.bytes_in_use(0) <= held - MASK_BYTES
    assert _bytes(x) == before, "the caller's tensor is the caller's"
    for _ in range(3):                                            # built again, then replayed
        assert _bytes(F.scaled_dot_product_attention(x, x, x, is_causal=True)) == want
    memory.release_operation_caches(0)


@card
def test_a_plan_recorded_before_replays_the_same_bytes_after(monkeypatch):
    from triton.compiler.compiler import CompiledKernel
    for owner, name, now in ((CompiledKernel, "run", CompiledKernel.__dict__["run"]), (Tensor, "item", Tensor.item),
                             (DA, "_interceptor", DA._interceptor), (FP, "_INSTALLED", False)):
        monkeypatch.setattr(owner, name, now)
    FP.install_seams()
    memory.release_operation_caches(0)
    arena = Arena(2, num_weights=0, num_inputs=1)

    def step():
        arena[1] = F.scaled_dot_product_attention(arena[0], arena[0], arena[0], is_causal=True)

    def eager(seed):
        arena[0] = _up(seed, 48)
        step()
        return _bytes(arena[1])
    eager(5)
    want = [eager(5), eager(6)]
    assert want[0] != want[1]
    arena[0] = _up(5, 48)
    own, others, _verify = FP.measure(step, 0)
    slab, other_slabs = FP.slabs(own, 0, others)
    records, failed, broken = FP.record(step, slab, other_slabs)
    assert failed is None and broken is None
    plan = FP.FrozenPlan(records, slab, arena.slots, (0,), scan_limit=1)
    plan.output_slots = (1,)
    plan.hand_out_outputs(arena)
    plan.graph_disabled = True

    def replayed(seed):
        arena[0] = _up(seed, 48)
        plan.replay(arena)
        return _bytes(arena[1])
    try:
        assert plan.kept, "the plan reads no mask: the case proves nothing"
        assert [replayed(5), replayed(6)] == want
        memory.release_operation_caches(0)
        noise = [_up(s, 48) for s in range(40)]                   # the memory given back is taken and written
        assert [replayed(5), replayed(6)] == want
        del noise
    finally:
        FP.retire(plan)
