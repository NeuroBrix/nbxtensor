"""A recorded launch reads an attention bias by its address: the plan holds the bias, whatever empties the caches.

The causal and the zero bias of an attention call are made by the library, cached by shape, and passed to no caller. The
caches empty between two requests (`clear_bias_caches`), the memory goes to another tensor, and the plan replays: without
a reference of its own it reads whatever stands there now. The experts' address tables are in the same case (an LRU
drops them).

What this would do if the code were wrong: a plan that holds nothing is red at `kept`, and on a card at the bytes; a plan
that holds too much, or past its retirement, is red at the tensors it must let go."""
import gc
import weakref
from collections import OrderedDict
from types import SimpleNamespace

import numpy as np
import pytest

import nbxtensor.nn.functional as F
from nbxtensor._impl.ops import elementwise_wrappers as ew
from nbxtensor.backend import frozen_plan as FP
from nbxtensor.backend import launcher as L
from nbxtensor.backend import replay_graph as RG
from nbxtensor.backend import runtime as _rt
from nbxtensor.memory import pointer_tables as PT
from nbxtensor.memory.allocator import DeviceAllocator
from nbxtensor.memory.arena import Arena
from nbxtensor.tensor import Tensor

ELSEWHERE = 64                                # an address no tensor of these tests has


def _tensor(*shape):
    return Tensor.from_numpy(np.zeros(shape, np.float32), device="cpu")


@pytest.fixture
def caches(monkeypatch):
    """The library's caches, empty and this test's own."""
    monkeypatch.setattr(ew, "_zero_bias_cache", OrderedDict())
    monkeypatch.setattr(ew, "_causal_bias_cache", OrderedDict())
    monkeypatch.setattr(PT, "_ptr_cache", OrderedDict())
    return SimpleNamespace(zero=ew._zero_bias_cache, causal=ew._causal_bias_cache, tables=PT._ptr_cache)


def _launch(*values, kinds=None):
    return FP.KERNEL, (SimpleNamespace(kinds=kinds), 1, 1, 1, 0, tuple(values))


def _plan(*records):
    slab = SimpleNamespace(device=0, retire=lambda: None)
    plan = FP.FrozenPlan(list(records), slab, [], ())
    plan.other_slabs = {}
    return plan


def _roots(plan):
    return {int(t._data_ptr) for t in plan.kept}


def _table():
    return SimpleNamespace(gate_ptrs={0: _tensor(3)}, up_ptrs={0: _tensor(3)}, down_ptrs={0: _tensor(3)},
                           q_tables={"gate": {0: (_tensor(3), _tensor(3), 1, 1)}}, pins=[])


def test_a_causal_bias_is_held_after_its_cache_empties_and_freed_with_the_plan(caches):
    caches.causal["read"], caches.causal["not read"] = _tensor(4, 4), _tensor(4, 4)
    read, other = (weakref.ref(caches.causal[k]._base) for k in ("read", "not read"))   # the arrays under them
    at = int(caches.causal["read"]._data_ptr)
    plan = _plan(_launch(at, ELSEWHERE, kinds=("ptr", "ptr")))
    assert _roots(plan) == {at}
    ew.clear_bias_caches()
    gc.collect()
    assert read() is not None and other() is None
    FP.retire(plan)
    gc.collect()
    assert read() is None


def test_a_zero_bias_is_held_by_its_row(caches):
    """The cache keeps a stride-0 view: the row under it is what the launch reads."""
    under = np.zeros((1, 8), np.float32)
    row = Tensor(under.ctypes.data, (1, 8), (8, 1), _tensor(1)._dtype, device="cpu")   # a tensor of its own, as on a card
    caches.zero["z"] = row.expand(1000, 8)
    at = int(row._data_ptr)
    assert _roots(_plan(_launch(at, kinds=("ptr",)))) == {at}
    assert _roots(_plan(_launch(at + 8 * 4, kinds=("ptr",)))) == set(), "the view's shape is not its extent"


def test_an_address_inside_the_bias_holds_it_and_the_one_after_does_not(caches):
    bias = caches.causal["b"] = _tensor(4, 4)
    at = int(bias._data_ptr)
    assert _roots(_plan(_launch(at + 63, kinds=("ptr",)))) == {at}
    assert _roots(_plan(_launch(at + 64, kinds=("ptr",)))) == set()
    assert _roots(_plan(_launch(at - 1, kinds=("ptr",)))) == set()


def test_each_bias_is_held_once_and_every_one_read_is_held(caches):
    biases = [_tensor(4, 4) for _ in range(3)]
    caches.causal.update(enumerate(biases))
    ats = [int(b._data_ptr) for b in biases]
    plan = _plan(_launch(ats[0], ats[2], kinds=("ptr", "ptr")), _launch(ats[0], ats[1] + 4, kinds=("ptr", "ptr")))
    assert _roots(plan) == set(ats) and len(plan.kept) == 3


def test_a_copy_reads_and_writes_by_address_too(caches):
    source, target = caches.causal["s"], caches.causal["t"] = _tensor(4, 4), _tensor(4, 4)
    copy = (FP.MEMCPY, (int(target._data_ptr), int(source._data_ptr), 64, 3))
    assert _roots(_plan(copy)) == {int(source._data_ptr), int(target._data_ptr)}


def test_an_integer_is_an_address_only_where_the_launch_says_so(caches):
    at = int(caches.causal.setdefault("b", _tensor(4, 4))._data_ptr)
    assert _roots(_plan(_launch(at, kinds=("i64",)))) == set()
    assert _roots(_plan(_launch(1.5, at, kinds=None))) == {at}, "Triton's own launch names no kinds"


def test_an_experts_table_is_held_with_its_scales(caches):
    table = caches.tables[1] = _table()
    scales, qmins = table.q_tables["gate"][0][:2]
    tensors = [table.gate_ptrs[0], table.up_ptrs[0], table.down_ptrs[0], scales, qmins]
    ats = [int(t._data_ptr) for t in tensors]
    plan = _plan(_launch(*ats, kinds=("ptr",) * 5))
    assert _roots(plan) == set(ats)
    assert not set(ats) & set(L._persistent_aux_tensors()), "an op plan is found by shape: a table is not its constant"


def test_an_op_plan_still_finds_both_biases(caches):
    causal, zero = caches.causal["c"], caches.zero["z"] = _tensor(4, 4), _tensor(1, 4).expand(4, 4)
    assert L._persistent_aux_tensors() == {int(causal._data_ptr): causal, int(zero._data_ptr): zero}


@pytest.mark.parametrize("release", ["retire", "drop_plan"])
def test_a_graph_that_fails_to_go_keeps_no_bias(caches, release):
    bias = caches.causal["b"] = _tensor(4, 4)
    plan = _plan(_launch(int(bias._data_ptr), kinds=("ptr",)))
    assert plan.kept

    def destroy():
        assert plan.kept, "the graph's launches read the bias: it goes after the graph"
        raise RuntimeError("driver")
    plan.graph = SimpleNamespace(destroy=destroy)
    with pytest.raises(RuntimeError, match="driver"):
        FP.retire(plan) if release == "retire" else FP.drop_plan({"sig": plan}, "sig")
    assert plan.graph is None and not plan.kept


def test_a_dropped_plan_gives_back_every_card(caches):
    bias, retired = caches.causal.setdefault("b", _tensor(4, 4)), []
    plan = _plan(_launch(int(bias._data_ptr), kinds=("ptr",)))
    plan.slab = SimpleNamespace(retire=lambda: retired.append(0))
    plan.other_slabs = {1: SimpleNamespace(retire=lambda: retired.append(1))}
    plans = {"sig": plan}
    FP.drop_plan(plans, "sig")
    assert plans == {} and retired == [0, 1] and not plan.kept


# --- on a card -------------------------------------------------------------------------------------------------------

HEADS, TOKENS, WIDTH = 2, 48, 32
card = pytest.mark.skipif(_rt.gpu_backend() != "cuda" or not RG.capable(), reason="stream capture: one CUDA card")


@pytest.fixture
def recording(monkeypatch):
    """The recording seams, installed as an engine does and taken out after the test."""
    from triton.compiler.compiler import CompiledKernel
    for owner, name, now in ((CompiledKernel, "run", CompiledKernel.__dict__["run"]), (Tensor, "item", Tensor.item),
                             (DeviceAllocator, "_interceptor", DeviceAllocator._interceptor), (FP, "_INSTALLED", False)):
        monkeypatch.setattr(owner, name, now)
    FP.install_seams()


def _card(array):
    return Tensor.from_numpy(array)


def _bytes(t):
    return t.to_host().numpy().tobytes()


@card
@pytest.mark.parametrize("replays", ["direct", "graph"])
@pytest.mark.parametrize("causal", [True, False], ids=["causal", "zero"])
def test_a_replay_after_the_caches_emptied_gives_the_eager_bytes(caches, recording, causal, replays):
    rng = np.random.default_rng(5)
    # A matrix-unit kernel (head dims up to 256) is told a bias is zero and does not read it: the common one reads it.
    width = WIDTH if causal else 512
    first, second = (rng.standard_normal((1, HEADS, TOKENS, width)).astype(np.float16) for _ in range(2))
    arena = Arena(2, num_weights=0, num_inputs=1)

    def step():
        x = arena[0]
        arena[1] = F.scaled_dot_product_attention(x, x, x, is_causal=causal)

    def eager(array):
        arena[0] = _card(array)
        step()
        return _bytes(arena[1])
    eager(first)                                                  # every kernel compiled, every setting chosen
    want = [eager(first), eager(second)]
    assert want[0] != want[1]
    cache = caches.causal if causal else caches.zero
    assert len(cache) == 1, "this attention reads no cached bias: the case proves nothing"

    arena[0] = _card(first)
    own, others, _verify = FP.measure(step, 0)
    slab, other_slabs = FP.slabs(own, 0, others)
    records, failed, broken = FP.record(step, slab, other_slabs)
    assert failed is None and broken is None
    plan = FP.FrozenPlan(records, slab, arena.slots, (0,), scan_limit=1)
    plan.output_slots = (1,)
    plan.hand_out_outputs(arena)
    plan.graph_disabled = replays == "direct"

    def replayed(array):
        arena[0] = _card(array)
        plan.replay(arena)
        return _bytes(arena[1])
    root = next(iter(cache.values())).storage_root()
    size, at = root.nbytes(), int(root._data_ptr)
    del root                                                      # the test holds none: the plan alone must

    def alive():
        gc.collect()
        return [o for o in gc.get_objects() if type(o) is Tensor and o._data_ptr == at]
    try:
        assert [replayed(first), replayed(second)] == want
        assert (plan.graph is None) == (replays == "direct")
        DeviceAllocator.sync_device()
        assert alive()
        ew.clear_bias_caches()                                    # between two requests
        gc.collect()
        # The freed memory is taken back and written: values that differ, one constant changes no softmax.
        noise, taken = rng.standard_normal(size // 4).astype(np.float32) * 9, []
        while len(taken) < 1024 and not any(abs(t._data_ptr - at) < size for t in taken[-1:]):
            taken.append(_card(noise))
        DeviceAllocator.sync_device()
        assert [replayed(first), replayed(second)] == want
    finally:
        FP.retire(plan)
    del taken
    assert not alive(), "a retired plan keeps no bias"


@card
def test_a_table_widened_before_the_recording_is_made_again_in_it(recording, monkeypatch):
    """The per-run caches empty before the measured run and before the recorded one."""
    from nbxtensor import tuning
    seen, resets = [], []
    monkeypatch.setattr(FP, "reset_run_caches", lambda: (resets.append(1), tuning.reset_run_caches()))
    own, others, _verify = FP.measure(lambda: seen.append(len(resets)), 0)
    slab, other_slabs = FP.slabs(max(own, 1 << 20), 0, others)
    try:
        assert FP.record(lambda: seen.append(len(resets)), slab, other_slabs)[1:] == (None, None)
    finally:
        slab.retire()
    assert seen == [1, 2]
