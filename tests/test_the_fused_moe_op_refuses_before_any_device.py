"""The fused MoE op (`ops.moe_fused.fused_moe`) refuses by name what it cannot route before it touches a device; a store
call wider than its slots is cut into runs of whole experts; a slot store answers the op's three questions by default.

  * the refusals: no activations; a backend that cannot read through a pointer loaded from a table (every path
    addresses its experts that way, and such a backend answers zeros in silence); half of a blended routing; neither a
    router's scores nor a blended routing;
  * `_runs_of_experts`: the aligned blocks (sorted by expert) cut into runs of at most `n_slots` distinct experts,
    every block in exactly one run, an expert never split across two;
  * `memory.expert_slots.ExpertSlotStore`: `decodes_on_card` only when the card's residency is armed for that layer;
    `on_routed` and `on_enqueued` keep nothing.

What this test would do if the code were wrong: a refusal moved after the first device call meets the sentinel that
replaces `DeviceAllocator.set_device` and raises "past the door" instead of the refusal - the `pytest.raises` match
fails; a run holding more experts than slots, an expert split across two runs, or a block in no run - RED on the runs;
a store answering True for a layer its card's map does not hold - RED. No card.
"""
from __future__ import annotations

import pytest

pytest.importorskip("triton")


def _past_the_door(*_a, **_k):
    raise RuntimeError("past the door: the op went on to the device")


@pytest.fixture
def op(monkeypatch):
    from nbxtensor.memory.allocator import DeviceAllocator
    from nbxtensor._impl.ops import moe_fused
    monkeypatch.setattr(DeviceAllocator, "set_device", staticmethod(_past_the_door))
    monkeypatch.setattr(moe_fused, "backend_loads_pointers_from_memory", lambda: True)
    return moe_fused


def test_no_activations_is_refused(op):
    with pytest.raises(RuntimeError, match="hidden_states is None"):
        op.fused_moe(object(), None, [], [], [], 2, 4)


def test_a_backend_that_cannot_load_a_pointer_is_refused(op, monkeypatch):
    monkeypatch.setattr(op, "backend_loads_pointers_from_memory", lambda: False)
    with pytest.raises(RuntimeError, match="cannot read through a pointer loaded"):
        op.fused_moe(object(), object(), [], [], [], 2, 4)


@pytest.mark.parametrize("given", ["indices", "weights"])
def test_half_a_blended_routing_is_refused(op, given):
    kw = {"topk_indices": object()} if given == "indices" else {"topk_weights": object()}
    with pytest.raises(RuntimeError, match="must be supplied together"):
        op.fused_moe(None, object(), [], [], [], 2, 4, **kw)


def test_no_routing_at_all_is_refused(op):
    with pytest.raises(RuntimeError, match="gate_scores is None and no blended routing"):
        op.fused_moe(None, object(), [], [], [], 2, 4)


@pytest.mark.parametrize("blocks,n_slots", [
    ([0, 0, 1, 2, 2, 3, 4], 2),
    ([5, 5, 5, 9], 1),
    ([0, 1, 2, 3, 4, 5, 6, 7], 3),
    ([3, 3, 7, 7, 7, 8], 8),
])
def test_a_store_call_is_cut_into_runs_of_whole_experts(blocks, n_slots):
    from nbxtensor._impl.ops.moe_fused import _runs_of_experts
    runs = _runs_of_experts(blocks, n_slots)
    assert all(0 < len(experts) <= n_slots for experts in runs), runs
    named = [e for experts in runs for e in experts]
    assert named == sorted(set(blocks)), (runs, "an expert is in exactly one run")
    if len(set(blocks)) <= n_slots:
        assert len(runs) == 1, runs


def test_a_slot_store_answers_the_ops_questions_by_default():
    from nbxtensor.memory.expert_slots import ExpertSlotStore
    store = ExpertSlotStore.__new__(ExpertSlotStore)      # no arena: the questions read no device
    store.device_decode = False
    assert store.decodes_on_card("L0") is False
    store.device_decode, store.layer_index = True, {"L0": 0}
    assert store.decodes_on_card("L0") is True
    assert store.decodes_on_card("L1") is False
    assert store.on_routed("L0", [1, 2], lambda e: None) is None
    assert store.on_enqueued("L0", [1, 2]) is None


@pytest.mark.cardless
@pytest.mark.parametrize("bad", ["relu", "swish", "", None, 123])
def test_unknown_activation_is_refused_before_any_device(op, bad):
    import nbxtensor.nn.functional as F
    from nbxtensor._impl.ops import moe_multi_device, moe_wrappers
    from nbxtensor.memory.expert_slots import ExpertSlotStore

    with pytest.raises(ValueError, match=repr(bad).replace("(", "\\(").replace(")", "\\)")):
        F.fused_moe(object(), object(), [], [], [], 2, 4, activation=bad)
    with pytest.raises(ValueError, match="unknown activation"):
        op.fused_moe(object(), object(), [], [], [], 2, 4, activation=bad)
    with pytest.raises(ValueError, match="unknown activation"):
        moe_multi_device.fused_moe_across_devices(object(), object(), object(), object(), 2, 4, 32, 0, activation=bad)
    with pytest.raises(ValueError, match="unknown activation"):
        moe_wrappers.moe_decode_vec_half_pass(object(), object(), 0, object(), object(), 2, 64, 32, False, activation=bad)
    with pytest.raises(ValueError, match="unknown activation"):
        moe_wrappers.moe_decode_vec_int4_pass(object(), object(), 0, object(), object(), 2, 64, 32, True, activation=bad)
    store = ExpertSlotStore.__new__(ExpertSlotStore)
    with pytest.raises(ValueError, match="unknown activation"):
        store.decode_on_card("L0", object(), object(), object(), lambda e: None, 2, 64, 32, activation=bad)


@pytest.mark.cardless
@pytest.mark.parametrize("reads", [True, False])
def test_the_cards_residency_is_refused_where_a_kernel_does_not_read_data_ptr(monkeypatch, reads):
    """Its tables hold `data_ptr()`. On Metal that is the CPU mapping: the band read through it was zeros, nothing
    raised. The refusal comes before the first host expert is read."""
    from nbxtensor.memory import expert_slots

    class Reached(Exception):
        pass

    def host(_e):
        raise Reached

    monkeypatch.setattr(expert_slots, "backend_kernels_read_data_ptr", lambda: reads)
    monkeypatch.setattr(expert_slots, "_gpu_backend", lambda: "metal")      # named in the refusal; no runtime needed
    store = expert_slots.ExpertSlotStore.__new__(expert_slots.ExpertSlotStore)
    store.layer_index, store.n_experts, store._host_layers = {"L0": 0}, 4, set()
    refused = "the metal backend's kernels do not read a tensor's data_ptr"
    with pytest.raises(Reached if reads else RuntimeError, match=None if reads else refused):
        store.decode_on_card("L0", object(), object(), object(), host, 2, 64, 32)
