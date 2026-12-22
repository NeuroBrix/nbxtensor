"""A decode-like step measured, recorded, verified, captured and replayed on a card whose pool holds freed blocks.

Before the measure and before the capture the pool gives its freed blocks back to the driver: they would otherwise be
counted in what the step needs, and stay held beside the slab the replay runs in. A freed block of the native pool is in
no per-pointer table, so a question asked of that table alone finds an empty pool and gives nothing back.

What this would do if the code were wrong: a whole segment still parked when the measured step or the capture starts is
red there; a replay that does not write what the eager step wrote is red at the bytes; a refused capture is red by name.
One CUDA card (skipped, said, without one)."""
import numpy as np
import pytest

import nbxtensor as nt
import nbxtensor.nn.functional as F
from nbxtensor.backend import frozen_plan as FP
from nbxtensor.backend import replay_graph as RG
from nbxtensor.backend import runtime as _rt
from nbxtensor.memory.allocator import DeviceAllocator
from nbxtensor.memory.arena import Arena
from nbxtensor.tensor import Tensor

WIDTH, KEYS, LAYERS, STEPS = 128, 64, 2, 6
MB = 2**20


def _card(array):
    return Tensor.from_numpy(array.astype(np.float16)).to("cuda:0")


def _bytes(t):
    return t.to_host().numpy().tobytes()


class _Decode:
    """`LAYERS` attention-like layers over slots [weights | input | intermediates]; the output feeds the next step."""

    def __init__(self):
        rng = np.random.default_rng(7)
        weights = [_card(rng.standard_normal(s) * k) for _ in range(LAYERS)
                   for s, k in (((WIDTH, KEYS), .1), ((KEYS, WIDTH), .5))]
        self.input, self.out = len(weights), len(weights) + 4 * LAYERS
        self.arena = Arena(self.out + 1, num_weights=len(weights), num_inputs=1)
        for slot, weight in enumerate(weights):
            self.arena[slot] = weight
        self.first = np.random.default_rng(3).standard_normal((1, WIDTH))

    def step(self):
        a, x, s = self.arena, self.arena[self.input], self.input + 1
        for layer in range(LAYERS):
            a[s] = nt.mm(x, a[2 * layer])
            a[s + 1] = F.softmax(a[s], -1)
            a[s + 2] = nt.mm(a[s + 1], a[2 * layer + 1])
            a[s + 3] = nt.tanh(x + a[s + 2])
            x, s = a[s + 3], s + 4

    def rewind(self):
        self.arena[self.input] = _card(self.first)

    def outputs(self, run):
        """The bytes of each of `STEPS` chained steps."""
        self.rewind()
        out = []
        for _ in range(STEPS):
            run()
            out.append(_bytes(self.arena[self.out]))
            self.arena[self.input] = self.arena[self.out].to("float16")
        return out


def _given_back(dev):
    """No wholly free segment left in the pool: what a live tensor shares a segment with stays."""
    return not DeviceAllocator._POOL.free_segments(dev)


def _park(dev):
    """Blocks freed on the card and kept by the pool."""
    blocks = [nt.zeros((mb * MB // 4,), dtype="float32", device=f"cuda:{dev}") for mb in (1, 4, 24)]
    DeviceAllocator.sync_device()
    del blocks
    assert not _given_back(dev)


@pytest.fixture
def recording(monkeypatch):
    """The recording seams, installed as an engine does and taken out after the test."""
    from triton.compiler.compiler import CompiledKernel
    for owner, name, now in ((CompiledKernel, "run", CompiledKernel.__dict__["run"]), (Tensor, "item", Tensor.item),
                             (DeviceAllocator, "_interceptor", DeviceAllocator._interceptor), (FP, "_INSTALLED", False)):
        monkeypatch.setattr(owner, name, now)
    FP.install_seams()


@pytest.mark.skipif(_rt.gpu_backend() != "cuda" or not RG.capable(), reason="stream capture: one CUDA card")
def test_a_replayed_step_starts_on_a_card_given_back_and_writes_the_eager_bytes(recording, monkeypatch):
    decode, dev, given_back = _Decode(), 0, {}
    decode.outputs(decode.step)                                   # every kernel compiled, every setting chosen
    eager = decode.outputs(decode.step)
    assert len(set(eager)) == STEPS, "the chained steps must differ for their bytes to prove anything"

    def measured():
        given_back.setdefault("measure", _given_back(dev))
        decode.step()
    decode.rewind()
    _park(dev)
    own, others, verify = FP.measure(measured, dev)
    assert given_back["measure"] and own > 0

    assert FP.room_for(dev, own, verify)[0]
    slab, other_slabs = FP.slabs(own, dev, others)
    decode.rewind()
    records, failed, broken = FP.record(decode.step, slab, other_slabs)
    assert failed is None and broken is None
    plan = FP.FrozenPlan(records, slab, decode.arena.slots, (decode.input,), scan_limit=decode.input + 1)
    plan.output_slots = (decode.out,)
    plan.hand_out_outputs(decode.arena)

    captured = RG.CapturedPlan

    def capture(*args, **kwargs):
        given_back.setdefault("capture", _given_back(dev))
        return captured(*args, **kwargs)
    monkeypatch.setattr(RG, "CapturedPlan", capture)
    try:
        plan.replay(decode.arena)                                 # the verify pass: the recorded launches, one by one
        _park(dev)
        assert decode.outputs(lambda: plan.replay(decode.arena)) == eager
        assert given_back["capture"]
        assert plan.graph is not None and not plan.graph_disabled, "the capture was refused"
    finally:
        FP.retire(plan)
