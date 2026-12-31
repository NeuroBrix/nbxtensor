"""A frozen plan records on private copies of its inputs and of its boundary, so that no replay writes into a buffer the
caller keeps, and gives them back when it is retired (`frozen_plan.record(..., arena=, input_slots=)`).

What this file does if the code were wrong:
- a caller that keeps one buffer and hands each step a one-row view of it (the embeddings of a context) finds the row
  the plan was recorded on overwritten by every replayed step, and the plan keeps the whole buffer alive;
- a boundary slot the recorded run empties is lost: the plan replays the recorded step's values for ever;
- a recording that fails or breaks leaves copies in the arena; a retired plan keeps its frozen inputs' memory;
- a host tensor's address is handed to a device copy, or a copy leaves another card current.

Every case runs on host tensors (no driver asked: the launch is a stand-in that reads and writes the recorded addresses,
as a kernel does) and, where a card is present, on its tensors with the library's own kernels.
"""
from __future__ import annotations

import ctypes
import gc
from types import SimpleNamespace

import numpy as np
import pytest

from nbxtensor.backend import frozen_plan as FP
from nbxtensor.memory.arena import Arena
from nbxtensor.tensor import Tensor

IN, EXTRA, OUT = 1, 2, 3          # the arena: [a weight | an input | intermediates: the boundary, the output]
ROWS, WIDTH, FIRST = 16, 64, 4


@pytest.fixture(autouse=True)
def _seams_undone(monkeypatch):
    """`install_seams` is once for the process: what it replaced is put back after each test."""
    from nbxtensor.memory.allocator import DeviceAllocator
    monkeypatch.setattr(FP, "_INSTALLED", FP._INSTALLED)
    try:
        from triton.compiler.compiler import CompiledKernel
    except ImportError:
        CompiledKernel = None
    if CompiledKernel is not None:
        monkeypatch.setattr(CompiledKernel, "run", CompiledKernel.run)
    monkeypatch.setattr(DeviceAllocator, "_interceptor", DeviceAllocator._interceptor)
    monkeypatch.setattr(Tensor, "item", Tensor.item)


class _HostKernel:
    """`dst = 2 * a + b` over the addresses it was launched with: the contents are read when it runs."""
    name, function, packed_metadata = "host_axpy", None, b""

    def run(self, g0, g1, g2, stream, function, metadata, a0, a1, a2, a, b, dst, n, step_a, step_b):
        def at(address, step):
            cells = (ctypes.c_float * (n * step)).from_address(address)
            return np.frombuffer(cells, dtype=np.float32)[::step]
        at(dst, 1)[:] = 2 * at(a, step_a) + at(b, step_b)


class _Host:
    """Host tensors and the stand-in launch; nothing here asks a driver."""
    device = "cpu"

    def __init__(self, monkeypatch):
        from nbxtensor.memory.allocator import DeviceAllocator

        def refused(*a, **k):
            raise AssertionError("a host tensor asked something of a device driver")
        for name in ("memcpy", "set_device", "ensure_launch_device", "get_device"):
            monkeypatch.setattr(DeviceAllocator, name, staticmethod(refused))
        from nbxtensor.backend import replay_graph
        monkeypatch.setattr(replay_graph, "capable", lambda: False)      # which backend captures is a driver's answer
        self.slab = SimpleNamespace(device=0, dev_idx=0, retire=lambda: None)

    def tensor(self, values):
        return Tensor.from_numpy(np.ascontiguousarray(values), device="cpu").clone()

    def step(self, a, b):
        """dst = 2a + b, row-major over `a`'s logical elements (the strides of a [B, 1, W] view: one per batch)."""
        dst = Tensor.from_numpy(np.zeros(tuple(a.shape), np.float32), device="cpu").clone()
        batch, width = a.shape[0], a.shape[-1]
        for i in range(batch):
            launch = (_HostKernel(), 1, 1, 1, 0, (a.data_ptr() + 4 * i * a.stride(0), b.data_ptr() + 4 * i * b.stride(0),
                                                  dst.data_ptr() + 4 * i * width, width, 1, 1))
            if FP.STATE.recording:
                FP.STATE.records.append((FP.KERNEL, launch))
            FP._run_action(FP.KERNEL, launch)
        return dst


class _Card:
    """The card's tensors and the library's kernels."""
    device = "card"

    def __init__(self, _monkeypatch):
        from nbxtensor.backend import launcher
        from nbxtensor.backend.runtime import gpu_backend
        from nbxtensor.memory.allocator import DeviceAllocator
        if gpu_backend() is None or DeviceAllocator.device_count() == 0:
            pytest.skip("no card on this host")
        from nbxtensor.memory.slab import SlabAllocator
        launcher.install()
        FP.install_seams()
        self.slab = SlabAllocator(16 << 20, 0)

    def tensor(self, values):
        return Tensor.from_numpy(np.ascontiguousarray(values)).to_device(0)

    def step(self, a, b):
        from nbxtensor._impl.ops import elementwise_wrappers as EW
        return EW.add(EW.add(a, a), b)


@pytest.fixture(params=[pytest.param(_Host, marks=pytest.mark.cardless, id="host"), pytest.param(_Card, id="card")])
def on(request, monkeypatch):
    return request.param(monkeypatch)


class _Watch:
    """`weakref.ref` for a Tensor, whose native class takes none: the tensor while it lives, then None."""

    def __init__(self, t):
        self.mark = self._mark(t)

    @staticmethod
    def _mark(t):
        return id(t), t.data_ptr(), tuple(t.shape)

    def __call__(self):
        gc.collect()
        return next((o for o in gc.get_objects() if type(o) is Tensor and self._mark(o) == self.mark), None)


def _values(t) -> np.ndarray:
    return np.array(t.contiguous().to_host().numpy(), copy=True)


def _data(seed, batch):
    return np.random.default_rng(seed).standard_normal((batch, ROWS, WIDTH)).astype(np.float32)


def _recorded(on, buf, other, segment, kills=False, slots=(IN, EXTRA)):
    """(the plan recorded on row FIRST of `buf` and of `other`, its arena)."""
    arena = Arena(4, num_weights=1, num_inputs=1)
    arena[IN], arena[EXTRA] = buf.narrow(1, FIRST, 1), other.narrow(1, FIRST, 1)
    on.step(arena[IN], arena[EXTRA])        # a kernel's first launch on a machine may prove it once, reading it back

    def run():
        arena[OUT] = on.step(arena[IN], arena[EXTRA])
        if kills:
            arena[EXTRA] = None

    records, failed, broken = FP.record(run, on.slab, {}, arena=arena, input_slots=slots)
    assert (failed, broken) == (None, None) and records
    where = {"scan_slots": (IN,)} if segment else {}
    plan = FP.FrozenPlan(records, on.slab, arena.slots, (IN,), scan_limit=2, extra_scan=(EXTRA,), **where)
    plan.output_slots = (OUT,)
    return plan, arena


def _replayed(plan, arena, buf, other, k):
    arena[IN], arena[EXTRA] = buf.narrow(1, k, 1), other.narrow(1, k, 1)
    plan.replay(arena)
    return _values(arena[OUT])


@pytest.mark.parametrize("batch", [1, 2])
@pytest.mark.parametrize("segment", [False, True], ids=["whole", "segment"])
def test_the_replays_leave_the_callers_buffer_as_it_was(on, segment, batch):
    """Row FIRST is what the plan was recorded on; the first replay runs its actions directly, the later ones through
    the captured graph where the backend captures."""
    a, b = _data(0, batch), _data(1, batch)
    buf, other = on.tensor(a), on.tensor(b)
    assert buf.narrow(1, FIRST, 1).is_contiguous() is (batch == 1) and buf.stride(0) == ROWS * WIDTH
    plan, arena = _recorded(on, buf, other, segment)
    try:
        assert plan.arena_snapshot[IN].storage_root() is not buf
        assert not 0 <= plan.arena_snapshot[IN].data_ptr() - buf.data_ptr() < buf.nbytes()
        for k in range(FIRST + 1, 15):
            got = _replayed(plan, arena, buf, other, k)
            eager = _values(on.step(buf.narrow(1, k, 1), other.narrow(1, k, 1)))
            assert got.tobytes() == eager.tobytes() == (a[:, k:k + 1] + a[:, k:k + 1] + b[:, k:k + 1]).tobytes(), k
        assert not plan.graph_disabled
        assert _values(buf)[:, FIRST].tobytes() == a[:, FIRST].tobytes()          # the recorded row
        assert _values(buf).tobytes() == a.tobytes() and _values(other).tobytes() == b.tobytes()
        kept = _Watch(buf)
        del buf
        assert kept() is None                                   # the plan holds its row, not the caller's buffer
        assert plan.arena_snapshot[IN].nbytes() == batch * WIDTH * 4
    finally:
        FP.retire(plan)


@pytest.mark.parametrize("segment", [False, True], ids=["whole", "segment"])
def test_a_boundary_slot_the_run_empties_is_still_read_by_the_replays(on, segment):
    a, b = _data(2, 2), _data(3, 2)
    buf, other = on.tensor(a), on.tensor(b)
    plan, arena = _recorded(on, buf, other, segment, kills=True)
    try:
        assert plan.arena_snapshot[EXTRA] is not None
        for k in range(FIRST + 1, 9):
            want = a[:, k:k + 1] + a[:, k:k + 1] + b[:, k:k + 1]
            assert _replayed(plan, arena, buf, other, k).tobytes() == want.tobytes(), k
        assert _values(other).tobytes() == b.tobytes() and _values(buf).tobytes() == a.tobytes()
    finally:
        FP.retire(plan)


@pytest.mark.parametrize("why", ["raises", "breaks"])
def test_a_recording_that_does_not_hold_leaves_the_callers_tensors(on, why):
    buf = on.tensor(_data(4, 1))
    arena = Arena(4, num_weights=1, num_inputs=1)
    view, boundary = buf.narrow(1, FIRST, 1), buf.narrow(1, 0, 1)
    arena[IN], arena[EXTRA] = view, boundary
    copies = []
    on.step(buf, buf)                       # its kernels proved before the recording, as above

    def run():
        copies.extend((_Watch(arena[IN]), _Watch(arena[EXTRA])))
        assert arena[IN] is not view
        arena[EXTRA] = None
        if why == "raises":
            raise ValueError("the step refused")
        if on.device == "card":
            on.step(buf, buf).narrow(1, 0, 1).narrow(2, 0, 1).item()
        else:
            FP.STATE.broken = "item() during recording"

    _records, failed, broken = FP.record(run, on.slab, {}, arena=arena, input_slots=(IN, EXTRA, IN))
    assert isinstance(failed, ValueError) if why == "raises" else (broken and "item" in broken)
    assert arena[IN] is view and arena[EXTRA] is boundary
    assert [w() for w in copies] == [None, None]                # nothing kept, the exception still held


def test_a_copy_that_fails_records_nothing_and_leaves_the_arena(on, monkeypatch):
    buf = on.tensor(_data(5, 1))
    arena = Arena(4, num_weights=1, num_inputs=1)
    views = arena[IN], arena[EXTRA] = buf.narrow(1, 0, 1), buf.narrow(1, 1, 1)
    real, made = FP.heap_copy, []

    def second_refused(t):
        if made:
            raise MemoryError("no room")
        copy = real(t)
        made.append(_Watch(copy))
        return copy

    monkeypatch.setattr(FP, "heap_copy", second_refused)
    monkeypatch.setattr(FP.STATE, "broken", "an earlier recording's")
    ran = []
    records, failed, broken = FP.record(lambda: ran.append(1), on.slab, {}, arena=arena, input_slots=(IN, EXTRA))
    assert (records, ran, broken) == ([], [], None) and isinstance(failed, MemoryError)
    assert arena[IN] is views[0] and arena[EXTRA] is views[1]
    assert made[0]() is None and FP.STATE.recording is False


def test_a_retired_plan_lets_its_inputs_go(on):
    buf, other = on.tensor(_data(6, 1)), on.tensor(_data(7, 1))
    plan, arena = _recorded(on, buf, other, False)
    held = _Watch(plan.frozen_inputs[IN])
    arena[IN] = None
    assert held() is not None
    FP.retire(plan)
    assert plan.arena_snapshot == [] and plan.frozen_inputs == {} and held() is None


def test_a_slot_named_twice_or_empty_or_no_tensor_is_left_right(on):
    """The three-argument call is unchanged, and so is a slot that holds no tensor."""
    buf = on.tensor(_data(8, 1))
    view = buf.narrow(1, 0, 1)
    arena = Arena(4, num_weights=1, num_inputs=1)
    arena[IN], arena[OUT] = view, 7
    assert FP.record(lambda: None, on.slab, {}) == ([], None, None)
    assert FP.record(lambda: None, on.slab, {}, arena=arena) == ([], None, None) and arena[IN] is view
    seen = []
    FP.record(lambda: seen.append(arena[IN]), on.slab, {}, arena=arena, input_slots=(IN, IN, EXTRA, OUT))
    assert arena[IN] is seen[0] is not view and arena[EXTRA] is None and arena[OUT] == 7
    assert _values(arena[IN]).tobytes() == _values(view).tobytes()


def test_a_heap_copy_is_a_fresh_contiguous_tensor_of_the_values(on):
    a = _data(9, 2)
    buf = on.tensor(a)
    for t, want in ((buf, a), (buf.narrow(1, 3, 1), a[:, 3:4]), (buf.transpose(1, 2), a.transpose(0, 2, 1))):
        got = FP.heap_copy(t)
        assert got.is_contiguous() and not got.is_view() and got.data_ptr() != t.data_ptr()
        assert got._device == t._device and _values(got).tobytes() == np.ascontiguousarray(want).tobytes()


@pytest.mark.cardless
@pytest.mark.parametrize("contiguous", [True, False])
def test_a_copy_runs_on_its_tensors_card_and_the_current_card_comes_back(monkeypatch, contiguous):
    """Two cards, by a stand-in allocator: the allocation, the copy and the strided copy of a tensor of card 1 are asked
    with card 1 current for the runtime and the launcher; card 0 is current again after."""
    from nbxtensor.memory.allocator import DeviceAllocator as DA
    now, asked = {"runtime": 0, "launcher": 0}, []
    monkeypatch.setattr(DA, "get_device", staticmethod(lambda: now["runtime"]))
    monkeypatch.setattr(DA, "set_device", staticmethod(lambda d: now.update(runtime=d)))
    monkeypatch.setattr(DA, "restore_device", staticmethod(lambda d: now.update(runtime=d)))
    monkeypatch.setattr(DA, "ensure_launch_device", staticmethod(lambda d: now.update(runtime=d, launcher=d)))
    monkeypatch.setattr(DA, "memcpy", staticmethod(lambda *a: asked.append(("copy", dict(now), a))))

    def fake(address, idx, contig=True):
        t = SimpleNamespace(_device="cuda", _device_idx=idx, shape=(2, 1), nbx_dtype="fp32", nbytes=lambda: 8,
                            data_ptr=lambda: address, is_contiguous=lambda: contig, is_same_memory=lambda o: False)
        t.contiguous = lambda: asked.append(("strided", dict(now))) or fake(0x9000, idx)
        t.copy_ = lambda new: asked.append(("copy_", dict(now), new))
        return t

    monkeypatch.setattr(FP._nt, "empty_like", lambda t: asked.append(("empty", dict(now))) or fake(0x9000, 1))
    FP.heap_copy(fake(0x1000, 1, contiguous))
    assert [e[0] for e in asked] == (["empty", "copy"] if contiguous else ["strided"])
    assert all(e[1] == {"runtime": 1, "launcher": 1} for e in asked) and now == {"runtime": 0, "launcher": 0}

    asked.clear()                                               # a boundary slot frozen on card 1
    slab = SimpleNamespace(device=0, dev_idx=0)
    frozen, new = fake(0x1000, 1), fake(0x2000, 1, contiguous)
    plan = FP.FrozenPlan([], slab, [frozen], (), scan_limit=0, extra_scan=(0,))
    assert plan._scan_extra(SimpleNamespace(slots=[new])) == 1
    assert [e[0] for e in asked] == ["copy" if contiguous else "copy_"]
    assert asked[0][1] == {"runtime": 1, "launcher": 1} and now == {"runtime": 0, "launcher": 0}

    asked.clear()                                               # two cards: never one card's copy over two addresses
    FP.copy_into(fake(0x1000, 1), fake(0x2000, 0))
    assert [e[0] for e in asked] == ["copy_"]


@pytest.mark.cardless
def test_values_cross_between_the_host_and_the_host_without_a_device_copy(monkeypatch):
    on = _Host(monkeypatch)
    a, b = on.tensor(_data(10, 1)), on.tensor(_data(11, 1))
    FP.copy_into(a, b)
    assert _values(a).tobytes() == _data(11, 1).tobytes() and a.data_ptr() != b.data_ptr()
