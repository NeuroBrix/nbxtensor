"""A device whose context was given back (`release_device_context`, `DeviceAllocator.retire_device`) leaves no buffer of
the dead context in the tables the library keeps from one launch to the next: the status word of a bounded kernel, the
shapes and strides of a strided one, the random state, the attention masks, the widened rotary tables, the experts'
address tables. The other devices' entries stay. A frozen plan recorded before refuses to replay, by name.

Before: both paths retired the addresses and dropped the modules, and kept those tables. The next `index_add` bound the
status word of the dead context and was refused ("fault_ptr ... was not handed out by the allocator"); a strided kernel
bound its shapes, a draw its state, the same way.

What this test does if the code is wrong: an entry of the released device is still there, or one of the other device is
gone (the card-less cells); the second round of the same three operations in one process is refused, or answers other
numbers, or a module of the library still holds a tensor of the dead context (the device cell); a plan replays addresses
of a dead context, or scans its inputs into them before it refuses.

Run: python -m pytest tests/test_a_reset_device_forgets_the_buffers_the_library_keeps_there.py
"""
import subprocess
import sys
from types import SimpleNamespace

import pytest

from _library_path import child_env

pytest.importorskip("triton")

from nbxtensor import tensor as _tensor  # noqa: E402
from nbxtensor._impl.ops import elementwise_wrappers as EW  # noqa: E402
from nbxtensor.backend import faults  # noqa: E402
from nbxtensor.backend import launcher as L  # noqa: E402
from nbxtensor.backend.frozen_plan import SETDEV, FrozenPlan  # noqa: E402
from nbxtensor.memory import device_context as dc  # noqa: E402
from nbxtensor.memory import pointer_tables as PT  # noqa: E402
from nbxtensor.memory.allocator import DeviceAllocator as DA  # noqa: E402
from nbxtensor.random import device_rng  # noqa: E402


class _Pin:
    """A pinned scope of a table, its release recorded."""

    def __init__(self, left):
        self.left = left

    def __exit__(self, *_exc):
        self.left.append(self)


def _experts(device, left, quantized=False):
    tables = PT.PtrTables()
    if quantized:
        tables.q_tables = {"gate": {device: ("sc", "mn", 1, 1)}}
    else:
        tables.gate_ptrs, tables.up_ptrs, tables.down_ptrs = {device: "g"}, {device: "u"}, {device: "d"}
    tables.pins = [_Pin(left)]
    return tables


@pytest.fixture
def kept(monkeypatch):
    """Every table with entries of devices 0 and 1; the pins released so far."""
    left = []
    monkeypatch.setattr(faults, "_FAULT_BUFFERS", {0: "word0", 1: "word1"})
    monkeypatch.setattr(_tensor, "_INT64_ARRAY_CACHE", {((2, 3), 0): "a", ((2, 3), 0, "narrow"): "b", ((0, 0), 1): "c"})
    monkeypatch.setattr(device_rng, "_DEVICE_STATES", {("cuda", 0): "s0", ("cuda", 1): "s1"})
    monkeypatch.setattr(EW, "_zero_bias_cache", {(0, 4, 8, "f"): "z0", (1, 4, 8, "f"): "z1"})
    monkeypatch.setattr(EW, "_causal_bias_cache", {(0, 4, 8, "f"): "c0", (1, 4, 8, "f"): "c1"})
    monkeypatch.setattr(EW, "_ROPE_TABLES", {d: (SimpleNamespace(_device_idx=d),) * 2 for d in (0, 1)})
    cache = type(PT._ptr_cache)()
    cache.update({10: _experts(0, left), 11: _experts(1, left), 12: _experts(0, left, quantized=True)})
    monkeypatch.setattr(PT, "_ptr_cache", cache)
    # the allocator's own books, which the two paths write as well
    for name in ("_cuda_ptr_device", "_cuda_ptr_size", "_cuda_ptr_epoch", "_cuda_live_bytes", "_range_size", "_VMM",
                 "_device_generation", "_retired_ptrs"):
        monkeypatch.setattr(DA, name, {})
    monkeypatch.setattr(DA, "_range_bases", [])
    from nbxtensor.memory.pool import SegmentPool
    monkeypatch.setattr(DA, "_POOL", SegmentPool(on_block=DA._block_reported))
    return left


@pytest.mark.parametrize("path", [DA.retire_device, dc._forget_the_device], ids=["retire_device", "forget_the_device"])
def test_the_entries_of_that_device_go_and_the_others_stay(kept, path):
    path(0)
    assert faults._FAULT_BUFFERS == {1: "word1"}
    assert _tensor._INT64_ARRAY_CACHE == {((0, 0), 1): "c"}
    assert device_rng._DEVICE_STATES == {("cuda", 1): "s1"}
    assert EW._zero_bias_cache == {(1, 4, 8, "f"): "z1"} and EW._causal_bias_cache == {(1, 4, 8, "f"): "c1"}
    assert list(EW._ROPE_TABLES) == [1]
    assert list(PT._ptr_cache) == [11] and len(kept) == 2, "the pins of a forgotten table are released"


def test_the_bench_scratch_goes_too_and_the_op_plans_with_their_buffers(kept, monkeypatch):
    dropped = []
    monkeypatch.setattr(L, "_BENCH_FLUSH", {0: "s0", 1: "s1"})
    monkeypatch.setattr(L, "drop_op_plans", lambda: dropped.append(True))
    DA.retire_device(0)
    assert L._BENCH_FLUSH == {1: "s1"} and dropped == [True]


def test_no_device_named_means_every_device(kept):
    """What a dropped runtime leaves (`metal_device.reset_runtime_for_tests`)."""
    dc._drop_tables_on()
    tables = (faults._FAULT_BUFFERS, _tensor._INT64_ARRAY_CACHE, device_rng._DEVICE_STATES, EW._zero_bias_cache,
              EW._causal_bias_cache, EW._ROPE_TABLES, PT._ptr_cache)
    assert not any(tables) and len(kept) == 3


@pytest.mark.parametrize("retired, refused", [(0, True), (1, True), (2, False)])
def test_a_plan_of_a_card_given_back_refuses_to_replay_before_it_copies_anything(kept, monkeypatch, retired, refused):
    """Its launches name addresses of the dead context, on its own card (0) or on the one it switches to (1)."""
    scanned = []
    monkeypatch.setattr(L, "_persistent_tensors", lambda: [])
    monkeypatch.setattr(FrozenPlan, "_scan_bound", lambda self, arena: scanned.append(arena) or [])
    monkeypatch.setattr(FrozenPlan, "_scan_extra", lambda self, arena: [])
    monkeypatch.setattr(FrozenPlan, "_direct_actions", lambda self, records=None: None)
    monkeypatch.setattr(FrozenPlan, "hand_out_outputs", lambda self, arena: None)
    plan = FrozenPlan([(SETDEV, (0,)), (SETDEV, (1,))], SimpleNamespace(device=0), [], ())
    plan.graph_disabled = True
    recorded = DA.generation(retired)
    DA.retire_device(retired)
    arena = SimpleNamespace(restore_from=lambda snapshot: None)
    if refused:
        with pytest.raises(RuntimeError, match=rf"FrozenPlan.replay: the context of device\(s\) {retired} "
                           rf"\(recorded at generation {recorded}, now at {DA.generation(retired)}\) was given back"):
            plan.replay(arena)
        assert scanned == []
    else:
        plan.replay(arena)
        assert scanned == [arena]


def test_a_plan_whose_slab_died_refuses_though_no_record_names_its_card(kept, monkeypatch):
    """The slabs of the other cards are handed to the plan after it is built: their own generation is read."""
    from nbxtensor.memory.slab import SlabAllocator
    monkeypatch.setattr(L, "_persistent_tensors", lambda: [])
    slab = object.__new__(SlabAllocator)
    slab.device, slab.generation = 1, DA.generation(1)
    plan = FrozenPlan([], SimpleNamespace(device=0), [], ())
    plan.other_slabs = {1: slab}
    plan._refuse_a_dead_context()
    DA.retire_device(1)
    with pytest.raises(RuntimeError, match=r"device\(s\) 1 \(recorded at generation \d+, now at \d+\) was given back"):
        plan._refuse_a_dead_context()


def test_every_table_names_a_function_that_exists():
    """The modules are read from `sys.modules` by name: one renamed would be passed over in silence."""
    import importlib
    for module, forget in dc._TABLES_BY_DEVICE + dc._OPERATION_RELEASES:
        assert callable(getattr(importlib.import_module(module), forget))


_ROUNDS = """
import sys
import numpy as np
import nbxtensor as nt
import nbxtensor.nn.functional as F
from nbxtensor import device, tensor as T
from nbxtensor.backend import faults, runtime
from nbxtensor.memory.allocator import DeviceAllocator as DA
from nbxtensor.random import device_rng
from nbxtensor.tensor import Tensor

def up(a):
    return Tensor.from_numpy(a).to_device(0)

def one_round():
    x, src = np.zeros((6, 4), np.float32), np.arange(12, dtype=np.float32).reshape(3, 4)
    added = nt.index_add(up(x), 0, up(np.array([4, 0, 4], np.int64)), up(src)).numpy()
    wide = np.arange(2 * 5 * 7, dtype=np.float32).reshape(2, 5, 7)
    strided = nt.add(up(wide).transpose(1, 2), up(np.ones((1, 7, 1), np.float32))).numpy()
    q = up(np.random.default_rng(3).standard_normal((1, 2, 12, 16)).astype(np.float32))
    attended = F.scaled_dot_product_attention(q, q, q, is_causal=True).numpy()
    device_rng.manual_seed(7, device=DEV)
    drawn = nt.rand(64, device=DEV).numpy()
    faults.check_device_faults()
    want = x.copy(); np.add.at(want, [4, 0, 4], src)
    np.testing.assert_array_equal(added, want)
    np.testing.assert_array_equal(strided, wide.transpose(0, 2, 1) + 1)
    return np.concatenate([drawn.ravel(), attended.ravel()])

def dead_tensors():
    # where a module of the library still holds a tensor of device 0 from a generation gone: its globals, through
    # containers and through the attributes of the library's own objects
    now, seen, found = DA.generation(0), set(), []
    def walk(o, where, depth):
        if id(o) in seen or depth > 8:
            return
        seen.add(id(o))
        if isinstance(o, Tensor):
            root = o.storage_root()
            if not o.is_cpu and o._device_idx == 0 and root._generation != now:
                found.append(where)
        elif isinstance(o, dict):
            for k, v in list(o.items()):
                walk(k, where + ".key", depth + 1); walk(v, f"{where}[{str(k)[:40]}]", depth + 1)
        elif isinstance(o, (list, tuple, set, frozenset)) or type(o).__name__ in ("deque", "WeakSet"):
            for v in list(o):
                walk(v, where + "[]", depth + 1)
        elif type(o).__module__.startswith("nbxtensor") or isinstance(o, type) and o.__module__.startswith("nbxtensor"):
            held = dict(getattr(o, "__dict__", {}))
            for c in type(o).__mro__:
                names = c.__dict__.get("__slots__", ())
                for s in (names,) if isinstance(names, str) else names:
                    if not s.startswith("__") and hasattr(o, s):
                        held[s] = getattr(o, s)
            for k, v in held.items():
                walk(v, f"{where}.{k}", depth + 1)
    for name, module in list(sys.modules.items()):
        if module is not None and name.split(".")[0] == "nbxtensor":
            for k, v in list(vars(module).items()):
                walk(v, f"{name}.{k}", 0)
    return found

DEV = f"{runtime.gpu_backend()}:0"
first = one_round()
tables = (faults._FAULT_BUFFERS, T._INT64_ARRAY_CACHE, device_rng._DEVICE_STATES)
assert all(tables), [len(t) for t in tables]             # each of the three was filled by the round
if runtime.gpu_backend() == "metal":                     # no context to give back there: the device is retired
    DA.device_synchronize(0)
    DA.retire_device(0)
else:
    answer = device.release_device_context(0)
    assert answer.status == "released", answer
assert not any(tables), [len(t) for t in tables]
held = up(np.zeros(4, np.float32))                       # the walk sees what it looks for
T._A_DEAD_ONE = {"a": [held]}; held._generation -= 1
assert [w for w in dead_tensors() if "_A_DEAD_ONE" not in w] == [], dead_tensors()
assert len(dead_tensors()) == 1
held._generation += 1; del T._A_DEAD_ONE, held
np.testing.assert_array_equal(one_round(), first)
print("TWO_ROUNDS_OK")
"""


def _has_gpu() -> bool:
    try:
        DA.set_device(0)
        return True
    except Exception:  # noqa: BLE001
        return False


@pytest.mark.skipif(not _has_gpu(), reason="needs a device")
def test_the_same_operations_run_again_after_the_device_was_given_back():
    """In a process of its own: what other tests hold on the device is not given back under them."""
    done = subprocess.run([sys.executable, "-c", _ROUNDS], capture_output=True, text=True, env=child_env())
    assert done.returncode == 0 and "TWO_ROUNDS_OK" in done.stdout, done.stdout + done.stderr
