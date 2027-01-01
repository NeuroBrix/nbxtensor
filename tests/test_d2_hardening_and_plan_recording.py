"""D2 hardening tests: record_op_plan after autotune sweep, _certified_depths exception narrowing,
Tensor.is_view() across all view constructors and ExpertSlotStore._bind, HostSpill.partial budget
remainder in non-float32 formats, _read_bytes/_fill_bytes card-less anti-mutants, and CUDA fault
700 vs OOM classification."""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

import nbxtensor.memory.host_spill as _host_spill
import nbxtensor.tensor as _nt
from nbxtensor._impl.ops import _configs as _C
from nbxtensor._impl.ops import ew_proof_child as _ewc
from nbxtensor._impl.ops import wrappers as _W
from nbxtensor.backend import faults as _faults
from nbxtensor.backend import launcher as _L
from nbxtensor.dtype.nbx_dtype import DType
from nbxtensor.errors import (
    BackendUnavailable,
    DeviceFault,
    DeviceNotNamed,
    NoGpuRuntime,
    OutOfDeviceMemory,
)
from nbxtensor.memory.allocator import DeviceAllocator as _DA
from nbxtensor.memory.expert_slots import ExpertSlotStore
from nbxtensor.memory.host_spill import HostSpill
from nbxtensor.ops import autotune_cache as _atc
from nbxtensor.tensor import Tensor


# ---------------------------------------------------------------------------
# 1. record_op_plan after autotune sweep vs genuinely multi-kernel ops
# ---------------------------------------------------------------------------

def _fake_device_tensor(ptr: int, nbytes: int = 64, owns: bool = True) -> Tensor:
    """Create a raw Tensor descriptor without touching a GPU driver."""
    t = Tensor(ptr, (nbytes // 4,), (1,), DType.float32, "cpu", owns_data=False, device_idx=0)
    # Bypass __del__ freeing a fake pointer by setting _owns_data only after __init__ when needed
    if owns:
        object.__setattr__(t, "_owns_data", True)
        object.__setattr__(t, "_generation", 999999)  # stale generation -> __del__ does not call free_device
    return t


def _fake_native_launch(in_t: Tensor, out_t: Tensor):
    """Minimal (prep, grid, args, packed_sources, native_spec) tuple accepted by _register_recorded_plan."""
    native_spec = (
        0,          # backend_code (CUDA)
        12345,      # fn_h
        64, 1, 1,   # bx, by, bz
        0,          # shared_mem
        [0, 0],     # tags: two pointer args
        [0, 1],     # srcs: args[0], args[1]
        [0, 0],     # cvals
    )
    return (None, (1, 1, 1), (in_t, out_t), None, native_spec)


def test_record_op_plan_retries_after_autotune_sweep_and_records_on_next_call(monkeypatch):
    """When calls trigger an autotune sweep (multi-launch), record_op_plan must NOT increment
    _OP_NO_PLAN_TRIES or insert no_plan_key into _OP_NO_PLAN; the next single-launch call
    registers the native plan."""
    no_plan = set()
    no_plan_tries = {}
    registered = []
    monkeypatch.setattr(_L, "_OP_NO_PLAN", no_plan)
    monkeypatch.setattr(_L, "_OP_NO_PLAN_TRIES", no_plan_tries)
    monkeypatch.setattr(_L, "_OP_PLAN_RECORDER", None)
    monkeypatch.setattr(_DA, "_interceptor", None)
    monkeypatch.setattr(_L._NATIVE, "register_op_plan", lambda *a, **k: registered.append(a))

    in_t = _fake_device_tensor(0x10000, owns=False)
    out_t = _fake_device_tensor(0x20000, owns=True)
    call_idx = [0]

    def op():
        call_idx[0] += 1
        if call_idx[0] <= 2:
            # Simulate two consecutive sweeps (must still not consume _OP_NO_PLAN_TRIES)
            _L._note_autotune_sweep()
            assert _L._OP_PLAN_RECORDER is not None
            for _ in range(3):
                _L._OP_PLAN_RECORDER.append(_fake_native_launch(in_t, out_t))
        else:
            # Next call hits autotune cache: single native launch
            assert _L._OP_PLAN_RECORDER is not None
            _L._OP_PLAN_RECORDER.append(_fake_native_launch(in_t, out_t))
        return out_t

    key = (901, 0, 1, (16,))
    try:
        # 1st and 2nd calls: swept -> neither registered nor counted toward _OP_NO_PLAN
        assert _L.record_op_plan(901, 0, 1, (16,), [in_t], op) is out_t
        assert _L.record_op_plan(901, 0, 1, (16,), [in_t], op) is out_t
        assert registered == []
        assert key not in no_plan
        assert key not in no_plan_tries

        # 3rd call: single launch without sweep -> registered in _NATIVE
        assert _L.record_op_plan(901, 0, 1, (16,), [in_t], op) is out_t
        assert len(registered) == 1
        assert key not in no_plan
    finally:
        object.__setattr__(out_t, "_owns_data", False)


def test_record_op_plan_marks_truly_multi_launch_op_in_no_plan_after_misses(monkeypatch):
    """A genuinely multi-kernel op (no autotune sweep) consumes _OP_NO_PLAN_TRIES on its 1st miss,
    enters _OP_NO_PLAN on its 2nd miss, and bypasses recording on the 3rd call."""
    no_plan = set()
    no_plan_tries = {}
    registered = []
    monkeypatch.setattr(_L, "_OP_NO_PLAN", no_plan)
    monkeypatch.setattr(_L, "_OP_NO_PLAN_TRIES", no_plan_tries)
    monkeypatch.setattr(_L, "_OP_PLAN_RECORDER", None)
    monkeypatch.setattr(_DA, "_interceptor", None)
    monkeypatch.setattr(_L._NATIVE, "register_op_plan", lambda *a, **k: registered.append(a))

    in_t = _fake_device_tensor(0x30000, owns=False)
    out_t = _fake_device_tensor(0x40000, owns=True)
    recorders_seen = []

    def multi_kernel_op():
        recorders_seen.append(_L._OP_PLAN_RECORDER is not None)
        if _L._OP_PLAN_RECORDER is not None:
            _L._OP_PLAN_RECORDER.append(_fake_native_launch(in_t, out_t))
            _L._OP_PLAN_RECORDER.append(_fake_native_launch(in_t, out_t))
        return out_t

    key = (902, 0, 1, (32,))
    try:
        _L.record_op_plan(902, 0, 1, (32,), [in_t], multi_kernel_op)
        assert no_plan_tries.get(key) == 1 and key not in no_plan
        _L.record_op_plan(902, 0, 1, (32,), [in_t], multi_kernel_op)
        assert no_plan_tries.get(key) == 2 and key in no_plan
        assert registered == []

        # 3rd call skips recording because no_plan_key is now in _OP_NO_PLAN
        _L.record_op_plan(902, 0, 1, (32,), [in_t], multi_kernel_op)
        assert recorders_seen == [True, True, False]
        assert registered == []
    finally:
        object.__setattr__(out_t, "_owns_data", False)


def test_configs_sweep_notifies_launcher_autotune_sweep_epoch(monkeypatch):
    """_configs._sweep must bump launcher._AUTOTUNE_SWEEP_EPOCH so record_op_plan sees real sweeps."""
    monkeypatch.setattr(_C, "_give_back_the_sweeps_memory", lambda: None)
    before = _L._AUTOTUNE_SWEEP_EPOCH
    tuned = SimpleNamespace(restore_value=None, reset_to_zero=None, arg_names=())
    res = _C._sweep(tuned, lambda *a, **k: "ok", (), {})
    assert res == "ok"
    assert _L._AUTOTUNE_SWEEP_EPOCH == before + 1


def test_do_bench_notifies_launcher_autotune_sweep_epoch(monkeypatch):
    """launcher.do_bench must bump _AUTOTUNE_SWEEP_EPOCH so record_op_plan retries after a benchmark."""
    from nbxtensor.backend import completion_bound as _completion
    monkeypatch.setattr(_completion, "wait", lambda *_a, **_k: None)
    monkeypatch.setattr(_completion, "bound_s", lambda: 1.0)
    monkeypatch.setattr(_L, "_bench_flush_scratch", lambda: SimpleNamespace(data_ptr=lambda: 0, _nbytes=0))
    monkeypatch.setattr(_L, "_probe_within_budget", lambda fn, budget_ms: 1.0)
    monkeypatch.setattr(_L, "_launches_an_interval", lambda fn, t_est: (1, 1.0))
    monkeypatch.setattr(_L, "_timed_repetitions", lambda fn, flush, rep, n, t_est, by: [0.5])
    before = _L._AUTOTUNE_SWEEP_EPOCH
    ms = _L.do_bench(lambda: None, warmup=0, rep=1)
    assert ms == pytest.approx(0.5)
    assert _L._AUTOTUNE_SWEEP_EPOCH == before + 1


# ---------------------------------------------------------------------------
# 2. _certified_depths exception narrowing (#4280)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    "exc",
    [
        NoGpuRuntime("no gpu"),
        DeviceNotNamed("no device"),
        BackendUnavailable("no backend"),
        KeyError("certify_num_stages"),
    ],
)
def test_certified_depths_returns_empty_on_expected_missing_runtime_errors(monkeypatch, exc):
    def _raise(*_a, **_k):
        raise exc

    monkeypatch.setattr(_W, "_arch_param", _raise)
    assert _atc._certified_depths() == ()


@pytest.mark.parametrize(
    "exc",
    [
        ValueError("corrupted yaml depth"),
        TypeError("unexpected non-iterable"),
        OSError("unreadable profile"),
    ],
)
def test_certified_depths_propagates_unexpected_profile_errors(monkeypatch, exc):
    def _raise(*_a, **_k):
        raise exc

    monkeypatch.setattr(_W, "_arch_param", _raise)
    with pytest.raises(type(exc)):
        _atc._certified_depths()


def test_certified_depths_returns_capped_depths(monkeypatch):
    monkeypatch.setattr(_W, "_arch_param", lambda sec, key, default: [2, 4])
    monkeypatch.setattr(_C, "_safe_num_stages", lambda n: min(n, 3))
    assert _atc._certified_depths() == (2, 3)


# ---------------------------------------------------------------------------
# 3. Tensor.is_view() across all view constructors and ExpertSlotStore._bind (#4152)
# ---------------------------------------------------------------------------

def test_is_view_across_all_view_constructors_and_expert_slot_store_bind(monkeypatch):
    base = Tensor.from_numpy(np.arange(24, dtype=np.float32).reshape(2, 3, 4), device="cpu")
    assert base.is_view() is False

    raw = Tensor.from_raw(base.data_ptr(), (24,), DType.float32, "cpu", owns_data=False, base=base)
    assert raw.is_view() is False

    # Every view constructor must report is_view() == True
    views = {
        "view_shape": base.view(6, 4),
        "as_strided": base.as_strided((6, 4), (4, 1)),
        "reshape_nocopy": base.reshape(4, 6),
        "select": base.select(1, 0),
        "narrow": base.narrow(2, 1, 2),
        "squeeze": base.unsqueeze(0).squeeze(0),
        "unsqueeze": base.unsqueeze(1),
        "flatten": base.flatten(1),
        "movedim": base.movedim(0, 2),
        "transpose": base.transpose(0, 2),
        "permute": base.permute(2, 0, 1),
        "expand": base.select(1, 0).unsqueeze(1).expand(2, 3, 4),
        "slice": base[0:1, 1:3, :],
    }
    for name, v in views.items():
        assert v.is_view() is True, f"{name} must have is_view() == True"

    # Complex / real views
    c_base = Tensor.from_numpy(np.array([1 + 2j, 3 + 4j], dtype=np.complex64), device="cpu")
    assert c_base.is_view() is False
    as_real = c_base.view_as_real()
    assert as_real.is_view() is True
    r_base = Tensor.from_numpy(np.arange(8, dtype=np.float32).reshape(4, 2), device="cpu")
    assert r_base.is_view() is False
    as_complex = r_base.view_as_complex()
    assert as_complex.is_view() is True

    # ExpertSlotStore._bind must mark bound device projections as views (is_view=True)
    bound_calls = []
    monkeypatch.setattr(_DA, "set_device", staticmethod(lambda _d: None))
    monkeypatch.setattr(_DA, "bind_mapped", staticmethod(lambda ptr, nb: bound_calls.append((ptr, nb))))
    like = tuple(Tensor.from_numpy(np.zeros((4, 4), dtype=np.float32), device="cpu") for _ in range(3))
    store = ExpertSlotStore(SimpleNamespace(n_slots=2), device_idx=0, like=like, in_place=True)
    bound = store._bind(like)
    assert len(bound) == 3 and len(bound_calls) == 3
    for i, t in enumerate(bound):
        assert t.is_view() is True, f"ExpertSlotStore._bind projection {i} must have is_view() == True"


# ---------------------------------------------------------------------------
# 4. HostSpill.partial passes remaining budget `left` in non-float32 formats (#4192)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    "dtype, kv_quant",
    [
        (DType.float16, "none"),
        (DType.float32, "int8"),
    ],
)
def test_host_spill_partial_passes_remaining_budget_left_for_non_float32(monkeypatch, dtype, kv_quant):
    """HostSpill.partial must pass left = max(0, budget_bytes - nbytes()) to partial_of_slices
    in non-float32 formats (float16, int8), never the full budget or 0."""
    rng = np.random.default_rng(42)
    num_layers, kv_heads, head_dim, page_tokens = 1, 2, 16, 8
    # Choose a budget large enough to hold spilled pages plus non-zero remaining headroom
    budget = 256 * 1024
    spill = HostSpill(num_layers, kv_heads, head_dim, head_dim, budget, dtype=dtype, kv_quant=kv_quant)

    k_pages = rng.standard_normal((2, kv_heads, page_tokens, head_dim)).astype(np.float32)
    v_pages = rng.standard_normal((2, kv_heads, page_tokens, head_dim)).astype(np.float32)
    spill.append(0, k_pages, v_pages)

    expected_left = max(0, spill.budget_bytes - spill.nbytes())
    assert 0 < expected_left < spill.budget_bytes

    q = rng.standard_normal((kv_heads, head_dim)).astype(np.float32)
    seen_budgets = []
    real_partial_of_slices = _host_spill.partial_of_slices

    def _spy(q_, read_, v_dim_, n_, groups_, scale_, budget_bytes_, label_, sample_):
        seen_budgets.append(budget_bytes_)
        return real_partial_of_slices(q_, read_, v_dim_, n_, groups_, scale_, budget_bytes_, label_, sample_)

    monkeypatch.setattr(_host_spill, "partial_of_slices", _spy)
    acc, m, l_val = spill.partial(0, q, groups=1, scale=head_dim ** -0.5)
    assert seen_budgets == [expected_left]
    assert np.all(np.isfinite(acc)) and np.all(np.isfinite(m)) and np.all(np.isfinite(l_val))


# ---------------------------------------------------------------------------
# 5. _read_bytes and _fill_bytes card-less anti-mutants (#4181)
# ---------------------------------------------------------------------------

def test_read_bytes_checks_device_faults_after_memcpy(monkeypatch):
    """Mutant killer: _read_bytes must call _faults.check_device_faults() after memcpy."""
    events = []
    monkeypatch.setattr(_DA, "get_device", staticmethod(lambda: 0))
    monkeypatch.setattr(
        _DA, "memcpy", staticmethod(lambda dst, src, nb, kind: events.append(("memcpy", dst, src, nb, kind)))
    )

    def _fault():
        events.append(("check_faults",))
        raise DeviceFault("sticky fault 700")

    monkeypatch.setattr(_faults, "check_device_faults", _fault)
    t = _fake_device_tensor(0x50000, nbytes=32, owns=False)
    with pytest.raises(DeviceFault, match="700"):
        _nt._read_bytes(t, 0x90000)
    assert events == [("memcpy", 0x90000, 0x50000, 32, 2), ("check_faults",)]


def test_fill_bytes_forwards_exact_byte_value(monkeypatch):
    """Mutant killer: _fill_bytes must forward the exact `value` byte (not hardcoded 0)."""
    calls = []
    monkeypatch.setattr(_DA, "get_device", staticmethod(lambda: 0))
    monkeypatch.setattr(
        _DA, "fill_device_bytes", staticmethod(lambda ptr, val, nb: calls.append((ptr, val, nb)))
    )
    t = _fake_device_tensor(0x60000, nbytes=48, owns=False)
    _nt._fill_bytes(t, 0x5A)
    _nt._fill_bytes(t, 0xFF)
    assert calls == [(0x60000, 0x5A, 48), (0x60000, 0xFF, 48)]


def test_fill_and_read_bytes_switch_and_restore_device_on_direct_call(monkeypatch):
    """Mutant killer: direct _fill_bytes/_read_bytes on another card switches to t._device_idx and restores."""
    trace = []
    monkeypatch.setattr(_DA, "get_device", staticmethod(lambda: 0))
    monkeypatch.setattr(_DA, "set_device", staticmethod(lambda d: trace.append(("set", d))))
    monkeypatch.setattr(_DA, "restore_device", staticmethod(lambda d: trace.append(("restore", d))))
    monkeypatch.setattr(
        _DA, "fill_device_bytes", staticmethod(lambda ptr, val, nb: trace.append(("fill", ptr, val, nb)))
    )
    monkeypatch.setattr(
        _DA, "memcpy", staticmethod(lambda dst, src, nb, kind: trace.append(("memcpy", dst, src, nb, kind)))
    )
    monkeypatch.setattr(_faults, "check_device_faults", lambda: trace.append(("check_faults",)))

    # Tensor on card 2 while current card is 0
    t_other = Tensor(0x70000, (8,), (1,), DType.float32, "cpu", owns_data=False, device_idx=2)
    _nt._fill_bytes(t_other, 0x33)
    assert trace == [("set", 2), ("fill", 0x70000, 0x33, 32), ("restore", 0)]

    trace.clear()
    _nt._read_bytes(t_other, 0x80000)
    assert trace == [("set", 2), ("memcpy", 0x80000, 0x70000, 32, 2), ("restore", 0), ("check_faults",)]

    # Direct call on the current card (0) must not call set_device / restore_device
    trace.clear()
    t_same = Tensor(0x71000, (8,), (1,), DType.float32, "cpu", owns_data=False, device_idx=0)
    _nt._fill_bytes(t_same, 0x11)
    assert trace == [("fill", 0x71000, 0x11, 32)]


# ---------------------------------------------------------------------------
# 6. CUDA fault 700 vs out-of-memory classification (#4175)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("status", [700, 714, 715, 716, 719])
def test_cuda_sticky_kernel_fault_is_never_classified_as_oom(status):
    """CUDA 700 (illegal address) and kin must NEVER be classified as OOM by _is_device_oom."""
    err = _faults.DeviceStatusError(f"fault {status}", "cuCtxSynchronize", status)
    assert _ewc._is_device_oom(err) is False
    assert _ewc._is_device_oom(RuntimeError(f"cuMemCreate failed (status {status})")) is False


def test_real_oom_errors_are_classified_as_oom():
    """OutOfDeviceMemory, CUDA status 2, and VMM status 2 must be classified as OOM."""
    assert _ewc._is_device_oom(OutOfDeviceMemory("out of memory")) is True
    assert _ewc._is_device_oom(_faults.DeviceStatusError("out of memory", "cuMemAlloc", 2)) is True
    assert _ewc._is_device_oom(RuntimeError("cuMemCreate failed (status 2)")) is True
    assert _ewc._is_device_oom(RuntimeError("cuMemMap failed (status 2)")) is True
    assert _ewc._is_device_oom(RuntimeError("guarded buffer failed (status 2)")) is True
