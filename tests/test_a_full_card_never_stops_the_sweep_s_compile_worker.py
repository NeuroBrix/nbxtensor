"""A full card never stops the sweep's compile worker (V100-32GB certify run, 2026-12-04).

After the key `matmul_kernel fp32 M_BUCKET=163840 N=32768 K=5120` filled the card, the sweep's compile worker died on
`cuDevicePrimaryCtxRetain failed (2: out of memory)` and every later key, the smallest included, failed the same way.

1. The worker only fills Triton's on-disk cache: its compile path opens no device context and loads no module.
2. A worker refused for lack of device memory finds the parent's parked pool released before it is asked again: the
   memory a finished key left in the pool never starves the next key's compile.
3. A context refusal in the worker is its own named, recoverable answer (`CompileWorkerNoContext`): the candidate is
   recorded as unable to compile, the sweep moves on, and the next key still runs.
4. The autotune headroom guard never reads a compile worker's answer as a refused benchmark buffer.
"""
from __future__ import annotations

import os
import pickle
import sys
import types

import pytest

from nbxtensor.backend import compile_bound as CB
from nbxtensor.backend import launcher as L
from nbxtensor.backend.faults import DeviceStatusError


# --- 1. the worker's compile opens no context -------------------------------------------------------------------

class _RecordingDriver:
    """A CUDA driver stand-in recording every call that needs a context."""
    artifact_kind = "cubin"

    def __init__(self):
        self.calls = []

    def _ensure_context(self):
        self.calls.append("cuDevicePrimaryCtxRetain")

    def load(self, binary, name, shared, **_):
        self._ensure_context()
        self.calls.append("cuModuleLoadData")
        return 1

    def load_options(self, md):
        return {}

    def block_for(self, md):
        return (128, 1, 1)

    def trailing_buffers(self, md):
        return ()

    def compute_capability(self):
        return 70


class _FakeKernel:
    __name__ = "fake_kernel"
    debug = False
    params = ()

    def _pack_args(self, backend, kwargs, bound_args, specialization, options):
        return types.SimpleNamespace(), {"x": "i32"}, {}, {}


def _fake_compile_stack(monkeypatch, drv):
    import triton.compiler
    import triton.runtime.jit
    compiled = []
    monkeypatch.setattr(L.CudaDriver, "instance", classmethod(lambda cls: drv))
    monkeypatch.setattr(L, "active_driver", lambda: drv)
    monkeypatch.setattr(L._triton_floor, "ensure", lambda: None)
    monkeypatch.setattr(L, "_binder", lambda kernel: ({}, {}, object()))
    monkeypatch.setattr(L, "nbx_binder", lambda kernel, args, kwargs: ({"x": 1}, [("i32", None)], {}))
    monkeypatch.setattr(L, "_source", lambda *a: "src")
    monkeypatch.setattr(L, "target", lambda: "cuda-70")
    monkeypatch.setattr(L, "_class_tiles", lambda *a: {})
    monkeypatch.setattr("nbxtensor.backend.runtime._cached_device_idx", lambda: 0)
    monkeypatch.setattr(triton.runtime.jit, "compute_cache_key", lambda *a: "k")

    def compile_(src, target=None, options=None):
        compiled.append(src)                    # Triton's compile writes its on-disk cache here, nothing loaded
        return types.SimpleNamespace(metadata=types.SimpleNamespace(num_ctas=1, name="fake_kernel", shared=0,
                                                                    num_warps=4), asm={"cubin": b"\0"})
    monkeypatch.setattr(triton.compiler, "compile", compile_)
    return compiled


def _spec(where):
    with open(os.path.join(where, "compile.pkl"), "wb") as fh:
        pickle.dump({"module": "m", "name": "fake_kernel", "args": [("val", 1)], "kwargs": {}}, fh)


def test_the_worker_s_compile_never_retains_a_context_nor_loads_a_module(monkeypatch, tmp_path):
    drv = _RecordingDriver()
    compiled = _fake_compile_stack(monkeypatch, drv)
    monkeypatch.setattr(CB, "jit_of", lambda obj: _FakeKernel())
    monkeypatch.setitem(sys.modules, "m", types.SimpleNamespace(fake_kernel=None))
    _spec(str(tmp_path))
    CB.compile_in_worker(str(tmp_path))
    assert compiled == ["src"], "the worker must still compile (that is what fills the on-disk cache)"
    assert drv.calls == [], f"the worker's compile reached the device: {drv.calls}"


def test_the_parent_s_prepare_still_loads(monkeypatch):
    drv = _RecordingDriver()
    _fake_compile_stack(monkeypatch, drv)
    L.prepare(_FakeKernel(), (1,), {})
    assert drv.calls == ["cuDevicePrimaryCtxRetain", "cuModuleLoadData"]


# --- 2. and 3. the parent's answer to a worker without a context ------------------------------------------------

class _Pool:
    """A simulated pool: what a finished key left parked, held from the driver until flushed."""

    def __init__(self, parked):
        self.parked, self.flushes = parked, 0

    def empty_cache_pool(self):
        self.flushes += 1
        freed, self.parked = self.parked, 0
        return freed


class _FullCardWorker:
    """A worker that cannot open its context while the parent's pool holds the card."""

    def __init__(self, pool, always_full=False):
        self.pool, self.always_full, self.asked = pool, always_full, 0

    def ask(self, job, timeout=None):
        self.asked += 1
        if self.always_full or self.pool.parked:
            CB.answer_no_context(job["where"], "cuDevicePrimaryCtxRetain failed (2: out of memory)")
        return 0, ""


def _bounded(monkeypatch, worker, pool):
    from nbxtensor.memory.allocator import DeviceAllocator
    from nbxtensor._impl.ops import ew_proof_child
    monkeypatch.setattr(CB, "bound_s", lambda: 60.0)
    monkeypatch.setattr(CB, "_named", lambda k: True)
    monkeypatch.setattr(ew_proof_child, "_WORKER", worker)
    monkeypatch.setattr(DeviceAllocator, "empty_cache_pool", staticmethod(pool.empty_cache_pool))


class _Named:
    __name__ = "fake_kernel"
    params = ()
    fn = types.SimpleNamespace(__module__="m")


def test_a_full_pool_left_by_the_last_key_is_released_before_the_worker_is_asked_again(monkeypatch):
    pool = _Pool(parked=23 * 2 ** 30)              # the big key's operands, parked after it ended
    worker = _FullCardWorker(pool)
    _bounded(monkeypatch, worker, pool)
    CB.precompile(_Named(), (1,), {})            # the next key's candidate compiles
    assert pool.flushes == 1 and pool.parked == 0
    assert worker.asked == 2


def test_a_worker_without_a_context_is_its_own_named_answer(monkeypatch):
    assert issubclass(CB.CompileWorkerNoContext, RuntimeError)
    assert not issubclass(CB.CompileWorkerNoContext, CB.CompileWorkerDied)
    pool = _Pool(parked=0)
    worker = _FullCardWorker(pool, always_full=True)
    _bounded(monkeypatch, worker, pool)
    with pytest.raises(CB.CompileWorkerNoContext, match="device memory"):
        CB.precompile(_Named(), (1,), {})
    assert worker.asked == 2                     # asked once more after the release, never in a loop


def test_the_worker_writes_a_context_refusal_instead_of_dying(monkeypatch, tmp_path):
    def no_context(*a, **k):
        raise DeviceStatusError("NeuroBrix launcher: cuDevicePrimaryCtxRetain failed (2: out of memory)",
                                "cuDevicePrimaryCtxRetain", 2)
    monkeypatch.setattr(CB, "jit_of", lambda obj: _FakeKernel())
    monkeypatch.setitem(sys.modules, "m", types.SimpleNamespace(fake_kernel=None))
    monkeypatch.setattr(L, "compile_only", no_context, raising=False)
    monkeypatch.setattr(L, "prepare", no_context)
    _spec(str(tmp_path))
    CB.compile_in_worker(str(tmp_path))          # no exception: the worker answers, it does not die
    assert os.path.exists(os.path.join(str(tmp_path), CB._NO_CONTEXT))


class _Cfg:
    def __init__(self, n):
        self.n, self.pre_hook = n, None

    def all_kwargs(self):
        return {"BLOCK": self.n}


def _launch_under_test(monkeypatch):
    from nbxtensor.ops import autotune_harness as H
    lut = object.__new__(H.LaunchUnderTest)
    lut.tuner = types.SimpleNamespace(fn=object(), arg_names=["out"])
    lut.args, lut.kwargs, lut.out = (object(),), {}, object()
    monkeypatch.setattr(lut, "poison", lambda: None)
    monkeypatch.setattr(lut, "launch", lambda cfg: None)
    monkeypatch.setattr(H, "_sync", lambda: None)
    monkeypatch.setattr(H.F, "deviation_against", lambda out, oracle: 0.0)
    monkeypatch.setattr(H, "config_dict", lambda cfg: {"BLOCK": cfg.n})
    return lut


def test_the_sweep_moves_on_past_a_candidate_without_a_context_and_the_next_key_runs(monkeypatch):
    lut = _launch_under_test(monkeypatch)

    def precompile(fn, args, kwargs):
        if kwargs["BLOCK"] == 64:
            raise CB.CompileWorkerNoContext("fake_kernel BLOCK=64: no device memory for the worker's context")
    monkeypatch.setattr(CB, "precompile", precompile)
    results, excluded, unrun = lut.sweep([_Cfg(64), _Cfg(32)], oracle=None, tolerance=1.0)
    assert [c.n for c, _d, _s in results] == [32]
    assert unrun and unrun[0]["kind"] == "no device memory to compile"
    results, _e, unrun = lut.sweep([_Cfg(32)], oracle=None, tolerance=1.0)       # the next key
    assert len(results) == 1 and not unrun


def test_a_compile_worker_that_dies_on_a_library_fault_still_stops_the_sweep(monkeypatch):
    lut = _launch_under_test(monkeypatch)

    def precompile(fn, args, kwargs):
        raise CB.CompileWorkerDied("fake_kernel: the compile worker died (exit 1): AttributeError")
    monkeypatch.setattr(CB, "precompile", precompile)
    with pytest.raises(CB.CompileWorkerDied):
        lut.sweep([_Cfg(64)], oracle=None, tolerance=1.0)


# --- 4. the headroom guard ---------------------------------------------------------------------------------------

@pytest.mark.parametrize("answer", ["CompileWorkerNoContext", "CompileWorkerDied"])
def test_the_headroom_guard_never_reads_a_compile_worker_s_answer_as_a_refused_buffer(monkeypatch, answer):
    from nbxtensor._impl.ops import wrappers as W
    exc_type = getattr(CB, answer, None) or CB.CompileWorkerDied
    calls = []

    def launch():
        calls.append(1)
        raise exc_type("fake_kernel: cuDevicePrimaryCtxRetain failed (2: out of memory)")
    with pytest.raises(exc_type):
        W._autotune_headroom_guard(launch)()
    assert calls == [1], "the guard retried a compile worker's answer as a refused benchmark buffer"
