"""A full card never stops the sweep's compile worker (V100-32GB certify run, 2026-12-04).

After the key `matmul_kernel fp32 M_BUCKET=163840 N=32768 K=5120` filled the card, the sweep's compile worker died on
`cuDevicePrimaryCtxRetain failed (2: out of memory)` and every later key, the smallest included, failed the same way.

1. The worker only fills Triton's on-disk cache: its compile path opens no device context and loads no module.
2. The worker is a compile child that sees no device (`compile_pool`): a full card cannot refuse it, so the retry after
   releasing the parked pool and its named no-context answer are gone with the case they served.
3. The autotune headroom guard never reads a compile worker's answer as a refused benchmark buffer.
"""
from __future__ import annotations

import os
import pickle
import sys
import types

import pytest

from nbxtensor.backend import compile_bound as CB
from nbxtensor.backend import launcher as L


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


def _fake_compile_stack(monkeypatch, drv, key="k"):
    """The launcher over `drv`, its compile stood in; `key` answers for Triton's cache key, None leaves Triton's own."""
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
    if key is not None:
        monkeypatch.setattr(triton.runtime.jit, "compute_cache_key", lambda *a: key)

    def compile_(src, target=None, options=None):
        compiled.append(src)                    # Triton's compile writes its on-disk cache here, nothing loaded
        return types.SimpleNamespace(metadata=types.SimpleNamespace(num_ctas=1, name="fake_kernel", shared=0,
                                                                    num_warps=4), asm={"cubin": b"\0"})
    monkeypatch.setattr(triton.compiler, "compile", compile_)
    return compiled


def _spec(where):
    with open(os.path.join(where, "compile.pkl"), "wb") as fh:
        pickle.dump({"module": "m", "name": "fake_kernel", "path": [], "args": [("val", 1)], "kwargs": {}}, fh)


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
    asked = []
    monkeypatch.setattr(CB, "precompile", lambda *a: asked.append(a))     # the child's compile, stood in
    L.prepare(_FakeKernel(), (1,), {})
    assert len(asked) == 1, "the parent's first compile was not bounded in the compile child first"
    assert drv.calls == ["cuDevicePrimaryCtxRetain", "cuModuleLoadData"]


def test_what_stood_in_for_the_cache_key_answers_no_later_launch(monkeypatch):
    """The launcher kept the key function of its first launch for the whole process: the stand-in above, one key for
    everything, then gave every later specialisation of a kernel the first one's binary (matmul, attention and sort
    cells wrong on an M4 Pro whenever this file ran before them, 2026-12-26)."""
    def two_specialisations(patch, key):
        """The binaries `prepare` answers for one kernel launched over two argument types."""
        _fake_compile_stack(patch, _RecordingDriver(), key=key)
        patch.setattr(CB, "precompile", lambda *a: None)
        held = ({}, {}, object())
        patch.setattr(L, "_binder", lambda kernel: held)
        patch.setattr(L, "nbx_binder", lambda kernel, args, kwargs: ({"x": args[0]}, [("i32", args[0])], {}))
        return [L.prepare(_FakeKernel(), (n,), {})[0] for n in (1, 2)]

    with monkeypatch.context() as stood_in:
        first, second = two_specialisations(stood_in, "k")
        assert first is second, "the stand-in is not the function asked: this process kept an earlier one"
    first, second = two_specialisations(monkeypatch, None)
    assert first is not second, "two specialisations of one kernel were given one binary"


# --- 2. a compile worker that dies still stops the sweep -------------------------------------------------------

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


def test_a_compile_worker_that_dies_on_a_library_fault_still_stops_the_sweep(monkeypatch):
    lut = _launch_under_test(monkeypatch)

    def precompile(fn, args, kwargs):
        raise CB.CompileWorkerDied("fake_kernel: the compile worker died (exit 1): AttributeError")
    monkeypatch.setattr(CB, "precompile", precompile)
    with pytest.raises(CB.CompileWorkerDied):
        lut.sweep([_Cfg(64)], oracle=None, tolerance=1.0)


# --- 3. the headroom guard ---------------------------------------------------------------------------------------

@pytest.mark.parametrize("answer", ["CompileWorkerDied", "CompileRefused", "CompileUnbounded"])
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
