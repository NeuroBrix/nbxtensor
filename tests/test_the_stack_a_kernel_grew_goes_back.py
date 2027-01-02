"""What a process keeps on a card beside its pool goes back before a child sized at the whole card starts.

A kernel that spills makes the CUDA driver raise the context's stack limit at its launch, and the memory behind it (the
limit times every thread the device can hold) stays for the life of the context: no pool lists it, no flush returns it.
`CudaDriver` states the limit it found and `release_stack` goes back to it; `memory.return_to_driver` calls it after the
pool's own memory, and `trace_replay._give_back` goes through that door before every replay child. The last test runs on
a CUDA card."""
from __future__ import annotations

import ctypes

import numpy as np
import pytest

from nbxtensor import memory
from nbxtensor._impl import trace_replay as TR
from nbxtensor.backend import launcher as L
from nbxtensor.memory import device_context
from nbxtensor.memory.allocator import DeviceAllocator as DA


class _Lib:
    """The three calls the stack limit meets; a module that loads raises nothing, `limit` is written by the test."""

    def __init__(self, limit=1024):
        self.limit, self.calls, self.status = limit, [], 0

    def cuCtxGetLimit(self, out, which):
        assert which.value == 0, "CU_LIMIT_STACK_SIZE"
        self.calls.append("get")
        out._obj.value = self.limit
        return self.status

    def cuCtxSetLimit(self, which, value):
        assert which.value == 0, "CU_LIMIT_STACK_SIZE"
        self.calls.append("set")
        self.limit = value.value
        return 0

    def cuModuleLoadData(self, module, _image):
        self.calls.append("module")
        module._obj.value = 1
        return 0

    def cuModuleGetFunction(self, function, _module, _name):
        function._obj.value = 2
        return 0

    def cuGetErrorString(self, _status, message):
        message._obj.value = b"invalid context"


@pytest.fixture
def driver(monkeypatch):
    drv = L.CudaDriver.__new__(L.CudaDriver)
    drv.lib, drv._modules, drv._arg_buffers, drv._base_stack = _Lib(), {}, {}, {}
    drv.selected, drv._param_counts = [], {}
    monkeypatch.setattr(drv, "_ensure_context", lambda *a, **k: None, raising=False)
    monkeypatch.setattr(DA, "get_device", staticmethod(lambda: 0))
    monkeypatch.setattr(DA, "set_device", staticmethod(lambda d: drv.selected.append(("set", d))))
    monkeypatch.setattr(DA, "restore_device", staticmethod(lambda d: drv.selected.append(("restore", d))))
    monkeypatch.setattr(L, "_DRIVER", drv)
    return drv


def test_the_limit_is_read_before_the_first_module_and_once(driver):
    driver.load(b"one", "k", 0)
    assert driver.lib.calls[:2] == ["get", "module"] and driver._base_stack == {0: 1024}
    driver.lib.limit = 4832                                       # a kernel spilled
    driver.load(b"two", "k", 0)
    assert driver._base_stack == {0: 1024} and driver.lib.calls.count("get") == 1


def test_a_raised_limit_goes_back_on_its_own_device(driver):
    driver._base_stack, driver.lib.limit = {1: 1024}, 4832
    L._release_stack(1)
    assert driver.lib.limit == 1024 and driver.selected == [("set", 1), ("restore", 0)]
    L._release_stack(1)
    assert driver.lib.calls.count("set") == 1, "a limit at its base is not written again"


def test_a_device_without_a_first_kernel_is_left_alone(driver):
    L._release_stack(0)
    assert driver.lib.calls == [] and driver.selected == []


def test_a_refused_read_is_raised_and_the_device_restored(driver):
    driver._base_stack, driver.lib.status = {1: 1024}, 201
    with pytest.raises(RuntimeError):
        L._release_stack(1)
    assert driver.selected[-1] == ("restore", 0)


def test_a_context_given_back_forgets_its_limit(driver):
    driver._base_stack = {0: 1024, 1: 2048}
    driver.forget_device(1)
    assert driver._base_stack == {0: 1024}


@pytest.mark.parametrize("installed", [None, object()], ids=["no_driver", "a_driver_without_the_limit"])
def test_nothing_to_lower_is_no_error(monkeypatch, installed):
    monkeypatch.setattr(L, "_DRIVER", installed)
    L._release_stack(0)


@pytest.mark.parametrize("recording", [False, True])
def test_a_replay_s_parent_gives_back_every_keeper_in_order(monkeypatch, recording):
    """The caches first (their blocks return to the pool), then the pool and the stack to the driver. A plan being
    recorded holds the operations' tables by address: they stay."""
    asked = []
    monkeypatch.setattr(L, "_RECORDER", object() if recording else None)
    monkeypatch.setattr(device_context, "release_operation_caches", lambda d: asked.append(("caches", d)))
    monkeypatch.setattr(DA, "reclaim_idle", staticmethod(lambda d: asked.append(("idle", d))))
    monkeypatch.setattr(DA, "return_to_driver", staticmethod(lambda d: asked.append(("pool", d))))
    TR._give_back(3)
    assert asked == [("caches", 3)] * (not recording) + [("idle", 3), ("pool", 3)]


@pytest.fixture
def emptied(driver, monkeypatch):
    """A card whose pool holds nothing: what `return_to_driver` does before the stack, recorded."""
    asked = []
    monkeypatch.setattr(DA, "device_synchronize", staticmethod(lambda d=None: asked.append(("sync", d))))
    monkeypatch.setattr(DA, "_range_vmm", staticmethod(lambda d: None))
    monkeypatch.setattr(DA, "_pool_flush", staticmethod(lambda d=None: asked.append(("flush", d)) or 0))
    return asked


def test_the_public_door_lowers_the_stack_of_its_device(driver, emptied):
    driver._base_stack, driver.lib.limit = {1: 1024}, 4832
    memory.return_to_driver(0)
    assert driver.lib.limit == 4832, "another device's stack is not this call's"
    memory.return_to_driver(1)
    assert driver.lib.limit == 1024 and ("flush", 1) in emptied


def _on_cuda():
    from nbxtensor.backend import runtime
    return DA.device_count() > 0 and runtime.gpu_backend() == "cuda"


@pytest.mark.skipif(not _on_cuda(), reason="CU_LIMIT_STACK_SIZE is CUDA's")
def test_the_card_gets_the_stack_back_and_the_kernel_still_runs():
    """An attention whose kernel spills, on a real context: the limit rises, `memory.return_to_driver`
    returns the memory beside what the pool held, and the same call gives the same bits afterwards."""
    from nbxtensor import Tensor
    from nbxtensor.nn import functional as F

    def attention():
        q, k = (Tensor.from_numpy(np.linspace(-1, 1, 4 * 2 * n * 32, dtype=np.float32).reshape(2, 4, n, 32),
                                  device=0) for n in (33, 41))
        return F.scaled_dot_product_attention(q, k, k).numpy()

    before = attention()
    drv = L._DRIVER
    DA.device_synchronize(0)
    base, limit = drv._base_stack[0], ctypes.c_size_t()
    if drv._stack_limit() == base:                                # no kernel of this card spilled: raise it as one does
        assert drv.lib.cuCtxSetLimit(ctypes.c_int(0), ctypes.c_size_t(4 * base)) == 0
    assert drv.lib.cuCtxGetLimit(ctypes.byref(limit), ctypes.c_int(0)) == 0 and limit.value > base
    L._release_stack, kept = (lambda _dev: None), L._release_stack  # the pool's own memory first, the stack left raised
    try:
        memory.return_to_driver(0)
    finally:
        L._release_stack = kept
    assert drv._stack_limit() > base
    short = DA._mem_get_info(0)[0]
    memory.return_to_driver(0)
    gained = DA._mem_get_info(0)[0] - short
    print(f"stack limit {limit.value} -> {base}; driver_free {short} -> {short + gained} (+{gained / (1 << 20):.0f} MiB)")
    assert drv._stack_limit() == base
    assert gained > 64 << 20, "the driver kept the stack's memory"
    np.testing.assert_array_equal(attention(), before)
