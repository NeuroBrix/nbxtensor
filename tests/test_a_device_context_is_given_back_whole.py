"""`nbxtensor.device.release_device_context(device)` gives back to the driver everything the process holds on the
device: the library's own caches and handles there first, then the device's primary context (CUDA
`cuDevicePrimaryCtxReset`, HIP `hipDevicePrimaryCtxReset`). A process that waits on a child taking the device next
keeps nothing on it.

Before: the library had no such call. A process could give back its cached blocks (`return_to_driver`) but the
context itself (some hundreds of MB on a card) stayed with the process until it exited.

What this test does if the code is wrong: the reset is called before the library dropped its own blocks and module
handles (they would dangle), or on another device, or not at all; a host with no backend, or Metal, raises instead of
answering "nothing_held"; a context the process never opened is reset anyway; a pointer a tensor still holds on the
released device is parked or freed through the driver after the release - RED.

Card-less: the driver is a stand-in table.

Run: python -m pytest tests/test_a_device_context_is_given_back_whole.py
"""
import ctypes

import pytest

from nbxtensor.backend import runtime as _rt
from nbxtensor.memory import device_context as dc
from nbxtensor.memory.allocator import DeviceAllocator as DA
from nbxtensor.memory.pool import SegmentPool


class _FakeDriver:
    """A driver library: the device handle is the ordinal plus 100, so a call on the ordinal itself shows."""

    def __init__(self, events, active=1, reset_rc=0, prefix="cu"):
        self.events, self.active, self.reset_rc = events, active, reset_rc
        setattr(self, f"{prefix}DeviceGet", self._get)
        setattr(self, f"{prefix}DevicePrimaryCtxGetState", self._state)
        setattr(self, f"{prefix}DevicePrimaryCtxReset", self._reset)

    @staticmethod
    def _get(ref, ordinal):
        ctypes.cast(ref, ctypes.POINTER(ctypes.c_int)).contents.value = ordinal.value + 100
        return 0

    def _state(self, handle, flags, active):
        ctypes.cast(active, ctypes.POINTER(ctypes.c_int)).contents.value = self.active
        return 0

    def _reset(self, handle):
        self.events.append(("reset", handle.value))
        return self.reset_rc


_CUDA = ("driver_libs", "cuDeviceGet", "cuDevicePrimaryCtxGetState", "cuDevicePrimaryCtxReset")
_HIP = ("rt_libs", "hipDeviceGet", "hipDevicePrimaryCtxGetState", "hipDevicePrimaryCtxReset")


@pytest.fixture
def driver(monkeypatch):
    """A two-device backend of the stand-in driver; the library's own release steps recorded."""
    events = []

    def install(backend="cuda", calls=_CUDA, **kw):
        lib = _FakeDriver(events, prefix="hip" if backend == "hip" else "cu", **kw)
        monkeypatch.setattr(_rt, "gpu_backend", lambda: backend)
        monkeypatch.setattr(_rt, "backend_table", lambda: {"context_reset": calls, "driver_libs": ["stand-in"]})
        monkeypatch.setattr(dc, "_load_library", lambda table, which: events.append(("load", which)) or lib)
        monkeypatch.setattr(DA, "device_count", staticmethod(lambda: 2))
        monkeypatch.setattr(dc, "_give_back_the_caches", lambda dev: events.append(("caches", dev)))
        monkeypatch.setattr(dc, "_forget_the_device", lambda dev: events.append(("forget", dev)))
        return events
    return install


def test_the_caches_go_back_then_the_context_is_reset_then_the_library_forgets_the_device(driver):
    events = driver()
    from nbxtensor import device
    got = device.release_device_context(1)
    assert got.released and got.status == dc.RELEASED and got.backend == "cuda" and got.device == 1
    assert events == [("load", "driver_libs"), ("caches", 1), ("reset", 101), ("forget", 1)]


def test_hip_resets_through_its_runtime(driver):
    events = driver("hip", _HIP)
    got = dc.release_device_context(0)
    assert got.released and events == [("load", "rt_libs"), ("caches", 0), ("reset", 100), ("forget", 0)]


def test_a_context_never_opened_is_left_alone(driver):
    events = driver(active=0)
    got = dc.release_device_context(1)
    assert got.status == dc.NOTHING_HELD and not got.released
    assert not [e for e in events if e[0] in ("caches", "reset", "forget")]


def test_a_refused_reset_is_an_answer_with_its_code_and_the_library_keeps_its_tables(driver):
    events = driver(reset_rc=201)
    got = dc.release_device_context(0)
    assert got.status == dc.REFUSED and got.code == 201 and "cuDevicePrimaryCtxReset(0)" in got.reason
    assert ("forget", 0) not in events and "kept" in got.reason       # the context lives: nothing that names it dropped


def test_a_device_the_process_does_not_see_is_refused_untouched(driver):
    events = driver()
    got = dc.release_device_context(5)
    assert got.status == dc.REFUSED and "sees 2 device(s)" in got.reason and events == []


def test_no_backend_and_metal_hold_nothing_and_never_raise(monkeypatch):
    def none():
        raise _rt.NoGpuRuntime("GPU runtime not found")
    monkeypatch.setattr(_rt, "gpu_backend", none)
    assert dc.release_device_context(0).status == dc.NOTHING_HELD
    monkeypatch.setattr(_rt, "gpu_backend", lambda: "metal")
    monkeypatch.setattr(DA, "device_count", staticmethod(lambda: 1))
    monkeypatch.setattr(dc, "_give_back_the_caches", lambda dev: None)
    got = dc.release_device_context(0)
    assert got.status == dc.NOTHING_HELD and got.backend == "metal"


def test_a_backend_without_a_reset_is_refused_by_name(monkeypatch):
    monkeypatch.setattr(_rt, "gpu_backend", lambda: "xpu")
    monkeypatch.setattr(_rt, "backend_table", lambda: {})
    monkeypatch.setattr(DA, "device_count", staticmethod(lambda: 1))
    monkeypatch.setattr(dc, "_give_back_the_caches", lambda dev: None)
    got = dc.release_device_context(0)
    assert got.status == dc.REFUSED and "xpu" in got.reason


@pytest.mark.parametrize("backend, status", [("metal", dc.NOTHING_HELD), ("xpu", dc.REFUSED)])
def test_where_no_context_is_given_back_the_caches_are_and_the_tables_stay(monkeypatch, backend, status):
    given = []
    monkeypatch.setattr(_rt, "gpu_backend", lambda: backend)
    monkeypatch.setattr(_rt, "backend_table", lambda: {})
    monkeypatch.setattr(dc, "_give_back_the_caches", given.append)
    monkeypatch.setattr(dc, "_forget_the_device", lambda dev: pytest.fail("the context lives: its tables stay"))
    monkeypatch.setattr(DA, "device_count", staticmethod(lambda: 2))
    assert dc.release_device_context(1).status == status and given == [1]
    for unseen in (-1, 2):
        assert dc.release_device_context(unseen).status == status
    assert given == [1], "a device the process does not see is left alone"

    def refused():
        raise RuntimeError("the driver refused the count")
    monkeypatch.setattr(DA, "device_count", staticmethod(refused))
    assert dc.release_device_context(0).status == status and given == [1]


def test_the_library_gives_its_caches_back_then_forgets_the_device_and_its_modules(monkeypatch):
    seen = []
    monkeypatch.setattr(DA, "return_to_driver", classmethod(lambda cls, dev: seen.append(("return_to_driver", dev))))
    monkeypatch.setattr(DA, "retire_device", classmethod(lambda cls, dev: seen.append(("retire_device", dev))))
    import nbxtensor.memory.pinned_pool as pp
    monkeypatch.setattr(pp, "release_host_pinned", lambda: seen.append(("pinned", None)) or 0)
    from nbxtensor.backend import launcher

    class _Drv:
        def forget_device(self, dev):
            seen.append(("forget_device", dev))
    monkeypatch.setattr(launcher, "_DRIVER", _Drv())
    monkeypatch.setattr(launcher, "reset_caches", lambda: seen.append(("reset_caches", None)))
    dc._give_back_the_caches(1)
    assert seen == [("return_to_driver", 1), ("pinned", None)]                 # driver calls, before the reset
    dc._forget_the_device(1)
    assert seen[2:] == [("retire_device", 1), ("forget_device", 1), ("reset_caches", None)]   # tables, after it


@pytest.fixture
def two_devices(monkeypatch):
    """The allocator's tables on a pool of two devices, each with a block a tensor holds and a free remainder."""
    pool = SegmentPool(on_block=DA._block_reported)
    for name, value in (("_POOL", pool), ("_cuda_ptr_device", {}), ("_cuda_ptr_size", {}), ("_cuda_ptr_epoch", {}),
                        ("_cuda_live_bytes", {}), ("_range_bases", []), ("_range_size", {}), ("_VMM", {}),
                        ("_device_generation", {}), ("_retired_ptrs", {}), ("_interceptor", None)):
        monkeypatch.setattr(DA, name, value)
    monkeypatch.setattr(_rt, "device_memory", lambda: pytest.fail("the driver was asked to free a retired address"))
    held = {}
    for dev, base in ((0, 1 << 32), (1, 2 << 32)):
        pool.add_free_segment(dev, base, 4 << 20, 2 << 20)
        ptr = pool.take(dev, 2 << 20)
        size = pool.alloc_size.pop(ptr)
        DA._cuda_ptr_size[ptr], DA._cuda_ptr_device[ptr] = size, dev
        DA._cuda_ptr_epoch[ptr] = DA._alloc_epoch
        DA._range_add(ptr, size)
        DA._cuda_live_bytes[dev] = 4 << 20
        held[dev] = ptr
    return pool, held


def test_a_retired_device_s_addresses_are_never_handed_out_nor_freed_through_the_driver(two_devices):
    pool, held = two_devices
    assert DA.retire_device(1) == 4 << 20
    assert not [p for p, b in pool.blocks.items() if b[4] == 1] and pool.take(1, 2 << 20) is None
    assert not DA.holds(held[1]) and DA.holds(held[0])
    DA.free_direct(held[1])                     # a tensor dropped after the release: no park, no driver call
    assert pool.take(1, 2 << 20) is None and DA._cuda_live_bytes[1] == 0
    assert [p for p, b in pool.blocks.items() if b[4] == 0] and DA._cuda_live_bytes[0] == 4 << 20


def test_a_driver_forgets_the_modules_of_that_device_only():
    from nbxtensor.backend.launcher import ModuleDriver
    drv = ModuleDriver.__new__(ModuleDriver)
    drv._modules = {(0, b"a"): 1, (1, b"a"): 2, (1, b"b"): 3}
    drv._arg_buffers = {(7, ("ptr",)): object()}
    drv.forget_device(1)
    assert drv._modules == {(0, b"a"): 1} and drv._arg_buffers == {}


def test_the_backend_tables_name_the_reset():
    assert _rt._GPU_BACKENDS["cuda"]["context_reset"] == _CUDA
    assert _rt._GPU_BACKENDS["hip"]["context_reset"] == _HIP


def _issue(pool, dev, base, seg=4 << 20, size=2 << 20):
    """The driver hands `base` to the current context of `dev` (a new segment) and the pool carves a block from it,
    the allocator's tables recording it as `malloc_direct` does; the block's pointer."""
    pool.add_free_segment(dev, base, seg, size)
    ptr = pool.take(dev, size)
    DA._cuda_ptr_size[ptr], DA._cuda_ptr_device[ptr] = pool.alloc_size.pop(ptr, size), dev
    DA._cuda_ptr_epoch[ptr] = DA._alloc_epoch
    DA._range_add(ptr, seg)
    DA._cuda_live_bytes[dev] = DA._cuda_live_bytes.get(dev, 0) + seg
    return ptr


def test_an_address_reused_after_the_release_is_never_freed_by_its_dead_owner(two_devices, monkeypatch):
    # qa B1: the old owner of X holds generation g; the device is released; the new context's driver hands X out
    # again; the old owner's free must not park nor free the NEW block, nor touch the new context's live bytes
    pool, held = two_devices
    x, g = held[1], DA.generation(1)
    DA.retire_device(1)
    assert DA.generation(1) == g + 1 and DA.generation(0) == 0
    assert _issue(pool, 1, x) == x                       # the same address, now the new context's block
    DA.free_direct(x, 1, g)                              # the old tensor dropped after the reuse
    assert not pool.blocks[x][3] and DA.holds(x)         # the new block: still allocated, not parked
    assert DA._cuda_ptr_device[x] == 1 and DA._cuda_live_bytes[1] == 4 << 20
    DA.free_device(x, 1, g)                                # the same through the interceptor seam
    assert not pool.blocks[x][3] and DA._cuda_live_bytes[1] == 4 << 20
    DA.free_direct(x, 1, DA.generation(1))               # the new owner's free works as ever: parked in its segment
    assert pool.blocks[x][3] and DA._cuda_live_bytes[1] == 4 << 20
    assert pool.take(1, 2 << 20) == x                    # and handed out again on the live context


def test_a_dead_generation_s_free_never_reaches_an_interceptor(two_devices, monkeypatch):
    from nbxtensor.memory.allocator import AllocatorInterceptor
    seen = []

    class _Seam(AllocatorInterceptor):
        def free(self, direct, ptr):
            seen.append(ptr)
            return direct(ptr)
    monkeypatch.setattr(DA, "_interceptor", _Seam())
    pool, held = two_devices
    g = DA.generation(1)
    DA.retire_device(1)
    DA.free_device(held[1], 1, g)
    assert seen == []                                    # a slab keyed by address never sees it either
    DA.free_device(held[0], 0, DA.generation(0))
    assert seen == [held[0]]


@pytest.mark.parametrize("free", ["free_direct", "free_device"])
def test_a_legacy_free_of_a_dead_pointer_never_reaches_the_driver(two_devices, free):
    # an owner that carries no generation: the retired address has no record left, and the free of an address the
    # library has no record of would go to the driver; the retired addresses are what stops it
    pool, held = two_devices
    DA.retire_device(1)
    assert held[1] not in DA._cuda_ptr_device and held[1] not in DA._cuda_ptr_size   # the dead records are dropped
    getattr(DA, free)(held[1])                           # the fixture's driver fails the test if it is asked
    assert DA._cuda_live_bytes[1] == 0 and DA._cuda_live_bytes[0] == 4 << 20


def test_an_owned_tensor_records_its_generation_and_frees_with_it(monkeypatch):
    import gc
    from nbxtensor.tensor import Tensor, DType
    gc.collect()                                         # tensors earlier tests left are freed before the patch
    freed = []
    monkeypatch.setattr(DA, "_device_generation", {1: 3})
    monkeypatch.setattr(DA, "free_device", staticmethod(lambda *a: freed.append(a)))
    mine = lambda: [f for f in freed if f[0] == 0x7000]  # noqa: E731  only this test's address is judged
    t = Tensor(0x7000, (4,), (1,), DType.float32, "cuda", owns_data=True, device_idx=1)
    v = Tensor(0x7000, (4,), (1,), DType.float32, "cuda", owns_data=False, device_idx=1, base=t)
    assert t._generation == 3
    del v
    gc.collect()
    assert mine() == []                                  # a view owns nothing
    del t
    gc.collect()
    assert mine() == [(0x7000, 1, 3)]


def test_a_tensor_alive_at_the_release_leaves_the_new_block_at_its_address_alone(two_devices):
    import gc
    from nbxtensor.tensor import Tensor, DType
    pool, held = two_devices
    x = held[1]
    t = Tensor(x, (1 << 19,), (1,), DType.float32, "cuda", owns_data=True, device_idx=1)
    DA.retire_device(1)
    assert _issue(pool, 1, x) == x
    del t
    gc.collect()
    assert not pool.blocks[x][3] and DA._cuda_ptr_device[x] == 1 and DA._cuda_live_bytes[1] == 4 << 20


def test_the_slabs_of_a_released_device_leave_the_active_list(two_devices, monkeypatch):
    # a dead slab left in the list would claim the free of a new tensor the new context put at the same address
    from nbxtensor.memory import slab as S
    monkeypatch.setattr(DA, "malloc_direct", staticmethod(lambda n, dev=None, pooled=True: (dev + 1) << 40))
    monkeypatch.setattr(S, "ACTIVE_SLABS", [])
    s0, s1 = S.SlabAllocator(1 << 16, 0), S.SlabAllocator(1 << 16, 1)
    assert (s1.device, s1.generation) == (1, 0)
    DA.retire_device(1)
    S.forget_device(1)
    assert S.ACTIVE_SLABS == [s0]
    s1.retire()                                          # its release: a dead generation's free, no driver call
    assert s1.base == 0
