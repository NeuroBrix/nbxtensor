"""The device-memory primitives of a C-ABI runtime (`nbxtensor.memory.device_memory.AbiMemory`): each primitive calls the
runtime symbol its table names, with the runtime's own argument shapes, and returns the runtime's status code beside the
value; a primitive the table does not name is not supported. Checked against a fake runtime that records its calls -
no device.

And what the allocator owes its caller over them: a request past a bound (`set_limit`, `set_allocator_limit`) takes the
room of the free memory the pool parked before it is refused, and the pool's served counts outlive a replaced runtime. And what a
Metal machine answers about its launcher before its first card tensor."""
import ctypes
from types import SimpleNamespace

import pytest

from nbxtensor import memory
from nbxtensor.backend import capabilities, metal_backend
from nbxtensor.errors import OutOfDeviceMemory
from nbxtensor.memory import allocator as alloc_mod
from nbxtensor.memory import pool as pool_mod
from nbxtensor.memory.allocator import DeviceAllocator as DA
from nbxtensor.memory.device_memory import AbiMemory

TABLE = {"malloc": "xMalloc", "free": "xFree", "mem_get_info": "xMemGetInfo", "memset": "xMemset",
         "memcpy": "xMemcpy", "malloc_host": "xMallocHost", "free_host": "xFreeHost", "malloc_host_flags": None, "set_device": "xSetDevice",
         "get_device": "xGetDevice", "device_count": "xGetDeviceCount"}


class FakeRuntime:
    def __init__(self):
        self.calls = []

    def __getattr__(self, name):
        def call(*args):
            self.calls.append((name, args))
            if name in ("xMalloc", "xMallocHost"):
                ctypes.cast(args[0], ctypes.POINTER(ctypes.c_void_p))[0] = 0x1000 + args[1].value
            elif name == "xMemGetInfo":
                ctypes.cast(args[0], ctypes.POINTER(ctypes.c_size_t))[0] = 7
                ctypes.cast(args[1], ctypes.POINTER(ctypes.c_size_t))[0] = 9
            elif name == "xGetDevice":
                ctypes.cast(args[0], ctypes.POINTER(ctypes.c_int))[0] = 3
            elif name == "xGetDeviceCount":
                ctypes.cast(args[0], ctypes.POINTER(ctypes.c_int))[0] = 4
            return 0
        return call


def test_each_primitive_calls_its_symbol_and_returns_the_code_beside_the_value():
    rt = FakeRuntime()
    m = AbiMemory(rt, TABLE)
    assert all(m.supports(p) for p in ("malloc", "free", "mem_get_info", "memset", "memcpy", "host_alloc", "host_free",
                                       "set_device", "get_device", "device_count"))
    assert m.malloc(16) == (0, 0x1010)
    assert m.free(0x1010) == 0
    assert m.mem_get_info() == (0, 7, 9)
    assert m.memset(0x1010, 0, 16) == 0
    assert m.memcpy(1, 2, 3, 3) == 0
    assert m.host_alloc(8) == (0, 0x1008)
    assert m.host_free(0x1008) == 0
    assert m.set_device(2) == 0
    assert m.get_device() == (0, 3)
    assert m.device_count() == (0, 4)
    assert m.budget() == (0, 9)
    names = [c[0] for c in rt.calls]
    assert names == ["xMalloc", "xFree", "xMemGetInfo", "xMemset", "xMemcpy", "xMallocHost", "xFreeHost", "xSetDevice",
                     "xGetDevice", "xGetDeviceCount", "xMemGetInfo"], names
    kinds = dict(rt.calls)["xMemcpy"]
    assert [a.value for a in kinds] == [1, 2, 3, 3]


def test_a_primitive_the_table_does_not_name_is_not_supported():
    m = AbiMemory(FakeRuntime(), {k: v for k, v in TABLE.items() if k not in ("malloc_host", "free_host")})
    assert m.supports("malloc") and not m.supports("host_alloc") and not m.supports("host_free")
    with pytest.raises(KeyError):
        m.host_alloc(8)


MIB = 1 << 20
_DEV = 97                       # a device index no host has: the shared native list it names is this module's alone


class Card:
    """A card in numbers behind the allocator: 64 GiB, addresses handed out in order, every malloc and free recorded."""

    def __init__(self):
        self.next, self.live, self.freed = 0x7C00_0000_0000, {}, []

    def supports(self, name):
        return name in ("malloc", "free", "mem_get_info")

    def malloc(self, nbytes):
        ptr, self.next = self.next, self.next + int(nbytes) + 4096
        self.live[ptr] = int(nbytes)
        return 0, ptr

    def free(self, ptr):
        self.freed.append(self.live.pop(int(ptr)))
        return 0

    def mem_get_info(self, *_):
        return 0, 64 * 1024 * MIB - sum(self.live.values()), 64 * 1024 * MIB


@pytest.fixture
def card(monkeypatch):
    """The allocator on `Card`, its pool on and empty, its tables this test's alone."""
    fake = Card()
    monkeypatch.setattr(alloc_mod._rt, "device_memory", lambda: fake)
    for table in ("_limit_bytes", "_allocator_limit_bytes", "_rung_limit_bytes", "_rung_limit_door", "_pool_cap_bytes",
                  "_cuda_live_bytes", "_cuda_peak_bytes", "_cuda_ptr_size", "_cuda_ptr_device", "_cuda_ptr_epoch",
                  "_range_size"):
        monkeypatch.setattr(DA, table, {})
    monkeypatch.setattr(DA, "_range_bases", [])
    monkeypatch.setattr(DA, "_context_unattributed", set())
    monkeypatch.setattr(DA, "_POOL", pool_mod.SegmentPool())
    monkeypatch.setattr(DA, "_pool_enabled", True)
    monkeypatch.setattr(DA, "_pool_enabled_init", True)
    monkeypatch.setattr(DA, "_interceptor", None)
    for name, answer in (("_range_vmm", None), ("reclaim_idle", 0), ("clear_last_error", 0), ("get_device", _DEV),
                         ("set_device", None), ("device_synchronize", None), ("sync_direct", None),
                         ("_past_budget", None), ("_mem_get_info", (64 * 1024 * MIB, 64 * 1024 * MIB))):
        monkeypatch.setattr(DA, name, staticmethod(lambda *a, _v=answer, **k: _v))
    return fake


@pytest.mark.parametrize("bound", [memory.set_limit, memory.set_allocator_limit], ids=["set_limit", "set_allocator_limit"])
def test_a_request_past_the_bound_takes_the_room_of_the_parked_memory_before_it_is_refused(card, bound):
    """100 MiB parked and 40 live under a bound of 200: 120 MiB more fit once the parked 100 go back to the driver;
    170 more never do, and are refused with the parked memory already given back."""
    bound(200 * MIB, _DEV)
    live, parked = DA.malloc_direct(40 * MIB, _DEV), DA.malloc_direct(100 * MIB, _DEV)
    DA.free_direct(parked)
    assert card.freed == [] and DA._POOL.cached[_DEV] == 100 * MIB

    taken = DA.malloc_direct(120 * MIB, _DEV)
    assert card.freed == [100 * MIB], "the parked segment was not given back before the retry"
    assert sorted(card.live.values()) == [40 * MIB, 120 * MIB]

    DA.free_direct(taken)
    with pytest.raises(OutOfDeviceMemory):
        DA.malloc_direct(170 * MIB, _DEV)
    assert card.freed == [100 * MIB, 120 * MIB], "refused with memory still parked"
    assert card.live == {live: 40 * MIB}


@pytest.fixture
def shared_pool(monkeypatch):
    """The allocator's pool replaced by a shared-native one; the device's shared list emptied before and after."""
    pool_mod._NativePool(_DEV).clear()
    monkeypatch.setattr(DA, "_POOL", pool_mod.SegmentPool(shared_native=True))
    monkeypatch.setattr(DA, "_alloc_epoch", DA._alloc_epoch)
    yield
    pool_mod._NativePool(_DEV).clear()


def _serve(pool):
    """One exact hit and one served from a larger block."""
    pool.add_free_segment(_DEV, 0x7A00_0000_0000, 8 * MIB, 8 * MIB)
    assert pool.take(_DEV, 8 * MIB) is not None
    pool.add_free_segment(_DEV, 0x7B00_0000_0000, 9 * MIB, 9 * MIB)
    assert pool.take(_DEV, 8 * MIB) is not None


@pytest.mark.parametrize("forget", ["forget_shared_native", "forget_device", "new_allocation_epoch"])
def test_the_served_counts_outlive_what_the_pool_forgets(shared_pool, forget):
    """A count of what was served is the process's history, not the forgotten runtime's memory: kept once, never twice."""
    _serve(DA._POOL)
    before = dict(DA._POOL.counters())
    assert before["exact"] + before["fit"] == 2, before
    for _ in range(2):
        if forget == "new_allocation_epoch":
            DA.new_allocation_epoch()
        elif forget == "forget_device":
            DA._POOL.forget_device(_DEV)
        else:
            DA._POOL.forget_shared_native()
        assert dict(DA._POOL.counters()) == before
    _serve(DA._POOL)
    after = DA._POOL.counters()
    assert after["exact"] + after["fit"] == 4


@pytest.fixture
def metal(monkeypatch):
    """A Metal machine before its first card tensor: the backend answers "metal" and nothing is declared."""
    monkeypatch.setattr(capabilities._rt, "gpu_backend", lambda: "metal")
    monkeypatch.setattr(capabilities, "_DECLARED_CAPABILITIES", {})
    return SimpleNamespace(capabilities=capabilities, backend=metal_backend)


def test_loading_pointers_on_metal_is_the_selected_launcher_s_answer_from_the_first_question(metal, monkeypatch):
    asked = []

    def select():
        asked.append(1)
        metal.capabilities.declare_backend_capability("metal", loads_pointers_from_memory=True)
        return "triton_ext"
    monkeypatch.setattr(metal.backend, "selected_metal_backend", select)
    assert metal.capabilities.backend_loads_pointers_from_memory() is True
    assert metal.capabilities.backend_loads_pointers_from_memory() is True and asked == [1]


def test_a_metal_selection_refused_is_refused_by_name_not_answered_false(metal, monkeypatch):
    def refuse():
        raise metal.backend.BackendSelectionRefused("no Metal backend is installed")
    monkeypatch.setattr(metal.backend, "selected_metal_backend", refuse)
    with pytest.raises(metal.backend.BackendSelectionRefused, match="no Metal backend"):
        metal.capabilities.backend_loads_pointers_from_memory()
