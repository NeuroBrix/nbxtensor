"""A tensor made by the native path that outlives its device's context (`release_device_context`) or its runtime (a new
allocation epoch) gives nothing back when it dies: the new context may have handed the same address to a live tensor,
and that one keeps its block.

The Python path has its generation rule (`free_device`). The native path had none: it returned the block to the one
free list its device has for the whole process, emptied at the release but the same list, so the free of the old owner
parked the new owner's block, and the next allocation was served memory in use.

What this does if the code is wrong: the third tensor below is given the second one's address.

Card-free: the pool's bookkeeping, at addresses no runtime issued, on a device index no host has."""
from __future__ import annotations

import gc

import pytest

from nbxtensor import DType, Tensor
from nbxtensor.memory import pool as pool_mod
from nbxtensor.memory.allocator import DeviceAllocator as DA
from nbxtensor.tensor import _NATIVE

DEV, BASE, SEGMENT = 96, 0x7C00_0000_0000, 1 << 20
SHAPE, BYTES = (256, 256), 1 << 18                       # float32: a quarter of the segment


@pytest.fixture
def device(monkeypatch):
    """A device whose driver hands the same segment out to every context."""
    monkeypatch.setattr(DA, "_POOL", pool_mod.SegmentPool(shared_native=True))
    monkeypatch.setattr(DA, "_alloc_epoch", DA._alloc_epoch)
    monkeypatch.setattr(DA, "_device_generation", dict(DA._device_generation))
    monkeypatch.setattr(DA, "_interceptor", None)
    _a_new_segment()
    yield
    gc.collect()
    pool_mod._NativePool(DEV).clear()


def _a_new_segment():
    DA._POOL.add_free_segment(DEV, BASE, SEGMENT, BYTES)


def _tensor():
    t = _NATIVE.fast_empty(Tensor, SHAPE, DType.float32, f"cuda:{DEV}", DEV, 4, DA.generation(DEV))
    assert t is not None, "the native pool did not serve the request"
    return t


REPLACED = pytest.mark.parametrize("replace", [lambda: DA.retire_device(DEV), DA.new_allocation_epoch],
                                   ids=["the device given back", "the runtime replaced"])


@REPLACED
def test_the_live_tensor_at_the_same_address_keeps_its_block(device, replace, library_log, capfd):
    old = _tensor()
    replace()
    _a_new_segment()
    live = _tensor()
    assert live._data_ptr == old._data_ptr == BASE       # the same address, now the live tensor's
    free, blocks = pool_mod._NativePool(DEV).free_bytes, pool_mod._NativePool(DEV).block_count()
    library_log()
    del old
    gc.collect()
    native = pool_mod._NativePool(DEV)
    assert (native.free_bytes, native.block_count()) == (free, blocks) == (SEGMENT - BYTES, 1)
    third = _tensor()
    assert third._data_ptr != live._data_ptr, "the live tensor's block was handed out again"
    said = library_log()
    assert f"free of {BASE:#x} on device {DEV}" in said and "nothing to free" in said
    assert "refused" not in capfd.readouterr().err        # expected of an owner that outlives its context: no alarm


@REPLACED
def test_the_live_tensor_s_own_free_works_as_ever(device, replace):
    old = _tensor()
    replace()
    _a_new_segment()
    live = _tensor()
    del old, live
    gc.collect()
    assert pool_mod._NativePool(DEV).free_segments() == [(BASE, SEGMENT)]


@REPLACED
def test_the_dead_owner_s_free_calls_no_driver_and_counts_no_byte(device, replace, monkeypatch):
    old = _tensor()
    replace()
    held = dict(DA._cuda_live_bytes)
    monkeypatch.setattr(DA, "free_device", staticmethod(lambda *a, **k: pytest.fail("the free reached the allocator")))
    del old
    gc.collect()
    assert dict(DA._cuda_live_bytes) == held and pool_mod._NativePool(DEV).block_count() == 0


def test_every_handle_of_a_device_names_its_pool_of_the_day():
    """A handle taken before the pool was replaced serves the new one, never the retired."""
    before, other = pool_mod._NativePool(DEV), pool_mod._NativePool(DEV)
    before.register_segment(BASE, SEGMENT)
    before.release(BASE, SEGMENT)
    other.clear()
    assert before.block_count() == 0 and before.take(BYTES) is None
    before.register_segment(BASE, SEGMENT)
    before.release(BASE, SEGMENT)
    assert other.free_segments() == [(BASE, SEGMENT)]
    other.clear()


def test_a_pool_of_no_device_is_cleared_alone():
    alone, shared = pool_mod._NativePool(), pool_mod._NativePool(DEV)
    for pool in (alone, shared):
        pool.register_segment(BASE, SEGMENT)
        pool.release(BASE, SEGMENT)
    alone.clear()
    assert alone.block_count() == 0 and shared.block_count() == 1
    alone.register_segment(BASE, SEGMENT)
    alone.release(BASE, SEGMENT)
    assert alone.free_bytes == SEGMENT
    shared.clear()


_REENTERS = '''
import nbxtensor.tensor as nt
from nbxtensor.memory.allocator import DeviceAllocator as DA

def owner(ptr):
    t = nt._make_contig_tensor(ptr, (4,), (1,), nt.DType.float32, "cuda:0", 0, 4, 4, 16)
    t._owns_data = True
    return t

held, freed = [owner(0x2000)], []
def free(ptr, _device, _generation):
    freed.append(ptr)
    held.clear()                          # as the garbage collector may, whenever Python runs
DA.free_device = staticmethod(free)
first = owner(0x1000)
del first
print("freed", freed)
'''


def test_a_free_that_frees_another_tensor_does_not_wait_for_itself():
    """In a process of its own: the wrong code never returns (the callback's lock was held while it ran)."""
    import subprocess
    import sys
    ran = subprocess.run([sys.executable, "-c", _REENTERS], capture_output=True, text=True, timeout=60)
    assert "freed [4096, 8192]" in ran.stdout, ran.stderr
