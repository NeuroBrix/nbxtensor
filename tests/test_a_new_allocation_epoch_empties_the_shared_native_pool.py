"""A new allocation epoch (a replaced device runtime) leaves no free block of the old runtime in the process-wide native
pool. `new_allocation_epoch` replaced the Python pool, but the native free lists it shares are one per device for the
whole process (`native/src/pool.rs`, DEVICE_POOLS): the next pool reached the same lists, and the first allocation
after a reset was served an address of the dropped runtime ("the pool did not hand back the segment it was just
given", then "pointer lies in no allocation of this Metal runtime" for every later launch touching it).

Card-free: the pool's bookkeeping only, at addresses no runtime issued, on a device index no host has.

Run: python -m pytest tests/test_a_new_allocation_epoch_empties_the_shared_native_pool.py
"""

import pytest

from nbxtensor.memory import pool as pool_mod
from nbxtensor.memory.allocator import DeviceAllocator as DA

_DEV = 97                       # a device index no host has: the shared list it names is this test's alone
_OLD, _NEW = 0x7A00_0000_0000, 0x7B00_0000_0000
_MIB, _REQ = 1 << 20, 4096


@pytest.fixture
def shared_pool(monkeypatch):
    """The allocator's pool replaced by a shared-native one for the test; the device's shared list emptied after."""
    monkeypatch.setattr(DA, "_POOL", pool_mod.SegmentPool(shared_native=True))
    monkeypatch.setattr(DA, "_alloc_epoch", DA._alloc_epoch)
    yield
    pool_mod._NativePool(_DEV).clear()


def test_a_block_parked_before_the_new_epoch_is_not_served_after_it(shared_pool):
    # a 1 MiB segment of the old runtime, wholly free (best fit for a small request, so it would be served first)
    DA._POOL.add_free_segment(_DEV, _OLD, _MIB, _REQ)
    DA.new_allocation_epoch()

    # the new runtime grows by a 2 MiB segment and takes the request from it, as `malloc_direct` does
    DA._POOL.add_free_segment(_DEV, _NEW, 2 * _MIB, _REQ)
    assert DA._POOL.take(_DEV, _REQ) == _NEW, (
        "the first allocation after the new epoch was served the old runtime's block")


def test_the_new_epoch_leaves_the_shared_list_of_the_device_empty(shared_pool):
    DA._POOL.add_free_segment(_DEV, _OLD, _MIB, _REQ)
    DA.new_allocation_epoch()
    assert pool_mod._NativePool(_DEV).block_count() == 0
