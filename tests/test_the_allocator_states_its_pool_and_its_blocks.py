"""`DeviceAllocator.pool_cached_bytes`, `pool_enabled`, `pool_stats`, `blocks_in_use`: the allocator's figures an
application reads (a memory line, a forensic dump, a certifier's per-key state) without reaching its private tables.
Until 2026-11-12 the library read `_cuda_live_bytes`, `_POOL.cached`, `_POOL.free`, `_cuda_ptr_size` and `_pool_enabled`
itself, in a dozen places.

What this test would do if the code were wrong: a block a tensor holds missing from `blocks_in_use` or listed at a
size other than its own, a freed block still listed as in use, the parked bytes not following the free, the counters
handed out as the live dict a caller could corrupt, the switch read before the allocator read it - RED."""
import pytest

from nbxtensor.memory.allocator import DeviceAllocator as DA


def _accelerator():
    if DA.device_count() == 0:          # only a machine without an accelerator skips; any other error fails
        pytest.skip("no accelerator on this machine")


def test_a_held_block_is_listed_at_its_size_and_a_freed_one_is_parked_not_listed():
    _accelerator()
    dev = DA.get_device()
    nbytes = 3 << 20
    ptr = DA.alloc_device(nbytes)
    try:
        held = DA.blocks_in_use(dev)
        assert held.get(ptr, 0) >= nbytes and ptr in DA.blocks_in_use()
        assert ptr not in DA.blocks_in_use(dev + 1)
        parked_before = DA.pool_cached_bytes(dev)
    finally:
        DA.free_device(ptr)
    assert ptr not in DA.blocks_in_use(dev)
    if DA.pool_enabled():
        assert DA.pool_cached_bytes(dev) >= parked_before + nbytes
        assert DA.pool_cached_bytes() >= DA.pool_cached_bytes(dev)
    else:
        assert DA.pool_cached_bytes(dev) == parked_before


def test_the_counters_are_a_copy_and_the_switch_is_the_allocator_s_own():
    _accelerator()
    st = DA.pool_stats()
    assert {"exact", "fit", "miss", "flushes", "evictions"} <= set(st)
    st["flushes"] = -1
    assert DA.pool_stats()["flushes"] != -1
    assert DA.pool_enabled() is DA._pool_enabled and isinstance(DA.pool_enabled(), bool)


@pytest.fixture
def native_pool():
    """A pool over the native free lists as the allocator's own, on a device number no card has."""
    from nbxtensor.memory.pool import SegmentPool
    table = {}
    pool = SegmentPool(shared_native=True, on_block=lambda p, n, d: table.pop(p, None) if n is None else table.update({p: n}))
    yield pool, table
    pool.forget_shared_native()


def test_a_native_pool_counts_its_free_blocks_and_reports_a_freed_one(native_pool):
    """Its free blocks are in no Python index: read there, the pool answered 0 free blocks whatever it held, a refused
    allocation said "(0 blocks)" and a replay was measured without its cached memory given back first."""
    pool, table = native_pool
    dev, base, mib = 63, 1 << 40, 1 << 20
    assert not pool.parks(dev) and pool.free_block_count(dev) == 0
    pool.add_free_segment(dev, base, 64 * mib, 64 * mib)
    assert pool.parks(dev) and pool.free_block_count(dev) == 1 and not pool.parks(dev + 1)
    a = pool.take(dev, 64 * mib)
    table[a] = 64 * mib                                  # as the allocator records it
    assert not pool.parks(dev) and pool.free_block_count(dev) == 0
    pool.release(a)
    assert a not in table and pool.parks(dev)


def test_a_range_and_a_python_free_block_are_memory_to_give_back():
    from nbxtensor.memory.pool import SegmentPool
    pool = SegmentPool()
    assert not pool.parks(0)
    pool.add_free_segment(0, 1 << 40, 4 << 20, 4 << 20)
    assert pool.parks(0) and pool.free_block_count(0) == 1
    pool.ranges[1] = [object()]
    assert pool.parks(1) and pool.free_block_count(1) == 0


def test_a_refused_allocation_says_how_many_blocks_its_native_pool_parks(native_pool, monkeypatch):
    """The refusal's text and its `pool_blocks` count the native pool's free blocks: read in the Python index, 48 MB
    parked in two blocks were announced as "(0 blocks)"."""
    from types import SimpleNamespace
    pool, _table = native_pool
    dev, base, mib = 63, 1 << 40, 1 << 20
    pool.add_free_segment(dev, base, 32 * mib, 32 * mib)
    pool.add_free_segment(dev, base + 64 * mib, 16 * mib, 16 * mib)
    monkeypatch.setattr(DA, "_POOL", pool)
    monkeypatch.setattr(DA, "clear_last_error", staticmethod(lambda: None))
    err = DA._oom(dev, 1 << 30, 2, SimpleNamespace(mem_get_info=lambda: (0, 100 * mib, 1 << 34)))
    assert "pool_cached=48MB (2 blocks)" in str(err) and err.pool_blocks == 2
