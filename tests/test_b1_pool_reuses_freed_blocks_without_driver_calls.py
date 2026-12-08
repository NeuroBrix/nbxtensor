"""DeviceAllocator pool initialization and exact-size reuse: freed blocks return to the pool and reuse hits 0 driver calls."""
from nbxtensor.memory.allocator import DeviceAllocator


def test_maybe_init_pool_enables_pool_flag():
    DeviceAllocator._maybe_init_pool()
    assert DeviceAllocator._pool_enabled_init is True
    assert DeviceAllocator._pool_enabled is True
    assert DeviceAllocator._POOL is not None


def test_segment_pool_reuses_freed_exact_block_with_zero_misses():
    from nbxtensor.memory.pool import SegmentPool

    pool = SegmentPool()
    nbytes = 2 * 1024 * 1024
    pool.add_free_segment(0, 0x10000000, nbytes, nbytes)
    p1 = pool.take(0, nbytes)
    assert p1 == 0x10000000
    pool.release(p1)
    misses_before = pool.stats["miss"]
    p2 = pool.take(0, nbytes)
    assert p2 == 0x10000000
    assert pool.stats["miss"] == misses_before
