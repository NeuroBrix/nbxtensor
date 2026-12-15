"""Scoped memory inspection hooks (`without_pool`, `shadowed_card`, `allocation_bytes`) restore allocator state."""
import nbxtensor.tensor as _nt
import pytest


def test_without_pool_disables_pooling_and_restores_on_exit():
    import nbxtensor.inspect as inspect
    from nbxtensor.memory.allocator import DeviceAllocator as DA

    orig_enabled = getattr(DA, "_pool_enabled", None)
    orig_init = getattr(DA, "_pool_enabled_init", False)
    try:
        DA._pool_enabled = True
        DA._pool_enabled_init = True
        with inspect.without_pool():
            assert DA._pool_enabled is False
            assert DA._pool_enabled_init is True
        assert DA._pool_enabled is True
        with pytest.raises(RuntimeError):
            with inspect.without_pool():
                assert DA._pool_enabled is False
                raise RuntimeError("boom")
        assert DA._pool_enabled is True
    finally:
        DA._pool_enabled = orig_enabled
        DA._pool_enabled_init = orig_init


@pytest.mark.cardless
def test_shadowed_card_scopes_counters_and_vmm_and_restores():
    import nbxtensor.backend.runtime as _rt
    import nbxtensor.inspect as inspect
    import nbxtensor.memory as mem
    from nbxtensor.memory.allocator import DeviceAllocator as DA

    orig_dm = _rt.device_memory
    orig_vars = {k: (type(v), v) for k, v in vars(DA).items()}

    MB = 1 << 20
    with inspect.shadowed_card(live_bytes={2: 3 << 30}, cached_bytes={2: 1 << 30}):
        assert mem.bytes_in_use(2) == 3 << 30
        assert mem.pool_cached_bytes(2) == 1 << 30

    with inspect.shadowed_card(device=0, vmm_chunk_bytes=2 * MB) as dev:
        assert dev == 0
        assert _rt.device_memory is not orig_dm
        before = mem.bytes_in_use(0)
        ptr = DA.malloc_direct(64 * MB, 0)
        assert mem.bytes_in_use(0) == before + 64 * MB
        DA.free_direct(ptr)
        mem.release_cached()
        assert mem.bytes_in_use(0) == before + 64 * MB
        mem.return_to_driver(0)
        assert mem.bytes_in_use(0) == before

    assert _rt.device_memory is orig_dm
    after_vars = {k: (type(v), v) for k, v in vars(DA).items()}
    assert after_vars == orig_vars


def test_allocation_bytes_accepts_documented_types_and_rejects_raw_int(native_paths_stepped_aside):
    """The span `allocation_bytes` reads is the allocator's RECORD of a Python-path allocation, so the native fast
    paths step aside: a native take from the process-wide free list an earlier test filled is not this cell's."""
    import nbxtensor.inspect as inspect
    from nbxtensor._impl.shadow import shadow_range
    from nbxtensor.memory.allocator import DeviceAllocator as DA
    from nbxtensor.memory.host_pin import HostPin
    from nbxtensor.tensor import Tensor

    with pytest.raises(TypeError, match="raw int"):
        inspect.allocation_bytes(0x1000)
    with pytest.raises(TypeError, match="raw int"):
        inspect.allocation_bytes(True)
    with pytest.raises(TypeError, match="Tensor or HostPin"):
        inspect.allocation_bytes("not-a-tensor")

    pin = HostPin("pinned", "cuda", 0x2000, 4096)
    assert inspect.allocation_bytes(pin) == 4096

    with inspect.shadowed_card(device=0, vmm_chunk_bytes=2 << 20):
        ptr = DA.malloc_direct(4096, 0, pooled=False)
        assert shadow_range(ptr) == (ptr, 4096)
        from nbxtensor.dtype import DType

        t = _nt.empty((1024,), DType.float32, device=0)
        assert inspect.allocation_bytes(t) == 4096
        t_ptr = t.data_ptr()
        DA._cuda_ptr_size.pop(t_ptr, None)
        assert inspect.allocation_bytes(t) == shadow_range(t_ptr)[1]
