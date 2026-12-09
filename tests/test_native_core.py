"""Card-less unit tests for _nbxtensor_native (Rust PyO3 abi3 micro-core) and SegmentPool wiring."""

from __future__ import annotations

import pytest

import nbxtensor.memory.pool as pool_mod

try:
    from nbxtensor import _nbxtensor_native as native
except Exception:
    native = None


def test_native_segment_pool_alloc_free_coalesce():
    if native is None:
        pytest.skip("_nbxtensor_native not built")
    np = native.NativeSegmentPool()
    np.register_segment(0x10000, 0x4000)
    np.release(0x10000, 0x4000)
    assert np.free_bytes == 0x4000
    assert np.block_count() == 1

    p1 = np.take(0x1000)
    p2 = np.take(0x1000)
    assert p1 == 0x10000
    assert p2 == 0x11000
    assert np.free_bytes == 0x2000

    np.release(p1, 0x1000)
    np.release(p2, 0x1000)
    assert np.block_count() == 1
    assert np.free_bytes == 0x4000
    assert np.free_segments() == [(0x10000, 0x4000)]
    assert np.drop_segment(0x10000) == 0x4000
    assert np.free_bytes == 0


def test_segment_pool_uses_native_when_available():
    sp = pool_mod.SegmentPool(on_block=lambda *a: None, shared_native=True)
    sp.add_free_segment(79, 0x200000, 0x200000, 0x100000)
    p1 = sp.take(79, 0x100000)
    assert p1 is not None
    added = sp.release(p1)
    assert added == 0x100000
    assert sp.free_segments(79) == [(0x200000, 0x200000)]
    assert sp.drop_segment(79, 0x200000) == 0x200000
    if native is not None:
        assert 79 in sp._native
    sp.forget_device(79)


def test_native_backend_probes_callable():
    if native is None:
        pytest.skip("_nbxtensor_native not built")
    assert isinstance(native.cuda_available(), bool)
    assert isinstance(native.hip_available(), bool)
    assert isinstance(native.ze_available(), bool)
    assert isinstance(native.metal_available(), bool)
    assert callable(native.cuda_launch)
    assert callable(native.hip_launch)
    assert callable(native.ze_launch)


def test_build_native_spec_supports_scratch_params_for_cuda_and_hip():
    from types import SimpleNamespace
    import nbxtensor.backend.launcher as launcher

    if native is None:
        pytest.skip("_nbxtensor_native not built")

    prep = SimpleNamespace(
        function=SimpleNamespace(value=0xDEAD),
        block=(128, 1, 1),
        shared=256,
        runtime=(("x", "*fp16"), ("n", "i32")),
        is_ptr=(True, False),
    )
    packed = ((None, 0, None), (None, 1, None))
    args = (SimpleNamespace(_data_ptr=0x1000), 64)

    for backend, want_cuda in (("cuda", True), ("hip", False)):
        drv = SimpleNamespace(backend=backend, wants_scratch_params=True, wants_extents=False)
        spec = launcher._build_native_spec(prep, packed, args, drv)
        assert spec == (want_cuda, 0xDEAD, 128, 1, 1, 256, (0, 2, 1, 1), (0, 1, -1, -1), (None, None, 0, 0))


def test_fast_arg_sig_u128_specializations():
    from types import SimpleNamespace
    from nbxtensor.dtype.nbx_dtype import DType

    if native is None:
        pytest.skip("_nbxtensor_native not built")

    t_f16_aligned = SimpleNamespace(_data_ptr=0x1000, _dtype=DType.float16)
    t_f16_unaligned = SimpleNamespace(_data_ptr=0x1004, _dtype=DType.float16)
    t_c64_aligned = SimpleNamespace(_data_ptr=0x2000, _dtype=DType.complex64)
    modes = bytes([2, 2])

    s1 = native.fast_arg_sig_u128((t_f16_aligned, 16), modes)
    s2 = native.fast_arg_sig_u128((t_f16_aligned, 32), modes)
    s3 = native.fast_arg_sig_u128((t_f16_aligned, 17), modes)
    s4 = native.fast_arg_sig_u128((t_f16_aligned, 1), modes)
    s5 = native.fast_arg_sig_u128((t_f16_unaligned, 16), modes)
    s6 = native.fast_arg_sig_u128((t_c64_aligned, 16), modes)
    assert isinstance(s1, int)
    assert s1 == s2
    assert len({s1, s3, s4, s5, s6}) == 5
    assert native.fast_arg_sig_u128((t_f16_aligned, 16), bytes([2, 0])) is None


def test_allocator_free_direct_returns_native_block_to_pool_without_driver_free(monkeypatch):
    """Regression: free_direct must recognize blocks issued by NativeSegmentPool without calling driver free."""
    from unittest.mock import patch
    from nbxtensor.memory.allocator import DeviceAllocator

    sp = pool_mod.SegmentPool(on_block=DeviceAllocator._block_reported, shared_native=True)
    sp.add_free_segment(80, 0x500000, 0x200000, 0x100000)
    p1 = sp.take(80, 0x100000)
    assert p1 is not None

    monkeypatch.setattr(DeviceAllocator, "_POOL", sp)
    monkeypatch.setattr(DeviceAllocator, "_pool_enabled", True)
    monkeypatch.setattr(DeviceAllocator, "_pool_enabled_init", True)
    with patch.object(DeviceAllocator, "_pool_parked_cap", return_value=0):
        with patch("nbxtensor.memory.allocator._rt.device_memory", side_effect=AssertionError("driver free must not run")):
            DeviceAllocator.free_direct(p1)
    assert sp.free_segments(80) == [(0x500000, 0x200000)]
    sp.forget_device(80)


def test_fast_empty_and_rust_drop_roundtrip():
    """fast_empty creates a Tensor(NativeTensorBase) whose Rust Drop returns the block to NativeSegmentPool."""
    import gc
    import nbxtensor.tensor as nt
    from nbxtensor.dtype.nbx_dtype import DType

    if native is None:
        pytest.skip("_nbxtensor_native not built")

    np = native.NativeSegmentPool(77)
    np.clear()
    np.register_segment(0x900000, 0x200000)
    np.release(0x900000, 0x200000)

    t = native.fast_empty(nt.Tensor, (256, 256), DType.float16, "cuda", 77, 2, 0)
    assert t is not None
    assert isinstance(t, nt.Tensor)
    assert t._data_ptr == 0x900000
    assert np.free_bytes == 0x200000 - 256 * 256 * 2

    t2 = native.fast_empty_like(nt.Tensor, t, 0)
    assert t2 is not None
    assert t2._data_ptr == 0x920000

    del t, t2
    gc.collect()
    assert np.free_bytes == 0x200000
    assert np.block_count() == 1
    np.clear()


def test_make_contig_tensor_works_with_native_tensor_base(monkeypatch):
    """_make_contig_tensor must use Tensor.__new__(Tensor), and nt.empty_like must work without NameError."""
    import nbxtensor.tensor as nt
    from nbxtensor.dtype.nbx_dtype import DType

    t = nt._make_contig_tensor(0x1000, (2, 3), (3, 1), DType.float16, "cuda", 0, 6, 2, 12)
    t._owns_data = False
    assert isinstance(t, nt.Tensor)
    assert t._shape == (2, 3) and t._nbytes == 12

    monkeypatch.setattr(nt.DeviceAllocator, "_pool_enabled", False)
    monkeypatch.setattr(nt, "empty", lambda shape, dtype, dev: t)
    t2 = nt.empty_like(t)
    assert t2 is t


def test_metal_buffer_registry_and_op_fast_misses():
    """metal_register_buffer/unregister and new op_*_fast hooks handle misses cleanly without driver calls."""
    import nbxtensor.tensor as nt
    from nbxtensor.dtype.nbx_dtype import DType

    if native is None:
        pytest.skip("_nbxtensor_native not built")

    native.metal_register_buffer(0xA00000, 0x10000, 0x1234)
    native.metal_unregister_buffer(0xA00000)

    t1 = nt._make_contig_tensor(0xA00000, (4, 8), (8, 1), DType.float16, "cuda", 0, 32, 2, 64)
    t1._owns_data = False
    t2 = nt._make_contig_tensor(0xA01000, (4, 8), (8, 1), DType.float16, "cuda", 0, 32, 2, 64)
    t2._owns_data = False
    t3 = nt._make_contig_tensor(0xA02000, (4, 8), (8, 1), DType.float16, "cuda", 0, 32, 2, 64)
    t3._owns_data = False

    assert native.op_sdpa_fast(nt.Tensor, t1, t2, t3, 0, 0, 0, 0) is None
    assert native.op_contig_strided_fast(nt.Tensor, t1, 0, 0) is None  # contiguous -> None

    t_non_contig = nt.Tensor(0xA00000, (8, 4), (1, 8), DType.float16, "cuda", device_idx=0)
    t_non_contig._owns_data = False
    assert native.op_contig_strided_fast(nt.Tensor, t_non_contig, 0, 0) is None

    assert native.metal_op_cat_dim0_fast(nt.Tensor, [t1, t2], 0, "cuda", 0) is None


def test_functional_empty_direct_fast_path(monkeypatch):
    """functional.empty hits native.fast_empty directly without falling through to tensor.empty."""
    import gc
    import nbxtensor.functional.creation as creation
    import nbxtensor.tensor as nt
    from nbxtensor.dtype.nbx_dtype import DType

    if native is None:
        pytest.skip("_nbxtensor_native not built")

    np = native.NativeSegmentPool(78)
    np.clear()
    np.register_segment(0xB00000, 0x200000)
    np.release(0xB00000, 0x200000)

    if not creation._FAST_INIT:
        creation._init_fast()
    monkeypatch.setattr(creation._DEV_CACHE, "idx", 78, raising=False)
    monkeypatch.setattr(creation._DA, "_interceptor", None)
    monkeypatch.setattr(creation._alloc.DeviceAllocator, "_pool_enabled", True)
    monkeypatch.setattr(creation._alloc.DeviceAllocator, "_pool_enabled_init", True)
    monkeypatch.setattr(creation._alloc, "_MALLOC_TRACE_FILE", None)
    monkeypatch.setattr(creation._alloc.DeviceAllocator._POOL, "ranges", {})
    monkeypatch.setattr(creation._nt_mod, "empty", lambda *a, **k: (_ for _ in ()).throw(AssertionError("should use fast_empty")))

    out = creation.empty((256, 256), dtype=DType.float16)
    assert isinstance(out, nt.Tensor)
    assert out._data_ptr == 0xB00000
    del out
    gc.collect()
    assert np.free_bytes == 0x200000
    np.clear()


def test_tensor_contiguous_fast_path_uses_launcher(monkeypatch):
    """Regression: Tensor.contiguous() on non-contiguous GPU tensor must not raise NameError on _launcher."""
    import nbxtensor.tensor as nt
    from nbxtensor.dtype.nbx_dtype import DType

    if native is None:
        pytest.skip("_nbxtensor_native not built")

    t = nt.Tensor(0xC00000, (8, 4), (1, 8), DType.float16, "cuda", device_idx=0)
    t._owns_data = False
    out = nt._make_contig_tensor(0xC01000, (8, 4), (4, 1), DType.float16, "cuda", 0, 32, 2, 64)
    out._owns_data = False

    monkeypatch.setattr(nt.DeviceAllocator, "_interceptor", None)
    monkeypatch.setattr(nt.DeviceAllocator, "_pool_enabled", True)
    monkeypatch.setattr(nt.DeviceAllocator, "_pool_enabled_init", True)
    monkeypatch.setattr(nt._alloc, "_MALLOC_TRACE_FILE", None)
    monkeypatch.setattr(nt.DeviceAllocator._POOL, "ranges", {})
    monkeypatch.setattr(nt._launcher, "_fast_op_stream", lambda: (0, None))
    monkeypatch.setattr(nt, "empty", lambda *a, **k: out)
    monkeypatch.setattr(nt, "_strided_copy", lambda src, dst: None)

    res = t.contiguous()
    assert res is out


def test_record_op_plan_aliased_inputs_cuda_and_metal(monkeypatch):
    """record_op_plan registers distinct input slots when inputs are aliased (e.g. matmul(a, a), sdpa(q, q, q))."""
    import nbxtensor.backend.launcher as launcher
    import nbxtensor.tensor as nt
    from nbxtensor.dtype.nbx_dtype import DType

    if native is None:
        pytest.skip("_nbxtensor_native not built")

    a = nt._make_contig_tensor(0xD00000, (4, 4), (4, 1), DType.float16, "cuda", 0, 16, 2, 32)
    a._owns_data = False
    out = nt._make_contig_tensor(0xD01000, (4, 4), (4, 1), DType.float16, "cuda", 0, 16, 2, 32)
    out._owns_data = True

    recorded = []
    monkeypatch.setattr(native, "register_op_plan", lambda *args: recorded.append(("cuda", args)))
    monkeypatch.setattr(native, "register_metal_op_plan", lambda *args: recorded.append(("metal", args)))

    def _cuda_fn():
        launcher._OP_PLAN_RECORDER.append((
            None, (1, 1, 1), (a, a, out), None,
            (True, 0xBEEF, 64, 1, 1, 0, (0, 0, 0), (0, 1, 2), (None, None, None)),
        ))
        return out

    res1 = launcher.record_op_plan(3, 0, 0, (4, 4, 4, 4, 1), [a, a], _cuda_fn)
    assert res1 is out
    assert len(recorded) == 1 and recorded[0][0] == "cuda"
    assert recorded[0][1][22] == [0, 1]
    assert recorded[0][1][23] == 2

    def _metal_fn():
        launcher._OP_PLAN_RECORDER.append((
            "metal", object(), 0xCAFE, 0,
            [a._data_ptr, a._data_ptr, a._data_ptr, out._data_ptr],
            b"\x01\x02", (1, 1, 1), (32, 1, 1),
        ))
        return out

    res2 = launcher.record_op_plan(4, 0, 0, (0, 0), [a, a, a], _metal_fn)
    assert res2 is out
    assert len(recorded) == 2 and recorded[1][0] == "metal"
    assert recorded[1][1][22] == [0, 1, 2]
    assert recorded[1][1][23] == 3

    assert native.op_rms_norm_fast(nt.Tensor, a, a, 0, 0, 0) is None
