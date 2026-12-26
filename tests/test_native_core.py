"""Card-less unit tests for _nbxtensor_native (Rust PyO3 abi3 micro-core) and SegmentPool wiring."""

from __future__ import annotations

import pytest

import nbxtensor.memory.pool as pool_mod
from nbxtensor.backend import launcher

from nbxtensor._native_loader import load_native

native = load_native()


def test_native_segment_pool_alloc_free_coalesce():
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
    assert sp.parked(79) == 0x100000
    assert sp.park(79, sp.release(p1)) == sp.parked(79) == 0x200000
    assert sp.free_segments(79) == [(0x200000, 0x200000)]
    assert sp.drop_segment(79, 0x200000) == 0x200000
    if native is not None:
        assert 79 in sp._native
    sp.forget_device(79)


def test_native_backend_probes_callable():
    assert isinstance(native.cuda_available(), bool)
    assert isinstance(native.hip_available(), bool)
    assert isinstance(native.ze_available(), bool)
    assert isinstance(native.metal_available(), bool)
    assert callable(native.cuda_launch)
    assert callable(native.hip_launch)
    assert callable(native.ze_launch)


def test_build_native_spec_supports_scratch_params_for_cuda_and_hip(monkeypatch):
    from types import SimpleNamespace
    import nbxtensor.backend.launcher as launcher

    monkeypatch.setattr(launcher, "_native_backend_ready", lambda backend: True)

    prep = SimpleNamespace(
        function=SimpleNamespace(value=0xDEAD),
        block=(128, 1, 1),
        shared=256,
        runtime=(("x", "*fp16"), ("n", "i32")),
        is_ptr=(True, False),
    )
    packed = ((None, 0, None), (None, 1, None))
    args = (SimpleNamespace(_data_ptr=0x1000), 64)

    # Non-driver objects must be rejected by the real-driver gate
    fake_drv = SimpleNamespace(backend="cuda", wants_scratch_params=True, wants_extents=False)
    assert launcher._build_native_spec(prep, packed, args, fake_drv) is None

    for cls_name, backend, want_code in (
        ("CudaDriver", "cuda", 0),
        ("HipDriver", "hip", 1),
        ("LevelZeroDriver", "xpu", 2),
    ):
        drv = type(cls_name, (), {"backend": backend, "wants_scratch_params": True, "wants_extents": False})()
        spec = launcher._build_native_spec(prep, packed, args, drv)
        assert spec == (want_code, 0xDEAD, 128, 1, 1, 256, (0, 2, 1, 1), (0, 1, -1, -1), (None, None, 0, 0))


def test_fast_arg_sig_u128_specializations():
    from types import SimpleNamespace
    from nbxtensor.dtype.nbx_dtype import DType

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

    launcher.drop_op_plans()             # a copy another test recorded for this shape would run on the made-up address
    native.metal_register_buffer(0xA00000, 0x10000, 0x1234)
    native.metal_unregister_buffer(0xA00000)

    t1 = nt._make_contig_tensor(0xA00000, (4, 8), (8, 1), DType.float16, "cuda", 0, 32, 2, 64)
    t1._owns_data = False
    t2 = nt._make_contig_tensor(0xA01000, (4, 8), (8, 1), DType.float16, "cuda", 0, 32, 2, 64)
    t2._owns_data = False
    t3 = nt._make_contig_tensor(0xA02000, (4, 8), (8, 1), DType.float16, "cuda", 0, 32, 2, 64)
    t3._owns_data = False

    assert native.op_sdpa_fast(nt.Tensor, t1, t2, t3, 0, 0, False, 0, 0) is None
    assert native.op_contig_strided_fast(nt.Tensor, t1, 0, 0) is None  # contiguous -> None

    t_non_contig = nt.Tensor(0xA00000, (8, 4), (1, 8), DType.float16, "cuda", device_idx=0)
    t_non_contig._owns_data = False
    assert native.op_contig_strided_fast(nt.Tensor, t_non_contig, 0, 0) is None

    import sys
    if sys.platform != "darwin":
        with pytest.raises(RuntimeError, match="macOS only"):
            native.metal_op_cat_dim0_fast(nt.Tensor, [t1, t2], 0, "cuda", 0)
    else:
        assert native.metal_op_cat_dim0_fast(nt.Tensor, [t1, t2], 0, "cuda", 0) is None


def test_a_recorded_copy_is_not_launched_on_the_made_up_address():
    """Run after a real copy of the same shape, as a worker of the whole suite does."""
    import numpy as np
    import nbxtensor as nt
    whole = np.arange(32, dtype=np.float16).reshape(4, 8)
    for _ in range(2):
        copy = nt.Tensor.from_numpy(whole, device=0).transpose(0, 1).contiguous()
    test_metal_buffer_registry_and_op_fast_misses()
    np.testing.assert_array_equal(copy.numpy(), whole.T)


def test_functional_empty_direct_fast_path(monkeypatch):
    """functional.empty hits native.fast_empty directly without falling through to tensor.empty."""
    import gc
    import nbxtensor.functional.creation as creation
    import nbxtensor.tensor as nt
    from nbxtensor.dtype.nbx_dtype import DType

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

    launcher.drop_op_plans()             # a copy another test recorded for this shape would run on the made-up address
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

    a = nt._make_contig_tensor(0xD00000, (4, 4), (4, 1), DType.float16, "cuda", 0, 16, 2, 32)
    a._owns_data = False
    out = nt._make_contig_tensor(0xD01000, (4, 4), (4, 1), DType.float16, "cuda", 0, 16, 2, 32)
    out._owns_data = True

    recorded = []
    monkeypatch.setattr(native, "register_op_plan", lambda *args: recorded.append(("cuda", args)))
    monkeypatch.setattr(native, "register_metal_op_plan", lambda *args: recorded.append(("metal", args)))

    def _cuda_fn():
        if launcher._OP_PLAN_RECORDER is None:
            return out
        launcher._OP_PLAN_RECORDER.append((
            None, (1, 1, 1), (a, a, out), None,
            (0, 0xBEEF, 64, 1, 1, 0, (0, 0, 0), (0, 1, 2), (None, None, None)),
        ))
        return out

    try:
        # aliased inputs record under their own alias mask (bit 0: inputs 0 and 1 share a buffer)
        res1 = launcher.record_op_plan(3, 0, 0, (4, 4, 4, 4, 1), [a, a], _cuda_fn)
        assert res1 is out
        assert len(recorded) == 1 and recorded[0][0] == "cuda"
        assert recorded[0][1][4] == [4, 4, 4, 4, 1, 1]
        assert recorded[0][1][23] == [0, 1]
        assert recorded[0][1][24] == 2
        recorded.clear()
        b = nt._make_contig_tensor(0xD02000, (4, 4), (4, 1), DType.float16, "cuda", 0, 16, 2, 32)
        b._owns_data = False

        def _cuda_fn_distinct():
            if launcher._OP_PLAN_RECORDER is None:
                return out
            launcher._OP_PLAN_RECORDER.append((
                None, (1, 1, 1), (a, b, out), None,
                (0, 0xBEEF, 64, 1, 1, 0, (0, 0, 0), (0, 1, 2), (None, None, None)),
            ))
            return out

        assert launcher.record_op_plan(3, 0, 0, (4, 4, 4, 4, 1), [a, b], _cuda_fn_distinct) is out
        assert len(recorded) == 1 and recorded[0][0] == "cuda"
        assert recorded[0][1][4] == [4, 4, 4, 4, 1, 0]
        assert recorded[0][1][23] == [0, 1]
        assert recorded[0][1][24] == 2
        recorded.clear()

        def _metal_fn():
            if launcher._OP_PLAN_RECORDER is None:
                return out
            launcher._OP_PLAN_RECORDER.append((
                "metal", object(), 0xCAFE, 0,
                [a._data_ptr, a._data_ptr, a._data_ptr, out._data_ptr],
                b"\x01\x02", (1, 1, 1), (32, 1, 1),
            ))
            return out

        res2 = launcher.record_op_plan(4, 0, 0, (0, 0), [a, a, a], _metal_fn)
        assert res2 is out
        assert len(recorded) == 1 and recorded[0][0] == "metal"
        assert recorded[0][1][4] == [0, 0, 7]                 # all three pairs share a buffer
        assert recorded[0][1][23] == [0, 1, 2]
        assert recorded[0][1][24] == 3

        assert native.op_rms_norm_fast(nt.Tensor, a, a, 0, 0, 0) is None
    finally:
        out._owns_data = False


def test_offset_view_effective_ptr_and_alignment_signature():
    """2071-1 & 2071-2: offset views use _data_ptr + _offset * _elem_size for alignment and OpKey."""
    import nbxtensor.tensor as nt
    from nbxtensor.dtype.nbx_dtype import DType

    t_aligned = nt._make_contig_tensor(0x100000, (4, 8), (8, 1), DType.float16, "cuda", 0, 32, 2, 64)
    t_aligned._owns_data = False

    # Contiguous narrow view at offset=1 (effective ptr = 0x100002 -> misaligned)
    t_off1 = nt._make_contig_tensor(0x100000, (3, 8), (8, 1), DType.float16, "cuda", 0, 24, 2, 48)
    t_off1._owns_data = False
    t_off1._offset = 1

    # Contiguous narrow view at offset=8 (effective ptr = 0x100010 -> 16-byte aligned)
    t_off8 = nt._make_contig_tensor(0x100000, (3, 8), (8, 1), DType.float16, "cuda", 0, 24, 2, 48)
    t_off8._owns_data = False
    t_off8._offset = 8

    modes = b"\x02"
    sig_aligned = native.fast_arg_sig_u128((t_aligned,), modes)
    sig_off1 = native.fast_arg_sig_u128((t_off1,), modes)
    sig_off8 = native.fast_arg_sig_u128((t_off8,), modes)
    assert sig_aligned is not None and sig_off1 is not None and sig_off8 is not None
    assert sig_aligned != sig_off1
    assert sig_aligned == sig_off8


def test_register_op_plan_validation_and_pool_safety():
    """2071-8 & 2071-9: register_op_plan validates slots/backend and NativeSegmentPool rejects bad releases."""
    import nbxtensor.tensor as nt
    from nbxtensor.dtype.nbx_dtype import DType

    # Invalid backend / out-of-range slots must raise ValueError
    with pytest.raises(ValueError):
        native.register_op_plan(
            1, 0, 0, 1, [4, 4, 1], [4, 4], [4, 1], 16, 2, 32, DType.float16, "cuda",
            9, 0x1234, 1, 1, 1, 32, 1, 1, 0, [0, 0], [0, 0], [0], 1, [], [],
        )
    with pytest.raises(ValueError):
        native.register_op_plan(
            1, 0, 0, 1, [4, 4, 1], [4, 4], [4, 1], 16, 2, 32, DType.float16, "cuda",
            0, 0x1234, 1, 1, 1, 32, 1, 1, 0, [0, 0], [0, 0], [0], 5, [], [],
        )
    with pytest.raises(ValueError):
        native.register_op_plan(
            1, 0, 0, 1, [4, 4, 1], [4, 4], [4, 1], 16, 2, 32, DType.float16, "cuda",
            0, 0x1234, 1, 1, 1, 32, 1, 1, 0, [0, 0], [0, 0], [9], 1, [], [],
        )

    # NativeSegmentPool ownership / double-free / partial drop_segment checks
    pool = native.NativeSegmentPool(79)
    pool.clear()
    pool.register_segment(0x200000, 0x2000)
    pool.release(0x200000, 0x2000)
    with pytest.raises(ValueError):
        pool.release(0x900000, 0x200)  # unknown pointer
    with pytest.raises(ValueError):
        pool.release(0x200000, 0x200)  # double-free
    ptr = pool.take(0x400)
    assert ptr == 0x200000
    assert pool.drop_segment(0x200000) == 0  # partial block cannot drop segment
    pool.release(ptr, 0x400)
    assert pool.drop_segment(0x200000) == 0x2000
    pool.clear()


def test_device_facts_fp64_metal_ignores_profile(monkeypatch):
    """2071-12: fixed-rule backends like metal never let a profile claim fp64."""
    from nbxtensor.backend import device_facts, runtime as rt

    monkeypatch.setattr(rt, "gpu_backend", lambda: "metal")
    assert device_facts.kernels_carry_fp64(profile={"kernels_carry_fp64": True}) is False


def test_wheel_hygiene_flags_binary_host_path(tmp_path):
    """2071-10: check_wheel_hygiene catches embedded host paths inside binary artifacts."""
    import subprocess
    import sys
    from pathlib import Path

    bad_so = tmp_path / "bad_ext.so"
    bad_so.write_bytes(b"\x7fELF\x00\x00/" + b"home/testuser/nbxtensor/src/lib.rs\x00")
    gate = Path(__file__).resolve().parent.parent / "tools" / "check_wheel_hygiene.py"
    proc = subprocess.run([sys.executable, str(gate), str(bad_so)], capture_output=True, text=True)
    assert proc.returncode == 1
    assert "bin_home_path" in proc.stderr


def test_ze_launch_resolves_cmd_list_and_passes_shared_arg(monkeypatch):
    """2075-1, 2075-3, 2075-4: Level Zero native launch resolves non-null cmd_list and binds shared local memory."""
    from types import SimpleNamespace
    import nbxtensor.backend.launcher as launcher
    import nbxtensor.backend.level_zero as lz

    # Null command list must be refused loudly by native.ze_launch
    with pytest.raises(ValueError, match="null"):
        native.ze_launch(0, 0x1234, 1, 1, 1, 32, 1, 1, 0, (1,), (-1,), (0,), ())

    # _ze_cmd_list(0) resolves the runtime's default immediate command list
    fake_rt = SimpleNamespace(command_list=lambda s=0: SimpleNamespace(value=0xABCDEF))
    monkeypatch.setattr(lz, "runtime", lambda: fake_rt)
    assert launcher._ze_cmd_list(0) == 0xABCDEF
    assert launcher._ze_cmd_list(0x4242) == 0x4242

    # Fast-cache hit on LevelZeroDriver forwards resolved cmd_list and shared=2048 to ze_launch
    calls = []
    monkeypatch.setattr(native, "ze_launch", lambda *a: calls.append(a))
    monkeypatch.setattr(launcher, "_stream", lambda: 0)
    monkeypatch.setattr(launcher, "_BUILD", None)
    monkeypatch.setattr(launcher, "_RECORDER", None)
    monkeypatch.setattr(launcher, "_OP_PLAN_RECORDER", None)
    monkeypatch.setattr(launcher._profile, "SESSION", None)
    monkeypatch.setattr(launcher._rt, "_cached_device_idx", lambda: 0)
    monkeypatch.setattr(launcher, "_fast_arg_sig", lambda args, ptable: ("xpu_sig",))
    monkeypatch.setattr(launcher, "_param_table", lambda k: (("x", False, None, None, False, False, None),))

    kernel = SimpleNamespace(__name__="ze_k", _nbx_param_modes=b"\x01")
    spec = (2, 0xCAFE, 64, 1, 1, 2048, (0,), (0,), (None,))
    # the seam checks the grid against the driver's dispatch widths on this path too, with the prepared kernel's block
    from nbxtensor.backend.level_zero_driver import LevelZeroDriver
    monkeypatch.setattr(launcher, "active_driver", lambda: LevelZeroDriver)
    prep = SimpleNamespace(block=(64, 1, 1))
    monkeypatch.setattr(launcher, "_fast_cache", lambda k: {(0, 1, (), 1): (prep, (), spec, ("x",))})

    launcher.launch(kernel, (4, 1, 1), SimpleNamespace(_data_ptr=0x1000))
    assert len(calls) == 1
    cmd_list, fn_h, gx, gy, gz, bx, by, bz, shared, tags, srcs, cvals, args = calls[0]
    assert cmd_list == 0xABCDEF
    assert fn_h == 0xCAFE
    assert (gx, gy, gz, bx, by, bz, shared) == (4, 1, 1, 64, 1, 1, 2048)


def test_record_op_plan_metal_scratch_and_planless(monkeypatch):
    """A Metal call whose extra pointers are buffers it allocated and freed itself registers them as scratch; a call
    that launches twice is remembered as planless at its second miss and then runs plainly."""
    import nbxtensor.backend.launcher as launcher
    import nbxtensor.tensor as nt
    from nbxtensor.dtype.nbx_dtype import DType

    a = nt._make_contig_tensor(0xE00000, (4, 4), (4, 1), DType.float16, "cuda", 0, 16, 2, 32)
    a._owns_data = False
    out = nt._make_contig_tensor(0xE01000, (4, 4), (4, 1), DType.float16, "cuda", 0, 16, 2, 32)
    out._owns_data = True
    recorded = []
    monkeypatch.setattr(native, "register_metal_op_plan", lambda *args: recorded.append(args))
    launcher._OP_NO_PLAN.clear()
    launcher._OP_NO_PLAN_TRIES.clear()

    scratch = 0xE02000

    def _fn():
        from nbxtensor.memory.allocator import DeviceAllocator as DA
        DA._interceptor.allocated[scratch] = 1024
        DA._interceptor.freed.add(scratch)
        launcher._OP_PLAN_RECORDER.append((
            "metal", object(), 0xCAFE, 0,
            [a._data_ptr, out._data_ptr, scratch], b"\x01", (1, 1, 1), (32, 1, 1),
        ))
        return out

    assert launcher.record_op_plan(4, 0, 0, (1, 2), [a], _fn) is out
    assert len(recorded) == 1
    assert recorded[0][25] == [2] and recorded[0][26] == [1024]

    def _two():
        launcher._OP_PLAN_RECORDER.append(("metal", object(), 1, 0, [a._data_ptr, out._data_ptr], b"", (1, 1, 1), (1, 1, 1)))
        launcher._OP_PLAN_RECORDER.append(("metal", object(), 2, 0, [a._data_ptr, out._data_ptr], b"", (1, 1, 1), (1, 1, 1)))
        return out

    key = (4, 0, 0, (9, 9))
    launcher.record_op_plan(4, 0, 0, (9, 9), [a], _two)
    assert key not in launcher._OP_NO_PLAN
    launcher.record_op_plan(4, 0, 0, (9, 9), [a], _two)
    assert key in launcher._OP_NO_PLAN


# --- the safety rules of a recorded plan (3114) -------------------------------------------------------------------------

def _metal_fixture(monkeypatch):
    import nbxtensor.backend.launcher as launcher
    import nbxtensor.tensor as nt
    from nbxtensor.dtype.nbx_dtype import DType

    a = nt._make_contig_tensor(0xF00000, (4, 4), (4, 1), DType.float16, "cuda", 0, 16, 2, 32)
    a._owns_data = False
    out = nt._make_contig_tensor(0xF01000, (4, 4), (4, 1), DType.float16, "cuda", 0, 16, 2, 32)
    out._owns_data = True
    recorded = []
    monkeypatch.setattr(native, "register_metal_op_plan", lambda *args: recorded.append(args))
    launcher._OP_NO_PLAN.clear()
    launcher._OP_NO_PLAN_TRIES.clear()
    launcher._OP_PLAN_KEEPALIVE.clear()
    return launcher, a, out, recorded


def _record_with(launcher, a, out, extra_ptrs, *, allocated=(), freed=(), written=(), key=(7, 7)):
    """One recorded Metal launch whose pointer list is [a, out, *extra_ptrs], with the allocator events given."""
    from nbxtensor.memory.allocator import DeviceAllocator as DA

    def _fn():
        for p, n in allocated:
            DA._interceptor.allocated[p] = n
        DA._interceptor.freed.update(freed)
        DA._interceptor.written.update(written)
        launcher._OP_PLAN_RECORDER.append((
            "metal", object(), 0xCAFE, 0, [a._data_ptr, out._data_ptr, *extra_ptrs], b"\x01", (1, 1, 1), (32, 1, 1),
        ))
        return out

    return launcher.record_op_plan(4, 0, 0, key, [a], _fn)


def test_a_buffer_the_call_hands_out_is_not_scratch(monkeypatch):
    launcher, a, out, recorded = _metal_fixture(monkeypatch)
    _record_with(launcher, a, out, [0xF02000], allocated=[(0xF02000, 1024)], freed=[])
    assert recorded == []


def test_a_buffer_filled_inside_the_call_is_not_scratch(monkeypatch):
    launcher, a, out, recorded = _metal_fixture(monkeypatch)
    _record_with(launcher, a, out, [0xF02000], allocated=[(0xF02000, 1024)], freed=[0xF02000], written=[0xF02000])
    assert recorded == []


def test_one_scratch_buffer_in_two_slots_is_refused(monkeypatch):
    launcher, a, out, recorded = _metal_fixture(monkeypatch)
    _record_with(launcher, a, out, [0xF02000, 0xF02000], allocated=[(0xF02000, 1024)], freed=[0xF02000])
    assert recorded == []


def test_two_distinct_scratch_buffers_are_both_registered(monkeypatch):
    launcher, a, out, recorded = _metal_fixture(monkeypatch)
    _record_with(launcher, a, out, [0xF02000, 0xF03000],
                 allocated=[(0xF02000, 1024), (0xF03000, 2048)], freed=[0xF02000, 0xF03000])
    assert len(recorded) == 1
    assert recorded[0][25] == [2, 3] and recorded[0][26] == [1024, 2048]


def test_a_cached_bias_is_kept_alive_and_released_on_reset(monkeypatch):
    import nbxtensor.tensor as nt
    from nbxtensor._impl.ops import elementwise_wrappers as ew
    from nbxtensor.dtype.nbx_dtype import DType

    launcher, a, out, recorded = _metal_fixture(monkeypatch)
    bias = nt._make_contig_tensor(0xF04000, (4, 4), (4, 1), DType.float16, "cuda", 0, 16, 2, 32)
    bias._owns_data = False
    monkeypatch.setitem(ew._zero_bias_cache, (0, 4, 4, DType.float16), bias)
    _record_with(launcher, a, out, [0xF04000])
    assert len(recorded) == 1
    assert any(t is bias for t in launcher._OP_PLAN_KEEPALIVE)
    launcher.reset_caches()
    assert launcher._OP_PLAN_KEEPALIVE == []


def test_a_planless_call_skips_the_recording(monkeypatch):
    launcher, a, out, recorded = _metal_fixture(monkeypatch)
    seen = []

    def _fn():
        seen.append(launcher._OP_PLAN_RECORDER)
        return out

    launcher._OP_NO_PLAN.add((4, 0, 0, (5, 5)))
    assert launcher.record_op_plan(4, 0, 0, (5, 5), [a], _fn) is out
    assert seen == [None] and recorded == []


def test_aliased_and_distinct_inputs_record_their_own_plans(monkeypatch):
    import nbxtensor.tensor as nt
    from nbxtensor.dtype.nbx_dtype import DType

    launcher, a, out, recorded = _metal_fixture(monkeypatch)
    b = nt._make_contig_tensor(0xF05000, (4, 4), (4, 1), DType.float16, "cuda", 0, 16, 2, 32)
    b._owns_data = False

    def _fn(*ins):
        def run():
            if launcher._OP_PLAN_RECORDER is not None:
                launcher._OP_PLAN_RECORDER.append(
                    ("metal", object(), 1, 0, [i._data_ptr for i in ins] + [out._data_ptr], b"", (1, 1, 1), (1, 1, 1)))
            return out
        return run

    launcher.record_op_plan(3, 0, 0, (1,), [a, a], _fn(a, a))
    launcher.record_op_plan(3, 0, 0, (1,), [a, b], _fn(a, b))
    assert [r[4] for r in recorded] == [[1, 1], [1, 0]]
    assert recorded[0][23] == [0, 1] and recorded[1][23] == [0, 1]


def test_the_alias_mask_matches_the_native_one():
    import nbxtensor.backend.launcher as launcher
    assert launcher._input_alias_mask([5]) == 0
    assert launcher._input_alias_mask([5, 6]) == 0 and launcher._input_alias_mask([5, 5]) == 1
    # pairs in order (0,1) (0,2) (1,2): q,k,k shares only (1,2)
    assert launcher._input_alias_mask([1, 2, 2]) == 4
    assert launcher._input_alias_mask([1, 1, 1]) == 7
    assert launcher._input_alias_mask([1, 2, 1]) == 2


def test_register_op_plan_scratch_validation_and_keepalive():
    """The non-Metal registration refuses a bad scratch description by name."""
    import nbxtensor.tensor as nt
    from nbxtensor.dtype.nbx_dtype import DType

    def reg(scratch_slots, scratch_bytes):
        native.register_op_plan(
            1, 0, 0, 1, [4, 4, 1], [4, 4], [4, 1], 16, 2, 32, DType.float16, "cuda",
            0, 0x1234, 1, 1, 1, 32, 1, 1, 0, [0, 0, 0, 0], [0, 0, 0, 0], [0], 1, scratch_slots, scratch_bytes,
        )

    reg([2, 3], [64, 128])                      # fine
    for slots, nbytes in (([2], [64, 128]), ([9], [64]), ([2], [0]), ([1], [64]), ([0], [64]), ([2, 2], [64, 64])):
        with pytest.raises(ValueError):
            reg(slots, nbytes)


def _cuda_fixture(monkeypatch):
    from types import SimpleNamespace
    import nbxtensor.backend.launcher as launcher

    class _T(launcher._NATIVE.NativeTensorBase):
        def __init__(self, ptr, owns=True):
            self._data_ptr = ptr
            self._offset = 0
            self._elem_size = 4
            self._owns_data = owns
            self._base = None
            self._shape = (1, 4)
            self._strides = (4, 1)
            self._numel = 4
            self._nbytes = 16
            self._dtype = 0
            self._device = "cuda:0"

    calls = []
    monkeypatch.setattr(launcher._NATIVE, "register_op_plan", lambda *a: calls.append(a))
    launcher._OP_NO_PLAN.clear()
    launcher._OP_NO_PLAN_TRIES.clear()
    launcher._OP_PLAN_KEEPALIVE.clear()
    return launcher, _T, SimpleNamespace, calls


def _cuda_record(launcher, SimpleNamespace, t_in, t_out, extras, key, events=None):
    """One recorded CUDA launch over [t_in, t_out, *extras]; `events(DA._interceptor)` plays the allocator's side."""
    from nbxtensor.memory.allocator import DeviceAllocator as DA

    def _fn():
        if events is not None:
            events(DA._interceptor)
        n = 2 + len(extras)
        spec = (1, 42, 32, 1, 1, 0, [0] * n, list(range(n)), [None] * n)
        launcher._OP_PLAN_RECORDER.append((SimpleNamespace(), (1, 1, 1), [t_in, t_out, *extras], (), spec))
        return t_out

    return launcher.record_op_plan(1, 0, 0, key, [t_in], _fn)


def test_a_non_metal_plan_carries_its_scratch_and_refuses_what_escapes(monkeypatch):
    launcher, T, NS, calls = _cuda_fixture(monkeypatch)
    t_in, t_out = T(0x1000), T(0x2000)

    def ev(buffers, freed, written=()):
        def play(w):
            for p, n in buffers:
                w.allocated[p] = n
            w.freed.update(freed)
            w.written.update(written)
        return play

    # a buffer allocated and freed inside the call: registered as scratch
    _cuda_record(launcher, NS, t_in, t_out, [T(0x3000)], (1,), ev([(0x3000, 256)], [0x3000]))
    assert len(calls) == 1 and calls[0][-2] == [2] and calls[0][-1] == [256]
    calls.clear()
    # one that escapes (never freed), one that is filled: refused
    _cuda_record(launcher, NS, t_in, t_out, [T(0x3000)], (2,), ev([(0x3000, 256)], []))
    _cuda_record(launcher, NS, t_in, t_out, [T(0x3000)], (3,), ev([(0x3000, 256)], [0x3000], [0x3000]))
    # the same buffer in two slots: refused
    tt = T(0x3000)
    _cuda_record(launcher, NS, t_in, t_out, [tt, tt], (4,), ev([(0x3000, 256)], [0x3000]))
    assert calls == []


def test_a_non_metal_plan_keeps_a_cached_bias_alive(monkeypatch):
    from nbxtensor._impl.ops import elementwise_wrappers as ew

    launcher, T, NS, calls = _cuda_fixture(monkeypatch)
    t_in, t_out, bias = T(0x1000), T(0x2000), T(0x4000)
    monkeypatch.setitem(ew._causal_bias_cache, (0, 4, 4, 0), bias)
    _cuda_record(launcher, NS, t_in, t_out, [bias], (9,))
    assert len(calls) == 1 and calls[0][-2] == []
    assert any(t is bias for t in launcher._OP_PLAN_KEEPALIVE)
    launcher.reset_caches()
    assert launcher._OP_PLAN_KEEPALIVE == []


def test_a_non_metal_scratch_buffer_counts_as_freed_once_the_launch_lets_go(monkeypatch):
    """The captured launch holds its tensors; a scratch buffer is freed only when the recorder drops that last reference,
    so the plan must be registered with it as scratch only if the recorder lets the launch go before it classes the pointers."""
    launcher, T, NS, calls = _cuda_fixture(monkeypatch)
    from nbxtensor.memory.allocator import DeviceAllocator as DA

    class _Scratch(T):
        def __del__(self):
            DA._interceptor.free(lambda ptr: None, self._data_ptr)

    t_in, t_out = T(0x1000), T(0x2000)

    def _fn():
        s = _Scratch(0x3000)
        DA._interceptor.allocated[0x3000] = 256
        spec = (1, 42, 32, 1, 1, 0, [0, 0, 0], [0, 1, 2], [None, None, None])
        launcher._OP_PLAN_RECORDER.append((NS(), (1, 1, 1), [t_in, t_out, s], (), spec))
        return t_out

    launcher.record_op_plan(1, 0, 0, (11,), [t_in], _fn)
    assert len(calls) == 1 and calls[0][-2] == [2] and calls[0][-1] == [256]


def test_a_non_metal_call_with_an_unplannable_pointer_is_remembered_as_planless(monkeypatch):
    launcher, T, NS, calls = _cuda_fixture(monkeypatch)
    t_in, t_out, stray = T(0x1000), T(0x2000), T(0x5000)
    key = (1, 0, 0, (12,))
    for expected in (False, True):
        _cuda_record(launcher, NS, t_in, t_out, [stray], (12,))
        assert (key in launcher._OP_NO_PLAN) is expected
    assert calls == []


def test_drop_op_plans_clears_the_plans_their_kept_buffers_and_the_planless_memo():
    import nbxtensor.backend.launcher as launcher
    launcher._OP_PLAN_KEEPALIVE.append(object())
    launcher._OP_NO_PLAN.add((1, 0, 0, ()))
    launcher._OP_NO_PLAN_TRIES[(1, 0, 0, ())] = 1
    launcher.drop_op_plans()
    assert launcher._OP_PLAN_KEEPALIVE == [] and not launcher._OP_NO_PLAN and not launcher._OP_NO_PLAN_TRIES
