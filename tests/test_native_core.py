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
    sp = pool_mod.SegmentPool(on_block=lambda *a: None)
    sp.add_free_segment(0, 0x200000, 0x200000, 0x100000)
    p1 = sp.take(0, 0x100000)
    assert p1 is not None
    added = sp.release(p1)
    assert added == 0x100000
    assert sp.free_segments(0) == [(0x200000, 0x200000)]
    assert sp.drop_segment(0, 0x200000) == 0x200000
    if native is not None:
        assert 0 in sp._native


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
