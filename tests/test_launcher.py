"""The library launcher: Triton compiles, and the dispatch layer launches through a vendor driver of its own."""
from __future__ import annotations

import numpy as np
import pytest

import nbxtensor.memory.allocator as _nbx_allocator  # the module the moved names live in (M2 cut of tensor.py)


def _cuda():
    # The module may legitimately be absent (another backend, a partial install);
    # a NAME inside it may not. Splitting the two is the whole point: an absent
    # module skips, a renamed symbol raises where the suite can see it, and the
    # guarded call stays guarded because "no device here" is a real answer.
    nbx = pytest.importorskip("nbxtensor.tensor")
    set_device = _nbx_allocator.DeviceAllocator.set_device
    try:
        set_device(0)
        return True
    except Exception:
        return False


pytestmark = pytest.mark.skipif(not _cuda(), reason="CUDA device required")


def _nbx(arr):
    from nbxtensor.tensor import Tensor
    return Tensor.from_numpy(np.ascontiguousarray(arr))


def _host(t, np_dtype):
    from nbxtensor.memory.allocator import DeviceAllocator
    buf = np.empty(t._nbytes, dtype=np.uint8)
    DeviceAllocator.memcpy(buf.ctypes.data, t.data_ptr(), t._nbytes, 2)
    return buf.view(np_dtype).reshape(t.shape)


def test_launch_is_byte_identical_to_upstream_on_a_house_kernel():
    from nbxtensor.backend.launcher import launch
    from nbxtensor.ops.fft_op import scale_kernel
    rng = np.random.default_rng(7)
    n = 3001                                              # a masked tail
    r0, i0 = rng.standard_normal(n).astype(np.float32), rng.standard_normal(n).astype(np.float32)
    a_r, a_i = _nbx(r0), _nbx(i0)
    b_r, b_i = _nbx(r0), _nbx(i0)
    grid = ((n + 1023) // 1024,)
    scale_kernel[grid](a_r, a_i, n, 0.37, BLOCK_SIZE=1024)                 # upstream launcher
    launch(scale_kernel, grid, b_r, b_i, n, 0.37, BLOCK_SIZE=1024)         # library launcher
    assert _host(a_r, np.float32).tobytes() == _host(b_r, np.float32).tobytes()
    assert _host(a_i, np.float32).tobytes() == _host(b_i, np.float32).tobytes()
    assert not np.array_equal(_host(b_r, np.float32), r0)                  # it did run
