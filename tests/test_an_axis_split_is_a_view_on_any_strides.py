"""`Tensor.unflatten` splits one dim as a VIEW on any strides, and a sliced stretch's `take_slice` therefore copies its
SLICE of a strided input, never the whole input. HAT-S at 2048 px on 16 GB (2026-10-22): the stretch read q, k, v as
views of the 6 912 MB qkv, and the `reshape` the slicing did made each whole input contiguous first - 3 x 2 304 MB beside
the qkv on every pass, unpriced. Values are compared with numpy's own split of the same array; needs a device.

Injection (seen red, then restored green, 2026-10-22): `take_slice` back to `x.reshape(...)` -> the peak cell red."""
from __future__ import annotations

import numpy as np
import pytest

from nbxtensor.backend.runtime import gpu_backend
from nbxtensor.memory.allocator import DeviceAllocator as DA
from nbxtensor.tensor import Tensor
from nbxtensor._impl.ops.axis_slices import take_slice

pytestmark = pytest.mark.skipif(gpu_backend() is None, reason="no device")


def test_unflatten_is_a_view_equal_to_numpys_split():
    a = np.arange(4 * 6 * 24 * 8, dtype=np.float32).reshape(4, 6 * 24, 8)
    x = Tensor.from_numpy(a, device=0).transpose(1, 2)           # (4, 8, 144), non-contiguous
    u = x.unflatten(2, (6, 24))
    ref = a.transpose(0, 2, 1).reshape(4, 8, 6, 24)
    assert tuple(u.shape) == ref.shape
    assert u.data_ptr() == x.data_ptr()                          # no copy
    assert np.array_equal(u.contiguous().numpy(), ref)


def test_a_slice_of_a_strided_input_copies_the_slice_only():
    a = np.random.default_rng(0).standard_normal((64, 512, 96)).astype(np.float32)
    x = Tensor.from_numpy(a, device=0).transpose(1, 2)           # (64, 96, 512): the token axis 2, strided
    total, inner, start, length = 512, 1, 128, 64
    take_slice(x, 2, total, inner, start, length)                # warm
    dev = DA.get_device()
    DA._pool_flush(dev)
    base = DA._cuda_live_bytes.get(dev, 0)
    DA._cuda_peak_bytes[dev] = base
    got = take_slice(x, 2, total, inner, start, length)
    peak = DA._cuda_peak_bytes.get(dev, 0) - base
    slice_bytes = 64 * 96 * 64 * 4
    assert np.array_equal(got.numpy(), a.transpose(0, 2, 1)[:, :, start:start + length])
    assert peak <= 2 * slice_bytes, (peak, slice_bytes, 64 * 96 * 512 * 4)
