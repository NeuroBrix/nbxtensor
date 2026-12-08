"""`roll_wrapper` equals `numpy.roll` and makes ONE output. Needs a CUDA device."""
from __future__ import annotations

import numpy as np
import pytest

from nbxtensor import device
from nbxtensor.tensor import Tensor
from nbxtensor.memory.allocator import DeviceAllocator as DA
from nbxtensor._impl.ops.shape_wrappers import roll_wrapper


def _has_cuda() -> bool:
    try:
        return device.available("cuda") and device.count() > 0
    except Exception:
        return False


pytestmark = pytest.mark.skipif(not _has_cuda(), reason="needs a CUDA device")


@pytest.mark.parametrize("shifts,dims", [((-8, -8), (1, 2)), ((3,), (2,)), ((5, -2), (2, 1)), ((0, 4), (1, 2))])
@pytest.mark.parametrize("strided", [False, True])
def test_roll_equals_numpy_roll(shifts, dims, strided):
    a = np.random.default_rng(1).standard_normal((2, 12, 20, 6)).astype(np.float32)
    x = Tensor.from_numpy(a).to("cuda")
    t = a
    if strided:
        x, t = x.permute(0, 2, 1, 3), np.transpose(t, (0, 2, 1, 3))
    got = roll_wrapper(x, list(shifts), list(dims)).to_numpy()
    assert np.array_equal(got, np.roll(t, shifts, dims))


def test_a_two_dim_roll_holds_one_output():
    x = Tensor.from_numpy(np.ones((1, 256, 256, 32), dtype=np.float32)).to("cuda")
    roll_wrapper(x, [-8, -8], [1, 2])
    dev = DA.get_device()
    DA._pool_flush(dev)
    base = DA._cuda_live_bytes.get(dev, 0)
    DA._cuda_peak_bytes[dev] = base
    out = roll_wrapper(x, [-8, -8], [1, 2])
    peak = DA._cuda_peak_bytes.get(dev, 0) - base
    assert peak <= out.numel() * 4 + (1 << 20), (peak, out.numel() * 4)
