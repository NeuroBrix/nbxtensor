"""Unit test for `native_group_norm_wrapper` on a device."""
from __future__ import annotations

import numpy as np
import pytest

from nbxtensor import device
from nbxtensor.ops.norm_wrappers import native_group_norm_wrapper
from nbxtensor.tensor import Tensor


def _has_gpu() -> bool:
    try:
        return device.count() > 0
    except Exception:
        return False


@pytest.mark.skipif(not _has_gpu(), reason="needs a GPU device")
def test_native_group_norm_wrapper_returns_output_mean_rstd() -> None:
    rng = np.random.default_rng(0)
    x = Tensor.from_numpy(rng.standard_normal((2, 4, 3, 3)).astype(np.float32)).to(device.default())
    w = Tensor.from_numpy(np.ones(4, dtype=np.float32)).to(device.default())
    b = Tensor.from_numpy(np.zeros(4, dtype=np.float32)).to(device.default())
    out, mean, rstd = native_group_norm_wrapper(x, w, b, 2, 4, 9, 2, 1e-5)
    assert tuple(out.shape) == (2, 4, 3, 3)
    assert tuple(mean.shape) == (2, 2)
    assert tuple(rstd.shape) == (2, 2)
