"""A component whose group norms read the whole image is sliced in space EXACTLY: each group norm over the sliced axis
is a synchronisation point with whole-input statistics, and each slice is normalised with them."""
import numpy as np
import pytest

from nbxtensor._impl.ops.norm_wrappers import group_norm_apply, group_norm_statistics, native_group_norm_wrapper


def _has_device():
    try:
        from nbxtensor.memory.allocator import DeviceAllocator
        return DeviceAllocator.device_count() > 0
    except Exception:
        return False


@pytest.mark.skipif(not _has_device(), reason="no device")
@pytest.mark.parametrize("shape,group,dtype", [((1, 128, 2, 16, 16), 32, "float32"),
                                               ((1, 128, 3, 60, 106), 32, "float16")])
def test_the_library_slices_its_group_norm_as_its_whole_norm(shape, group, dtype):
    """The slices normalised with the whole input's statistics match `native_group_norm_wrapper` to its fp32 noise."""
    from nbxtensor.tensor import Tensor
    rng = np.random.default_rng(0)
    xs = (rng.standard_normal(shape) * 3 + 1).astype(dtype)
    w = rng.standard_normal(shape[1]).astype(dtype)
    b = rng.standard_normal(shape[1]).astype(dtype)
    up = lambda a: Tensor.from_numpy(np.ascontiguousarray(a)).to_device(0)
    n, c = shape[0], shape[1]
    hw = int(np.prod(shape[2:]))
    ref = native_group_norm_wrapper(up(xs), up(w), up(b), n, c, hw, group, 1e-6)[0].numpy().astype(np.float64)
    mean, rstd = group_norm_statistics(up(xs), group, 1e-6)
    H = shape[-2]
    parts = [group_norm_apply(up(xs[..., a:a + 7, :]), up(w), up(b), group, mean, rstd)[0].numpy().astype(np.float64)
             for a in range(0, H, 7)]
    got = np.concatenate(parts, axis=-2)
    tol = 1e-5 if dtype == "float32" else 2e-3
    err = float(np.abs(got - ref).max() / np.abs(ref).max())
    assert err < tol, f"relative error {err:.2e}"
