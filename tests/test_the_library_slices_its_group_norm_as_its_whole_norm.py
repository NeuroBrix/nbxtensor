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


def _fp64_statistics(x, group, eps):
    """(mean, rstd) of each (sample, group) as torch computes them in fp64."""
    torch = pytest.importorskip("torch")
    t = torch.from_numpy(x).double().reshape(x.shape[0], group, -1)
    return t.mean(2).numpy(), (1 / torch.sqrt(t.var(2, unbiased=False) + eps)).numpy()


@pytest.mark.skipif(not _has_device(), reason="no device")
@pytest.mark.parametrize("dtype", ["float32", "float16"])
@pytest.mark.parametrize("axis,step", [(2, 1), (-2, 7), (-1, 33)])
def test_statistics_come_from_the_sums_of_the_slices(dtype, axis, step):
    """Slices cut along any axis after the channels, one of them empty, give the statistics of the whole input, two
    samples kept apart, and `group_norm_apply` normalises a slice with them."""
    import nbxtensor.nn.functional as F
    from nbxtensor.tensor import Tensor
    x = (np.random.default_rng(0).standard_normal((2, 64, 3, 30, 53)) * 3 + 1).astype(dtype)
    x[1] *= 2
    card = Tensor.from_numpy(x).to_device(0)
    size = x.shape[axis]
    parts = [F.group_norm_partial_sums(card.narrow(axis, a, min(step, size - a)), 32) for a in range(0, size, step)]
    parts.append(F.group_norm_partial_sums(card.narrow(axis, 0, 0), 32))
    sums, squares, counts = zip(*parts)
    assert counts[-1] == 0 and sum(counts) == x[0].size // 32
    mean, rstd = F.group_norm_from_sums(sums, squares, sum(counts), 1e-6)
    whole = F.group_norm_statistics(card, 32, 1e-6)
    for got, native, exact in zip((mean, rstd), whole, _fp64_statistics(x, 32, 1e-6)):
        assert np.abs(got.numpy() - exact).max() < 2e-6
        assert np.abs(got.numpy() - native.numpy()).max() < 4e-6
    piece = F.group_norm_apply(card.narrow(axis, 0, step), None, None, 32, mean, rstd)[0].numpy()
    expected = F.group_norm_apply(card, None, None, 32, *whole)[0].narrow(axis, 0, step).numpy()
    assert np.abs(piece - expected).max() < (1e-5 if dtype == "float32" else 1e-2)


@pytest.mark.skipif(not _has_device(), reason="no device")
def test_the_sums_of_many_slices_are_added_with_their_rounding_kept():
    """A total 2^24 and then a thousand sums of 1: fp32 adds none of them, the door gives their fp64 total."""
    import nbxtensor.nn.functional as F
    from nbxtensor.tensor import Tensor
    values = np.array([2.0 ** 24] + [1.0] * 1000, dtype=np.float32)
    up = lambda a: Tensor.from_numpy(np.asarray(a, np.float32).reshape(1, 1)).to_device(0)
    count = 2 ** 20
    plain = np.float32(0)
    for v in values:
        plain = np.float32(plain + v)
    mean, _ = F.group_norm_from_sums([up(v) for v in values], [up(2.0 ** 30)] * len(values), count, 1e-6)
    assert plain == 2.0 ** 24
    assert float(mean.numpy()[0, 0]) == np.float32(values.astype(np.float64).sum() / count)


@pytest.mark.skipif(not _has_device(), reason="no device")
def test_one_added_sum_is_taken_as_the_lists_are():
    import nbxtensor.nn.functional as F
    from nbxtensor.tensor import Tensor
    x = Tensor.from_numpy(np.random.default_rng(1).standard_normal((1, 8, 5, 9)).astype(np.float32)).to_device(0)
    s, ss, n = F.group_norm_partial_sums(x, 4)
    for one, many, whole in zip(F.group_norm_from_sums(s, ss, n, 1e-6), F.group_norm_from_sums([s], [ss], n, 1e-6),
                                F.group_norm_statistics(x, 4, 1e-6)):
        np.testing.assert_array_equal(one.numpy(), many.numpy())
        np.testing.assert_allclose(one.numpy(), whole.numpy(), rtol=1e-6)


@pytest.mark.skipif(not _has_device(), reason="no device")
def test_sums_that_make_no_statistics_are_refused_by_name():
    import nbxtensor.nn.functional as F
    from nbxtensor.tensor import Tensor
    up = lambda shape, dtype=np.float32: Tensor.from_numpy(np.ones(shape, dtype)).to_device(0)
    s = up((1, 4))
    with pytest.raises(ValueError, match="channels in 3 groups"):
        F.group_norm_partial_sums(up((1, 8, 4)), 3)
    with pytest.raises(ValueError, match="count is 0"):
        F.group_norm_from_sums(s, s, 0, 1e-6)
    with pytest.raises(ValueError, match="2 sums and 1 sums of squares"):
        F.group_norm_from_sums([s, s], [s], 4, 1e-6)
    with pytest.raises(ValueError, match=r"a sum is \(1, 2\)"):
        F.group_norm_from_sums(s, up((1, 2)), 4, 1e-6)
    with pytest.raises(TypeError, match="float16"):
        F.group_norm_from_sums(s, up((1, 4), np.float16), 4, 1e-6)
