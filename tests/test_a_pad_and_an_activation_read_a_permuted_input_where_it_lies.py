"""The replication pad and the element-wise activations read a permuted input where it lies, with one allocation -
the result. mochi-1-preview's VAE at the 8 GB rung (2026-10-28): its silu copied a 3 GB permute output contiguous
first, and its replication pad held that copy plus one output-sized tensor per padded axis (narrow + expand + cat),
none priced by the plan.

What this test would do if the code were wrong: a copy beside the result (more than one allocation - red); an edge
not repeated, or a value at the wrong place for a permuted input (numpy disagrees - red)."""
import numpy as np
import pytest

from nbxtensor.memory.allocator import DeviceAllocator
from nbxtensor.tensor import Tensor


def _has_gpu() -> bool:
    try:
        DeviceAllocator.set_device(0)
        return True
    except Exception:
        return False


pytestmark = pytest.mark.skipif(not _has_gpu(), reason="needs a device")


@pytest.mark.parametrize("n_axes", [1, 2, 3])
@pytest.mark.parametrize("permuted", [False, True])
def test_the_replication_pad_repeats_the_edge_in_one_pass(counted_allocations, n_axes, permuted):
    """The pad wrapper's own allocations, native fast paths stepped aside: one, the result."""
    from nbxtensor._impl.ops import wrappers as W
    rng = np.random.default_rng(n_axes)
    host = rng.standard_normal((2, 3, 4, 5, 6)).astype(np.float32)
    x = Tensor.from_numpy(host).to_device(0)
    ref_in = host
    if permuted:
        x = x.permute(0, 2, 1, 3, 4)
        ref_in = host.transpose(0, 2, 1, 3, 4)
    pads = [1, 2, 0, 3, 2, 1][:2 * n_axes]
    W.function(f"replication_pad{n_axes}d_wrapper")(x, pads)      # a process's first launch allocates once beside
    sizes = counted_allocations()
    out = W.function(f"replication_pad{n_axes}d_wrapper")(x, pads)
    assert len(sizes) == 1, f"allocations beside the result: {sizes}"
    width = [(0, 0)] * (5 - n_axes) + [(pads[2 * k], pads[2 * k + 1]) for k in reversed(range(n_axes))]
    np.testing.assert_array_equal(out.numpy(), np.pad(ref_in, width, mode="edge"))


@pytest.mark.parametrize("name", ["silu", "relu", "sigmoid_wrapper", "neg"])
def test_an_activation_of_a_permuted_input_keeps_its_layout_and_copies_nothing(counted_allocations, name):
    """The activation wrapper's own allocations, native fast paths stepped aside: one, the result."""
    from nbxtensor._impl.ops import wrappers as W
    rng = np.random.default_rng(1)
    host = rng.standard_normal((2, 3, 4, 5)).astype(np.float32)
    x = Tensor.from_numpy(host).to_device(0).permute(0, 2, 3, 1)
    assert not x.is_contiguous()
    W.function(name)(x)                                             # a process's first launch allocates once beside
    sizes = counted_allocations()
    out = W.function(name)(x)
    assert len(sizes) == 1, f"allocations beside the result: {sizes}"
    assert tuple(out.stride()) == tuple(x.stride()) and tuple(out.shape) == tuple(x.shape)
    v = host.transpose(0, 2, 3, 1)
    ref = {"silu": v / (1 + np.exp(-v)), "relu": np.maximum(v, 0), "sigmoid_wrapper": 1 / (1 + np.exp(-v)),
           "neg": -v}[name]
    np.testing.assert_allclose(out.contiguous().numpy(), ref, rtol=1e-5, atol=1e-6)


#: every other element-wise function of one operand, with what it is asked beside it
ALONE = {"gelu": {}, "gelu tanh": {"approximate": "tanh"}, "leaky_relu": {"negative_slope": 0.2}, "elu": {"alpha": 0.7}, "exp": {},
         "rsqrt": {}, "sqrt_wrapper": {}, "abs_wrapper": {}, "log_wrapper": {}, "reciprocal": {}, "erf": {}, "floor_wrapper": {},
         "ceil_wrapper": {}, "round_wrapper": {}, "trunc_wrapper": {}, "softplus_wrapper": {"beta": 2.0}, "exp2_wrapper": {},
         "tan_wrapper": {}, "celu_wrapper": {"alpha": 0.7}, "threshold_wrapper": {"threshold": 0.1, "value": -3.0},
         "clamp": {"min_val": -0.5, "max_val": 0.25}, "clamp low": {"min_val": -0.5}, "clamp_min_wrapper": {"min_val": 0.1}}


@pytest.mark.parametrize("dtype", [np.float16, np.float32])
@pytest.mark.parametrize("case", ALONE)
def test_a_function_of_one_operand_gives_the_bytes_of_its_dense_copy_and_makes_none(counted_allocations, case, dtype):
    """A permuted operand and its contiguous copy: the same launch (kernel, count, compile-time words), the same bytes."""
    from nbxtensor._impl.ops import elementwise_wrappers as E
    function, asked = getattr(E, case.split()[0]), ALONE[case]
    host = np.random.default_rng(3).standard_normal((3, 17, 5, 31)).astype(dtype)
    host.flat[:6] = [np.nan, np.inf, -np.inf, 0.0, -0.0, 1.0]
    x = Tensor.from_numpy(host).to_device(0).permute(0, 2, 3, 1)
    dense = x.contiguous()
    ref = function(dense, **asked)
    function(x, **asked)                                            # a process's first launch allocates once beside
    sizes = counted_allocations()
    out = function(x, **asked)
    assert len(sizes) == 1, f"allocations beside the result: {sizes}"
    assert tuple(out.stride()) == tuple(x.stride()) and out.nbx_dtype == ref.nbx_dtype
    assert out.contiguous().numpy().tobytes() == ref.numpy().tobytes()


@pytest.mark.parametrize("case", ["gelu", "gelu tanh", "exp", "clamp"])
def test_a_permuted_operand_launches_what_its_dense_copy_launches(monkeypatch, case):
    """The kernel, its grid, its count, its constants and its compile-time words: no key is new."""
    from nbxtensor._impl.ops import elementwise_wrappers as E
    launches = []

    class Kernel:
        def __getitem__(self, grid):
            return lambda x, out, n, *constants, **words: launches.append((grid(words), n, constants, words))
    x = Tensor.from_numpy(np.ones((3, 17, 5, 31), np.float16)).to_device(0).permute(0, 2, 3, 1)
    dense = x.contiguous()
    monkeypatch.setattr(E, f"{case.split()[0]}_forward_kernel", Kernel())
    for operand in (x, dense):
        getattr(E, case.split()[0])(operand, **ALONE[case])
    assert launches[0] == launches[1]


def test_a_conv3d_adds_each_tap_into_its_sum(counted_allocations):
    """`_conv3d_via_conv2d` adds each later tap INTO the sum: `out + tap` held the old sum, the tap and the new one.
    Counted are the wrapper's own allocations, native fast paths stepped aside."""
    from nbxtensor._impl.ops import conv_wrappers as _nbx_conv_wrappers
    rng = np.random.default_rng(2)
    x = Tensor.from_numpy(rng.standard_normal((1, 4, 5, 8, 8)).astype(np.float32)).to_device(0)
    w = Tensor.from_numpy(rng.standard_normal((6, 4, 3, 3, 3)).astype(np.float32)).to_device(0)
    _nbx_conv_wrappers._conv3d_via_conv2d(x, w, None, 1, (0, 1, 1), 1, 1)        # a process's first launch allocates once beside
    sizes = counted_allocations()
    out = _nbx_conv_wrappers._conv3d_via_conv2d(x, w, None, 1, (0, 1, 1), 1, 1)
    full = out.numel() * 4
    assert sum(1 for n in sizes if n >= full) == 3, f"output-sized allocations for 3 taps: {sizes}"
