"""A 2-D convolution adds its bias in the kernel's fp32 accumulator, before its one store: one rounding.

Ideal rounding leaves a mean error of 0.25 ulp (the error is uniform over half a spacing on each side). Added to the
stored fp16 map, the bias cost a second rounding: 0.71 ulp of mean error on Apple's cards against fp64. The device cells
hold every path to 0.30: over the ideal by the fp32 sums' own noise, far under two roundings.

The bias stays out of the autotune key: the tuner is asked with None in the bias's place, and the launch with the bias
takes that key's tile. The cells without a card hold that, and that every part of a cut convolution is handed the
bias."""
import ast
import inspect
import types

import numpy as np
import pytest

import nbxtensor
from nbxtensor import errors
from nbxtensor._impl.ops import _configs, conv2d, conv_wrappers, depthwise_conv2d
from nbxtensor.memory.allocator import DeviceAllocator
from nbxtensor.ops import launch_keys as LK, launch_observer, tiling_sizes
from nbxtensor.ops.oracles.conv2d_fp64 import conv2d_reference

DType, Tensor = nbxtensor.DType, nbxtensor.Tensor
MEAN_ULPS = 0.30


# --- without a card: what is launched

def _host(shape, value=1.0):
    return Tensor.from_numpy(np.full(shape, value, np.float32), device="cpu")


class _Config:
    def __init__(self, tile):
        self.kwargs = {"BLOCK": tile}

    def all_kwargs(self):
        return {**self.kwargs, "num_warps": 4}


class _Kernel:
    """A tuned kernel that notes its launches: `plain` the tuner's, `biased` the raw kernel's. `refuses`: the tiles
    whose grid the card refuses."""

    def __init__(self, refuses=()):
        self.launches, self.refuses = [], refuses
        self.fn = _Raw(self)

    def __getitem__(self, grid):
        return lambda *args, **kwargs: self.launches.append(("plain", grid, args, kwargs))


class _Raw:
    __name__ = "a_kernel"

    def __init__(self, tuned):
        self.tuned = tuned

    def __getitem__(self, grid):
        def launch(*args, **kwargs):
            if kwargs["BLOCK"] in self.tuned.refuses:
                raise errors.LaunchTooWide("too wide")
            self.tuned.launches.append(("biased", grid, args, kwargs))
        return launch


def _grid(meta):
    return (1024 // meta["BLOCK"],)


@pytest.fixture
def launch(monkeypatch):
    """`launch(kernel, bias, configs)`: `_launch_with_bias` where the key's configuration reads as each of `configs` in
    turn. Returns the operands and the arguments each reading was asked with."""
    monkeypatch.setattr(conv_wrappers._core, "_autotune_headroom_guard", lambda tuned: tuned)

    def run(kernel, bias, configs):
        operands, asked, left = (_host((1, 2)), 7), [], list(configs)

        def certified(tuned, args, kwargs):
            asked.append((args, dict(kwargs)))
            return left.pop(0)
        monkeypatch.setattr(_configs, "certified_config", certified)
        conv_wrappers._launch_with_bias(kernel, _grid, operands, dict(size=3), bias)
        assert not left
        return operands, asked
    return run


def test_without_a_bias_the_tuner_launches_as_before(launch):
    kernel = _Kernel()
    operands, asked = launch(kernel, None, [])
    assert not asked and kernel.launches == [("plain", _grid, (*operands, None), dict(size=3))]


def test_a_bias_takes_the_tile_of_the_key_without_it(launch):
    kernel, bias = _Kernel(), _host((2,))
    operands, asked = launch(kernel, bias, [_Config(64)])
    assert asked == [((*operands, None), dict(size=3))]
    (kind, grid, args, kwargs), = kernel.launches
    assert kind == "biased" and grid == (16,) and args[:2] == operands and args[2].data_ptr() == bias.data_ptr()
    assert kwargs == dict(size=3, HAS_BIAS=True, BLOCK=64, num_warps=4)


def test_a_key_nothing_holds_is_swept_without_the_bias_then_launched_with_it(launch):
    kernel = _Kernel()
    launch(kernel, _host((2,)), [None, _Config(32)])
    assert [(k, a[2] is None) for k, _g, a, _m in kernel.launches] == [("plain", True), ("biased", False)]


def test_a_sweep_that_leaves_nothing_is_refused_by_name(launch):
    with pytest.raises(RuntimeError, match="a_kernel left no configuration"):
        launch(_Kernel(), _host((2,)), [None, None])


def test_a_kept_tile_the_grid_refuses_is_chosen_again(launch):
    kernel = _Kernel(refuses=(8,))
    launch(kernel, _host((2,)), [_Config(8), _Config(128)])
    assert [k for k, *_ in kernel.launches] == ["plain", "biased"] and kernel.launches[1][3]["BLOCK"] == 128


def test_a_dry_run_records_the_key_and_launches_nothing_with_a_bias(launch, monkeypatch):
    monkeypatch.setattr(launch_observer, "_OBSERVER", types.SimpleNamespace(active=lambda: True))
    kernel = _Kernel()
    launch(kernel, _host((2,)), [])
    assert [k for k, *_ in kernel.launches] == ["plain"]


@pytest.mark.parametrize("kernel, stores", [(conv2d.conv2d_forward_kernel, 2),
                                            (depthwise_conv2d.depthwise_conv2d_kernel, 1)])
def test_every_store_of_the_kernel_follows_the_sum_of_the_bias(kernel, stores):
    fn = kernel.fn.fn if hasattr(kernel.fn, "fn") else kernel.fn
    tree = ast.parse(inspect.getsource(fn))
    found = 0
    for block in (b for n in ast.walk(tree) for b in (getattr(n, "body", None), getattr(n, "orelse", None))
                  if isinstance(b, list)):
        for i, line in enumerate(block):
            if ast.unparse(line).startswith("tl.store("):
                found += 1
                fused = [s for s in block[:i] if isinstance(s, ast.If) and ast.unparse(s.test) == "HAS_BIAS"]
                assert len(fused) == 1 and "accum +=" in ast.unparse(fused[0])
    assert found == stores
    assert list(inspect.signature(fn).parameters.values())[-1].default is False


@pytest.mark.parametrize("route", ["plain", "cut", "depthwise", "depthwise with a dilation"])
def test_every_launch_of_a_convolution_is_handed_its_bias(monkeypatch, route):
    """The wrappers over host tensors, the launch noted: each launch, a cut convolution's every part, has the bias."""
    seen = []
    monkeypatch.setattr(conv_wrappers, "_launch_with_bias", lambda k, g, ops, meta, bias: seen.append(bias))
    monkeypatch.setattr(conv_wrappers, "set_device", lambda *_a: None)
    monkeypatch.setattr(LK, "matrix_unit_conv_operands", lambda *_a: None)
    monkeypatch.setattr(Tensor, "copy_", lambda self, other: self)
    if route == "cut":
        monkeypatch.setattr(tiling_sizes, "conv2d_band_bytes", lambda: 8 * 16 * 4 * 4)
    groups = 8 if route.startswith("depthwise") else 1
    dilation = 2 if route.endswith("dilation") else 1
    bias = _host((8,))
    conv_wrappers.conv2d_wrapper(_host((1, 8, 16, 16)), _host((8, 8 // groups, 3, 3)), bias, padding=dilation,
                                 dilation=dilation, groups=groups)
    assert (len(seen) > 1) == (route == "cut") and seen
    assert all(b.data_ptr() == bias.data_ptr() for b in seen)


# --- on a card: the values

def _gpu() -> bool:
    try:
        DeviceAllocator.set_device(0)
        return True
    except Exception:
        return False


gpu = pytest.mark.skipif(not _gpu(), reason="no device")


@pytest.fixture
def one_setting(monkeypatch):
    """One launch setting for every key: a sweep per key would measure the tuner."""
    for kernel in (conv_wrappers.conv2d_forward_kernel, conv_wrappers.depthwise_conv2d_kernel):
        monkeypatch.setattr(kernel, "configs", kernel.configs[:1])


def _mean_ulps(got, want):
    """The mean distance of an fp16 map to the fp64 values, in the spacing of fp16 at each value."""
    ulp = np.spacing(np.abs(want).astype(np.float16)).astype(np.float64)
    return float((np.abs(got.astype(np.float64) - want) / ulp).mean())


def _operands(groups, kernel, dtype):
    rng = np.random.default_rng(29)
    shapes = (2, 32, 48, 40), (32, 32 // groups, kernel, kernel), (32,)
    scales = 1.0, 0.2, 1.0
    held = [(rng.standard_normal(s) * k).astype(np.float16).astype(np.float32) for s, k in zip(shapes, scales)]
    return held, [Tensor.from_numpy(a, device=0).to(dtype) for a in held]


def _reference(held, asked):
    x, w, b = held
    pair = {k: (asked[k],) * 2 for k in ("stride", "padding", "dilation")}
    return conv2d_reference(x, w, groups=asked["groups"], **pair) + b.astype(np.float64)[None, :, None, None]


CASES = {"plain 3x3": (3, dict(stride=1, padding=1, dilation=1, groups=1)),
         "plain 1x1": (1, dict(stride=1, padding=0, dilation=1, groups=1)),
         "stride 2": (3, dict(stride=2, padding=1, dilation=1, groups=1)),
         "grouped": (3, dict(stride=1, padding=1, dilation=1, groups=4)),
         "depthwise": (3, dict(stride=1, padding=1, dilation=1, groups=32)),
         "cut": (3, dict(stride=1, padding=1, dilation=1, groups=1)),
         "cut grouped": (3, dict(stride=1, padding=1, dilation=1, groups=4))}


@gpu
@pytest.mark.parametrize("case", sorted(CASES))
def test_an_fp16_convolution_with_a_bias_is_rounded_once(monkeypatch, one_setting, case):
    """The matrix unit's own kernel is stepped aside: this is the convolution every other card launches."""
    monkeypatch.setattr(LK, "matrix_unit_conv_operands", lambda *_a: None)
    kernel, asked = CASES[case]
    held, (x, w, b) = _operands(asked["groups"], kernel, DType.float16)
    if case.startswith("cut"):
        monkeypatch.setattr(tiling_sizes, "conv2d_band_bytes", lambda: 2 * 32 * 40 * 2 * 9)
    out = conv_wrappers.conv2d_wrapper(x, w, b, **asked)
    assert out.nbx_dtype == DType.float16
    error = _mean_ulps(out.numpy(), _reference(held, asked))
    print(f"{case}: {error:.3f} ulp")
    assert error <= MEAN_ULPS


@gpu
@pytest.mark.parametrize("dtype, atol", [("float32", 2e-5), ("bfloat16", 0.1)])
@pytest.mark.parametrize("case", ["plain 3x3", "depthwise", "cut", "grouped"])
def test_the_other_widths_keep_their_values(monkeypatch, one_setting, case, dtype, atol):
    """fp32, and bf16 at half its spacing (0.03125 at 8) with room for its operands' own rounding."""
    monkeypatch.setattr(LK, "matrix_unit_conv_operands", lambda *_a: None)
    kernel, asked = CASES[case]
    _held, (x, w, b) = _operands(asked["groups"], kernel, DType[dtype])
    held = [t.float().numpy() for t in (x, w, b)]            # the operands as the card holds them
    if case == "cut":
        monkeypatch.setattr(tiling_sizes, "conv2d_band_bytes", lambda: 2 * 32 * 40 * 4 * 9)
    out = conv_wrappers.conv2d_wrapper(x, w, b, **asked)
    assert out.nbx_dtype == DType[dtype]
    assert np.abs(out.float().numpy() - _reference(held, asked)).max() <= atol


@gpu
@pytest.mark.parametrize("ndim, groups, stride, kernel", [(1, 1, 2, 4), (1, 4, 2, 4), (2, 1, 2, 4), (2, 4, 1, 3)])
def test_an_fp16_transposed_convolution_with_a_bias_is_rounded_once(ndim, groups, stride, kernel):
    """Its product is held in fp32 and its overlap-add takes the bias before the one store."""
    rng = np.random.default_rng(31)
    spatial = (64, 12)[2 - ndim:]
    shapes = (2, 32) + spatial, (32, 16 // groups) + (kernel,) * ndim, (16,)
    x, w, b = ((rng.standard_normal(s) * k).astype(np.float16) for s, k in zip(shapes, (1.0, 0.2, 1.0)))
    op = (nbxtensor.conv_transpose1d, nbxtensor.conv_transpose2d)[ndim - 1]
    out = op(*(Tensor.from_numpy(a, device=0) for a in (x, w, b)), stride=stride, padding=1, groups=groups)
    want = np.zeros((2, 16) + tuple((n - 1) * stride + kernel for n in spatial))
    xs, ws = x.astype(np.float64), w.astype(np.float64)
    for g in range(groups):
        cin, cout = slice(32 // groups * g, 32 // groups * (g + 1)), slice(16 // groups * g, 16 // groups * (g + 1))
        for taps in np.ndindex((kernel,) * ndim):
            at = tuple(slice(t, t + (n - 1) * stride + 1, stride) for t, n in zip(taps, spatial))
            want[(slice(None), cout) + at] += np.einsum("nc...,co->no...", xs[:, cin], ws[(cin, slice(None)) + taps])
    want = want[(slice(None),) * 2 + (slice(1, -1),) * ndim] + b.astype(np.float64).reshape((1, 16) + (1,) * ndim)
    assert out.nbx_dtype == DType.float16 and _mean_ulps(out.numpy(), want) <= MEAN_ULPS


@gpu
def test_the_dilated_depthwise_wrapper_adds_its_bias_in_its_kernel(one_setting):
    asked = dict(stride=1, padding=2, dilation=2, groups=32)
    held, (x, w, b) = _operands(32, 3, DType.float16)
    out = conv_wrappers.conv_depthwise2d_wrapper(x, w, b, stride=1, padding=2, dilation=2)
    assert _mean_ulps(out.numpy(), _reference(held, asked)) <= MEAN_ULPS


@gpu
def test_a_key_swept_with_a_bias_gives_the_same_bits_as_a_served_one(monkeypatch):
    """No setting kept for the key: the plain sweep runs first, over an output nobody wrote, then the launch with the
    bias overwrites it whole."""
    monkeypatch.setattr(LK, "matrix_unit_conv_operands", lambda *_a: None)
    kernel, asked = CASES["plain 3x3"]
    monkeypatch.setattr(conv_wrappers.conv2d_forward_kernel, "configs", conv_wrappers.conv2d_forward_kernel.configs[:2])
    monkeypatch.setattr(conv_wrappers.conv2d_forward_kernel, "cache", {})
    held, (x, w, b) = _operands(1, kernel, DType.float16)
    first, second = (conv_wrappers.conv2d_wrapper(x, w, b, **asked).numpy() for _ in range(2))
    assert np.array_equal(first, second)
    assert _mean_ulps(first, _reference(held, asked)) <= MEAN_ULPS
