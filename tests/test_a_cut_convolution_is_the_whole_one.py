"""A convolution over the band budget runs in tiles (`tiling_sizes.conv2d_tiles`): in height, or in width when one output
row is over the budget. The tiles give the uncut convolution's bits, the derived keys are the launched ones, and
`conv2d_cost` declares the allocator's peak. The operands are small integers: every sum is exact in every dtype, so the
order a tile's launch adds in cannot hide a wrong window behind a rounding."""
import dataclasses
import itertools

import numpy as np
import pytest

import nbxtensor
from nbxtensor import memory
from nbxtensor._impl import kernel_identity
from nbxtensor._impl.ops import conv_wrappers
from nbxtensor.dtype import policy
from nbxtensor.memory.allocator import DeviceAllocator
from nbxtensor.ops import launch_keys as LK, tiling_sizes
from nbxtensor.shape import contiguous_strides
from nbxtensor.tuning import OperandSpec

DType = nbxtensor.DType
F16, F32 = DType.float16, DType.float32


def _spec(shape, dtype):
    return OperandSpec(tuple(shape), contiguous_strides(shape), dtype)


def _out(n, k, s, p, d):
    return (n + 2 * p - d * (k - 1) - 1) // s + 1


def _launched(tile, k, s, p, d):
    return _out(tile[3] - tile[2], k, s, p, d)


@pytest.mark.parametrize("axis", [2, 3])
def test_every_output_of_a_tile_reads_the_window_of_the_whole_convolution(axis):
    short_last = cut = 0
    for n, k, s, p, d, columns in itertools.product((1, 2, 7, 23, 40), (1, 2, 3, 5), (1, 2, 3, 4), (0, 1, 2, 4, 9),
                                                    (1, 3, 9), (1, 2, 3, 7)):
        out_n = _out(n, k, s, p, d)
        if out_n <= 1:
            continue
        # the other axis is one input, one output: a slice is one 4-byte value, the target `columns` of them
        budget = 4 * columns * 2
        pair = (lambda v, other: (v, other) if axis == 2 else (other, v))
        got, tiles = tiling_sizes.conv2d_tiles(1, 1, pair(n, 1), pair(out_n, 1), pair(k, 1), pair(s, 1), pair(p, 0),
                                               pair(d, 1), 4, budget)
        if not tiles:
            assert got == 0
            continue
        assert got == axis
        cut += 1
        assert [t[0] for t in tiles] == [0] + [t[1] for t in tiles[:-1]] and tiles[-1][1] == out_n
        short_last += tiles[-1][1] - tiles[-1][0] < tiles[0][1]
        for o0, o1, i0, i1, skip in tiles:
            assert 0 <= i0 < i1 <= n and o1 - o0 <= columns
            assert skip + o1 - o0 <= _launched((o0, o1, i0, i1), k, s, p, d) < out_n
            for o, t in itertools.product(range(o0, o1), range(k)):
                whole, here = o * s - p + t * d, i0 + (skip + o - o0) * s - p + t * d
                assert here == whole and ((i0 <= here < i1) or not 0 <= here < n)
    assert cut > 500 and short_last > 100


def test_the_height_is_cut_while_a_row_fits_and_the_width_when_it_does_not():
    def axis(in_hw, budget, pad=(1, 1)):
        out_hw = tuple(_out(n, 3, 1, p, 1) for n, p in zip(in_hw, pad))
        return tiling_sizes.conv2d_tiles(1, 8, in_hw, out_hw, (3, 3), (1, 1), pad, (1, 1), 4, budget)[0]
    row = 8 * 100 * 4
    assert axis((64, 100), row) == 2 and axis((64, 100), row - 1) == 3
    # a tile of one row is launched with its neighbours: on three rows it is the whole height again, the width is cut
    assert axis((3, 100), row) == 3
    assert axis((3, 3), 1) == 0                      # neither axis makes a smaller tile: the convolution runs whole


def _keys(x, w, stride, padding, dilation, groups, budget, dtype=F32, compute=None, graph=None):
    return LK.conv_launches(x, w, stride, padding, dilation, False, groups, dtype, dtype, compute, budget, graph=graph)


def test_the_keys_of_a_height_cut_on_whole_strides_are_the_ones_of_before():
    # a 4096 x 4096 decoder's convolution, as the certified directories name it
    keys = _keys((1, 128, 4096, 4096), (128, 128, 3, 3), 1, 1, 1, 1, 4 << 30)
    assert [k[1][2:7] for k in keys] == [(1025, 4096, 128, 1025, 4096), (1026, 4096, 128, 1026, 4096)]


def test_a_speech_at_its_longest_is_derived_and_priced(monkeypatch):
    monkeypatch.setattr(LK, "matrix_unit_conv_operands", lambda *a: None)
    budget = tiling_sizes.conv2d_band_bytes()
    x, w = (1, 96, 1, 8192 * 2048), (96, 96, 1, 7)          # 6.4 GB of float32 in one row
    for d in (1, 3, 9):
        assert 96 * 8192 * 2048 * 4 > budget
        keys = _keys(x, w, 1, (0, 3 * d), (1, d), 1, budget)
        assert keys and all(k[0] == LK.CONV2D and k[1][6] < 8192 * 2048 for k in keys)
        cost = conv_wrappers.conv2d_cost(_spec(x, "float32"), _spec(w, "float32"), 1, (0, 3 * d), (1, d))
        out = 96 * 8192 * 2048 * 4
        assert out < cost.peak_bytes < out + budget


class _Host:
    """A numpy array under the two calls the tile loop makes of a tensor, `narrow` (a view) and `copy_`."""

    def __init__(self, a):
        self.a = a

    def narrow(self, axis, start, length):
        assert 0 <= start and length > 0 and start + length <= self.a.shape[axis]
        return _Host(self.a[(slice(None),) * axis + (slice(start, start + length),)])

    def copy_(self, other):
        assert self.a.shape == other.a.shape
        self.a[...] = other.a


def _host_conv(x, w, bias=None, stride=(1, 1), padding=(0, 0), dilation=(1, 1), groups=1, contract_half=False):
    """The convolution by its definition, in numpy: for each weight tap, the padded input read at that tap."""
    x, w = x.a, w.a
    kh, kw = w.shape[2:]
    oh, ow = (_out(x.shape[2 + a], w.shape[2 + a], stride[a], padding[a], dilation[a]) for a in (0, 1))
    padded = np.pad(x, ((0, 0), (0, 0), (padding[0],) * 2, (padding[1],) * 2))
    ins, outs, parts = w.shape[1], w.shape[0] // groups, []
    for g in range(groups):
        part = np.zeros((x.shape[0], outs, oh, ow), x.dtype)
        for i, j in itertools.product(range(kh), range(kw)):
            read = padded[:, g * ins:(g + 1) * ins, i * dilation[0]:, j * dilation[1]:]
            read = read[:, :, ::stride[0], ::stride[1]][:, :, :oh, :ow]
            part += np.einsum("nihw,oi->nohw", read, w[g * outs:(g + 1) * outs, :, i, j])
        parts.append(part)
    whole = np.concatenate(parts, 1)
    return _Host(whole if bias is None else whole + bias.a[None, :, None, None])


@pytest.mark.parametrize("bias", [False, True])
@pytest.mark.parametrize("stride", [1, 2])
@pytest.mark.parametrize("axis", [2, 3])
def test_the_tile_loop_assembles_the_values_of_the_whole_convolution(monkeypatch, axis, stride, bias):
    """Without a card: the loop a cut convolution runs, each tile computed in numpy. It is red when a tile reads other
    inputs than its own, keeps the outputs its padding spoiled, or is written elsewhere than at its place."""
    monkeypatch.setattr(conv_wrappers, "conv2d_wrapper", _host_conv)
    monkeypatch.setattr(tiling_sizes, "_value", lambda *path: {("conv2d", "band_budget_divisor"): 2}[path])
    rng = np.random.default_rng(11)
    x = _Host(rng.integers(-9, 10, (2, 4, 61, 9) if axis == 2 else (2, 4, 9, 61)))
    b = _Host(rng.integers(1, 9, 6)) if bias else None
    for kernel, pad, dilation, groups in itertools.product((3, 5), (1, 2), (1, 2), (1, 2)):
        w = _Host(rng.integers(-9, 10, (6, 4 // groups, kernel, kernel)))
        asked = (stride,) * 2, (pad,) * 2, (dilation,) * 2, groups
        whole = _host_conv(x, w, b, *asked).a
        # tiles of two slices of 8-byte outputs, under a budget of four: a row fits it when the image is tall, and is
        # over it when the image is wide
        budget = 4 * 8 * 2 * 6 * whole.shape[5 - axis]
        cut, tiles = tiling_sizes.conv2d_tiles(2, 6, x.a.shape[2:], whole.shape[2:], (kernel,) * 2, *asked[:3],
                                               8, budget)
        assert cut == axis and len(tiles) > 10 and all(skip > 0 for *_, skip in tiles[1:])
        out = _Host(np.full(whole.shape, 10 ** 6))
        got = conv_wrappers._conv2d_band_streamed(x, w, b, out, cut, tiles, *asked).a
        assert np.array_equal(got, whole), (kernel, pad, dilation, groups)


def _gpu() -> bool:
    try:
        DeviceAllocator.set_device(0)
        return True
    except Exception:
        return False


gpu = pytest.mark.skipif(not _gpu(), reason="no device")


@pytest.fixture(autouse=True)
def _one_setting(monkeypatch):
    """One launch setting for every key: a sweep per key would measure the tuner, and every setting gives the same bits
    (`test_every_launch_candidate_of_conv2d_gives_the_same_bits`)."""
    kernel = conv_wrappers.conv2d_forward_kernel
    monkeypatch.setattr(kernel, "configs", kernel.configs[:1])


def _ints(rng, shape, high, dtype):
    return nbxtensor.Tensor.from_numpy(rng.integers(-high, high + 1, shape).astype(np.float32), device=0).to(DType[dtype])


def _launch_spy(monkeypatch):
    """The key values of every `conv2d_forward_kernel` launch, the tuner's and the raw kernel's (the launch with a bias,
    which takes the tuner's tile), in `LK.conv2d_launches`' order."""
    seen, kernel = [], conv_wrappers.conv2d_forward_kernel

    class Spy:
        def __init__(self, target):
            self._target = target
            self.__kernel_name__ = kernel_identity.name_of(target)

        def __getattr__(self, name):
            value = getattr(self._target, name)
            return Spy(value) if name == "fn" and self._target is kernel else value

        def __getitem__(self, grid):
            def launch(x, w, out, N, in_c, in_h, _iw, out_c, out_h, _ow, iw_key, ow_key, n_key, *a, **k):
                seen.append((LK.CONV2D, (n_key, in_c, in_h, iw_key, out_c, out_h, ow_key, k["kernel_height"], k["kernel_width"],
                                         k["stride_height"], k["stride_width"], k["padding_height"], k["padding_width"],
                                         k["dilation_height"], k["dilation_width"], k["groups"], k["fp16"],
                                         *(LK.key_dtype_name(t.nbx_dtype) for t in (x, w, out)))))
                return self._target[grid](x, w, out, N, in_c, in_h, _iw, out_c, out_h, _ow, iw_key, ow_key, n_key,
                                          *a, **k)
            return launch
    monkeypatch.setattr(conv_wrappers, "conv2d_forward_kernel", Spy(kernel))
    return seen


# height, kernel height, the budget in output rows: one row alone; two rows' tiles in height; a row over it
SHAPES = {"one row": (1, 1, 0.4), "height": (17, 3, 4), "width": (17, 3, 0.4)}


@gpu
@pytest.mark.parametrize("dtype", ["float32", "float16", "bfloat16"])
@pytest.mark.parametrize("shape", sorted(SHAPES))
def test_a_cut_convolution_gives_the_bits_of_the_whole_one_at_the_derived_keys(monkeypatch, shape, dtype):
    in_h, kh, rows = SHAPES[shape]
    in_w, whole_budget = 61, tiling_sizes.conv2d_band_bytes()
    size = 4 if dtype == "float32" else 2
    rng = np.random.default_rng(7)
    seen, wrong, cut = _launch_spy(monkeypatch), [], 0
    monkeypatch.setattr(LK, "matrix_unit_conv_operands", lambda *a: None)
    for i, (stride, dilation, pad, groups) in enumerate(itertools.product((1, 2, 3), (1, 3, 9), (0, 1, 4), (1, 2))):
        bias = (i // 2) % 2 == 1                    # with and without, under each stride, dilation, padding and groups
        dh = 1 if in_h == 1 else min(dilation, 3)
        asked = dict(stride=(1 if in_h == 1 else stride, stride), padding=(0 if in_h == 1 else pad, pad),
                     dilation=(dh, dilation), groups=groups)
        x, w, b = (_ints(rng, s, h, dtype) for s, h in (((2, 4, in_h, in_w), 2), ((6, 4 // groups, kh, 3), 1), ((6,), 3)))
        b = b if bias else None
        monkeypatch.setattr(tiling_sizes, "conv2d_band_bytes", lambda: whole_budget)
        whole = conv_wrappers.conv2d_wrapper(x, w, b, **asked).float().numpy()
        budget = int(2 * 6 * whole.shape[3] * size * rows)
        monkeypatch.setattr(tiling_sizes, "conv2d_band_bytes", lambda: budget)
        seen.clear()
        got = conv_wrappers.conv2d_wrapper(x, w, b, **asked).float().numpy()
        launched = set(seen)
        derived = _keys(x.shape, w.shape, asked["stride"], asked["padding"], asked["dilation"], groups, budget, DType[dtype])
        cut += len(seen) > 1
        if not np.array_equal(whole, got) or launched != set(derived):
            wrong.append((asked, bias, int((whole != got).sum()), launched ^ set(derived)))
    assert not wrong, f"{len(wrong)} of 54: {wrong[:4]}"
    assert cut > 35


@gpu
def test_a_half_product_stored_in_float32_is_cut_at_the_size_it_stores(monkeypatch):
    rng = np.random.default_rng(3)
    x, w = _ints(rng, (1, 4, 1, 64), 2, "float16"), _ints(rng, (6, 4, 1, 3), 1, "float16")
    monkeypatch.setattr(LK, "matrix_unit_conv_operands", lambda *a: None)
    budget = 6 * 64 * 3                                              # over it stored in float32, under it in float16
    monkeypatch.setattr(tiling_sizes, "conv2d_band_bytes", lambda: budget)
    seen = _launch_spy(monkeypatch)
    before = policy.compute()
    policy.set_compute(native_bf16=False, dtype=F16, graph_dtype=F32)
    try:
        out = conv_wrappers.conv2d_wrapper(x, w, None, padding=(0, 1))
        cost = conv_wrappers.conv2d_cost(_spec(x.shape, "float16"), _spec(w.shape, "float16"), 1, (0, 1))
    finally:
        policy.set_compute(**{f.name: getattr(before, f.name) for f in dataclasses.fields(before)})
    assert out.nbx_dtype == F32 and len(seen) > 1
    assert set(seen) == set(_keys(x.shape, w.shape, 1, (0, 1), 1, 1, budget, F16, F16, F32))
    assert 6 * 64 * 4 < cost.peak_bytes < 2 * 6 * 64 * 4             # the output and one tile of it


@gpu
@pytest.mark.parametrize("stride", [1, 2])
def test_a_conv3d_whose_frames_are_over_the_budget_is_the_whole_one(monkeypatch, stride):
    rng = np.random.default_rng(9)
    x, w, b = _ints(rng, (2, 4, 5, 16, 24), 2, "float32"), _ints(rng, (6, 4, 3, 3, 3), 1, "float32"), _ints(rng, (6,), 3, "float32")
    asked = dict(stride=(stride, 1, 1), padding=(1, 1, 1))
    whole = nbxtensor.nn.functional.conv3d(x, w, b, **asked).float().numpy()
    monkeypatch.setattr(tiling_sizes, "conv2d_band_bytes", lambda: 5 * 6 * 24 * 4 * 6)
    seen = _launch_spy(monkeypatch)
    monkeypatch.setattr(LK, "matrix_unit_conv_operands", lambda *a: None)
    got = nbxtensor.nn.functional.conv3d(x, w, b, **asked).float().numpy()
    assert np.array_equal(whole, got)
    assert max(k[1][5] for k in seen) < 16
    assert set(seen) == set(LK.conv_launches(x.shape, w.shape, asked["stride"], asked["padding"], 1, False, 1, F32, F32,
                                             None, tiling_sizes.conv2d_band_bytes()))


def _strided(a, how, dtype):
    """`a` on the card through strides: a frame of a video, [T, C, H, W] read in [C, T, H, W]; or one row repeated."""
    if how == "frames":
        return _to_card(a.transpose(1, 0, 2, 3).copy(), dtype).transpose(0, 1)
    return _to_card(a[:, :, :1].copy(), dtype).expand(*a.shape)


def _to_card(a, dtype):
    return nbxtensor.Tensor.from_numpy(a, device=0).to(DType[dtype])


@gpu
@pytest.mark.parametrize("dtype", ["float32", "float16", "bfloat16"])
@pytest.mark.parametrize("how", ["frames", "stretched"])
@pytest.mark.parametrize("route", ["matrix unit", "implicit GEMM", "depthwise", "tiles"])
def test_an_input_read_through_its_strides_gives_the_dense_one_s_bits(monkeypatch, route, how, dtype):
    rng = np.random.default_rng(13)
    a = rng.integers(-9, 10, (2, 8, 24, 32)).astype(np.float32)
    if how == "stretched":
        a[:] = a[:, :, :1]
    groups = 8 if route == "depthwise" else 1
    w, b = _ints(rng, (8, 8 // groups, 3, 3), 2, dtype), _ints(rng, (8,), 3, dtype)
    if route in ("implicit GEMM", "tiles"):
        monkeypatch.setattr(LK, "matrix_unit_conv_operands", lambda *a: None)
    if route == "tiles":
        monkeypatch.setattr(tiling_sizes, "conv2d_band_bytes", lambda: 2 * 8 * 32 * 4 * 5)
    x = _strided(a, how, dtype)
    assert not x.is_contiguous()
    conv_wrappers.conv2d_wrapper(x, w, b, padding=1, groups=groups)    # a tile's first launch is judged on the host: it reads x
    seen, contiguous = [], nbxtensor.Tensor.contiguous
    monkeypatch.setattr(nbxtensor.Tensor, "contiguous", lambda t, *k: (seen.append(t) if t is x else None, contiguous(t, *k))[1])
    got, dense = (conv_wrappers.conv2d_wrapper(t, w, b, padding=1, groups=groups).float().numpy() for t in (x, _to_card(a, dtype)))
    assert np.array_equal(got, dense)
    assert not seen
    assert np.array_equal(got, _host_conv(_Host(a), _Host(w.float().numpy()), _Host(b.float().numpy()), padding=(1, 1), groups=groups).a)


@pytest.mark.parametrize("groups, unit, budget", [(8, {}, 1 << 30), (1, {}, 5000), (1, None, 1 << 30)])
def test_an_input_read_through_its_strides_costs_what_the_dense_one_costs(monkeypatch, groups, unit, budget):
    """Depthwise, tiles, the matrix unit (`unit` None: every convolution its own): no route copies the input."""
    monkeypatch.setattr(tiling_sizes, "conv2d_band_bytes", lambda: budget)
    monkeypatch.setattr(LK, "matrix_unit_conv_operands", lambda *a: (1, False) if unit is None else None)
    shape, w = (2, 8, 24, 32), _spec((8, 8 // groups, 3, 3), "float16")
    dense = _spec(shape, "float16")
    laid = type(dense)(shape, (24 * 32, 2 * 24 * 32, 32, 1), "float16")
    a, b = (conv_wrappers.conv2d_cost(x, w, 1, 1, 1, groups).peak_bytes for x in (dense, laid))
    assert a == b


@gpu
@pytest.mark.parametrize("dtype", ["float32", "float16"])
@pytest.mark.parametrize("bias", [False, True])
@pytest.mark.parametrize("shape,kernel,asked,rows", [
    ((1, 32, 1, 1 << 18), (1, 7), dict(padding=(0, 9), dilation=(1, 3)), 0.5),
    ((1, 32, 512, 512), (3, 3), dict(padding=(1, 1)), 100), ((1, 32, 512, 512), (3, 3), dict(stride=2, padding=1), 100),
    ((1, 32, 64, 4096), (3, 3), dict(padding=(1, 1)), 0.9)])
def test_the_price_of_a_cut_convolution_is_the_allocator_s_peak(monkeypatch, shape, kernel, asked, rows, bias, dtype):
    monkeypatch.setattr(DeviceAllocator, "_pool_enabled_init", True)     # every block asked of the driver and given back:
    monkeypatch.setattr(DeviceAllocator, "_pool_enabled", False)         # what is live is then what the peak counts
    rng = np.random.default_rng(5)
    x, w, b = _ints(rng, shape, 2, dtype), _ints(rng, (64, 32, *kernel), 1, dtype), _ints(rng, (64,), 3, dtype)
    b = b if bias else None
    out_w = conv_wrappers.conv2d_wrapper(x, w, b, **asked).shape[3]
    size = 4 if dtype == "float32" else 2
    monkeypatch.setattr(tiling_sizes, "conv2d_band_bytes", lambda: int(64 * out_w * size * rows))
    conv_wrappers.conv2d_wrapper(x, w, b, **asked)                       # the constants of a first call stay out of the peak
    memory.reset_bytes_peak(0)
    held = memory.bytes_peak(0)
    out = conv_wrappers.conv2d_wrapper(x, w, b, **asked)
    peak = memory.bytes_peak(0) - held
    declared = conv_wrappers.conv2d_cost(_spec(shape, dtype), _spec(w.shape, dtype), bias=bias, **asked)
    print(f"{shape} {asked} {dtype} {bias}: peak {peak} declared {declared.peak_bytes}")
    assert out.shape[1] == 64 and abs(declared.peak_bytes - peak) <= max(1 << 20, declared.peak_bytes // 50)
