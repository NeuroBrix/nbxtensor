"""A launch grid past 65535 blocks on axis 1 or 2 is cut, and a launch that fails names its kernel.

CUDA gives a grid 2**31 - 1 blocks along x and 65535 along y and z. `stack(...).amax()` of a video model's latents made
`contiguous()` copy a transposed (86400, 128, 4) in one launch of (4, 1, 86400) blocks: `cuLaunchKernel` failed, and the
error named no kernel. Here, without a card: the cuts themselves, the copy replayed element by element, the grid of each
wrapper whose axis 1 or 2 a legitimate shape can fill, and the driver's refusal. On a card: the copies' values."""
import ctypes
import importlib
import itertools
from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("triton")

import nbxtensor
import nbxtensor.tensor as T
from nbxtensor._impl.ops.elementwise_launch import class_meta, ew_bucket
from nbxtensor.backend import cuda_launch, cuda_profile, faults, launch_grid as LG, launcher
from nbxtensor.errors import LaunchTooWide
from nbxtensor.shape import contiguous_strides

DType = nbxtensor.DType
LIMIT = 65535
EDGES = (1, 65534, 65535, 65536, 86400, 2 * 65535, 2 * 65535 + 1)


# --- the cuts

def test_the_limit_is_the_documented_one():
    assert LG.AXIS_LIMIT == LIMIT
    assert launcher.CudaDriver.grid_axis_limits == (2 ** 31 - 1, LIMIT, LIMIT)


@pytest.mark.parametrize("extent", (0,) + EDGES)
@pytest.mark.parametrize("per,step", [(1, 1), (8, 1), (1, 256), (3, 7)])
def test_the_spans_cover_every_item_once_and_each_fits(extent, per, step):
    spans = list(LG.axis_spans(extent, per, step))
    assert [i for start, n in spans for i in (start, start + n)] == \
        [e for start, n in spans for e in (start, start + n)]
    ends = [0] + [start + n for start, n in spans]
    assert [start for start, _n in spans] == ends[:-1] and ends[-1] == extent
    assert all(0 < n and n * per <= LIMIT for _start, n in spans)
    assert all(start % step == 0 for start, _n in spans)
    assert (len(spans) <= 1) is (extent * per <= LIMIT)


def test_one_item_wider_than_the_axis_is_refused_by_name():
    with pytest.raises(LaunchTooWide, match="65536 blocks each"):
        list(LG.axis_spans(2, per=65536))


def test_a_slice_moves_what_walks_the_axis_and_nothing_else():
    a, flat, one = _fake((86400, 4)), _spread((86400, 4)), _fake((1, 4))
    (n0, a0, f0, o0, x0), (n1, a1, f1, o1, x1) = LG.axis_slices(86400, a, flat, one, None)
    assert (n0, n1) == (65535, 20865) and x0 is x1 is None
    assert a0.data_ptr() == a.data_ptr() and a1.data_ptr() == a.data_ptr() + 65535 * 4 * 4
    assert f0 is f1 is flat and o0 is o1 is one
    (whole,) = LG.axis_slices(65535, b := _fake((65535, 4)), None)
    assert whole[0] == 65535 and whole[1] is b
    assert "cuda:0" in repr(a) and "cuda:0" in repr(a1)


@pytest.mark.parametrize("extent", [1, 64 * 65535, 64 * 65535 + 1, 64 * 65535 * 4 + 1])
def test_a_tile_grows_only_past_the_limit(extent):
    block = LG.block_within(extent, 64)
    assert -(-extent // block) <= LIMIT
    assert block == 64 or -(-extent // (block // 2)) > LIMIT


@pytest.mark.parametrize("rows,cols", [(8, 8), (2040, 2056), (2048, 2048), (1, 10 ** 6), (10 ** 6, 1), (9000, 9000)])
def test_a_plane_s_tiles_fit_one_axis(rows, cols):
    r, c = LG.tiles_within(rows, 8, cols, 8)
    assert -(-rows // r) * -(-cols // c) <= LIMIT
    assert ((r, c) == (8, 8)) is (-(-rows // 8) * -(-cols // 8) <= LIMIT)


# --- tensors without a card

_ADDRESS = itertools.count(1 << 40, 1 << 38)


def _fake(shape, dtype=DType.float32, strides=None, address=None):
    """A device tensor of an address nothing reads."""
    return T.Tensor(next(_ADDRESS) if address is None else address, tuple(shape),
                    contiguous_strides(shape) if strides is None else tuple(strides), dtype, device="cuda:0")


def _spread(shape):
    return _fake(shape, strides=(0,) + tuple(contiguous_strides(shape))[1:])


class _Launches:
    """A kernel that notes (grid, args, constants) in place of launching; a grid that is a function of the tile is
    asked with `tile`."""

    def __init__(self, tile=None):
        self.tile, self.seen = tile or {}, []

    def __getitem__(self, grid):
        def launch(*args, **constants):
            g = grid({**self.tile, **constants}) if callable(grid) else grid
            self.seen.append((tuple(int(v) for v in g) + (1,) * (3 - len(g)), args, constants))
        return launch

    def fit(self):
        return all(g[1] <= LIMIT and g[2] <= LIMIT and min(g) > 0 for g, _a, _c in self.seen)


@pytest.fixture(autouse=True)
def _cardless_device_name(request, monkeypatch):
    """Keep fake device tensors printable and `.device` readable without a GPU driver, so a failing assertion in a
    cardless test fails instead of turning into a NoGpuRuntime skip."""
    if "needs_device" in request.fixturenames:
        return
    monkeypatch.setattr(T._rt, "gpu_backend", lambda: "cuda")


@pytest.fixture
def no_card(monkeypatch):
    """`no_card(module, kernel, tile)`: the kernel of a wrappers' module noted, its allocations fake. The fault word a bounded
    kernel arms is one of them, kept for the life of the process: it goes back with the rest, or the next read of a
    card would copy from an address nobody allocated."""
    monkeypatch.setattr(faults, "_FAULT_BUFFERS", {})
    monkeypatch.setattr(faults, "_BOUND_ARMED", faults._BOUND_ARMED)
    monkeypatch.setattr(T, "empty", lambda shape, dtype=None, device=None, **_k: _fake(shape, dtype or DType.float32))
    monkeypatch.setattr(T, "zeros", lambda shape, dtype=None, device=None, **_k: _fake(shape, dtype or DType.float32))
    monkeypatch.setattr(T._rt, "gpu_backend", lambda: "cuda")
    monkeypatch.setattr(T._rt, "set_device", lambda *_a: None)

    def stand_in(module, kernel, tile=False, home=None):
        m = importlib.import_module(f"nbxtensor._impl.ops.{module}")
        if hasattr(m, "set_device"):
            monkeypatch.setattr(m, "set_device", lambda *_a: None)
        if hasattr(m, "_gpu_backend"):
            monkeypatch.setattr(m, "_gpu_backend", lambda: "cuda")
        noted = _Launches()
        if tile:                                    # the certified tile of a count: a sweep on a card
            monkeypatch.setattr(m, "_ew_meta", lambda n: class_meta(ew_bucket(n), 1024, 4))
        monkeypatch.setattr(m if home is None else importlib.import_module(f"nbxtensor._impl.ops.{home}"), kernel, noted)
        return m, noted
    return stand_in


# --- the copy, replayed element by element

class _Transpose(_Launches):
    """`transpose_2d_kernel` over host memory, block by block: what each program of the grid loads and stores."""

    def __init__(self, hits, dst):
        super().__init__()
        self.hits, self.dst = hits, dst

    def __getitem__(self, grid):
        note = super().__getitem__(grid)

        def launch(src, dst, M, N, sz, sm, sn, BLOCK_M, BLOCK_N, num_warps):
            note(src, dst, M, N, sz, sm, sn)
            gm, gn, gz = grid
            m = np.arange(gm * BLOCK_M).reshape(-1)
            n = np.arange(gn * BLOCK_N)
            m, n, z = m[m < M], n[n < N], np.arange(gz)
            read = (z[:, None, None] * sz + m[None, :, None] * sm + n[None, None, :] * sn) * 4 + src.data_ptr()
            write = ((z[:, None, None] * M + m[None, :, None]) * N + n[None, None, :]) + \
                (dst.data_ptr() - self.dst.ctypes.data) // 4
            base = int(read.min())
            held = np.ctypeslib.as_array(ctypes.cast(base, ctypes.POINTER(ctypes.c_float)),
                                         (int(read.max() - base) // 4 + 1,))
            np.add.at(self.hits, write.reshape(-1), 1)
            self.dst[write.reshape(-1)] = held[((read - base) // 4).reshape(-1)]
        return launch


@pytest.mark.parametrize("shape,launches", [
    ((65535, 5, 4), 1), ((65536, 5, 4), 2), ((86400, 5, 4), 2), ((131071, 2, 3), 3), ((3, 40, 70), 1)])
def test_the_copy_writes_every_element_once_whatever_the_batch(monkeypatch, shape, launches):
    Z, N, M = shape
    held = np.arange(Z * N * M, dtype=np.float32)
    out, hits = np.full(held.size, -1, np.float32), np.zeros(held.size, np.int64)
    src = _fake((Z, M, N), strides=(N * M, 1, M), address=held.ctypes.data)
    kernel = _Transpose(hits, out)
    monkeypatch.setattr(T, "_TRANSPOSE_2D_KERNEL", kernel)
    monkeypatch.setattr(T._rt, "set_device", lambda *_a: None)
    T._strided_copy(src, _fake((Z, M, N), address=out.ctypes.data))
    assert (hits == 1).all()
    np.testing.assert_array_equal(out.reshape(Z, M, N), held.reshape(shape).transpose(0, 2, 1))
    assert len(kernel.seen) == launches and kernel.fit()


@pytest.mark.parametrize("columns,tiled", [(LIMIT * 32, True), (LIMIT * 32 + 1, False)])
def test_a_transpose_of_too_many_columns_takes_the_linear_kernel(monkeypatch, columns, tiled):
    tile, linear = _Launches(), _Launches({"BLOCK_SIZE": 1024})
    monkeypatch.setattr(T, "_TRANSPOSE_2D_KERNEL", tile)
    monkeypatch.setattr(importlib.import_module("nbxtensor._impl.ops.strided_copy"), "strided_copy_kernel", linear)
    monkeypatch.setattr(T, "_upload_index_array", lambda *_a: None)
    monkeypatch.setattr(T, "_ew_meta", lambda _n: {"BLOCK_SIZE": 1024, "num_warps": 4})
    monkeypatch.setattr(T, "_ew_grid_of", lambda *_a: (1,))
    monkeypatch.setattr(T._rt, "set_device", lambda *_a: None)
    T._strided_copy(_fake((2, columns), strides=(1, 2)), _fake((2, columns)))
    assert (len(tile.seen), len(linear.seen)) == ((1, 0) if tiled else (0, 1)) and tile.fit()


# --- the wrappers whose batch is cut

def _moves(noted, position, whole, step):
    """The launches' tensors at `position` start where the previous launch's items end."""
    at = whole.data_ptr()
    for grid, args, _c in noted.seen:
        assert args[position].data_ptr() == at
        at += step * grid[2]
    return True


@pytest.mark.parametrize("n,launches", [(LIMIT // 3, 1), (LIMIT // 3 + 1, 2), (86400, 4)])
def test_bilinear_and_depthwise_cut_their_batch(no_card, n, launches):
    ops, noted = no_card("linalg_wrappers", "upsample_bilinear2d_kernel")
    x = _fake((n, 3, 4, 5))
    out = ops.upsample_bilinear2d_wrapper(x, (8, 10))
    assert len(noted.seen) == launches and noted.fit() and sum(g[2] for g, _a, _c in noted.seen) == n * 3
    assert _moves(noted, 0, x, 4 * 5 * 4) and _moves(noted, 1, out, 8 * 10 * 4)
    assert [a[2] * 3 for _g, a, _c in noted.seen] == [g[2] for g, _a, _c in noted.seen]

    ops, noted = no_card("conv_wrappers", "conv_depthwise2d_kernel")
    w = _fake((3, 1, 3, 3))
    out = ops.conv_depthwise2d_wrapper(x, w, padding=1)
    assert len(noted.seen) == launches and noted.fit() and sum(g[2] for g, _a, _c in noted.seen) == n * 3
    assert _moves(noted, 0, x, 4 * 5 * 4) and _moves(noted, 2, out, 4 * 5 * 4)
    assert all(a[1].data_ptr() == w.data_ptr() for _g, a, _c in noted.seen)


@pytest.mark.parametrize("n,launches", [(65535, 1), (65536, 2), (86400, 2)])
def test_grid_sample_cuts_its_batch(no_card, n, launches):
    ops, noted = no_card("shape_wrappers", "grid_sampler_2d_kernel", home="grid_sampler")
    x, where = _fake((n, 2, 4, 4)), _fake((n, 3, 5, 2))
    out = ops.grid_sampler_2d_wrapper(x, where)
    assert len(noted.seen) == launches and noted.fit() and sum(g[2] for g, _a, _c in noted.seen) == n
    assert _moves(noted, 0, x, 2 * 16 * 4) and _moves(noted, 1, where, 30 * 4) and _moves(noted, 2, out, 30 * 4)


@pytest.mark.parametrize("k,launches", [(65535, 1), (65536, 2), (86400, 2)])
def test_argmin_cuts_the_axis_behind_the_reduced_one(no_card, k, launches):
    ops, noted = no_card("reduction_wrappers", "argmin_kernel")
    x = _fake((2, 7, k))
    ops.argmin_wrapper(x, dim=1)
    at = 0
    for grid, args, _c in noted.seen:
        assert args[0].data_ptr() == x.data_ptr() + 4 * at          # program k reads base + k, K unchanged
        assert args[1].data_ptr() == noted.seen[0][1][1].data_ptr() + 8 * at
        assert args[2:5] == (2, 7, k)
        at += grid[1]
    assert at == k and len(noted.seen) == launches and noted.fit()


@pytest.mark.parametrize("n,launches", [(65535, 1), (65536, 2), (86400, 2)])
def test_a_batched_product_cuts_its_batch(no_card, n, launches):
    ops, noted = no_card("linalg_wrappers", "baddbmm_kernel")
    noted.tile = {"BLOCK_M": 32, "BLOCK_N": 32}
    a, b, c = _fake((n, 3, 5)), _fake((n, 5, 2)), _fake((n, 3, 2))
    ops.baddbmm_wrapper(c, a, b)
    assert len(noted.seen) == launches and noted.fit() and sum(g[-1] * g[-2] for g, _a, _c in noted.seen) >= n
    starts = {t.data_ptr() for _g, args, _c in noted.seen for t in args if isinstance(t, T.Tensor)}
    for t, step in ((a, 60), (b, 40), (c, 24)):
        assert {t.data_ptr() + i * LIMIT * step for i in range(launches)} <= starts


@pytest.mark.parametrize("batch,launches", [(LIMIT // 4, 1), (LIMIT // 4 + 1, 2), (30000, 2)])
def test_the_chunked_delta_rule_cuts_its_batch(no_card, batch, launches):
    ops, prepare = no_card("gated_delta_rule_chunked", "gated_delta_rule_chunk_prepare_kernel")
    _m, state = no_card("gated_delta_rule_chunked", "gated_delta_rule_chunk_state_kernel")
    _m, output = no_card("gated_delta_rule_chunked", "gated_delta_rule_chunk_output_kernel")
    state.tile = output.tile = {"BV": 16}
    q, k, v = (_fake((batch, 5, 4, 16)) for _ in range(3))
    g, b = _fake((batch, 5, 4)), _fake((batch, 5, 4))
    out, end = ops.gated_delta_rule_chunked_wrapper(q, k, v, g, b, qk_l2norm=True, eps=1e-6, scale=0.25,
                                                    compute_dtype=DType.float32)
    for noted, axis in ((prepare, 1), (state, 1), (output, 2)):
        assert len(noted.seen) == launches and noted.fit() and sum(x[0][axis] for x in noted.seen) == batch * 4
    items = [x[0][1] // 4 for x in prepare.seen]
    for noted, position, whole, step in ((prepare, 0, k, 1280), (prepare, 1, v, 1280), (prepare, 2, g, 80),
                                         (state, 6, end, 4096), (output, 0, q, 1280), (output, 5, out, 1280)):
        assert [x[1][position].data_ptr() for x in noted.seen] == \
            [whole.data_ptr() + step * sum(items[:i]) for i in range(launches)]
    assert all(x[2]["HAS_STATE"] is False for x in state.seen)


@pytest.mark.parametrize("positions,launches", [(65535, 1), (65536, 2), (86400, 2), (2 * 65280 + 1, 3)])
def test_the_paged_gather_is_cut_on_whole_pages(no_card, positions, launches):
    ops, noted = no_card("paged_kv_quant", "paged_kv_gather_quant_int8_kernel")
    pages = -(-positions // 256)
    table = _fake((2, pages), DType.int32)
    out = ops.paged_kv_gather_quant(_fake((9, 2, 256, 32), DType.uint8), _fake((9, 2, 256)), None, table, positions, 4,
                                    DType.float32, "int8", 32)
    at = 0
    for grid, args, _c in noted.seen:
        assert at % 256 == 0 and args[2].data_ptr() == table.data_ptr() + at // 256 * 4
        assert args[3].data_ptr() == out.data_ptr() + at * 32 * 4
        at += grid[2]
    assert at == positions and len(noted.seen) == launches and noted.fit()


@pytest.mark.parametrize("name", ["triu", "tril"])
def test_wide_planes_are_masked_one_a_launch(no_card, name):
    for shape, planes in (((3, 5, 9000, 9000), 15), ((86400, 5, 6), 0)):
        ops, plane = no_card("shape_wrappers", f"{name}_kernel")
        ops, batch = no_card("shape_wrappers", f"{name}_batch_kernel")
        x = _fake(shape)
        getattr(ops, f"{name}_wrapper")(x, 1)
        assert plane.fit() and batch.fit() and (len(plane.seen), len(batch.seen)) == (planes, int(not planes))
        assert [a[0].data_ptr() for _g, a, _c in plane.seen] == \
            [x.data_ptr() + i * 9000 * 9000 * 4 for i in range(planes)]


@pytest.mark.parametrize("n", [256 * LIMIT, 256 * LIMIT + 1])
def test_the_overlap_adds_grow_their_tile(no_card, n):
    ops, noted = no_card("conv_wrappers", "unfold_backward_1d_kernel", home="unfold_op")
    ops.unfold_backward_wrapper(_fake((1, 5, 8)), [1, n], 1, 8, 4)
    (grid, _a, c), = noted.seen
    assert noted.fit() and grid[1] * c["BLOCK_SIZE"] >= n and c["BLOCK_SIZE"] == (256 if n == 256 * LIMIT else 512)


@pytest.mark.parametrize("n", [1024 * LIMIT, 1024 * LIMIT + 1])
def test_a_wide_element_wise_row_doubles_the_class_s_tile(n):
    from nbxtensor._impl.ops.elementwise_launch import ew_launch_within
    meta = class_meta(ew_bucket(n), 1024, 4)
    grid, held = ew_launch_within(7, n, meta)
    if n == 1024 * LIMIT:
        assert held is meta and tuple(grid(meta)) == (7, LIMIT)
    else:
        assert grid == (7, -(-n // 2048)) and held == {"BLOCK_SIZE": 2048, "num_warps": 4}


@pytest.mark.parametrize("side,grown", [(2040, False), (2100, True)])
def test_a_volume_pool_grows_its_tile(no_card, side, grown):
    ops, noted = no_card("conv_wrappers", "max_pool3d_forward_kernel")
    ops.max_pool3d_wrapper(_fake((1, 2, 3, side, side)), 1, 1)
    (grid, _a, c), = noted.seen
    assert noted.fit() and grid[1] == -(-side // c["BLOCK_H"]) * -(-side // c["BLOCK_W"])
    assert ((c["BLOCK_H"], c["BLOCK_W"]) != (ops._POOL_BH, ops._POOL_BW)) is \
        (-(-side // ops._POOL_BH) * -(-side // ops._POOL_BW) > LIMIT)


# --- the wrappers whose tile grows, or whose programs share the axis

@pytest.mark.parametrize("n", [64 * LIMIT, 64 * LIMIT + 1])
def test_index_select_and_addr_grow_their_columns(no_card, n):
    ops, noted = no_card("index_wrappers", "index_select_kernel")
    ops.index_select_wrapper(_fake((64, 100)), 1, _fake((n,), DType.int64))
    (grid, args, _c), = noted.seen
    assert noted.fit() and args[-2:] == ((64, 64) if n == 64 * LIMIT else (32, 128))
    assert grid[0] * args[-2] >= 64 and grid[1] * args[-1] >= n

    n = n - 32 * LIMIT
    ops, noted = no_card("elementwise_wrappers", "addr_kernel")
    ops.addr_wrapper(_fake((40, n)), _fake((40,)), _fake((n,)))
    (grid, args, _c), = noted.seen
    assert noted.fit() and args[-2:] == ((32, 32) if n == 32 * LIMIT else (16, 64))
    assert grid[0] * args[-2] >= 40 and grid[1] * args[-1] >= n


@pytest.mark.parametrize("side,grown", [(2040, False), (4096, True)])
def test_a_pool_grows_its_tile(no_card, side, grown):
    for name, wrapper in (("avg_pool2d_forward_kernel", "avg_pool2d_wrapper"),
                          ("max_pool2d_forward_kernel", "max_pool2d_wrapper")):
        ops, noted = no_card("conv_wrappers", name)
        getattr(ops, wrapper)(_fake((1, 2, side, side)), 1, 1)
        (grid, _args, c), = noted.seen
        tile = (c["BLOCK_H"], c["BLOCK_W"])
        assert noted.fit() and grid[1] == -(-side // tile[0]) * -(-side // tile[1])
        assert (tile != (ops._POOL_BH, ops._POOL_BW)) is \
            (-(-side // ops._POOL_BH) * -(-side // ops._POOL_BW) > LIMIT)
        assert grown is False or tile[0] * tile[1] >= ops._POOL_BH * ops._POOL_BW


@pytest.mark.parametrize("planes", [4 * LIMIT, 4 * LIMIT + 1, 400000])
def test_nearest_shares_the_planes_between_the_programs_there_are(no_card, planes):
    ops, noted = no_card("shape_wrappers", "upsample_nearest2d_kernel", tile=True)
    ops.upsample_nearest2d_wrapper(_fake((planes, 1, 2, 2)), (4, 4))
    ops, volume = no_card("shape_wrappers", "upsample_nearest3d_kernel", tile=True)
    ops.upsample_nearest3d_wrapper(_fake((planes, 1, 2, 2, 2)), (4, 4, 4))
    for n in (noted, volume):
        assert n.fit() and n.seen[0][0][1] == min(-(-planes // 4), LIMIT)


def test_the_smallest_depthwise_tile_is_the_kernel_s_own():
    from nbxtensor._impl.ops.depthwise_conv2d import _DEPTHWISE_CONV2D_CONFIGS as configs
    from nbxtensor.ops.tiling_sizes import DEPTHWISE_MIN_TILE
    assert DEPTHWISE_MIN_TILE == tuple(min(c.kwargs[t] for c in configs) for t in ("TH", "TW"))


@pytest.mark.parametrize("n,k,s,p", [(65535, 7, 1, 3), (65536, 7, 1, 3), (200000, 7, 1, 3), (300001, 5, 2, 2),
                                     (100000, 1, 1, 0)])
def test_a_tall_depthwise_convolution_is_cut_on_the_windows_of_the_whole_one(n, k, s, p):
    from nbxtensor.ops.tiling_sizes import depthwise_tiles
    size = lambda i: (i + 2 * p - k) // s + 1
    out = size(n)
    axis, tiles = depthwise_tiles((n, 8), (out, 8), (k, 1), (s, 1), (p, 0))
    assert bool(tiles) is (out > LIMIT) and axis == (2 if tiles else 0)
    assert [t[0] for t in tiles] == ([0] + [t[1] for t in tiles[:-1]] if tiles else [])
    assert not tiles or tiles[-1][1] == out
    for o0, o1, i0, i1, skip in tiles:
        assert skip + o1 - o0 <= size(i1 - i0) <= LIMIT
        for o, t in itertools.product((o0, o1 - 1), (0, k - 1)):
            whole, here = o * s - p + t, i0 + (skip + o - o0) * s - p + t
            assert here == whole and (i0 <= here < i1 or not 0 <= here < n)


@pytest.mark.parametrize("n,k,s,p", [
    (LIMIT * 32, 3, 1, 1),
    (LIMIT * 32 + 1, 3, 1, 1),
    (LIMIT * 32 + 50000, 5, 1, 2),
    (LIMIT * 64 + 101, 5, 2, 2),
])
def test_a_wide_depthwise_convolution_is_cut_on_the_windows_of_the_whole_one(n, k, s, p):
    from nbxtensor.ops.tiling_sizes import DEPTHWISE_MIN_TILE, depthwise_tiles
    most = LIMIT * DEPTHWISE_MIN_TILE[1]
    size = lambda i: (i + 2 * p - k) // s + 1
    out = size(n)
    axis, tiles = depthwise_tiles((8, n), (8, out), (1, k), (1, s), (0, p))
    assert bool(tiles) is (out > most) and axis == (3 if tiles else 0)
    assert [t[0] for t in tiles] == ([0] + [t[1] for t in tiles[:-1]] if tiles else [])
    assert not tiles or tiles[-1][1] == out
    for o0, o1, i0, i1, skip in tiles:
        assert skip + o1 - o0 <= size(i1 - i0) <= most
        for o, t in itertools.product((o0, o1 - 1), (0, k - 1)):
            whole, here = o * s - p + t, i0 + (skip + o - o0) * s - p + t
            assert here == whole and (i0 <= here < i1 or not 0 <= here < n)


@pytest.mark.parametrize("batch,expected_ns", [(LIMIT // 4, [LIMIT // 4]), (LIMIT // 4 + 1, [LIMIT // 4, 1])])
def test_flash_attention_cuts_its_batch_times_heads_grid(no_card, monkeypatch, batch, expected_ns):
    nheads, seq, hd = 4, 16, 32
    tile_unit = {"block_k": 32}

    # 1. m8n8k4 flash path
    ops, noted = no_card("attention_wrappers", "flash_attention_m8n8k4_kernel", home="flash_attention_m8n8k4")
    noted.tile = {"MB": 2}
    monkeypatch.setattr(ops, "_matrix_unit", lambda: {"name": "v100"})
    monkeypatch.setattr("nbxtensor.dtype.operands.matrix_unit_split_scale", lambda _u: (0, 0))
    q, k, v = (_fake((batch, nheads, seq, hd), DType.float16) for _ in range(3))
    bias = _fake((batch, nheads, seq, seq), DType.float16)
    ops._flash_m8n8k4(q, k, v, bias, 0.125, 1, tile_unit, has_bias=True)
    assert noted.fit() and [g[1] for g, _a, _c in noted.seen] == [n * nheads for n in expected_ns]
    step_q = nheads * seq * hd * 2
    assert [a[0].data_ptr() for _g, a, _c in noted.seen] == [
        q.data_ptr() + sum(expected_ns[:i]) * step_q for i in range(len(expected_ns))
    ]

    # 2. certified flash path
    ops, cert = no_card("attention_wrappers", "flash_attention_certified_kernel", home="flash_attention")
    cert.tile = {"BLOCK_M": 64}
    monkeypatch.setattr(ops._lk, "flash_tiles_certified", lambda: True)
    monkeypatch.setattr(ops._lk, "unit_flash", lambda *_a, **_k: None)
    monkeypatch.setattr(ops, "flash_route_heads", lambda *_a, **_k: 0)
    monkeypatch.setattr(ops._ew, "_get_zero_bias", lambda _d, sq, sk, _dt: _fake((sq, sk), DType.float16))
    ops.scaled_dot_product_attention_wrapper(q, k, v)
    assert cert.fit() and [g[1] for g, _a, _c in cert.seen] == [n * nheads for n in expected_ns]
    assert [a[0].data_ptr() for _g, a, _c in cert.seen] == [
        q.data_ptr() + sum(expected_ns[:i]) * step_q for i in range(len(expected_ns))
    ]

    # 3. standard flash forward path
    ops, fwd = no_card("attention_wrappers", "flash_attention_forward_kernel", home="flash_attention")
    monkeypatch.setattr(ops._lk, "flash_tiles_certified", lambda: False)
    monkeypatch.setattr(ops._lk, "unit_flash", lambda *_a, **_k: None)
    monkeypatch.setattr(ops, "flash_route_heads", lambda *_a, **_k: 0)
    monkeypatch.setattr(ops, "_sdpa_launch_meta", lambda *_a, **_k: {})
    monkeypatch.setattr(ops._nbx_launcher, "max_shared_memory_per_block", lambda *_a, **_k: None)
    ops.scaled_dot_product_attention_wrapper(q, k, v)
    assert fwd.fit() and [g[1] for g, _a, _c in fwd.seen] == [n * nheads for n in expected_ns]
    assert [a[0].data_ptr() for _g, a, _c in fwd.seen] == [
        q.data_ptr() + sum(expected_ns[:i]) * step_q for i in range(len(expected_ns))
    ]


def test_gemm_m8n8k4_slices_a_batched_bias_and_keeps_a_broadcast_bias(no_card, monkeypatch):
    ops, _ = no_card("linalg_wrappers", "baddbmm_kernel")
    seen = []

    class _RunKernel:
        def run(self, *args, grid, **kwargs):
            seen.append((tuple(int(v) for v in grid), args, kwargs))

    monkeypatch.setattr(ops, "_M8N8K4_IMPORTS", (_RunKernel(), lambda *_a: {}, lambda _u: (0, 0)))
    monkeypatch.setattr(ops, "_matrix_unit", lambda: {"name": "v100"})
    Z, M, K, N = LIMIT + 1, 3, 5, 2
    tile = {"block_m": 16, "block_n": 16, "block_k": 16, "warps_m": 1, "warps_n": 1,
            "group_m": 1, "split_a": False, "split_b": False}
    a, b, c = _fake((Z, M, K)), _fake((Z, K, N)), _fake((Z, M, N))

    batched_bias = _fake((Z, M, N))
    ops._gemm_m8n8k4(a, b, batched_bias, c, 1.0, 1.0, False, 0, tile, bias_strides=(M * N, N, 1))
    assert [g[1] for g, _a, _k in seen] == [LIMIT, 1]
    assert [args[2].data_ptr() for _g, args, _k in seen] == [
        batched_bias.data_ptr(), batched_bias.data_ptr() + LIMIT * M * N * 4
    ]

    seen.clear()
    row_bias = _fake((N,))
    ops._gemm_m8n8k4(a, b, row_bias, c, 1.0, 1.0, False, 0, tile, bias_strides=None)
    assert [g[1] for g, _a, _k in seen] == [LIMIT, 1]
    assert [args[2].data_ptr() for _g, args, _k in seen] == [row_bias.data_ptr(), row_bias.data_ptr()]


# --- the driver refuses, and a failure is named

@pytest.fixture
def a_kernel():
    handle = ctypes.c_void_p(0x4077)
    held = cuda_profile.NAMES.get(0x4077)
    cuda_profile.NAMES[0x4077] = "transpose_2d_kernel"
    yield handle
    cuda_profile.NAMES.pop(0x4077) if held is None else cuda_profile.NAMES.__setitem__(0x4077, held)


@pytest.mark.parametrize("grid,ok", [((4, 1, 65535), True), ((4, 65535, 1), True), ((86400, 1, 1), True),
                                     ((4, 1, 65536), False), ((4, 86400, 1), False), ((4, 1, 86400), False)])
def test_the_cuda_launch_refuses_a_wide_axis_before_the_driver_call(a_kernel, grid, ok):
    called = []
    bound = lambda: cuda_launch.prepare(lambda *a: called.append(a) or 0, None, dict, a_kernel, grid, (128, 1, 1), 0,
                                        [("i32", 3)], None)
    if ok:
        assert cuda_launch.dims(grid, (128, 1, 1), a_kernel) == grid + (128, 1, 1)
        bound().run(0)
        assert called[0][1:7] == grid + (128, 1, 1)
        return
    with pytest.raises(LaunchTooWide, match=r"transpose_2d_kernel.*this backend allows 65535"):
        cuda_launch.dims(grid, (128, 1, 1), a_kernel)
    assert bound() is None and called == []         # a plan's launch then goes live, where the refusal is raised


def test_a_failed_launch_names_its_kernel_grid_and_block(a_kernel):
    driver = SimpleNamespace(lib=SimpleNamespace(cuGetErrorString=lambda *_a: 0))
    check = lambda *a: launcher.CudaDriver._check(driver, *a)
    bound = cuda_launch.prepare(lambda *_a: 1, check, dict, a_kernel, (4, 1, 7), (128, 1, 1), 0,
                                [("i32", 3)], None)
    with pytest.raises(RuntimeError, match=r"transpose_2d_kernel.*\(4, 1, 7\).*\(128, 1, 1\)"):
        bound.run(0)


# --- on a card

def test_no_made_up_fault_word_is_left_behind():
    """The tests above armed bounded kernels on made-up memory."""
    assert not any(buf.data_ptr() >= 1 << 40 and buf.data_ptr() % (1 << 38) == 0
                   for buf in faults._FAULT_BUFFERS.values())


@pytest.mark.parametrize("shape", [(65535, 16, 4), (65536, 16, 4), (86400, 128, 4), (2, 3)])
def test_the_copy_on_a_card(needs_device, shape):
    x = np.arange(np.prod(shape), dtype=np.float32).reshape(shape)
    got = nbxtensor.from_numpy(x).transpose(-1, -2).numpy()
    np.testing.assert_array_equal(got, np.swapaxes(x, -1, -2))


@pytest.mark.parametrize("columns", [LIMIT * 32, LIMIT * 32 + 1])
def test_a_wide_transpose_on_a_card(needs_device, columns):
    x = np.arange(3 * columns, dtype=np.float32).reshape(columns, 3)
    got = nbxtensor.from_numpy(x).transpose(0, 1).numpy()
    np.testing.assert_array_equal(got, x.T)
