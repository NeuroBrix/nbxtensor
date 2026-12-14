"""The mechanisms that leave the Triton engine, as the library's own - `tile_starts`, the two
host allocation switches, `ParkedTensor`, `unary_`, `LayerPrefetcher`, `BlockRatchet`, `load_into_arenas`.

Each is the library's logic moved (engine ff9adef40); campagnes/2026-12-07_sep_a/lot3/equal_to_engine.py ran every one
beside the library function it replaces on the same inputs, 53 cases, 0 differ. These tests hold the library to the
same answers without the library: the library's `tile_starts` answers are embedded below, the others are checked against
what they must compute (the input's bytes back, the activation computed out of place, the stored bytes at their held
dtype). Seen red on main c8823e1: none of these names exists there."""
import json
import platform
import struct

import numpy as np
import pytest

from nbxtensor.dtype.nbx_dtype import DType
from nbxtensor.tensor import Tensor


# --- tile_starts: the library's `TilingEngine._compute_axis_positions` answers (ff9adef40) --------------------------
ENGINE_TILE_STARTS = [
    (0, 8, 4, [0]),
    (5, 8, 4, [0]),
    (8, 8, 4, [0]),
    (9, 8, 4, [0, 1]),
    (100, 32, 24, [0, 24, 48, 68]),
    (130, 64, 48, [0, 48, 66]),
    (128, 64, 64, [0, 64]),
    (129, 64, 64, [0, 64, 65]),
    (7, 1, 5, [0, 5, 6]),
    (200, 128, 96, [0, 72]),
]


@pytest.mark.parametrize("extent,tile,stride,want", ENGINE_TILE_STARTS)
def test_tile_starts_answers_as_the_engine_did(extent, tile, stride, want):
    from nbxtensor._impl.ops.tiles import tile_starts
    assert tile_starts(extent, tile, stride) == want


def test_every_tile_fits_and_the_last_is_flush_with_the_edge():
    from nbxtensor._impl.ops.tiles import tile_starts
    for extent in range(1, 300):
        for tile, stride in ((16, 8), (64, 48), (7, 7)):
            s = tile_starts(extent, tile, stride)
            assert s == sorted(set(s)) and s[0] == 0 and s[-1] == max(0, extent - tile)


# --- the host allocation switches ---------------------------------------------------------------------------------
@pytest.fixture
def fresh_switches(monkeypatch):
    from nbxtensor.memory import host
    monkeypatch.setattr(host, "_set", {})
    return host


def test_the_mmap_threshold_is_set_once(fresh_switches):
    host = fresh_switches
    glibc = platform.libc_ver()[0] == "glibc"
    assert host.set_mmap_threshold(1 << 20) == ((1 << 20) if glibc else None)
    assert host.set_mmap_threshold(1 << 20) == ((1 << 20) if glibc else None)
    with pytest.raises(host.HostSwitchAlreadySet, match="mmap_threshold"):
        host.set_mmap_threshold(1 << 21)
    for bad in (0, -1, 1.5, True, "1"):
        with pytest.raises(ValueError):
            host.set_mmap_threshold(bad)


def test_the_huge_page_switch_is_numpys_and_set_once(fresh_switches):
    host = fresh_switches
    ma = np._core.multiarray if hasattr(np, "_core") else np.core.multiarray
    before = ma._set_madvise_hugepage(False)          # the switch returns the state it replaces
    ma._set_madvise_hugepage(before)
    try:
        assert host.set_huge_pages(not before) is (not before)
        assert ma._set_madvise_hugepage(not before) is (not before)   # numpy now holds it
        assert host.set_huge_pages(not before) is (not before)
        with pytest.raises(host.HostSwitchAlreadySet, match="huge_pages"):
            host.set_huge_pages(before)
        with pytest.raises(ValueError):
            host.set_huge_pages(1)
    finally:
        ma._set_madvise_hugepage(before)


# --- the in-place activations ---------------------------------------------------------------------------------------
def test_the_in_place_activations_are_the_seven_element_wise_ones():
    from nbxtensor._impl.ops.inplace import INPLACE_SAFE, unary_
    assert INPLACE_SAFE == {"leaky_relu", "relu", "silu", "gelu", "hardswish", "elu", "mish"}
    with pytest.raises(ValueError, match="softmax"):
        unary_("softmax", object(), min_bytes=1)


@pytest.mark.parametrize("name", ["leaky_relu", "relu", "silu", "gelu", "hardswish", "elu", "mish"])
@pytest.mark.parametrize("big", [True, False])
@pytest.mark.parametrize("strided", [False, True])
def test_unary_writes_into_its_input_only_when_big_and_contiguous(name, big, strided):
    from nbxtensor._impl.ops import wrappers
    from nbxtensor._impl.ops.inplace import unary_
    rng = np.random.default_rng(20261207)
    a = rng.uniform(-4, 4, (16, 3 * 1024 + 7)).astype(np.float32)
    a[0, :3] = (0.0, -0.0, -3.5)
    want = wrappers.function(name)(Tensor.from_numpy(a, device=0)).numpy()
    x = Tensor.from_numpy(a, device=0)
    x = x.t() if strided else x
    y = unary_(name, x, min_bytes=1 if big else 1 << 40)
    assert (y.data_ptr() == x.data_ptr()) is (big and not strided)
    got = y.numpy()
    assert (got.T if strided else got).tobytes() == want.tobytes()


# --- ParkedTensor ---------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("dt", [np.float32, np.float16, np.int64])
def test_a_parked_tensor_comes_back_once_with_its_bytes(dt):
    from nbxtensor.memory.parked import AlreadyUploaded, ParkedTensor
    a = (np.arange(3 * 5 * 7) - 50).reshape(3, 5, 7).astype(dt)
    t = Tensor.from_numpy(a, device=0)
    p = ParkedTensor(t)
    assert p.shape == (3, 5, 7) and p.dtype == t.dtype and p.nbytes() == 0
    del t
    back = p.upload()
    assert back._device == "cuda" and back.numpy().tobytes() == a.tobytes()
    with pytest.raises(AlreadyUploaded):
        p.upload()


# --- LayerPrefetcher and BlockRatchet -----------------------------------------------------------------------------
def _host_weights(seed, pinned=("w0",)):
    rng = np.random.default_rng(seed)
    arrs = {f"w{i}": rng.standard_normal((17, 33)).astype(np.float16) for i in range(3)}
    hosts = {k: Tensor.from_numpy(v, device=0).to_host(pinned=k in pinned) for k, v in arrs.items()}
    return arrs, hosts


@pytest.mark.parametrize("depth", [0, 2])
def test_the_prefetcher_copies_each_key_once_to_the_device(depth):
    from nbxtensor.backend.device_facts import host_shares_memory_with_device
    from nbxtensor.memory.prefetch import LayerPrefetcher
    with LayerPrefetcher(depth, "cuda:0") as lp:
        assert bool(lp.copy_stream_handle) is (depth > 0 and not host_shares_memory_with_device())
        for key in range(3):
            arrs, hosts = _host_weights(key)
            first = lp.prefetch(key, {**hosts, "none": None})
            assert lp.prefetch(key, hosts) is first and "none" not in first
            got = lp.wait(key)
            assert all(got[k]._device == "cuda" and got[k].numpy().tobytes() == arrs[k].tobytes() for k in arrs)
        assert lp.next_keys([0, 1, 2, 3, 4], 1) == ([2, 3] if depth == 2 else [])
        lp.drop(1)
        assert lp.cached_keys == (0, 2)
        lp.clear(keep=[2])
        assert lp.cached_keys == (2,)
    assert lp.copy_stream_handle == 0 and len(lp) == 0


def test_the_prefetcher_refuses_a_negative_depth_and_a_device_without_ordinal():
    from nbxtensor.memory.prefetch import LayerPrefetcher
    with pytest.raises(ValueError, match="depth"):
        LayerPrefetcher(-1, 0)
    with pytest.raises(ValueError, match="ordinal"):
        LayerPrefetcher(0, "cuda:x")


def test_the_block_ratchet_streams_blocks_and_keeps_the_resident_ones():
    from nbxtensor.memory.block_ratchet import BlockRatchet
    from nbxtensor.memory.prefetch import LayerPrefetcher
    blocks = {b: _host_weights(10 + b) for b in range(4)}
    r = BlockRatchet(LayerPrefetcher(1, 0), {b: h for b, (_, h) in blocks.items()}, resident={0})
    assert r.prefetch(99) is None
    for b in range(4):
        r.prefetch(b)
        got = r.wait(b)
        assert all(got[k].numpy().tobytes() == blocks[b][0][k].tobytes() for k in got)
    assert r.on_device(2) is not None and sorted(r.blocks_on_device) == [0, 1, 2, 3]
    assert set(r.host_originals(2)) == {"w0", "w1", "w2"} and r.host_originals(2)["w1"]._device == "cpu"
    assert sorted(r.streamed_on_device()) == [1, 2, 3]
    for b in r.streamed_on_device():
        assert r.evict(b) is True
    assert r.evict(3) is False
    r.end_pass()
    assert r.blocks_on_device == [0] and r.prefetcher.cached_keys == (0,)
    r.close()
    assert r.blocks_on_device == []


# --- load_into_arenas -----------------------------------------------------------------------------------------------
def test_load_into_arenas_places_each_tensor_at_its_held_dtype(tmp_path):
    from nbxtensor import memory as M
    from nbxtensor.dtype.convert import f32_to_bf16_bits
    from nbxtensor.io.reader import Reader
    from nbxtensor.errors import ReadRefused
    from nbxtensor.io.safetensors import load_into_arenas
    rng = np.random.default_rng(1927)
    f32 = rng.standard_normal((3, 4, 5)).astype(np.float32)
    tensors = {"a.f32": ("F32", f32), "b.f16": ("F16", rng.standard_normal((5, 7)).astype(np.float16)),
               "c.i64": ("I64", rng.integers(-9, 9, (11,)).astype(np.int64)),
               "d.host": ("F32", f32 * 2), "skipped": ("F32", f32)}
    hdr, blob, off = {}, b"", 0
    for k, (sd, arr) in tensors.items():
        b = arr.tobytes()
        hdr[k] = {"dtype": sd, "shape": list(arr.shape), "data_offsets": [off, off + len(b)]}
        blob, off = blob + b, off + len(b)
    hj = json.dumps(hdr).encode()
    path = tmp_path / "shard.safetensors"
    path.write_bytes(struct.pack("<Q", len(hj)) + hj + blob)
    held = {DType.float32: DType.float16}          # the caller's rule: fp32 held at fp16, the rest as stored
    m = M.weight_arenas()
    m.reserve(0, 1 << 16)
    m.reserve_host(1 << 12)
    m.allocate()
    w = load_into_arenas(str(path), hdr, 8 + len(hj), reader=Reader(2), arenas=m,
                         held_dtype=lambda s: held.get(s, s), devices={}, default_device=0, chunk_bytes=4096, slots=2,
                         host_keys={"d.host"}, only={"a.f32", "b.f16", "c.i64", "d.host"})
    assert sorted(w) == ["a.f32", "b.f16", "c.i64", "d.host"]
    assert w["a.f32"].nbx_dtype == DType.float16 and w["a.f32"]._device == "cuda"
    assert w["a.f32"].numpy().tobytes() == f32.astype(np.float16).tobytes()
    assert w["b.f16"].numpy().tobytes() == tensors["b.f16"][1].tobytes()
    assert w["c.i64"].numpy().tobytes() == tensors["c.i64"][1].tobytes()
    assert w["d.host"]._device == "cpu" and w["d.host"].numpy().tobytes() == (f32 * 2).astype(np.float16).tobytes()
    del w, m
    bad = {"z": {"dtype": "Q7", "shape": [1], "data_offsets": [0, 1]}}      # its own shard: no range overlaps it
    bj = json.dumps(bad).encode()
    bad_path = tmp_path / "unknown.safetensors"
    bad_path.write_bytes(struct.pack("<Q", len(bj)) + bj + b"\0")
    m = M.weight_arenas()
    m.reserve(0, 1 << 12)
    m.allocate()
    with pytest.raises(ReadRefused, match="stores 'z' as 'Q7'"):
        load_into_arenas(str(bad_path), bad, 8 + len(bj), reader=Reader(1), arenas=m, held_dtype=lambda s: s,
                         devices={}, default_device=0, chunk_bytes=4096, slots=2, only={"z"})
