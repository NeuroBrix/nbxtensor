"""Every weight read of `nbxtensor.io` but the mapped-shard views (`mapped_view`, `mapped_shards.ShardMaps`, kept for
the zero-copy expert views an application maps on purpose) reads by positioned reads and maps no file: with
`mmap.mmap` and `numpy.memmap` made to raise, the direct reader (host, staged and unified paths), `load_into_arenas`,
`fp16_range_scan`, `bf16_abs_maxima` and `stack_shards` / `concat_shards` still give their bytes.

What this test would do if the code were wrong: any of them mapping its file (a page fault per page, a commit charge
for the whole file on Windows) - RED, on the raise."""
import ctypes
import json
import mmap
import struct

import numpy as np
import pytest

from _direct_card import HostCard, RecordingReader, device_bytes, write_safetensors
from nbxtensor.dtype.convert import f32_to_bf16_bits
from nbxtensor.dtype.nbx_dtype import DType
from nbxtensor.io import direct, read_safetensors
from nbxtensor.io import safetensors as sf


class Mapped(AssertionError):
    pass


@pytest.fixture
def no_mapping(monkeypatch):
    def refuse(*args, **kwargs):
        raise Mapped("a file was mapped")
    monkeypatch.setattr(mmap, "mmap", refuse)
    monkeypatch.setattr(np, "memmap", refuse)
    with pytest.raises(Mapped):                       # the guard itself bites
        np.memmap(__file__, dtype=np.uint8, mode="r")


@pytest.fixture
def shard(tmp_path):
    rng = np.random.default_rng(5)
    f32 = rng.standard_normal(5000).astype(np.float32)
    bf = f32_to_bf16_bits(f32 * 3)
    tensors = {"bf": ("BF16", (5000,), bf.tobytes()), "f32": ("F32", (5000,), f32.tobytes()),
               "f16": ("F16", (50, 2), f32[:100].astype(np.float16).tobytes())}
    path = tmp_path / "m.safetensors"
    start = write_safetensors(path, tensors)
    raw = path.read_bytes()
    header = json.loads(raw[8:8 + struct.unpack("<Q", raw[:8])[0]])
    return path, header, start, {k: v[2] for k, v in tensors.items()}


@pytest.mark.parametrize("where", ["host", "staged", "unified"])
def test_the_direct_reader_maps_nothing(shard, no_mapping, where):
    path, _, _, want = shard
    card = None if where == "host" else HostCard(unified=where == "unified")
    reader = RecordingReader(card)
    got = read_safetensors(path, device="cpu" if where == "host" else "cuda:0", reader=reader, chunk_bytes=8192,
                           slots=2, _card=card)
    reader.close()
    assert {k: device_bytes(t) for k, t in got.items()} == want


def test_load_into_arenas_maps_nothing(shard, no_mapping, monkeypatch):
    path, header, start, want = shard
    bufs = []

    class Arena:
        def alloc(self, n):
            bufs.append(np.zeros(n, np.uint8))
            return bufs[-1].ctypes.data

    arenas = type("A", (), {"devices": {0: Arena()}, "host": Arena()})()
    monkeypatch.setattr(direct, "_Card", lambda index: HostCard(index=index))
    monkeypatch.setattr(sf.DeviceAllocator, "memcpy", staticmethod(lambda d, s, n, kind=3: ctypes.memmove(d, s, n)))
    monkeypatch.setattr("nbxtensor.device.select", lambda index: None)
    reader = RecordingReader()
    out = sf.load_into_arenas(str(path), header, start, reader=reader, arenas=arenas, held_dtype=lambda s: s,
                              devices={}, default_device=0, chunk_bytes=4096, slots=2, host_keys={"f16"},
                              keep={})
    reader.close()
    assert {k: device_bytes(t) for k, t in out.items()} == want


def test_the_scans_and_the_shard_builders_map_nothing(shard, no_mapping):
    path, header, start, want = shard
    scan = sf.fp16_range_scan([path])
    assert scan.fits and scan.scanned == 10_100
    maxima = {k: (n, top) for k, n, top in sf.bf16_abs_maxima(path, header, start)}
    assert maxima["bf"][0] == 5000
    assert maxima["bf"][1] == float(np.abs((np.frombuffer(want["bf"], np.uint16).astype(np.uint32) << 16)
                                           .view(np.float32)).max())
    stacked = sf.stack_shards([sf.ShardRef(str(path), "f32"), sf.ShardRef(str(path), "f32")], 0)
    assert device_bytes(stacked) == want["f32"] * 2
    joined = sf.concat_shards([sf.ShardRef(str(path), "f16"), sf.ShardRef(str(path), "f16")], 1)
    f16 = np.frombuffer(want["f16"], np.float16).reshape(50, 2)
    assert device_bytes(joined) == np.concatenate([f16, f16], 1).tobytes()     # strided slices: through a buffer
    assert joined.nbx_dtype == DType.float16
