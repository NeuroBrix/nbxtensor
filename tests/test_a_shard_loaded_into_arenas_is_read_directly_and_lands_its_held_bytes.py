"""`nbxtensor.io.safetensors.load_into_arenas` reads a shard by the direct reader, card-free here (stand-in cards
`_direct_card.HostCard`, a stand-in arena per device and a host block in host bytes): each tensor lands at its held
dtype on the device the caller names (bfloat16 narrowed on the card, float32 converted on the host into a staging
slot, a stored dtype as read), a host-held tensor in its slice of the host block, a channels-innermost weight in that
layout, and with `keep` each device tensor's held form kept beside it (bfloat16 as stored, float32 converted once). On a
card that draws on host memory nothing is staged. The bytes equal what the per-tensor placement (`place_in_arena`) gives
the same stored bytes.

What this test would do if the code were wrong: a tensor on the wrong card, a host-held tensor staged, a KRSC weight in
stored order, a kept form other than `held_form`'s, an arena slice shared by two tensors - RED."""
import ctypes

import numpy as np
import pytest

from _direct_card import HostCard, RecordingReader, device_bytes, write_safetensors
from nbxtensor.dtype.convert import bf16_bits_to_f16, f32_to_bf16_bits
from nbxtensor.dtype.nbx_dtype import DType
from nbxtensor.io import direct
from nbxtensor.io import safetensors as sf

F16, BF16, F32 = DType.float16, DType.bfloat16, DType.float32


class _Arena:
    """A device arena or the host block, in host bytes: each slice its own buffer."""

    def __init__(self):
        self.buffers = []

    def alloc(self, nbytes):
        if nbytes == 0:
            return 0
        buf = np.zeros(nbytes, np.uint8)
        self.buffers.append(buf)
        return buf.ctypes.data


class _Arenas:
    def __init__(self, devices):
        self.devices = {d: _Arena() for d in devices}
        self.host = _Arena()


def _rule(stored):
    return {BF16: F16, F32: F16}.get(stored, stored)


@pytest.fixture
def shard(tmp_path):
    rng = np.random.default_rng(11)
    f32 = (rng.standard_normal((6, 700)) * 3).astype(np.float32)
    bf = f32_to_bf16_bits(rng.standard_normal(3000).astype(np.float32) * 9e4)    # past the half range too
    conv = rng.standard_normal((4, 3, 2, 2)).astype(np.float16)
    tensors = {"a.bf16": ("BF16", (3000,), bf.tobytes()), "b.f32": ("F32", f32.shape, f32.tobytes()),
               "c.f16": ("F16", (5, 7), rng.standard_normal(35).astype(np.float16).tobytes()),
               "d.i64": ("I64", (9,), np.arange(9, dtype=np.int64).tobytes()),
               "e.host": ("F32", (300,), f32.reshape(-1)[:300].tobytes()),
               "f.conv": ("F16", conv.shape, conv.tobytes()),
               "g.empty": ("F32", (0,), b"")}
    path = tmp_path / "s.safetensors"
    start = write_safetensors(path, tensors, gaps={"c.f16": 70_000})
    import json
    import struct
    raw = path.read_bytes()
    header = json.loads(raw[8:8 + struct.unpack("<Q", raw[:8])[0]])
    want = {"a.bf16": bf16_bits_to_f16(bf, saturate=True).tobytes(), "b.f32": f32.astype(np.float16).tobytes(),
            "c.f16": tensors["c.f16"][2], "d.i64": tensors["d.i64"][2],
            "e.host": f32.reshape(-1)[:300].astype(np.float16).tobytes(),
            "f.conv": np.ascontiguousarray(conv.transpose(0, 2, 3, 1)).tobytes(), "g.empty": b""}
    return path, header, start, tensors, want


@pytest.fixture
def cards(monkeypatch):
    made = {}

    def card(index, unified=False):
        made.setdefault(index, HostCard(unified=unified, index=index))
        return made[index]

    def memcpy(dst, src, nbytes, kind=3):
        assert kind == 1
        ctypes.memmove(dst, src, nbytes)

    def half(ptr, count, device_idx):
        bits = np.ctypeslib.as_array((ctypes.c_uint16 * count).from_address(ptr))
        bf16_bits_to_f16(bits.copy(), out=bits.view(np.float16), saturate=True)

    monkeypatch.setattr(sf.DeviceAllocator, "memcpy", staticmethod(memcpy))
    monkeypatch.setattr(sf, "half_in_place", half)
    monkeypatch.setattr("nbxtensor.device.select", lambda index: None)
    return made, card


def _load(shard, cards, monkeypatch, unified=False, keep=None, chunk=4096):
    path, header, start, _, _ = shard
    made, card = cards
    monkeypatch.setattr(direct, "_Card", lambda index: card(index, unified))
    arenas = _Arenas([0, 1])
    reader = RecordingReader()
    out = sf.load_into_arenas(str(path), header, start, reader=reader, arenas=arenas, held_dtype=_rule,
                              devices={"b.f32": 1, "c.f16": 1}, default_device=0, chunk_bytes=chunk, slots=2,
                              host_keys={"e.host"}, krsc={"f.conv"}, keep=keep)
    reader.close()
    return out, arenas, made


@pytest.mark.parametrize("unified", [False, True])
@pytest.mark.parametrize("chunk", [4096, 1 << 20])
def test_each_tensor_lands_its_held_bytes_where_the_caller_said(shard, cards, monkeypatch, unified, chunk):
    _, _, _, _, want = shard
    out, arenas, made = _load(shard, cards, monkeypatch, unified=unified, chunk=chunk)
    assert {k: device_bytes(t) for k, t in out.items()} == want
    assert {k: (t.nbx_dtype, t._device, t._device_idx) for k, t in out.items() if k != "e.host"} == {
        "a.bf16": (F16, "cuda", 0), "b.f32": (F16, "cuda", 1), "c.f16": (F16, "cuda", 1), "d.i64": (DType.int64,
                                                                                                    "cuda", 0),
        "f.conv": (F16, "cuda", 0), "g.empty": (F16, "cuda", 0)}
    assert out["e.host"]._device == "cpu" and out["e.host"].nbx_dtype == F16
    assert tuple(out["f.conv"].stride()) == (12, 1, 6, 3)
    for card in made.values():
        staged = any(e[0] == "pinned" for e in card.log)
        assert staged is not unified
        assert set(card.events) == card.waited
    owned = [t.data_ptr() for t in out.values() if t.nbytes()]
    assert len(set(owned)) == len(owned)


def test_a_kept_piece_holds_each_device_tensor_s_held_form(shard, cards, monkeypatch):
    path, header, start, tensors, want = shard
    keep = {}
    out, arenas, _ = _load(shard, cards, monkeypatch, keep=keep)       # the arenas hold the bytes
    assert {k: device_bytes(t) for k, t in out.items()} == want
    assert sorted(keep) == ["a.bf16", "b.f32", "c.f16", "d.i64", "f.conv", "g.empty"]
    for k, (raw, shape, dtype) in keep.items():
        code, _, stored = tensors[k]
        sdt = sf.SF_DTYPE_INFO[code][1]
        h_raw, h_dtype, _ = sf.held_form(stored, shape, sdt, sf.SF_DTYPE_INFO[code][0], _rule(sdt), None)
        assert (bytes(memoryview(raw).cast("B")), dtype) == (bytes(memoryview(h_raw).cast("B")), h_dtype), k
    assert keep["a.bf16"][2] == BF16 and keep["b.f32"][2] == F16
