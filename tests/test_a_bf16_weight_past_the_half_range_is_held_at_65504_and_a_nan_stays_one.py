"""bfloat16 held as float16 by a weight loader saturates: a value past float16's range, an infinity included, is held
at +-65504, clamped once converted, in float16, where 65504 is exact; a NaN stays a NaN. In bfloat16 the bound itself
is not representable (65504 rounds to 65536, which converts to an infinity), so a clamp made there leaves every value
from 65520 up an infinity. The host rule (`dtype.convert.bf16_bits_to_f16(saturate=True)`) is the conversion of every
loader of the library: the direct reader on the host, staged to a card, and on a unified card; `load_to_pinned_host`;
`held_form` (which keeps bfloat16 as stored for the card to narrow). Without `saturate` the narrowing is numpy's cast
(a graph constant keeps an infinity it was written with).

What this test would do if the code were wrong: the clamp dropped, made in bfloat16, or applied to a NaN; the loaders
narrowing without it - RED."""
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest

from _direct_card import HostCard, RecordingReader, device_bytes, write_safetensors
from nbxtensor.dtype.convert import bf16_bits_to_f16
from nbxtensor.dtype.nbx_dtype import DType
from nbxtensor.io import read_safetensors
from nbxtensor.io import safetensors as sf

# bf16 patterns -> the float16 the loaders hold them at
EDGES = {
    0x477F: 65280.0,           # the largest bf16 below the fp16 bound: exact in fp16
    0x4780: 65504.0,           # 65536: past the bound, an fp16 infinity once converted -> held at the bound
    0x477F | 0x8000: -65280.0,
    0xC780: -65504.0,          # -65536
    0x7F7F: 65504.0,           # bf16's largest finite (3.39e38)
    0xFF7F: -65504.0,
    0x7F80: 65504.0,           # +inf
    0xFF80: -65504.0,          # -inf
    0x3F80: 1.0,
    0x0000: 0.0,
    0x8000: -0.0,
    0x3380: float(np.float16(2.0 ** -24)),   # fp16's smallest subnormal, exact
}
NANS = [0x7FC0, 0xFFC0, 0x7F81]


def _bits():
    return np.array(list(EDGES) + NANS, dtype=np.uint16)


def test_the_host_rule_holds_the_bound_and_keeps_nan():
    got = bf16_bits_to_f16(_bits(), saturate=True)
    assert got[:len(EDGES)].tolist() == list(EDGES.values())
    assert np.signbit(got[list(EDGES).index(0x8000)])
    assert np.isnan(got[len(EDGES):]).all()


def test_without_saturate_the_narrowing_keeps_its_infinities():
    with np.errstate(over="ignore"):
        got = bf16_bits_to_f16(_bits())
    assert got[list(EDGES).index(0x4780)] == np.inf and got[list(EDGES).index(0xFF80)] == -np.inf


def test_a_clamp_in_bfloat16_would_not_hold_the_bound():
    """The reason the clamp is made in float16: 65504 has no bfloat16; the nearest is 65536, an fp16 infinity."""
    from nbxtensor.dtype.convert import f32_to_bf16_bits
    bound_in_bf16 = f32_to_bf16_bits(np.array([65504.0], np.float32))
    with np.errstate(over="ignore"):
        assert bf16_bits_to_f16(bound_in_bf16)[0] == np.inf


@pytest.mark.parametrize("where", ["host", "staged", "unified"])
def test_the_direct_reader_holds_the_edges(tmp_path, where):
    path = tmp_path / "edges.safetensors"
    bits = _bits()
    write_safetensors(path, {"w": ("BF16", (bits.size,), bits.tobytes())})
    card = None if where == "host" else HostCard(unified=where == "unified")
    reader = RecordingReader(card)
    got = read_safetensors(path, device="cpu" if where == "host" else "cuda:0", reader=reader, chunk_bytes=4096,
                           slots=2, hold_as=lambda d: DType.float16 if d == DType.bfloat16 else d, _card=card)
    reader.close()
    held = np.frombuffer(device_bytes(got["w"]), np.float16)
    assert held[:len(EDGES)].tolist() == list(EDGES.values())
    assert np.isnan(held[len(EDGES):]).all()


def test_the_pinned_host_load_and_the_held_form_narrow_alike(monkeypatch):
    bits = _bits()
    pool = ThreadPoolExecutor(2)
    try:
        dest = {}

        def host_destination(shape, dtype, arena):
            from nbxtensor.tensor import Tensor
            from nbxtensor.shape import contiguous_strides
            buf = dest.setdefault("w", np.zeros(int(np.prod(shape)) * 2, np.uint8))
            return Tensor(buf.ctypes.data, tuple(shape), contiguous_strides(tuple(shape)), dtype, "cpu",
                          owns_data=False, base=buf)

        monkeypatch.setattr(sf, "_host_destination", host_destination)
        t = sf.load_to_pinned_host(bits.tobytes(), (bits.size,), DType.bfloat16, DType.float16, (2, pool))
        held = np.frombuffer(device_bytes(t), np.float16)
        assert held[:len(EDGES)].tolist() == list(EDGES.values()) and np.isnan(held[len(EDGES):]).all()
        raw, dtype, _ = sf.held_form(bits.tobytes(), (bits.size,), DType.bfloat16, None, DType.float16, (2, pool))
        assert dtype == DType.bfloat16 and raw == bits.tobytes()    # the card narrows it, saturating (half_in_place)
    finally:
        pool.shutdown()
