"""nbxtensor.dtype.convert: the one place bfloat16 meets float32 and float16 on the host."""
import numpy as np
import pytest

from nbxtensor.dtype import convert as C


def _every_pattern():
    return np.arange(2 ** 16, dtype=np.uint32).astype(np.uint16)


def test_widening_is_exact_and_round_trips():
    bits = _every_pattern()
    f = C.bf16_bits_to_f32(bits)
    finite = np.isfinite(f)
    assert np.array_equal(C.f32_to_bf16_bits(f[finite]), bits[finite])


def test_rounding_is_nearest_even():
    # 1 + 2^-8 sits exactly between two bf16 values (1 and 1 + 2^-7): ties to the even one, 1.0
    half = np.array([1 + 2 ** -8, 1 + 3 * 2 ** -8], dtype=np.float32)
    got = C.bf16_bits_to_f32(C.f32_to_bf16_bits(half))
    assert got.tolist() == [1.0, 1 + 2 ** -6]


def test_every_nan_becomes_torchs_quiet_nan():
    """torch/headeronly/util/BFloat16.h round_to_nearest_even: `if (std::isnan(src)) return UINT16_C(0x7FC0);`
    - the sign of a NaN is not kept."""
    nans = np.array([0x7FC00000, 0xFFC00000, 0x7F800001, 0xFF800001], dtype=np.uint32).view(np.float32)
    assert C.f32_to_bf16_bits(nans).tolist() == [0x7FC0] * 4


def test_narrowing_to_half_is_widening_then_numpys_cast():
    bits = _every_pattern()
    want = C.bf16_bits_to_f32(bits).astype(np.float16)
    assert np.array_equal(C.bf16_bits_to_f16(bits).view(np.uint16), want.view(np.uint16))
    out = np.empty(bits.size, dtype=np.float16)
    C.bf16_bits_to_f16(bits[:100], out=out[:100])
    assert np.array_equal(out[:100].view(np.uint16), want[:100].view(np.uint16))


def test_the_void_carrier_is_read_and_anything_else_refused():
    bits = np.array([0x3F80, 0x4000], dtype=np.uint16)
    assert C.bf16_bits_to_f32(bits.view("V2")).tolist() == [1.0, 2.0]
    with pytest.raises(TypeError, match="bfloat16 host carrier"):
        C.bf16_bits_to_f32(np.zeros(2, dtype=np.float32))


def test_the_rounding_streams_beyond_one_step():
    a = np.random.default_rng(1).standard_normal(3 * (1 << 18) + 5).astype(np.float32)
    ref = ((a.view(np.uint32) + 0x7FFF + ((a.view(np.uint32) >> 16) & 1)) >> 16).astype(np.uint16)
    assert np.array_equal(C.f32_to_bf16_bits(a), ref)


def test_the_largest_magnitude_ignores_nan_and_reads_infinity():
    bits = C.f32_to_bf16_bits(np.array([1.0, -70000.0, np.nan, 3.0], dtype=np.float32))
    assert C.bf16_abs_max(bits) == float(C.bf16_bits_to_f32(bits)[1].__abs__())
    assert C.bf16_abs_max(np.array([0x7F80], dtype=np.uint16)) == float("inf")


@pytest.mark.parametrize("saturate", [False, True])
def test_bf16_to_f16_lut_matches_oracle_all_65536_patterns_and_blocks(saturate):
    """All 65 536 uint16 patterns match widening->cast(+clip) bit-for-bit, with and without out=, across _STEP blocks."""
    bits = _every_pattern()
    wide = C.bf16_bits_to_f32(bits)
    want = np.empty(bits.size, dtype=np.float16)
    with np.errstate(over="ignore"):
        np.copyto(want, wide, casting="unsafe")
    if saturate:
        np.clip(want, -C._F16_MAX, C._F16_MAX, out=want)

    got = C.bf16_bits_to_f16(bits, saturate=saturate)
    assert np.array_equal(got.view(np.uint16), want.view(np.uint16))

    # Multi-_STEP array with out=
    big_bits = np.tile(bits, 5)
    assert big_bits.size > C._STEP
    big_out = np.empty(big_bits.size, dtype=np.float16)
    res = C.bf16_bits_to_f16(big_bits, out=big_out, saturate=saturate)
    assert res is big_out
    assert np.array_equal(big_out.view(np.uint16), np.tile(want.view(np.uint16), 5))

    # Aliased out= sharing memory with bits (exact in-place and shifted overlap)
    inplace = big_bits.copy()
    C.bf16_bits_to_f16(inplace, out=inplace.view(np.float16), saturate=saturate)
    assert np.array_equal(inplace, np.tile(want.view(np.uint16), 5))

    overlap = np.empty(big_bits.size + 16, dtype=np.uint16)
    overlap[:big_bits.size] = big_bits
    C.bf16_bits_to_f16(overlap[:big_bits.size], out=overlap[8:8 + big_bits.size].view(np.float16), saturate=saturate)
    assert np.array_equal(overlap[8:8 + big_bits.size], np.tile(want.view(np.uint16), 5))


def test_bf16_abs_max_integer_edges_nan_inf_empty_and_multiblock():
    """bf16_abs_max ignores all NaNs, returns inf for +/-inf, 0.0 for empty/all-NaN, and scans past _STEP."""
    assert C.bf16_abs_max(np.empty(0, dtype=np.uint16)) == 0.0
    all_nans = np.array([0x7F81, 0x7FC0, 0x7FFF, 0xFF81, 0xFFC0, 0xFFFF], dtype=np.uint16)
    assert C.bf16_abs_max(all_nans) == 0.0
    # Negative infinity (-inf = 0xFF80) -> +inf
    assert C.bf16_abs_max(np.array([0x3F80, 0xFF80, 0x7FC0], dtype=np.uint16)) == float("inf")
    # Largest finite bf16 (0x7F7F) alongside NaNs
    neg_max = np.array([0x7FC0, 0xFF7F, 0xFFFF, 0x3F80], dtype=np.uint16)
    expected_max = float(np.uint32(0x7F7F << 16).view(np.float32))
    assert C.bf16_abs_max(neg_max) == expected_max
    # Multi-_STEP array with peak in the last block and NaNs in every block
    n = 2 * C._STEP + 17
    arr = np.full(n, 0x3F80, dtype=np.uint16)  # 1.0
    arr[10] = 0x7FC0                           # NaN in block 0
    arr[C._STEP + 5] = 0xFFFF                  # -NaN in block 1
    arr[-1] = 0xC780                           # -65536.0 in last block
    assert C.bf16_abs_max(arr) == 65536.0


def test_bf16_abs_max_peak_memory_is_bounded_by_one_step():
    """bf16_abs_max allocates at most one uint16 _STEP buffer regardless of input size."""
    import tracemalloc
    n = 4 * C._STEP + 3
    arr = np.full(n, 0x3F80, dtype=np.uint16)
    tracemalloc.start()
    try:
        top = C.bf16_abs_max(arr)
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    assert top == 1.0
    assert peak <= 2 * C._STEP + (64 << 10), f"peak {peak} exceeds one uint16 _STEP buffer ({2 * C._STEP})"


def test_direct_host_conversion_uses_process_cores_not_disk_reader_width(monkeypatch, tmp_path):
    """io.direct host conversion uses the cores offered to the process, never the disk reader's width."""
    import json, struct
    from nbxtensor import DType
    from nbxtensor.io import Reader, direct, read_safetensors
    from nbxtensor.io import safetensors as sf

    seen_widths = []
    real_convert = sf.convert_into

    def spy_convert(raw, stored, held, out, io=None):
        seen_widths.append(None if io is None else io[0])
        return real_convert(raw, stored, held, out, io)

    monkeypatch.setattr(sf, "convert_into", spy_convert)
    monkeypatch.setattr(direct, "_convert_workers", lambda: 6)

    arr = C.f32_to_bf16_bits(np.linspace(-2.0, 2.0, 1024, dtype=np.float32))
    raw = arr.tobytes()
    header = json.dumps({"w": {"dtype": "BF16", "shape": [1024], "data_offsets": [0, len(raw)]}}).encode()
    p = tmp_path / "m.safetensors"
    p.write_bytes(struct.pack("<Q", len(header)) + header + raw)

    # Disk reader has width=1 (ceiling=1), yet host conversion must get width=6 (process cores).
    reader = Reader(ceiling=1)
    try:
        assert reader.width == 1
        out = read_safetensors(p, device="cpu", reader=reader, chunk_bytes=1 << 20, slots=2,
                               hold_as=lambda dt: DType.float16)
    finally:
        reader.close()
    assert seen_widths == [6], f"expected conversion width 6 (process cores), got {seen_widths}"
    want = C.bf16_bits_to_f16(arr, saturate=True)
    assert np.array_equal(out["w"].numpy().view(np.uint16), want.view(np.uint16))
