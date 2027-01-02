"""nbxtensor.dtype.convert: the one place bfloat16 meets float32 and float16 on the host."""
import numpy as np
import pytest

from nbxtensor.dtype import convert as C


def _every_pattern():
    return np.arange(2 ** 16, dtype=np.uint32).astype(np.uint16)


def _numpys_half(bits):
    """numpy's cast of the widened values; a NaN's bits, which a processor's own cast may set quiet, by the rule."""
    with np.errstate(over="ignore", invalid="ignore"):
        half = C.bf16_bits_to_f32(bits).astype(np.float16)
    nan = (bits & 0x7FFF) > 0x7F80
    half.view(np.uint16)[nan] = (bits[nan] & 0x8000) | 0x7C00 | (bits[nan] & 0x7F) << 3
    return half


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
    want = _numpys_half(bits)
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
def test_bf16_to_f16_matches_oracle_all_65536_patterns_and_blocks(saturate):
    """All 65 536 uint16 patterns match widening->cast(+clip) bit-for-bit, with and without out=, across _STEP blocks."""
    bits = _every_pattern()
    want = _numpys_half(bits)
    if saturate:
        np.clip(want, np.finfo(np.float16).min, np.finfo(np.float16).max, out=want)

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


def test_direct_host_conversion_uses_its_own_threads_not_disk_reader_width(monkeypatch, tmp_path):
    """io.direct host conversion uses the threads offered to the conversions, never the disk reader's width."""
    import json, struct
    from nbxtensor import DType
    from nbxtensor.io import Reader, direct, read_safetensors
    from nbxtensor.io import safetensors as sf

    seen_widths = []
    real_convert = sf._convert_together

    def spy_convert(jobs, io):
        seen_widths.append(None if io is None else io[0])
        return real_convert(jobs, io)

    monkeypatch.setattr(sf, "_convert_together", spy_convert)
    monkeypatch.setattr(direct, "_convert_workers", lambda: 6)

    arr = C.f32_to_bf16_bits(np.linspace(-2.0, 2.0, 1024, dtype=np.float32))
    raw = arr.tobytes()
    header = json.dumps({"w": {"dtype": "BF16", "shape": [1024], "data_offsets": [0, len(raw)]}}).encode()
    p = tmp_path / "m.safetensors"
    p.write_bytes(struct.pack("<Q", len(header)) + header + raw)

    # Disk reader has width=1 (ceiling=1), yet host conversion must get width=6 (its own threads).
    reader = Reader(ceiling=1)
    try:
        assert reader.width == 1
        out = read_safetensors(p, device="cpu", reader=reader, chunk_bytes=1 << 20, slots=2,
                               hold_as=lambda dt: DType.float16)
    finally:
        reader.close()
    assert seen_widths == [6], f"expected conversion width 6 (its own threads), got {seen_widths}"
    want = C.bf16_bits_to_f16(arr, saturate=True)
    assert np.array_equal(out["w"].numpy().view(np.uint16), want.view(np.uint16))


# --- bfloat16 -> float16, the native loop (`native/src/dtype_convert.rs`) -------------------------------------------

def _half_by_rule(saturate):
    """The float16 bits of every bfloat16 pattern: numpy's float32 -> float16 cast for a number; for a NaN the rule
    written in integers (sign, all-ones exponent, payload in place), since numpy's own cast of a NaN is the
    processor's, which may set the quiet bit."""
    bits = _every_pattern()
    wide = (bits.astype(np.uint32) << 16).view(np.float32)
    with np.errstate(all="ignore"):
        half = wide.astype(np.float16)
    if saturate:
        half = np.clip(half, np.finfo(np.float16).min, np.finfo(np.float16).max)
    nan = np.isnan(wide)
    want = half.view(np.uint16).copy()
    want[nan] = (bits[nan] & 0x8000) | 0x7C00 | ((bits[nan] & 0x7F) << 3)
    return bits, want


@pytest.mark.parametrize("saturate", [False, True])
def test_every_pattern_by_the_public_door_and_by_the_void_carrier(saturate):
    from nbxtensor import dtype
    bits, want = _half_by_rule(saturate)
    assert np.array_equal(dtype.bf16_bits_to_f16(bits, saturate=saturate).view(np.uint16), want)
    void = dtype.bf16_bits_to_f16(bits.view("<V2").reshape(256, 256), saturate=saturate)
    assert void.shape == (256, 256) and np.array_equal(void.view(np.uint16).reshape(-1), want)


@pytest.mark.parametrize("n", [0, 1, 7, 4097])
def test_a_narrowing_writes_its_elements_and_none_beside_them(n):
    bits, want = _half_by_rule(True)
    memory = np.full(n + 2, 0x1234, np.uint16)
    out = memory[1:1 + n].view(np.float16)
    assert C.bf16_bits_to_f16(bits[-n:] if n else bits[:0], out=out, saturate=True) is out
    assert memory[0] == memory[-1] == 0x1234
    assert np.array_equal(memory[1:1 + n], want[-n:] if n else want[:0])


def test_a_narrowing_reads_and_writes_at_an_odd_address():
    """A weight's bytes start where its file's header ends: any address."""
    bits, want = _half_by_rule(True)
    raw, held = np.zeros(2 * bits.size + 1, np.uint8), np.zeros(2 * bits.size + 1, np.uint8)
    raw[1:] = bits.view(np.uint8)
    C.bf16_bits_to_f16(raw[1:].view(np.uint16), out=held[1:].view(np.float16), saturate=True)
    assert held[1:].tobytes() == want.tobytes()


def test_a_strided_source_and_a_strided_destination():
    bits, want = _half_by_rule(False)
    assert np.array_equal(C.bf16_bits_to_f16(bits[::-3]).view(np.uint16), want[::-3])
    memory = np.zeros((bits.size // 256, 512), np.float16)
    out = memory[:, ::2]
    assert C.bf16_bits_to_f16(bits, out=out) is out
    assert np.array_equal(np.ascontiguousarray(out).view(np.uint16).reshape(-1), want) and not memory[:, 1::2].any()


def test_a_destination_that_cannot_hold_the_result_is_refused_by_name():
    bits = np.zeros(8, np.uint16)
    fixed = np.zeros(8, np.float16)
    fixed.setflags(write=False)
    for out in (np.zeros(7, np.float16), np.zeros(9, np.float16), np.zeros(8, np.float32), np.zeros(8, np.uint16),
                fixed):
        with pytest.raises(ValueError, match="writable float16 array of 8 elements"):
            C.bf16_bits_to_f16(bits, out=out)


class _BusyPython:
    """A Python thread that never waits: it gives the interpreter's lock up only when asked, once per switch interval."""

    def __enter__(self):
        import threading
        self.stop, up = False, threading.Event()

        def _spin():
            up.set()
            while not self.stop:
                pass

        self.thread = threading.Thread(target=_spin)
        self.thread.start()
        up.wait()

    def __exit__(self, *_):
        self.stop = True
        self.thread.join()


@pytest.fixture
def slow_lock():
    """A switch interval of 50 ms: taking the lock back from a busy thread costs that much, so a time counts them."""
    import sys
    before = sys.getswitchinterval()
    sys.setswitchinterval(0.05)
    yield 0.05
    sys.setswitchinterval(before)


def test_a_narrowing_takes_the_lock_back_once_beside_a_busy_python_thread(slow_lock):
    """48 MiB beside a busy Python thread. A loop that takes the interpreter's lock back at every block of 65 536
    elements (numpy's `take`: 384 blocks, two takes each) waits a switch interval each time, 38 s here."""
    import time
    bits = np.resize(_every_pattern(), 24 << 20)
    out = np.zeros(bits.size, np.float16)
    alone = min(_timed(lambda: C.bf16_bits_to_f16(bits, out=out, saturate=True)) for _ in range(3))
    with _BusyPython():
        time.sleep(slow_lock)                    # the lock is the other thread's
        beside = min(_timed(lambda: C.bf16_bits_to_f16(bits, out=out, saturate=True)) for _ in range(3))
    # one wait inside the call, and the one its caller may meet between two bytecodes; far under twenty
    assert beside < 10 * alone + 20 * slow_lock, (alone, beside)


def _timed(run):
    import time
    start = time.perf_counter()
    run()
    return time.perf_counter() - start


def test_two_parts_of_one_weight_are_inside_the_conversion_together(monkeypatch):
    """`convert_into(io=...)` hands a large weight's parts to several threads: each thread's entry in the native loop
    waits for the other's, so parts converted one after the other never get past it. That the loop itself leaves the
    lock free is the next test's."""
    import threading
    from concurrent.futures import ThreadPoolExecutor
    from nbxtensor import DType
    from nbxtensor.io import convert_into
    native, both = C.load_native(), threading.Barrier(2)

    class _Together:
        @staticmethod
        def bf16_to_f16_host_fast(*args):
            both.wait(timeout=30)
            native.bf16_to_f16_host_fast(*args)

    bits = np.resize(_every_pattern(), 4 << 20)
    out = np.zeros(2 * bits.size, np.uint8)
    monkeypatch.setattr(C, "load_native", lambda: _Together)
    with ThreadPoolExecutor(2) as pool:
        convert_into(bits.tobytes(), DType.bfloat16, DType.float16, out, (2, pool))
    monkeypatch.undo()
    assert out.tobytes() == C.bf16_bits_to_f16(bits, saturate=True).tobytes()


def test_python_runs_while_a_narrowing_does(slow_lock):
    """The lock is free during the loop: another thread's Python goes forward inside the one native call. A loop that
    keeps the lock leaves the counter where it was."""
    import threading
    import time
    bits, up = np.resize(_every_pattern(), 64 << 20), threading.Event()
    out = np.zeros(bits.size, np.float16)
    native, turns, stop = C.load_native(), 0, False

    def _count():
        nonlocal turns
        up.set()
        while not stop:
            turns += 1
            time.sleep(0)                        # the lock offered at each turn

    thread = threading.Thread(target=_count)
    thread.start()
    up.wait()
    try:
        before = turns
        native.bf16_to_f16_host_fast(bits.ctypes.data, out.ctypes.data, bits.size, True)
        during = turns - before
    finally:
        stop = True
        thread.join()
    assert during > 10, during


def test_a_scalar_array_keeps_its_shape_both_ways():
    """A 0-D array is one element of shape (): `np.ascontiguousarray` alone would make it (1,)."""
    value = np.array(-1.5, dtype=np.float32)
    bits = C.f32_to_bf16_bits(value)
    assert bits.shape == () and bits.dtype == np.uint16 and int(bits) == 0xBFC0
    wide = C.bf16_bits_to_f32(bits)
    assert wide.shape == () and wide.dtype == np.float32 and float(wide) == -1.5
    assert int(C.f32_to_bf16_bits(np.array(np.nan, dtype=np.float32))) == 0x7FC0


def test_a_scalar_void_carrier_keeps_its_shape():
    carrier = np.array(0xBFC0, dtype=np.uint16).view("V2")
    assert carrier.shape == ()
    assert C.bf16_bits(carrier).shape == () and int(C.bf16_bits(carrier)) == 0xBFC0
    wide = C.bf16_bits_to_f32(carrier)
    assert wide.shape == () and float(wide) == -1.5


def test_a_scalar_is_written_into_the_given_array():
    out = np.zeros((), dtype=np.uint16)
    assert C.f32_to_bf16_bits(np.array(2.0, dtype=np.float32), out=out) is out and int(out) == 0x4000


@pytest.mark.parametrize("shape", [(1,), (1, 1), (0,), (2, 0), (2, 3)])
def test_every_other_shape_is_kept_both_ways(shape):
    values = np.arange(int(np.prod(shape)), dtype=np.float32).reshape(shape)
    bits = C.f32_to_bf16_bits(values)
    assert bits.shape == shape
    np.testing.assert_array_equal(C.bf16_bits_to_f32(bits), values)
    assert C.bf16_bits_to_f32(bits).shape == shape


@pytest.mark.parametrize("code, name", [("U16", "uint16"), ("U32", "uint32"), ("U64", "uint64"), ("C64", "complex64")])
def test_the_safetensors_codes_of_the_wide_unsigned_and_complex_types(code, name):
    from nbxtensor.dtype import itemsize as widths
    assert widths.from_safetensors(code) == name
    assert widths.itemsize(name) == np.dtype(name).itemsize
