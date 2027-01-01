"""Widening bfloat16 patterns holds ONE float32-sized temporary whatever the interpreter: on Python 3.14 and later
numpy no longer elides the temporary of `(bits.astype(np.uint32) << 16)`, so the host peak of a bfloat16 -> float16
conversion was two temporaries there and one on 3.12, and a caller pricing one (a weight load on a unified-memory
card) was short by the source's size times two.
The values are numpy's, but a NaN's: what a cast makes of a signalling NaN is the processor's affair (numpy's quiets it
on one machine and not on another), and the library's is stated: it stays a NaN, its sign and its payload's bits kept in
place.
What this test would do if the code were wrong: the peak traced by tracemalloc reaches two temporaries on 3.14+ (red
there); a value off by a bit pattern (the numpy oracle disagrees: red everywhere). Card-less: host arrays only."""
import tracemalloc

import numpy as np
import pytest

from nbxtensor.dtype import convert as C

N = 1 << 20                                     # elements: one uint32 temporary is 4 MiB
SLACK = 64 << 10                                # interpreter bookkeeping, far below a second temporary


def _bits():
    rng = np.random.default_rng(7)
    b = rng.integers(0, 1 << 16, N, dtype=np.uint16)
    return b


def _peak(fn):
    tracemalloc.start()
    try:
        fn()
        return tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()


def _oracle_f32(b):
    return np.array([int(x) << 16 for x in b[:4096]], dtype=np.uint32).view(np.float32)


@pytest.mark.parametrize("saturate", [False, True])
def test_bf16_to_f16_into_a_given_output_holds_one_temporary(saturate):
    b = _bits()
    out = np.empty(N, dtype=np.float16)
    peak = _peak(lambda: C.bf16_bits_to_f16(b, out=out, saturate=saturate))
    assert peak <= 4 * N + SLACK, f"peak {peak} bytes: more than one float32 temporary of {4 * N}"


def test_bf16_to_f32_holds_only_its_result():
    b = _bits()
    peak = _peak(lambda: C.bf16_bits_to_f32(b))
    assert peak <= 4 * N + SLACK, f"peak {peak} bytes: more than the {4 * N}-byte result"


def test_the_widened_values_are_the_patterns_top_halves():
    b = _bits()
    ref = _oracle_f32(b)
    np.testing.assert_array_equal(C.bf16_bits_to_f32(b)[:4096].view(np.uint32), ref.view(np.uint32))
    with np.errstate(over="ignore"):
        want16 = ref.astype(np.float16).view(np.uint16)
    nan, bits = np.isnan(ref), b[:4096].astype(np.uint32) << 16
    want16[nan] = ((bits >> 16) & 0x8000 | 0x7C00 | (bits >> 13) & 0x3FF)[nan]
    assert nan.any() and np.isnan(want16.view(np.float16)[nan]).all()
    np.testing.assert_array_equal(C.bf16_bits_to_f16(b)[:4096].view(np.uint16), want16)
    finite = ref[~np.isnan(ref)]
    assert C.bf16_abs_max(b[:4096]) == float(np.abs(finite).max())
