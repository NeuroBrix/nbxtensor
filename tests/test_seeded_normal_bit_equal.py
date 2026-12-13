"""Verify `nbxtensor.random`'s seeded normal draw matches `torch.randn` on CPU bit for bit, against a recorded table.

The table (`_seeded_normal_x86_goldens.json`) holds torch's own draws (torch 2.14.0, x86_64 Linux) for every case
below: per case the sha256 of the bit pattern (little-endian words: u4 float32, u2 float16 and bfloat16, u8 float64)
and its first words, every word for the large float64 draw. No torch is needed to run it.

float32, float16 and bfloat16 draws, and float64 draws of fewer than 16 values, are bit-equal on every host: the
library reproduces torch's arithmetic in its own code. float64 draws of 16 values and more take the host's double
log, cos and sin (NumPy) where torch takes glibc's: on the table's own host (x86_64 with glibc) they keep the bounds
measured against torch there; on another libm they are held to the largest distance measured on it (2 ULP, Apple M4
Pro, 2026-12-13), every word compared. The 1000-value draw is held to its ULP bound and never to its sha256: two x86
torch builds differ there by 1 ULP in 2 words of 1000."""
from __future__ import annotations

import hashlib
import json
import platform
from pathlib import Path

import numpy as np
import pytest

import nbxtensor

GOLD = json.loads((Path(__file__).parent / "_seeded_normal_x86_goldens.json").read_text())

#: the table's own host: torch's double log, cos and sin are glibc's, and so are the host's
GOLDEN_HOST = platform.machine() == "x86_64" and platform.libc_ver()[0] == "glibc"
#: the largest distance a float64 draw of 16 values and more was measured at against the table on another libm
OFF_HOST_ULP = 2

SEEDS = (0, 1, 7, 42, (1 << 31) - 1, (1 << 32) - 1)
SHAPES = (
    (0,), (1,), (5,), (15,), (16,), (17,), (31,), (32,), (33,),
    (4, 4), (3, 5, 7), (1000,), (1024,),
)
SMALL_F64_SEEDS = (0, 7, 42)
SMALL_F64_SHAPES = ((0,), (1,), (5,), (15,), (16,), (17,), (32,))
STREAM_SEED = 123456
STREAM_SHAPES = ((5,), (17,), (16,), (3, 7))
WORD = {"float32": "<u4", "float16": "<u2", "bfloat16": "<u2", "float64": "<u8"}


def _cases(name):
    return {(c["dtype"], c["seed"], tuple(c["shape"])): c for c in GOLD[name]}


MT = _cases("test_mt_randn_bit_equal")
SMALL_F64 = _cases("test_mt_randn_float64_small_bit_equal")


def _words(arr: np.ndarray, dtype_name: str) -> np.ndarray:
    """The draw's bit pattern as the table's little-endian words (bfloat16 arrives as its uint16 bits)."""
    w = np.dtype(WORD[dtype_name])
    return np.ascontiguousarray(arr).reshape(-1).view(w.newbyteorder("=")).astype(w)


def _sha(arr: np.ndarray, dtype_name: str) -> str:
    return hashlib.sha256(_words(arr, dtype_name).tobytes()).hexdigest()


def _golden_words(case, key):
    return np.array([int(h, 16) for h in case[key]], dtype=np.uint64).view(np.int64)


def _assert_bit_equal(got, case):
    assert got.shape == tuple(case["shape"])
    head = [format(int(v), "x").zfill(2 * np.dtype(WORD[case["dtype"]]).itemsize)
            for v in _words(got, case["dtype"])[:len(case["head_hex"])]]
    assert head == case["head_hex"], f"first words differ: {head} vs {case['head_hex']}"
    assert _sha(got, case["dtype"]) == case["sha256"]


def _assert_within(got, case, key, bound):
    ulp = np.abs(got.view(np.int64)[:len(case[key])] - _golden_words(case, key))
    assert int(np.max(ulp, initial=0)) <= bound, f"{int(ulp.max())} ULP from torch's draw, bound {bound}"
    return ulp


def test_the_table_holds_every_case_the_tests_read():
    """No case drops out of the table in silence: the grid read below is the table, case for case."""
    assert set(MT) == {(d, s, sh) for d in ("float32", "float16", "bfloat16") for s in SEEDS for sh in SHAPES}
    assert set(SMALL_F64) == {("float64", s, sh) for s in SMALL_F64_SEEDS for sh in SMALL_F64_SHAPES}
    # a float64 draw of 16 values and more is compared word for word off the table's host: every word is recorded
    assert all(len(c["words_hex"]) == int(np.prod(sh)) for (_, _, sh), c in SMALL_F64.items() if int(np.prod(sh)) >= 16)
    stream = GOLD["test_generator_and_rng_stream_sequential_bit_equal"]
    assert {d: [(c["seed"], tuple(c["shape"])) for c in cs] for d, cs in stream.items()} == \
        {d: [(STREAM_SEED, sh) for sh in STREAM_SHAPES] for d in ("float32", "float16", "bfloat16")}
    assert GOLD["cases"] == len(MT) + len(SMALL_F64) + 1 + sum(len(cs) for cs in stream.values())


@pytest.mark.parametrize("dtype_name", ["float32", "float16", "bfloat16"])
@pytest.mark.parametrize("seed", SEEDS)
@pytest.mark.parametrize("shape", SHAPES)
def test_mt_randn_bit_equal(dtype_name, seed, shape):
    got = nbxtensor.random.mt_randn(seed, shape, dtype=dtype_name)
    _assert_bit_equal(got, MT[(dtype_name, seed, shape)])


@pytest.mark.parametrize("seed", SMALL_F64_SEEDS)
@pytest.mark.parametrize("shape", SMALL_F64_SHAPES)
def test_mt_randn_float64_small_bit_equal(seed, shape):
    got = nbxtensor.random.mt_randn(seed, shape, dtype="float64")
    case = SMALL_F64[("float64", seed, shape)]
    if GOLDEN_HOST or int(np.prod(shape)) < 16:
        _assert_bit_equal(got, case)
    else:
        _assert_within(got, case, "words_hex", OFF_HOST_ULP)


def test_mt_randn_float64_large_within_one_ulp():
    # On Linux with glibc >= 2.29, PyTorch's manylinux wheel binds log@GLIBC_2.2.5 while Python's
    # libm binds log@@GLIBC_2.29, so ~0.2% of float64 n >= 16 draws can differ by at most 1 ULP.
    case = GOLD["test_mt_randn_float64_large_within_one_ulp"]
    got = nbxtensor.random.mt_randn(42, (1000,), dtype="float64")
    assert len(case["words_hex"]) == 1000
    if GOLDEN_HOST:
        ulp = _assert_within(got, case, "words_hex", 1)
        assert int(np.sum(ulp == 0)) >= 995
    else:
        _assert_within(got, case, "words_hex", OFF_HOST_ULP)


@pytest.mark.parametrize("dtype_name", ["float32", "float16", "bfloat16"])
def test_generator_and_rng_stream_sequential_bit_equal(dtype_name):
    want = GOLD["test_generator_and_rng_stream_sequential_bit_equal"][dtype_name]

    nbx_gen = nbxtensor.random.Generator(STREAM_SEED)
    for shape, case in zip(STREAM_SHAPES, want):
        _assert_bit_equal(nbx_gen.normal(shape, dtype=dtype_name), case)

    nbxtensor.random.set_run_seed(STREAM_SEED)
    try:
        _assert_bit_equal(nbxtensor.random.init_draw(STREAM_SHAPES[0], dtype=dtype_name), want[0])
        for shape, case in zip(STREAM_SHAPES[1:], want[1:]):
            _assert_bit_equal(nbxtensor.random.next_normal(shape, dtype=dtype_name), case)
    finally:
        nbxtensor.random.set_run_seed(None)


def test_mt_randn_refuses_unsupported_dtype():
    with pytest.raises(ValueError, match="unsupported dtype"):
        nbxtensor.random.mt_randn(42, (4,), dtype="int32")
