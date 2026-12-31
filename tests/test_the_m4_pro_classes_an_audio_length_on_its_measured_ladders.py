"""The Apple M4 Pro profile classes the lengths an audio request forms on ladders measured on that chip.

A new sentence of a speech model forms new output widths, patch counts, attention lengths and waveform columns. Each
dimension below was swept on the M4 Pro on 2026-12-31 (two passes, losses read against the noise of an exact size);
these pins hold the classes the profile states, so a later edit of a row is a measured change, never a silent one.
"""
from __future__ import annotations

import pathlib

import yaml

import nbxtensor
from nbxtensor.ops import autotune_bucket as B

M4_PRO = pathlib.Path(nbxtensor.__file__).parent / "backend" / "devices" / "apple" / "apple_m4_pro.yml"
P = yaml.safe_load(M4_PRO.read_text(encoding="utf-8"))


def _classes(dim, lo, hi):
    return len({B.bucket_of(dim, n, P) for n in range(lo, hi + 1)})


def test_an_output_width_under_64_is_classed_by_steps_of_8():
    assert _classes("W", 1, 63) == 8
    assert [B.bucket_of("W", n, P) for n in (1, 8, 9, 63, 64)] == [8, 8, 16, 64, 64]


def test_an_output_width_above_8192_is_classed_by_steps_of_8192_to_65536():
    assert _classes("W", 8193, 65536) == 7
    assert [B.bucket_of("W", n, P) for n in (8193, 63488, 65536, 65537)] == [16384, 65536, 65536, 81920]


def test_a_patch_count_is_exact_to_8_then_by_8_to_64_then_by_the_eighth_of_an_octave():
    assert _classes(B.CONV_PATCHES, 1, 512) == 39
    assert [B.bucket_of(B.CONV_PATCHES, n, P) for n in (8, 9, 64, 65, 512)] == [8, 16, 64, 72, 512]


def test_the_two_lengths_of_a_flash_attention_take_the_rows_of_a_matrix_product_to_512_and_default_above():
    for dim in (B.ATTENTION_ROWS, B.ATTENTION_KEYS):
        assert _classes(dim, 1, 512) == 24
        assert [B.bucket_of(dim, n, P) for n in range(1, 513)] == [B.bucket_of(B.GEMM_ROWS, n, P) for n in range(1, 513)]
        assert {B.bucket_of(dim, n, P) for n in range(1, 513)} <= {B.bucket_of("default", n, P) for n in range(1, 513)}
        above = list(range(513, 20000)) + [2 ** k + d for k in range(15, 23) for d in (-1, 0, 1, 777)]
        assert [B.bucket_of(dim, n, P) for n in above] == [B.bucket_of("default", n, P) for n in above]   # not measured


def test_a_one_deep_product_classes_its_columns_by_the_half_octave_above_4096():
    assert _classes(B.ONE_DEEP_COLUMNS, 4097, 262144) == 24              # 12 half octaves, multiples of 16 apart
    assert [B.bucket_of(B.ONE_DEEP_COLUMNS, n, P) for n in range(1, 4097)] == [
        B.bucket_of(B.BATCHED_COLUMNS, n, P) for n in range(1, 4097)]


def test_the_rows_of_m_stay_exact_under_64_on_this_chip():
    assert "M" not in P["autotune"]["buckets"]
    assert _classes("M", 1, 63) == 63
