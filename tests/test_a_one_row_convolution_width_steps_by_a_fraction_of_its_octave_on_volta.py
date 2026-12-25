"""Volta's one-row convolution widths step by a fraction of their octave (`autotune.buckets.W` of volta.yml): exact up to
4, a quarter-octave up to 256, an eighth up to 8 192, a quarter above. A quarter everywhere lost 25.4 % at 3 840 and 7.4 %
at 480 (2026-12-24), so those two widths must stay tops of their own; below 256 the finer steps bought nothing.

What it catches: a row whose fraction or bound moved (the pinned widths), a top the ladder before did not have, whose
certified settings would then be missing (the subset case), and a 2-D convolution put on the ladder.

Injections, seen red: `per_octave: 4` on the 8 192 row; `per_octave: 8` on the 256 row; `up_to: 512` for 256;
`up_to: 4096` for 8 192; the one-row condition of `conv_width_key` removed, whole or on its input side."""
from __future__ import annotations

import pathlib

import pytest

import nbxtensor
from nbxtensor import tuning
from nbxtensor.ops import autotune_bucket as B
from nbxtensor.ops import launch_keys as LK

VOLTA = pathlib.Path(nbxtensor.__file__).parent / "backend" / "devices" / "nvidia" / "volta.yml"

#: The ladder these rows replaced (library main d3d1daf): the certified settings were proven at its tops.
BEFORE = [{"up_to": 64, "step": 1}, {"up_to": 256, "step": 16}, {"up_to": 1024, "step": 32},
          {"up_to": 2048, "step": 128}, {"up_to": 4096, "step": 256}, {"up_to": 8192, "step": 512},
          {"up_to": 16384, "step": 2048}, {"up_to": 32768, "step": 4096}, {"up_to": 65536, "step": 8192},
          {"up_to": 131072, "step": 16384}, {"up_to": 262144, "step": 32768}, {"up_to": 524288, "step": 65536},
          {"up_to": None, "per_octave": 4}]


@pytest.mark.parametrize("width, top", [
    (1, 1), (3, 3), (4, 4), (5, 5), (9, 10), (17, 20), (41, 48), (48, 48), (65, 80), (129, 160), (225, 256),
    (257, 288), (449, 480), (480, 480), (481, 512), (513, 576), (1025, 1152), (1920, 1920), (3585, 3840),
    (3840, 3840), (3841, 4096), (4097, 4608), (7680, 7680), (7681, 8192), (8193, 10240), (444721, 458752),
])
def test_a_one_row_convolution_keys_its_width_at_the_top_of_its_step(width, top):
    with tuning.bind_hardware_file(VOLTA):
        assert LK.conv_width_key(1, 1, width, width, 3, 1, 1, 1) == (top, top)           # k3, padding 1: same width out
        assert LK.conv_width_key(1, 1, width, 0, 1, 2, 0, 1) == (top, (top - 1) // 2 + 1)    # the output follows the top


@pytest.mark.parametrize("width", [41, 65, 449, 3585, 8193])
def test_a_two_d_depthwise_convolution_keeps_its_exact_extents(width):
    with tuning.bind_hardware_file(VOLTA):
        assert LK.conv_width_key(2, 2, width, width, 3, 1, 1, 1) == (width, width)
        assert LK.conv_width_key(3, 1, width, width - 2, 3, 1, 0, 1) == (width, width - 2)


def test_every_top_was_a_top_of_the_ladder_before():
    with tuning.bind_hardware_file(VOLTA):
        tops = {int(LK.bucket_of("W", w)) for w in range(1, 1 << 17)}
        tops |= {int(LK.bucket_of("W", w)) for w in range(1 << 17, 1 << 22, 4096)}
    before = B.parse_ladder(BEFORE)
    assert sorted(t for t in tops if B.bucket(t, before) != t) == []
    assert len([t for t in tops if t <= 8192]) == 4 + 6 * 4 + 5 * 8                      # 68 classes where there were 124
