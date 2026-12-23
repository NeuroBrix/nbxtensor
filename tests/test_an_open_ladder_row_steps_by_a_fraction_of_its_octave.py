"""The open row of a bucket ladder stepped by a FIXED amount forever: on the GEMM row ladder, 524 288 past 2 097 152.
A dimension that grows with the request (the MoE combine's rows, tokens x hidden) then makes one class a step: 1 020
classes between 2 621 440 and 536 870 912 for one model, each certified apart (certification r5, 2026-12-21, card
3702), while the profile's own comment called those rows a quarter-octave.

A row may now say `per_octave: n`: from the previous row's bound `lo`, the octave [lo * 2**j, lo * 2**(j+1)] is cut in
`n` steps of lo * 2**j / n. On the GEMM ladder with n = 4 the first octave above 2 097 152 keeps its 524 288 step (no
key there moves), and the same 2.6 to 537 million rows make 32 classes.

What this test would do if the code were wrong: a step taken from the wrong octave shows as a top that is not a
multiple of its octave's step or a class that crosses an octave (the walk cases); a floor that does not invert the
bucket shows in the round-trip case; a row that cannot be cut in whole steps, or that stands first with no octave to
start from, must be refused by name rather than give fractional classes (the refusal cases).
"""
from __future__ import annotations

import pytest

from nbxtensor.ops import autotune_bucket as B

_GEMM_TAIL = [{"up_to": 1048576, "step": 131072}, {"up_to": 2097152, "step": 262144}, {"up_to": None, "per_octave": 4}]


def _profile(rows, dim="M"):
    return {"architecture": "test", "autotune": {"buckets": {dim: rows, "default": rows}}}


def test_the_first_octave_keeps_the_fixed_step_it_had():
    lad = B.parse_ladder(_GEMM_TAIL)
    for v in (2097153, 2621440, 3000000, 4194304):
        assert B.bucket(v, lad) == -(-v // 524288) * 524288, v


def test_each_octave_is_cut_in_four_whole_steps():
    lad = B.parse_ladder(_GEMM_TAIL)
    assert B.bucket(4194305, lad) == 4194304 + 1048576
    assert B.bucket(8388608, lad) == 8388608
    assert B.bucket(8388609, lad) == 8388608 + 2097152
    assert B.bucket(100139008, lad) == 100663296                       # the r5 key, in [67 108 864, 134 217 728]


def test_the_moe_combine_rows_make_thirty_two_classes():
    prof = _profile(_GEMM_TAIL)
    tops = {B.bucket_of("M", v, prof) for v in range(2621440, 536870912 + 1, 524288)}
    assert len(tops) == 32, len(tops)


def test_the_floor_inverts_the_bucket_across_rows_and_octaves():
    prof = _profile(_GEMM_TAIL)
    tops = list(B.class_tops("M", 600_000_000, prof))
    assert tops == sorted(set(tops))
    prev = 0
    for top in tops:
        floor = B.class_floor("M", top, prof)
        assert floor == prev + 1, (top, floor, prev)                   # the classes tile the line, no gap, no overlap
        assert B.bucket_of("M", floor, prof) == top == B.bucket_of("M", top, prof)
        prev = top


def test_a_fixed_ladder_walks_as_it_did():
    elements = [{"up_to": 65536, "step": 65536}, {"up_to": 1048576, "step": 1048576},
                {"up_to": 16777216, "step": 16777216}, {"up_to": None, "step": 68719476736}]
    prof = {"architecture": "test", "autotune": {"buckets": {"elements": elements}}}
    assert list(B.class_tops("elements", 1, prof)) == [65536]
    assert list(B.class_tops("elements", 2_000_000, prof)) == [65536, 1048576, 16777216]
    assert list(B.class_tops("elements", 20_000_000, prof)) == [65536, 1048576, 16777216, 68719476736]


@pytest.mark.parametrize("rows, said", [
    ([{"up_to": None, "per_octave": 4}], "previous row's bound"),
    ([{"up_to": 6, "step": 1}, {"up_to": None, "per_octave": 4}], "whole"),
    ([{"up_to": 8, "step": 1}, {"up_to": 24, "per_octave": 4}], "close an octave"),
    ([{"up_to": 8, "step": 1}, {"up_to": None, "per_octave": 4, "step": 2}], "not both"),
    ([{"up_to": 8, "step": 1}, {"up_to": None, "per_octave": 0}], "per_octave >= 1"),
])
def test_a_row_that_cannot_be_cut_in_whole_octave_steps_is_refused_by_name(rows, said):
    with pytest.raises(ValueError, match=said):
        B.parse_ladder(rows)


def test_every_shipped_profile_parses_and_its_open_rows_step_by_a_fraction_of_an_octave():
    from pathlib import Path

    import yaml
    root = Path(B.__file__).resolve().parents[1] / "backend" / "devices"
    seen = 0
    for path in sorted(root.rglob("*.yml")):
        spec = ((yaml.safe_load(path.read_text()) or {}).get("autotune") or {}).get("buckets") or {}
        for dim, rows in spec.items():
            if dim == "elements":
                continue
            lad = B.parse_ladder(rows)
            if lad and lad[-1][0] is None:
                assert isinstance(lad[-1][1], B.PerOctave) and lad[-1][1].n in (1, 2, 4, 8), (path.name, dim, lad[-1])
                seen += 1
    assert seen >= 90, seen
