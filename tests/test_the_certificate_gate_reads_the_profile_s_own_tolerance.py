"""The certificate gate (`autotune_certified._tolerance_for`) reads the tolerance a profile states for a dtype from
the device's description, through the one resolution `device_files.merged((vendor, profile))`.

Seen 2026-12-06 (qa 1260 on the device-facts round): `merged` took the device file as one `(vendor, name)` pair and
its second argument became the card's read facts, while the gate still called `merged(vendor, profile)`: the profile
name was taken for a facts answer and every certified file's proof re-read raised `ValueError` instead of reading
its tolerance. What this test would see if the call were wrong again: an error, or None, for a dtype Volta states."""
from __future__ import annotations

from nbxtensor.ops import autotune_certified as C


def test_the_gate_reads_the_tolerance_volta_states_for_each_dtype():
    assert C._tolerance_for("nvidia", "volta", "fp16") == 2.0e-2
    assert C._tolerance_for("nvidia", "volta", "bfloat16") == 4.0e-2
    assert C._tolerance_for("nvidia", "volta", "fp32") == 1.0e-4


def test_a_dtype_the_profile_does_not_state_has_no_tolerance():
    assert C._tolerance_for("nvidia", "volta", "int8") is None
