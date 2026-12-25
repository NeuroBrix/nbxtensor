"""The certificate gate (`autotune_certified.tolerance_for`) reads the tolerance a profile states for a dtype from
the device's description, through the one resolution `device_files.merged((vendor, profile))`.

The fault this holds shut: `merged` took the device file as one `(vendor, name)` pair and
its second argument became the card's read facts, while the gate still called `merged(vendor, profile)`: the profile
name was taken for a facts answer and every certified file's proof re-read raised `ValueError` instead of reading
its tolerance. What this test would see if the call were wrong again: an error, or None, for a dtype Volta states."""
from __future__ import annotations

from nbxtensor.ops import autotune_certified as C


def test_the_gate_reads_the_tolerance_volta_states_for_each_dtype():
    assert C.tolerance_for("nvidia", "volta", "fp16") == 2.0e-2
    assert C.tolerance_for("nvidia", "volta", "bfloat16") == 4.0e-2
    assert C.tolerance_for("nvidia", "volta", "fp32") == 1.0e-4


def test_a_dtype_the_profile_does_not_state_has_no_tolerance():
    assert C.tolerance_for("nvidia", "volta", "int8") is None


def test_a_short_dtype_name_reads_the_tolerance_of_its_long_name():
    for short, long in (("fp16", "float16"), ("bf16", "bfloat16"), ("fp32", "float32")):
        assert C.tolerance_for("nvidia", "volta", short) == C.tolerance_for("nvidia", "volta", long) is not None


def test_a_profile_no_device_file_describes_has_no_tolerance():
    assert C.tolerance_for("nvidia", "no_such_profile", "fp16") is None


def test_the_tolerance_is_a_public_name_of_the_certified_directory():
    assert "tolerance_for" in C.__all__
