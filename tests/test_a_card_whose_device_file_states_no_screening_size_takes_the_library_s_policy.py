"""A card whose device file states no `autotune_screen_max_bytes` takes the library's POLICY, never a refusal.

`serve --triton` on an RTX 4070 (ada) stopped on "the hardware profile declares no `autotune_screen_max_bytes`"
(issue #34): the launcher read the key raw from the profile in force and refused when it was absent. The key now
resolves in the library's one order (`device_files.merged`: stated > read > measured > launch > documented > policy),
whose last level holds the library's own policy (`backend_constants.POLICIES`): the smallest screening size a device
file states, volta's 32 MiB, with its source. A stated value always wins (the M4 Pro states 1 GiB).

What this test would do if the code were wrong: a description without the key resolving to nothing, the launcher's
screen read refusing it or taking another value, a policy without its source, a stated value replaced — RED."""
import pytest

from nbxtensor.backend import backend_constants, device_files, launcher
from nbxtensor._impl.ops import _configs

KEY = "autotune_screen_max_bytes"
VOLTA_STATED = device_files.read("nvidia", "volta")[KEY]


def _ada_without_the_key():
    ada = device_files.read("nvidia", "ada")
    ada.pop(KEY)
    return ada


def test_the_policy_is_volta_s_stated_size_with_its_source():
    policy = backend_constants.POLICIES[KEY]
    assert VOLTA_STATED == 33554432
    assert policy["value"] == VOLTA_STATED
    assert "volta" in policy["source"] and "never gives a wrong result" in policy["source"]


def test_an_ada_file_without_the_key_resolves_to_the_policy_value():
    assert device_files.merged(_ada_without_the_key(), where="nvidia/ada", required=(KEY,))[KEY] == 33554432


def test_a_card_no_file_covers_resolves_to_the_policy_value():
    assert device_files.merged({}, required=(KEY,))[KEY] == 33554432


def test_an_application_policy_for_the_key_replaces_the_library_s():
    mine = {KEY: {"value": 4096, "source": "an application policy"}}
    assert device_files.merged(_ada_without_the_key(), policies=mine)[KEY] == 4096


@pytest.mark.parametrize("vendor, name, stated", [("apple", "apple_m4_pro", 1073741824),
                                                  ("nvidia", "volta", 33554432)])
def test_a_stated_size_keeps_its_value(vendor, name, stated):
    assert device_files.merged((vendor, name))[KEY] == stated


@pytest.mark.parametrize("profile, expected", [
    (_ada_without_the_key(), 33554432),
    ({}, 33554432),
    (device_files.read("apple", "apple_m4_pro"), 1073741824),
])
def test_the_launcher_s_screen_reads_the_resolved_size_never_a_refusal(monkeypatch, profile, expected):
    monkeypatch.setattr(_configs, "active_vendor_profile", lambda: dict(profile))
    assert launcher._screen_max_bytes() == expected
