"""GPUDirect Storage is a run-time detection, never a dependency (`nbxtensor.io.direct_storage_status`): Linux, the
cuFile library loadable, the nvidia-fs driver loaded, the file on ext4 or xfs. The first condition that fails is the
named reason; when all hold, the status says so and that the reader has no cuFile read path (`used` False on every
host). A staged load logs the reason once per file system type. No device runtime is opened.

What this test would do if the code were wrong: a missing library or driver reported as available, a network file
system taken for a local one, a reader claiming to use cuFile - RED."""
import ctypes
import ctypes.util
import os

import pytest

from nbxtensor.io import direct, direct_storage_status


@pytest.fixture
def linux_with_cufile(monkeypatch):
    monkeypatch.setattr(direct.sys, "platform", "linux")
    monkeypatch.setattr(ctypes.util, "find_library", lambda name: "libcufile.so.0" if name == "cufile" else None)
    monkeypatch.setattr(ctypes, "CDLL", lambda name: object())
    real_exists = os.path.exists
    monkeypatch.setattr(direct.os.path, "exists",
                        lambda p: True if p == "/proc/driver/nvidia-fs" else real_exists(p))
    monkeypatch.setattr(direct, "_mount_type", lambda path: "xfs")


def test_every_condition_held_is_available_and_still_not_used(linux_with_cufile):
    s = direct_storage_status("/weights/shard.safetensors")
    assert s.available is True and s.used is False and "no cuFile read path" in s.reason


def test_another_platform(monkeypatch):
    monkeypatch.setattr(direct.sys, "platform", "darwin")
    s = direct_storage_status(__file__)
    assert (s.available, s.used) == (False, False) and "this is darwin" in s.reason


def test_no_library(linux_with_cufile, monkeypatch):
    monkeypatch.setattr(ctypes.util, "find_library", lambda name: None)
    assert "no cuFile library" in direct_storage_status(__file__).reason


def test_a_library_that_does_not_load(linux_with_cufile, monkeypatch):
    def refuse(name):
        raise OSError("undefined symbol")
    monkeypatch.setattr(ctypes, "CDLL", refuse)
    assert "does not load (undefined symbol)" in direct_storage_status(__file__).reason


def test_no_driver(linux_with_cufile, monkeypatch):
    monkeypatch.setattr(direct.os.path, "exists", lambda p: False)
    s = direct_storage_status(__file__)
    assert not s.available and "nvidia-fs driver is not loaded" in s.reason


def test_a_network_file_system(linux_with_cufile, monkeypatch):
    monkeypatch.setattr(direct, "_mount_type", lambda path: "nfs")
    s = direct_storage_status("/cache/shard.safetensors")
    assert not s.available and "is on a nfs file system" in s.reason


def test_this_host_answers_without_a_device(monkeypatch):
    s = direct_storage_status(__file__)
    assert s.used is False and s.reason


def test_a_staged_load_says_it_once_per_file_system(monkeypatch, caplog):
    monkeypatch.setattr(direct, "_GDS_SAID", {})
    monkeypatch.setattr(direct, "_mount_type", lambda path: "nfs")
    caplog.set_level("INFO", logger="nbxtensor.io.direct")
    direct._say_direct_storage("/a.safetensors")
    direct._say_direct_storage("/b.safetensors")
    lines = [r.getMessage() for r in caplog.records if "GPUDirect Storage not used" in r.getMessage()]
    assert len(lines) == 1 and "/a.safetensors" in lines[0]
