"""`nbxtensor.Device(kind, index)`: the plain-data name of a device (docs/API.md section 1). Frozen, hashable, printed
"kind:index", parsed from that text; a kind the library has no backend for, a compound placement or a negative index is
refused by name. Importing the package for it opens no device runtime."""
import subprocess
import sys

import pytest

import nbxtensor
from nbxtensor.backend.backend_constants import FACT_SOURCES
from nbxtensor.device import Device
from nbxtensor.errors import DeviceNotNamed


def test_the_package_names_the_type_the_device_door_defines():
    assert nbxtensor.Device is Device
    assert "Device" in nbxtensor.__all__


@pytest.mark.parametrize("kind", sorted(FACT_SOURCES) + ["cpu"])
def test_every_backend_the_library_reads_is_a_kind(kind):
    d = Device(kind, 1)
    assert (d.kind, d.index, str(d)) == (kind, 1, f"{kind}:1")
    assert Device.parse(str(d)) == d


def test_it_is_plain_frozen_data():
    d = Device("metal", 0)
    assert d == Device("metal", 0) and hash(d) == hash(Device("metal", 0)) and d != Device("metal", 1)
    with pytest.raises(AttributeError):
        d.index = 2


def test_a_bare_kind_is_its_first_device():
    assert Device.parse("cpu") == Device("cpu", 0) and Device.parse("cuda") == Device("cuda", 0)


@pytest.mark.parametrize("text, said", [
    ("mps:0", "mps"),                       # another framework's word for an Apple GPU, not a backend of the library
    ("fgp:cuda:0,cuda:1", "one device"),    # a placement over several devices
    ("cuda:x", "cuda:x"),
    ("", "''"),
])
def test_text_that_names_no_device_is_refused_by_name(text, said):
    with pytest.raises(DeviceNotNamed, match=said):
        Device.parse(text)


@pytest.mark.parametrize("kind, index", [("mps", 0), ("cuda", -1), ("cuda", True), ("cuda", 1.0)])
def test_a_device_the_library_cannot_name_is_refused(kind, index):
    with pytest.raises(DeviceNotNamed):
        Device(kind, index)


def test_naming_a_device_opens_no_runtime():
    code = ("import sys, nbxtensor; d = nbxtensor.Device.parse('cuda:1'); "
            "print(sorted(m for m in sys.modules if m.startswith(('nbxtensor.memory', 'nbxtensor.backend.runtime', "
            "'triton'))))")
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True).stdout.strip()
    assert out == "[]", out


def test_device_default_reads_backend_facts_and_handles_no_runtime(monkeypatch):
    from nbxtensor.backend import runtime
    from nbxtensor import device as dev_mod
    from nbxtensor.errors import DeviceQueryFailed

    monkeypatch.setattr(runtime, "gpu_backend", lambda: "metal")
    monkeypatch.setattr(dev_mod, "count", lambda: 1)
    monkeypatch.setattr(dev_mod, "current", lambda: 0)
    assert Device.default() == Device("metal", 0)

    monkeypatch.setattr(runtime, "gpu_backend", lambda: "hip")
    monkeypatch.setattr(dev_mod, "count", lambda: 2)
    monkeypatch.setattr(dev_mod, "current", lambda: 1)
    assert Device.default() == Device("hip", 1)

    monkeypatch.setattr(runtime, "gpu_backend", lambda: "cuda")
    monkeypatch.setattr(dev_mod, "count", lambda: 0)
    assert Device.default() == Device("cpu", 0)

    def _query_refused():
        raise DeviceQueryFailed("driver refused count")

    monkeypatch.setattr(dev_mod, "count", _query_refused)
    with pytest.raises(DeviceQueryFailed, match="driver refused count"):
        Device.default()

    def _no_runtime():
        raise runtime.NoGpuRuntime("no GPU runtime")

    monkeypatch.setattr(runtime, "gpu_backend", _no_runtime)
    assert Device.default() == Device("cpu", 0)
