"""Every name the separation's first library lot makes public, or that applications already reach, is documented in
docs/API.md with its docstring in the code (DESIGN rule 10)."""
import inspect
import re
from pathlib import Path

import pytest

API = (Path(__file__).resolve().parents[1] / "docs" / "API.md").read_text(encoding="utf-8")

NAMES = [("nbxtensor.device", "Device"), ("nbxtensor.device", "DeviceNotNamed"), ("nbxtensor.device", "available"),
         ("nbxtensor.device", "properties"), ("nbxtensor.device", "DeviceProperties"),
         ("nbxtensor.memory", "empty_cache"), ("nbxtensor.memory", "stats"), ("nbxtensor.memory", "AllocatorStats"),
         ("nbxtensor.io.reader", "Reader"), ("nbxtensor.memory.streams", "NBXStream"),
         ("nbxtensor.memory.streams", "NBXEvent"), ("nbxtensor.memory.streams", "copy_async"),
         ("nbxtensor.memory.host_pin", "HostPin"), ("nbxtensor.memory.host_pin", "pin_host_buffer"),
         ("nbxtensor.random.rng_stream", "active"), ("nbxtensor.ops.autotune_cache", "arch_fingerprint")]


@pytest.mark.parametrize("module, name", NAMES, ids=[f"{m}.{n}" for m, n in NAMES])
def test_the_name_is_in_the_api_with_its_docstring(module, name):
    import importlib
    obj = getattr(importlib.import_module(module), name)
    assert inspect.getdoc(obj), f"{module}.{name} has no docstring"
    word = re.compile(rf"(?<![A-Za-z0-9_]){re.escape(name)}(?![A-Za-z0-9_])")
    lines = [line for line in API.splitlines() if word.search(line)]
    assert lines, f"{module}.{name} is not in docs/API.md"
    assert any(module in line or re.match(rf"\s*(def|class)\s+{re.escape(name)}\b", line) for line in lines), \
        f"{module}.{name}: no API.md line names its module or defines it"
