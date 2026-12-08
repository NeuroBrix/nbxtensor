"""Every name the separation's library lots make public, or that applications already reach, is documented in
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


LOT2 = [("nbxtensor.functional", n) for n in ["tensor", "zeros", "ones", "full", "empty", "arange", "cat", "stack",
                                              "where", "topk", "pad", "frombuffer", "quantile", "conv3d"]] + \
       [("nbxtensor.linalg", "vector_norm"), ("nbxtensor.dtype.itemsize", "finfo"), ("nbxtensor.dtype.itemsize", "FInfo"),
        ("nbxtensor.random.generator", "Generator"), ("nbxtensor.dtype.policy", "Compute"),
        ("nbxtensor.dtype.policy", "compute"), ("nbxtensor.dtype.policy", "set_compute")]


@pytest.mark.parametrize("module, name", LOT2, ids=[f"{m}.{n}" for m, n in LOT2])
def test_a_lot_two_name_is_in_the_api_with_its_docstring(module, name):
    test_the_name_is_in_the_api_with_its_docstring(module, name)


LOT3 = [("nbxtensor._impl.ops.tiles", "tile_starts"), ("nbxtensor.memory.host", "set_mmap_threshold"),
        ("nbxtensor.memory.host", "set_huge_pages"), ("nbxtensor.memory.host", "HostSwitchAlreadySet"),
        ("nbxtensor.memory.parked", "ParkedTensor"), ("nbxtensor.memory.parked", "AlreadyUploaded"),
        ("nbxtensor._impl.ops.inplace", "unary_"), ("nbxtensor.memory.prefetch", "LayerPrefetcher"),
        ("nbxtensor.memory.block_ratchet", "BlockRatchet"), ("nbxtensor.io.safetensors", "load_into_arenas")]


@pytest.mark.parametrize("module, name", LOT3, ids=[f"{m}.{n}" for m, n in LOT3])
def test_a_lot_three_name_is_in_the_api_with_its_docstring(module, name):
    test_the_name_is_in_the_api_with_its_docstring(module, name)
