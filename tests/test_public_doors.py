"""Every record of the public door tables, executed through the public path it names: each sample against its NumPy
reference, each alias on a small sample, each door without a tensor against what `docs/API.md` says of it.

The cells and their names are `_door_core.py`'s; `tools/public_api_test_audit.py` reads them in the JUnit report of a
CUDA run and of a Metal run. `NBX_CARD_TEST=1` is such a run: a host without a device fails there, it never skips.
"""
from __future__ import annotations

import contextlib
import os
import re
from collections.abc import Mapping
from types import SimpleNamespace

import numpy as np
import pytest

import nbxtensor as nt
from nbxtensor import device, memory
from nbxtensor.errors import DeviceQueryFailed, NoGpuRuntime

from _door_core import (AsDtype, alias_id, all_registered_doors, contract_id, door_function, door_path, regimes_of,
                        resolve, sample_id)

INFOS = all_registered_doors()
OPS = [i for i in INFOS if i.kind == "tensor"]
CELLS = [(info, regime, dtype, index) for info in OPS for regime in regimes_of(info) for dtype in info.dtypes
         for index in range(len(info.sample_builder(regime, dtype)))]
ALIASES = [(info, alias) for info in INFOS for alias in info.aliases]
CONTRACTS = [i for i in INFOS if i.kind == "contract"]


@pytest.fixture
def ordinal(record_property):
    """0, or None on a host without a device. The report says which backend answered."""
    try:
        cards, backend = device.count(), device.gpu_backend()
    except (DeviceQueryFailed, NoGpuRuntime):
        cards, backend = 0, "host"
    if cards < 1 and os.environ.get("NBX_CARD_TEST") == "1":
        pytest.fail("NBX_CARD_TEST=1 requires at least 1 active GPU/Metal device")
    record_property("backend", backend if cards else "host")
    return 0 if cards else None


def _given(value, ordinal):
    """A sample's argument as the door takes it: every array a tensor on the device, or on the host without one."""
    where = "cpu" if ordinal is None else ordinal
    if isinstance(value, AsDtype):
        return nt.Tensor.from_numpy(value.values, device=where).to(value.dtype)
    if isinstance(value, np.ndarray):
        return nt.Tensor.from_numpy(value, device=where)
    if isinstance(value, (list, tuple)):
        return type(value)(_given(v, ordinal) for v in value)
    if isinstance(value, Mapping):
        return {k: _given(v, ordinal) for k, v in value.items()}
    return value


def _same(got, want, sample, dtype):
    if isinstance(want, (list, tuple)):
        assert isinstance(got, (list, tuple)) and len(got) == len(want), f"{type(got).__name__} for {len(want)} results"
        for g, w in zip(got, want):
            _same(g, w, sample, dtype)
        return
    want = np.asarray(want)
    if isinstance(got, nt.Tensor):
        wide = {"float64": "float", "complex128": "complex"}.get(want.dtype.name)
        kind = dtype if wide and dtype.lstrip("b").startswith(wide) else want.dtype.name
        name = got.nbx_dtype.name.rstrip("_")
        assert name == kind, f"the result is {name}, {kind} is due"
        got = (got.float() if kind == "bfloat16" else got).numpy()
    got = np.asarray(got)
    assert got.shape == want.shape, f"the result is {got.shape}, {want.shape} is due"
    if want.dtype.kind in "biu":
        np.testing.assert_array_equal(got, want)
        return
    with np.errstate(over="ignore"):
        want = want.astype(got.dtype)           # a value past the type's range is its infinity
    np.testing.assert_allclose(got, want, rtol=sample.rtol, atol=sample.atol, equal_nan=True)


@contextlib.contextmanager
def _device_needed(ordinal):
    """On a host without a device, a door that computes refuses a host tensor by name: that one refusal is a skip.

    With a device nothing is converted, and under NBX_CARD_TEST=1 the fixture has already failed.
    """
    try:
        yield
    except RuntimeError as exc:
        if ordinal is None and "computed on a device and got a tensor of the host" in str(exc):
            pytest.skip(f"needs a GPU device: {exc}")
        raise


def _run(path, sample, dtype, ordinal):
    door, want = door_function(path), sample.reference_fn_or_value
    args = _given(tuple(sample.args_np), ordinal)
    kwargs = _given(sample.kwargs_np, ordinal)
    if sample.expected_error is not None:
        refusal = sample.expected_error
        kind, text = refusal if isinstance(refusal, tuple) else (refusal, "")
        with pytest.raises(kind) as caught, _device_needed(ordinal):
            door(*args, **kwargs)
        assert re.search(text, str(caught.value)), f"the refusal does not say {text!r}: {caught.value}"
        return
    if callable(want):
        want = want(*sample.args_np, **sample.kwargs_np)
    with _device_needed(ordinal):
        _same(door(*args, **kwargs), want, sample, dtype)


@pytest.mark.parametrize("info, regime, dtype, index", CELLS, ids=[sample_id(*cell) for cell in CELLS])
def test_a_door_gives_the_reference(info, regime, dtype, index, ordinal):
    try:
        _run(door_path(info.namespace, info.name), info.sample_builder(regime, dtype)[index], dtype, ordinal)
    finally:
        if regime == "grand" and ordinal is not None:
            memory.release_cached()


@pytest.mark.parametrize("info, alias", ALIASES, ids=[alias_id(*a) for a in ALIASES])
def test_an_alias_is_the_door(info, alias, ordinal):
    path = door_path(*alias)
    if info.kind == "contract":
        assert resolve(path) is resolve(door_path(info.namespace, info.name))
        return
    regime = "petit" if "petit" in regimes_of(info) else regimes_of(info)[0]
    for sample in info.sample_builder(regime, info.dtypes[0]):
        _run(path, sample, info.dtypes[0], ordinal)


@pytest.mark.parametrize("info", CONTRACTS, ids=[contract_id(i) for i in CONTRACTS])
def test_a_door_keeps_its_contract(info, ordinal):
    if info.requires_device and ordinal is None:
        pytest.skip("needs a GPU device")       # never under NBX_CARD_TEST=1: the fixture has failed
    _keeps(info, ordinal)


def _keeps(info, ordinal):
    """The door's contract, run. One that declares it needs no device runs on a host without one: a skip there would
    report a contract nobody checked, so it is a failure naming the door."""
    try:
        info.check_fn(ordinal)
    except pytest.skip.Exception as skipped:
        if ordinal is None and not info.requires_device:
            pytest.fail(f"{door_path(info.namespace, info.name)} declares requires_device=False and its contract "
                        f"skips on a host without a device: {skipped}")
        raise


def _contract(requires_device, check):
    return SimpleNamespace(namespace="memory", name="a_door", requires_device=requires_device, check_fn=check)


def test_a_contract_that_needs_no_device_may_not_skip_without_one():
    def skips(_ordinal):
        pytest.skip("no card here")
    with pytest.raises((pytest.fail.Exception, pytest.skip.Exception)) as said:     # a skip let through is red here
        _keeps(_contract(False, skips), None)
    assert said.type is pytest.fail.Exception
    assert re.search("a_door declares requires_device=False.*no card here", str(said.value))
    for requires, ordinal in ((False, 0), (True, None), (True, 0)):     # a device is there, or the door declares it
        with pytest.raises(pytest.skip.Exception):
            _keeps(_contract(requires, skips), ordinal)


def test_a_contract_that_holds_or_breaks_is_reported_as_it_is():
    seen = []
    _keeps(_contract(False, seen.append), None)
    assert seen == [None]

    def breaks(_ordinal):
        raise AssertionError("broken")
    with pytest.raises(AssertionError, match="broken"):
        _keeps(_contract(False, breaks), None)
