"""The library's suite on a host without a device: its card tests skip by name (`_no_device.py`, the one mechanism the
engine's suite registers too)."""
from _no_device import (pytest_configure, pytest_make_collect_report, pytest_runtest_call,  # noqa: F401
                        pytest_runtest_setup)
import logging
import pytest


@pytest.fixture
def library_log(caplog):
    """Capture `nbxtensor.*` debug log records emitted since the previous call."""
    caplog.set_level(logging.DEBUG, logger="nbxtensor")

    def text() -> str:
        out = "\n".join(r.getMessage() for r in caplog.records)
        caplog.clear()
        return out

    return text


@pytest.fixture
def without_matrix_unit(monkeypatch):
    """The card as if its profile declared no `matrix_unit`."""
    import importlib
    from nbxtensor._impl.ops import wrappers as W
    monkeypatch.setattr("nbxtensor._impl.ops.matrix_units.matrix_unit", lambda: {})
    for _m in (W, *(importlib.import_module(f"nbxtensor._impl.ops.{f}") for f in W._FAMILY_MODULES)):
        monkeypatch.setattr(_m, "_matrix_unit", lambda: {})


@pytest.fixture(autouse=True)
def _reclaimers_of_this_test_alone(monkeypatch):
    """A proof worker registers itself for the allocator's refusals when it starts: one a test made up is forgotten with
    the test, never asked for its memory by a later one."""
    from nbxtensor.memory.allocator import DeviceAllocator
    monkeypatch.setattr(DeviceAllocator, "_idle_reclaimers", list(DeviceAllocator._idle_reclaimers))


@pytest.fixture
def needs_device():
    """Skip on a host without a visible GPU device."""
    from nbxtensor import device
    from nbxtensor.errors import NoGpuRuntime
    try:
        n = device.count()
    except NoGpuRuntime:
        n = 0
    if n < 1:
        pytest.skip("needs a GPU device: none visible on this host")


def owned_cache_env(root) -> dict:
    """Return environment overrides isolating Triton and replay caches under `root`."""
    from pathlib import Path
    root = Path(root)
    return {"TRITON_CACHE_DIR": str(root / "triton"),
            "NBX_REPLAY_CACHE": str(root / "replay")}


import sys as _sys

import pytest as _pytest


@_pytest.fixture(autouse=True)
def _a_fresh_compile_memo():
    """Each test starts with no compile settled in this process (`backend.compile_bound._SETTLED`): the memo keeps a
    worker's answer for the rest of a run, and a test that stands in a worker of its own must be asked, never answered
    by an earlier test's compile of the same spec."""
    cb = _sys.modules.get("nbxtensor.backend.compile_bound")
    if cb is not None:
        cb._SETTLED.clear()
    yield


@_pytest.fixture
def device_profile_comes_back():
    """The device description in force, the capability it was resolved for and the card's read facts are given back as
    the test found them, on the same objects. Resolving a capability records it as the one in force
    (`device_files.for_arch`), so a test that resolves another class's leaves every later test of the process under it:
    a Blackwell's figures, an Intel class's tiles on a V100, an AMD class on a machine without a card."""
    from nbxtensor._impl.ops import _configs
    held = [(d, dict(d)) for d in (_configs._ACTIVE_PROFILE, _configs._IN_FORCE, _configs._DEVICE_FACTS)]
    yield
    for d, before in held:
        d.clear()
        d.update(before)


@_pytest.fixture
def triton_knobs_come_back():
    """Triton's own knobs, given back as the test found them: the test assigns them (`triton.knobs.cache.dir = ...`),
    which also sets their environment variables. Never `monkeypatch.setattr` on one: its undo writes the value it READ
    as an explicit setting, and from then on the environment is no longer asked. Every later test of the process that
    set `TRITON_CACHE_DIR` to own a cold cache compiled in the machine's warm one."""
    knobs = _pytest.importorskip("triton").knobs
    with knobs.cache.scope(), knobs.compilation.scope(), knobs.runtime.scope():
        yield knobs


@_pytest.fixture
def native_paths_stepped_aside():
    """The allocator's designed door (`AllocatorInterceptor`) stands in front of the device operations for the cell
    and is removed at its teardown. While one stands, the native fast paths step aside (each runs only with no
    interceptor in force), so every allocation and every launch passes the Python wrappers and the Python launcher,
    whatever state an earlier test left the process in. The value is the interceptor: `start()` begins counting the
    byte sizes of the allocations asked for from then on, a runtime sweep's left out, and returns their live list."""
    from nbxtensor.memory.allocator import AllocatorInterceptor, DeviceAllocator

    class _Counting(AllocatorInterceptor):
        def __init__(self):
            self.sizes = None

        def malloc(self, direct, nbytes, dev_idx, pooled):
            if self.sizes is not None and not self.unmeasured:       # a cold key's sweep is not the cell's
                self.sizes.append(nbytes)
            return direct(nbytes, dev_idx, pooled)

        def start(self):
            self.sizes = []
            return self.sizes

    door = _Counting()
    DeviceAllocator.install_interceptor(door)
    try:
        yield door
    finally:
        DeviceAllocator.remove_interceptor(door)


@_pytest.fixture
def counted_allocations(native_paths_stepped_aside):
    """The device allocations a cell's wrapper makes, counted through `native_paths_stepped_aside`. The value is a
    function: called, it starts the count afresh and returns the live list of the byte sizes asked for from then on."""
    return native_paths_stepped_aside.start
