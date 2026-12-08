"""The library's suite on a host without a device: its card tests skip by name (`_no_device.py`, the one mechanism the
engine's suite registers too)."""
from _no_device import (pytest_configure, pytest_make_collect_report, pytest_runtest_call,  # noqa: F401
                        pytest_runtest_setup)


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
