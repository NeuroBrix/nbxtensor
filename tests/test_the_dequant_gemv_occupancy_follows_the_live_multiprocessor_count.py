"""The M=1 dequant-GEMV occupancy rule reads the device it runs on: the grid it aims for is the live
multiprocessor count times a wave count, so no device file has to state it.

A profile that states `block_sizes.dequant_gemv.min_programs` keeps it as an override. A backend that reports no
count keeps the pinned BLOCK_N and still launches. A malformed value in a profile is refused by name. The driver
queries are faked here: nothing reaches a card."""

import ctypes

import pytest

import nbxtensor.backend.launcher as L
import nbxtensor._impl.ops.linalg_wrappers as W
from nbxtensor._impl.ops.dequant_gemv import BLOCK_N


@pytest.fixture
def rule(monkeypatch):
    """Set the device file's dequant_gemv entry and the live count; the rule is re-read for each case."""

    def set_(config, count):
        monkeypatch.setattr(W, "_DEQUANT_GEMV_MIN_PROGRAMS", None)
        monkeypatch.setattr(W, "_dequant_gemv_config", lambda: config)
        monkeypatch.setattr(L, "multiprocessor_count", lambda: count)

    return set_


def test_a_profile_without_the_key_aims_for_two_waves_of_the_live_multiprocessors(rule):
    rule({}, 80)
    # N 4096 at the pinned 64 is a 64-program grid; halved until it reaches 2 x 80 = 160 programs
    assert BLOCK_N == 64
    assert W._dequant_gemv_block_n(4096) == 16


def test_a_backend_that_reports_no_count_keeps_the_pinned_block_and_launches(rule):
    rule({}, None)
    assert W._dequant_gemv_block_n(4096) == BLOCK_N


def test_a_wave_count_stated_in_the_profile_is_used(rule):
    rule({"waves": 4}, 80)
    # 4 x 80 = 320: 64 -> 128 -> 256 -> 512 programs
    assert W._dequant_gemv_block_n(4096) == 8


def test_a_stated_min_programs_overrides_the_count(rule):
    rule({"min_programs": 80}, 999)
    assert W._dequant_gemv_block_n(4096) == 32


@pytest.mark.parametrize(
    "config, named",
    [({"min_programs": "many"}, "min_programs"), ({"min_programs": -1}, "min_programs"),
     ({"waves": 0}, "waves"), ({"waves": 1.5}, "waves")],
)
def test_a_malformed_value_is_refused_by_name(rule, config, named):
    rule(config, 80)
    with pytest.raises(ValueError, match=rf"block_sizes\.dequant_gemv\.{named}"):
        W._dequant_gemv_block_n(4096)


class _Lib:
    """A driver library that answers one device attribute."""

    def __init__(self, answers):
        self.answers, self.asked = answers, []

    def _get(self, out, attr, dev):
        self.asked.append(attr)
        out._obj.value = self.answers[attr]
        return 0

    cuDeviceGetAttribute = hipDeviceGetAttribute = _get


@pytest.fixture
def device_zero(monkeypatch):
    from nbxtensor.memory.allocator import DeviceAllocator
    monkeypatch.setattr(DeviceAllocator, "get_device", staticmethod(lambda: 0))


def test_cuda_asks_the_driver_for_its_multiprocessor_count(device_zero):
    driver = L.CudaDriver.__new__(L.CudaDriver)
    driver.lib = _Lib({16: 80})                  # CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT
    driver._check = lambda ret, what: None
    assert driver.multiprocessor_count() == 80
    assert driver.lib.asked == [16]


def test_hip_asks_the_driver_for_its_multiprocessor_count(device_zero):
    driver = L.HipDriver.__new__(L.HipDriver)
    driver.lib = _Lib({63: 120})                 # hipDeviceAttributeMultiprocessorCount
    driver._check = lambda ret, what: None
    assert driver.multiprocessor_count() == 120
    assert driver.lib.asked == [63]


def test_a_backend_without_the_query_answers_none(monkeypatch):
    class _NoCount(L.Driver):
        pass

    monkeypatch.setattr(L, "_SM_COUNT", L._UNREAD, raising=False)
    monkeypatch.setattr(L, "active_driver", lambda: _NoCount.__new__(_NoCount))
    assert L.multiprocessor_count() is None
