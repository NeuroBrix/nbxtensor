"""`nbxtensor.backend.device_files.merged(file, facts, measured, policies, backend=, required=)`: the ONE resolution of a
device's description key: stated in its file > read from its driver > measured once > how the library launches >
documented > policy > absent (refused by name, `DeviceKeyUnresolved`, where the caller requires it). A pure function:
everything it decides from is passed in. The library's picker (`ops/_configs.arch_smem_budget`) goes through it, fed
by the current card's `device_facts.read`, so a card no device file covers runs on its own driver's answer.

What this test would catch if the code were wrong: a read fact ignored by the picker (a card with no file refused for
want of a number its driver gives), a read value overriding a stated one (or a mismatch kept silent), a documented
value ranked above a read or measured one, a policy applied over a fact, a key nothing answers handed a default
instead of a refusal by name, a driver call inside merged, the Volta or M4 Pro descriptions changed by the move — RED.
"""
import ctypes
import json
import logging

import pytest

from nbxtensor.backend import device_files
from nbxtensor.backend.device_files import DeviceKeyUnresolved, merged
from nbxtensor._impl.ops import _configs

SMEM, GRANULE, RELEASE = "memory.max_shared_memory_per_block", "memory.state_page_granule_bytes", "memory.async_release"


def _answer(facts=None, documented=None, refused=None):
    """A `device_facts.read` answer, as recorded."""
    return {"facts": {k: {"value": v, "source": f"call({k})"} for k, v in (facts or {}).items()},
            "documented": {k: {"value": v, "source": f"documented:https://vendor.example/{k}"}
                           for k, v in (documented or {}).items()},
            "refused": {k: {"why": why, "source": f"call({k})"} for k, why in (refused or {}).items()}}


def _get(desc, dotted):
    for part in dotted.split("."):
        desc = desc[part]
    return desc


# --- the order ------------------------------------------------------------------------------------------------------

def test_stated_wins_over_read_and_the_mismatch_is_said_naming_both(caplog):
    file = {"memory": {"max_shared_memory_per_block": 98304}}
    with caplog.at_level(logging.WARNING):
        out = merged(file, _answer({"shared_memory_per_block_bytes": 65536}))
    assert _get(out, SMEM) == 98304
    said = " ".join(r.getMessage() for r in caplog.records)
    assert "98304" in said and "65536" in said and "kept" in said, said
    assert file == {"memory": {"max_shared_memory_per_block": 98304}}           # nothing edited


def test_a_read_fact_fills_the_key_its_file_leaves_unstated():
    out = merged({"memory": {}}, _answer({"shared_memory_per_block_bytes": 65536, "state_page_granule_bytes": 64}))
    assert _get(out, SMEM) == 65536 and _get(out, GRANULE) == 64


def test_documented_ranks_below_read():
    """qa m2 / ORCH (3): a documented constant is not a read fact; where both exist, the read wins."""
    out = merged({}, _answer({"state_page_granule_bytes": 256}, documented={"state_page_granule_bytes": 128}))
    assert _get(out, GRANULE) == 256


def test_documented_ranks_below_measured_and_launch_and_above_policy():
    measured = {"memory": {"state_page_granule_bytes": 512}}
    out = merged({}, _answer(documented={"state_page_granule_bytes": 128}), measured)
    assert _get(out, GRANULE) == 512
    policy = {GRANULE: {"value": 4096, "source": "an application policy"}}
    out = merged({}, _answer(documented={"state_page_granule_bytes": 128}), None, policy)
    assert _get(out, GRANULE) == 128
    assert _get(merged({}, None, None, policy), GRANULE) == 4096


def test_measured_once_fills_what_is_neither_stated_nor_read():
    measured = {"memory": {"compiled_op_workspace": 123, "max_shared_memory_per_block": 1}}
    out = merged({"memory": {"compiled_op_workspace": 7}}, _answer({"shared_memory_per_block_bytes": 65536}),
                 measured)
    assert _get(out, "memory.compiled_op_workspace") == 7                       # stated
    assert _get(out, SMEM) == 65536                                             # read beats measured
    assert _get(merged({}, None, measured), "memory.compiled_op_workspace") == 123


def test_the_launch_fact_comes_from_the_backend_table_and_yields_to_a_stated_one():
    assert _get(merged({}, backend="cuda"), RELEASE) is False
    assert _get(merged({"memory": {"async_release": True}}, backend="cuda"), RELEASE) is True
    assert "memory" not in merged({}, backend=None)                             # no backend: no launch fact


def test_policies_apply_last_in_their_three_forms_each_with_its_source():
    budget = _answer({"device_memory_budget_bytes": 16 << 30})
    policies = {"memory.a": {"value": 0.2, "source": "s"},
                "memory.b": {"fraction_of_device_memory": 0.1, "source": "vLLM gpu_memory_utilization 0.9"},
                "memory.c": {"per_backend": {"cuda": 0, "metal": 5}, "source": "s"}}
    out = merged({"memory": {"a": 1}}, budget, None, policies, backend="metal")
    assert out["memory"] == {"a": 1, "b": int(0.1 * (16 << 30)), "c": 5, "async_release": False}
    out = merged({}, None, None, policies, backend="hip")                       # no budget read, no hip entry
    assert out["memory"] == {"a": 0.2, "async_release": False}
    with pytest.raises(ValueError, match="source"):
        merged({}, None, None, {"memory.d": {"value": 1}})
    with pytest.raises(ValueError, match="none of"):
        merged({}, None, None, {"memory.d": {"cap": 1, "source": "s"}})


def test_a_required_key_nothing_answers_is_refused_by_name_with_the_driver_s_words():
    with pytest.raises(DeviceKeyUnresolved) as e:
        merged({}, _answer(refused={"shared_memory_per_block_bytes": "CUDA_ERROR_INVALID_DEVICE"}), required=[SMEM])
    assert e.value.key == SMEM and "CUDA_ERROR_INVALID_DEVICE" in str(e.value)
    with pytest.raises(DeviceKeyUnresolved, match="memory.nothing"):
        merged({}, None, required=["memory.nothing"])
    assert _get(merged({}, _answer({"shared_memory_per_block_bytes": 1024}), required=[SMEM]), SMEM) == 1024


def test_merged_calls_no_driver(monkeypatch):
    from nbxtensor.backend import device_facts, runtime

    def refused(*_a, **_k):
        raise AssertionError("merged asked a driver")
    monkeypatch.setattr(device_facts, "read", refused)
    monkeypatch.setattr(runtime, "gpu_backend", refused)
    merged(("nvidia", "volta"), _answer({"shared_memory_per_block_bytes": 98304}), {"memory": {"x": 1}},
           {"memory.y": {"value": 2, "source": "s"}}, backend="cuda", required=[SMEM])


@pytest.mark.parametrize("vendor, name", [("nvidia", "volta"), ("apple", "apple_m4_pro"), ("apple", "apple_silicon")])
def test_a_device_file_resolves_byte_identical_through_merged(vendor, name):
    """Fingerprint: with no fact, measure, launch fact or policy, merged is the two halves exactly as before; with the
    card's own read facts (the stated values), still byte-identical."""
    before = json.dumps(device_files.merge(device_files.read(vendor, name), {}), sort_keys=True)
    assert json.dumps(merged((vendor, name)), sort_keys=True) == before
    stated = merged((vendor, name))["memory"]["max_shared_memory_per_block"]
    again = merged((vendor, name), _answer({"shared_memory_per_block_bytes": stated}))
    assert json.dumps(again, sort_keys=True) == before


# --- the picker -----------------------------------------------------------------------------------------------------

@pytest.fixture
def picker(monkeypatch):
    """A clean picker: no profile in force, no facts read, the arch and the card's answer faked by each test."""
    from nbxtensor.backend import launcher
    monkeypatch.setattr(_configs, "_ACTIVE_PROFILE", {})
    monkeypatch.setattr(_configs, "_DEVICE_FACTS", {})
    monkeypatch.setattr(_configs, "_UNDOCUMENTED", {})
    monkeypatch.setattr(_configs, "_READ_ANNOUNCED", set())

    def fake(arch, backend, answer):
        monkeypatch.setattr(launcher, "arch_name", lambda: arch)
        _configs._DEVICE_FACTS.update(backend=backend, answer=answer)
    return fake


def test_a_card_no_description_file_covers_resolves_its_smem_budget_from_its_driver(picker, caplog):
    """qa B1: a device no file covers (an arch string no file declares or prefixes) is no longer refused for want of a
    number its driver gives: the picker resolves the budget from the read fact, and says so."""
    picker("zz-unknown-gpu", "hip", _answer({"shared_memory_per_block_bytes": 65536}))
    with caplog.at_level(logging.WARNING):
        assert _configs.arch_smem_budget() == 65536
        assert _configs.fits_shared_memory(65536) and not _configs.fits_shared_memory(65537)
    said = " ".join(r.getMessage() for r in caplog.records)
    assert "zz-unknown-gpu" in said and "read from its driver" in said, said


def test_a_card_with_no_file_and_no_answer_is_still_refused_by_name_with_the_driver_s_words(picker):
    picker("zz-unknown-gpu", "hip", _answer(refused={"shared_memory_per_block_bytes": "hipErrorInvalidDevice"}))
    assert _configs.arch_smem_budget() is None
    with pytest.raises(RuntimeError, match="hipErrorInvalidDevice"):
        _configs.fits_shared_memory(1024)


def test_a_minor_no_file_documents_runs_on_its_own_read_budget_never_its_major_s(picker):
    picker(81, "cuda", _answer({"shared_memory_per_block_bytes": 101376}))
    assert _configs.arch_smem_budget() == 101376


def test_a_stated_budget_is_never_second_guessed_by_a_driver_call(picker, monkeypatch):
    from nbxtensor.backend import device_facts
    picker(70, "cuda", None)
    _configs._DEVICE_FACTS.clear()

    def refused(*_a, **_k):
        raise AssertionError("the picker asked the driver for a budget its file states")
    monkeypatch.setattr(device_facts, "read", refused)
    assert _configs.arch_smem_budget() == 98304                                 # volta.yml, measured
    assert _configs.active_vendor_profile()["_profile"] == "volta"


def test_the_picker_reads_the_current_card_once_through_the_one_reader(picker, monkeypatch):
    from nbxtensor.backend import device_facts, runtime
    picker("zz-unknown-gpu", "hip", None)
    _configs._DEVICE_FACTS.clear()
    asked = []

    def read(index=0):
        asked.append(index)
        return _answer({"shared_memory_per_block_bytes": 49152})
    monkeypatch.setattr(device_facts, "read", read)
    monkeypatch.setattr(runtime, "gpu_backend", lambda: "hip")
    assert _configs.arch_smem_budget() == 49152 and _configs.arch_smem_budget() == 49152
    assert asked == [None]                                                      # the current card, once
    device_files.forget()
    assert _configs.arch_smem_budget() == 49152 and asked == [None, None]       # forget: read again


# --- the new driver calls (recorded answers) -----------------------------------------------------------------------

class _HipLib:
    """The HIP runtime's attribute and granularity calls as a recording."""

    def __init__(self, vmm, granularity=2097152, rc=0):
        self.vmm, self.granularity, self.rc, self.props = vmm, granularity, rc, []
        for name in ("hipModuleLoadData", "hipModuleGetFunction", "hipModuleLaunchKernel"):
            setattr(self, name, object())

    def hipGetErrorString(self, ret):
        return b"hipErrorNotSupported"

    def hipDeviceGetAttribute(self, out, attr, ordinal):
        assert attr == 89, attr
        ctypes.cast(out, ctypes.POINTER(ctypes.c_int)).contents.value = self.vmm
        return 0

    def hipMemGetAllocationGranularity(self, out, prop, option):
        p = ctypes.cast(prop, ctypes.POINTER(ctypes.c_char * 64))
        from nbxtensor.backend.launcher import _HipAllocProp
        self.props.append(_HipAllocProp.from_buffer_copy(bytes(p.contents)[:ctypes.sizeof(_HipAllocProp)]))
        assert option == 0
        ctypes.cast(out, ctypes.POINTER(ctypes.c_size_t)).contents.value = self.granularity
        return self.rc


def _hip(lib):
    from nbxtensor.backend.launcher import HipDriver
    return HipDriver(lib=lib)


def test_hip_reads_its_vmm_granularity_where_the_device_has_virtual_memory():
    lib = _HipLib(vmm=1)
    assert _hip(lib).vmm_granularity(3) == 2097152
    (prop,) = lib.props
    assert (prop.type, prop.location.type, prop.location.id) == (1, 1, 3)       # pinned, on device 3
    assert _hip(_HipLib(vmm=0)).vmm_granularity(0) is None                      # no VMM: not offered
    with pytest.raises(RuntimeError, match="hipMemGetAllocationGranularity"):
        _hip(_HipLib(vmm=1, rc=801)).vmm_granularity(0)


def test_level_zero_asks_its_virtual_memory_page_size_for_the_smallest_reservation():
    import importlib.util
    from pathlib import Path
    spec = importlib.util.spec_from_file_location(
        "_lz_contracts_vmm", Path(__file__).with_name("test_the_level_zero_backend_keeps_its_contracts.py"))
    base = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(base)

    class PageZe(base.FakeZe):
        def zeVirtualMemQueryPageSize(self, ctx, dev, size, out):
            self.calls.append(("zeVirtualMemQueryPageSize", size.value))
            base._obj(out).value = 65536
            return 0
    lib = PageZe()
    rt = base.Z.LevelZeroRuntime(lib=lib)
    assert rt.vmm_page_size(0) == 65536
    assert ("zeVirtualMemQueryPageSize", 1) in lib.calls
