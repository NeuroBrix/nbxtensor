"""`nbxtensor.backend.device_facts.read(device_index)`: the card's own facts, read from its driver at first launch, one
entry per fact the backend answers, `{"value": int | bool, "source": str}`; a fact the backend does not offer is absent;
a fact it claims and cannot answer is refused by name (`DeviceFactUnreadable(fact, backend, why)`), never None and
never a default.

CUDA, HIP and Level Zero cannot run here: their readers are proven on RECORDED DRIVER ANSWERS (the wrappers' raw
answers faked, `facts_from(backend, answers)` turning them into the facts). Metal is proven on the same fixtures AND
live on this Mac, where every fact read must equal the value the M4 Pro's device files state (measured there).

What this test would catch if the code were wrong: a fact answered with None or a default, a fact a backend does not
offer present anyway, a driver failure answered with a number, the Metal heap alignment taken from one length when it
varies, a documented constant without its document, an unverified one not labelled so, the unified-memory question
answered by a second reader, a torch import on the way — RED."""
import os
import subprocess
import sys

import pytest

from nbxtensor.backend import backend_constants, device_facts
from nbxtensor.backend.device_facts import DeviceFactUnreadable, facts_from

FACTS = {"state_page_granule_bytes", "unified_memory", "shared_memory_per_block_bytes", "compute_units",
         "vmm_granularity_bytes", "device_memory_budget_bytes"}


class _Recorded:
    """A backend's raw driver answers for one device, as recorded: a method per wrapper call; an Exception instance
    stands for a driver call that failed."""

    def __init__(self, **answers):
        self._answers = answers

    def __getattr__(self, name):
        if name.startswith("_") or name not in self._answers:
            raise AttributeError(name)
        value = self._answers[name]

        def call():
            if isinstance(value, Exception):
                raise value
            return value
        return call


def _cuda(**over):
    base = dict(integrated=0, shared_memory_per_block=98304, multiprocessor_count=80, vmm_granularity=2097152,
                total_bytes=34359738368)                                   # a V100-SXM2 32 GB as its driver answers
    base.update(over)
    return _Recorded(**base)


def _well_formed(facts):
    assert set(facts) <= FACTS, set(facts) - FACTS
    for fact, entry in facts.items():
        assert set(entry) == {"value", "source"}, fact
        assert isinstance(entry["value"], (bool, int)) and entry["value"] is not None, fact
        assert isinstance(entry["source"], str) and entry["source"], fact


def test_cuda_facts_are_its_driver_answers_and_the_granule_its_document():
    facts = facts_from("cuda", _cuda())
    _well_formed(facts)
    assert {k: v["value"] for k, v in facts.items()} == {
        "unified_memory": False, "shared_memory_per_block_bytes": 98304, "compute_units": 80,
        "vmm_granularity_bytes": 2097152, "device_memory_budget_bytes": 34359738368, "state_page_granule_bytes": 128}
    assert facts["shared_memory_per_block_bytes"]["source"].startswith("cuDeviceGetAttribute(")
    assert "97" in facts["shared_memory_per_block_bytes"]["source"]
    assert "16" in facts["compute_units"]["source"]
    assert facts["unified_memory"]["source"] == "cuDeviceGetAttribute(CU_DEVICE_ATTRIBUTE_INTEGRATED=18)"
    assert facts["vmm_granularity_bytes"]["source"].startswith("cuMemGetAllocationGranularity")
    assert facts["device_memory_budget_bytes"]["source"].startswith("nvmlDeviceGetMemoryInfo")
    assert facts["state_page_granule_bytes"]["source"].startswith("documented:")


def test_a_cuda_card_without_virtual_memory_management_offers_no_granularity():
    facts = facts_from("cuda", _cuda(vmm_granularity=None))
    assert "vmm_granularity_bytes" not in facts
    _well_formed(facts)


@pytest.mark.parametrize("call, fact", [("shared_memory_per_block", "shared_memory_per_block_bytes"),
                                        ("multiprocessor_count", "compute_units"),
                                        ("integrated", "unified_memory"),
                                        ("vmm_granularity", "vmm_granularity_bytes")])
def test_a_cuda_driver_call_that_fails_is_refused_by_the_fact_s_name(call, fact):
    with pytest.raises(DeviceFactUnreadable) as refused:
        facts_from("cuda", _cuda(**{call: RuntimeError("CUDA_ERROR_INVALID_DEVICE")}))
    assert (refused.value.fact, refused.value.backend) == (fact, "cuda")
    assert "CUDA_ERROR_INVALID_DEVICE" in refused.value.why


@pytest.mark.parametrize("total", [None, 0])
def test_a_cuda_budget_nvml_does_not_answer_is_refused_never_guessed(total):
    with pytest.raises(DeviceFactUnreadable) as refused:
        facts_from("cuda", _cuda(total_bytes=total))
    assert refused.value.fact == "device_memory_budget_bytes"


def test_hip_facts_are_its_driver_answers_and_its_granule_is_labelled_unverified():
    facts = facts_from("hip", _Recorded(integrated=1, shared_memory_per_block=65536, multiprocessor_count=304,
                                        total_bytes=206141652992))
    _well_formed(facts)
    assert {k: v["value"] for k, v in facts.items()} == {
        "unified_memory": True, "shared_memory_per_block_bytes": 65536, "compute_units": 304,
        "device_memory_budget_bytes": 206141652992, "state_page_granule_bytes": 128}
    assert "vmm_granularity_bytes" not in facts
    assert facts["unified_memory"]["source"] == "hipDeviceGetAttribute(hipDeviceAttributeIntegrated=16)"
    assert "74" in facts["shared_memory_per_block_bytes"]["source"] and "63" in facts["compute_units"]["source"]
    assert facts["device_memory_budget_bytes"]["source"].startswith("hipMemGetInfo")
    granule = facts["state_page_granule_bytes"]["source"]
    assert granule.startswith("documented:") and "UNVERIFIED:" in granule


def test_level_zero_reads_the_cache_line_extension_where_the_driver_answers_it():
    raw = dict(integrated=False, shared_memory_per_block=131072, multiprocessor_count=64, total_bytes=17163091968)
    facts = facts_from("xpu", _Recorded(cache_line_size=64, **raw))
    _well_formed(facts)
    assert {k: v["value"] for k, v in facts.items()} == {
        "unified_memory": False, "shared_memory_per_block_bytes": 131072, "compute_units": 64,
        "device_memory_budget_bytes": 17163091968, "state_page_granule_bytes": 64}
    assert facts["state_page_granule_bytes"]["source"].startswith("zeDeviceGetCacheProperties(")
    # a driver without the extension: the documented line, said so
    documented = facts_from("xpu", _Recorded(cache_line_size=None, **raw))["state_page_granule_bytes"]
    assert documented["value"] == 64 and documented["source"].startswith("documented:")


def _metal(**over):
    base = dict(has_unified_memory=True, max_threadgroup_memory=32768, working_set_bytes=19069665280,
                heap_aligns={1 << k: 256 for k in range(21)})
    base.update(over)
    return _Recorded(device_answers=base, integrated=base["has_unified_memory"])


def test_metal_facts_are_the_device_s_answers_and_offer_no_cuda_only_fact():
    facts = facts_from("metal", _metal())
    _well_formed(facts)
    assert {k: v["value"] for k, v in facts.items()} == {
        "unified_memory": True, "shared_memory_per_block_bytes": 32768, "device_memory_budget_bytes": 19069665280,
        "state_page_granule_bytes": 256}
    assert facts["state_page_granule_bytes"]["source"].startswith("MTLDevice.heapBufferSizeAndAlign")


def test_a_metal_heap_alignment_that_varies_with_the_length_is_refused_by_name():
    aligns = {1 << k: 256 for k in range(21)}
    aligns[1 << 20] = 16384
    with pytest.raises(DeviceFactUnreadable) as refused:
        facts_from("metal", _metal(heap_aligns=aligns))
    assert (refused.value.fact, refused.value.backend) == ("state_page_granule_bytes", "metal")
    assert "16384" in refused.value.why


def test_a_backend_without_a_reader_is_refused_by_name():
    with pytest.raises(DeviceFactUnreadable) as refused:
        facts_from("vulkan", _Recorded())
    assert refused.value.backend == "vulkan"


def test_every_backend_states_how_it_releases_a_page_with_its_document():
    for backend in ("cuda", "hip", "xpu", "metal"):
        entry = device_facts.launch_facts(backend)["async_release"]
        assert entry["value"] is False and entry["source"], backend
    assert set(backend_constants.LAUNCH) == {"cuda", "hip", "xpu", "metal"}


def test_the_current_device_s_unified_memory_is_the_one_reader_s_answer(monkeypatch):
    from nbxtensor.backend import runtime
    monkeypatch.setattr(runtime, "gpu_backend", lambda: "metal")
    seen = []

    def recorded(index):
        seen.append(index)
        return _metal(has_unified_memory=False)
    monkeypatch.setitem(device_facts._ANSWERS, "metal", recorded)
    assert device_facts.host_shares_memory_with_device() is False
    assert seen == [None]                                       # the current device, through the same reader


_ON_M4_PRO = sys.platform == "darwin" and os.environ.get("NBX_GPU_BACKEND", "metal") == "metal"


def _chip():
    try:
        import Metal
        return str(Metal.MTLCreateSystemDefaultDevice().name())
    except Exception:
        return ""


@pytest.mark.skipif(not _ON_M4_PRO or _chip() != "Apple M4 Pro", reason="the stated values are the M4 Pro's")
def test_the_m4_pro_reads_what_its_device_files_state():
    from nbxtensor.backend import device_files
    stated_library = device_files.read("apple", "apple_m4_pro")
    facts = device_facts.read(0)
    _well_formed(facts)
    assert facts["unified_memory"]["value"] is True
    assert facts["shared_memory_per_block_bytes"]["value"] == stated_library["memory"]["max_shared_memory_per_block"]
    # the engine's half of apple_m4_pro.yml (memory.state_page_granule_bytes, MEASURED 2026-10-16 on this chip) and
    # the budget the profile plans in (recommendedMaxWorkingSetSize, MEASURED 2026-10-04: 19 069 665 280)
    assert facts["state_page_granule_bytes"]["value"] == 256
    assert facts["device_memory_budget_bytes"]["value"] == 19069665280
    assert "compute_units" not in facts and "vmm_granularity_bytes" not in facts
    assert device_facts.host_shares_memory_with_device() is facts["unified_memory"]["value"]


@pytest.mark.skipif(not _ON_M4_PRO, reason="the live read needs an Apple GPU")
def test_reading_the_facts_imports_no_torch():
    code = ("import sys; from nbxtensor.backend import device_facts; device_facts.read(0); "
            "print('torch' in sys.modules)")
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert out.stdout.strip() == "False", out.stdout + out.stderr


def _level_zero_stand_in():
    import importlib.util
    from pathlib import Path
    spec = importlib.util.spec_from_file_location(
        "_lz_contracts_facts", Path(__file__).with_name("test_the_level_zero_backend_keeps_its_contracts.py"))
    base = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(base)
    return base


@pytest.mark.parametrize("line, answer", [(64, 64), (128, 128), (0, None)])
def test_the_level_zero_cache_line_is_asked_through_its_extension_chained_to_the_cache_properties(line, answer):
    import ctypes
    base = _level_zero_stand_in()
    Z = base.Z

    class CacheZe(base.FakeZe):
        """The stand-in loader answering zeDeviceGetCacheProperties: one cache, the extension filled when the driver
        has it (`line` > 0), left untouched when it does not."""

        def zeDeviceGetCacheProperties(self, dev, n, props):
            self.calls.append(("zeDeviceGetCacheProperties", props is not None))
            if props is None:
                base._obj(n).value = 1
                return 0
            p = props[0]
            assert p.stype == Z._ST_DEVICE_CACHE_PROPERTIES
            ext = ctypes.cast(p.pNext, ctypes.POINTER(Z._CacheLineSizeExt)).contents
            assert ext.stype == Z._ST_DEVICE_CACHELINE_SIZE_EXT
            if line:
                ext.cacheLineSize = line
            return 0
    rt = Z.LevelZeroRuntime(lib=CacheZe())
    assert rt.cache_line_size(0) == answer
