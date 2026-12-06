"""`nbxtensor.backend.device_facts.read(device_index)`: the card's own facts, read from its driver at first launch, in three
maps: `facts` ({fact: {"value", "source"}}, what the driver answered), `documented` (a backend value no driver call
answers, its source `documented:<vendor URL>`, never mixed with the read facts) and `refused` ({fact: {"why",
"source"}}: refused PER FACT, one unreadable fact never drops the others); a fact the backend does not offer is in none
of them; never None, never a default.

CUDA, HIP and Level Zero cannot run here: their readers are proven on RECORDED DRIVER ANSWERS (the wrappers' raw
answers faked, `facts_from(backend, answers)` turning them into the facts). Metal is proven on the same fixtures AND
live on this Mac, where every fact read must equal the value the M4 Pro's device files state (measured there).

What this test would catch if the code were wrong: a fact answered with None or a default, a fact a backend does not
offer present anyway, a driver failure answered with a number or dropping the other facts, the Metal heap alignment
taken from one length when it varies, a documented constant among the read facts or without its vendor page, a
per-chip value stated as a backend constant, the unified-memory question answered by a second reader, a torch import on
the way — RED."""
import ctypes
import os
import subprocess
import sys

import pytest

from nbxtensor.backend import backend_constants, device_facts
from nbxtensor.backend.device_facts import DeviceFactUnreadable, facts_from

FACTS = {"state_page_granule_bytes", "unified_memory", "shared_memory_per_block_bytes", "compute_units",
         "vmm_granularity_bytes", "device_memory_budget_bytes", "max_buffer_bytes"}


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


def _well_formed(answer):
    """The three maps, each entry of its own form; a fact in at most one of facts / refused; documented never a fact
    the driver answered; every documented source a vendor page (https), never UNVERIFIED."""
    assert set(answer) == {"facts", "documented", "refused"}, set(answer)
    facts, documented, refused = answer["facts"], answer["documented"], answer["refused"]
    for part in (facts, documented, refused):
        assert set(part) <= FACTS, set(part) - FACTS
    for fact, entry in list(facts.items()) + list(documented.items()):
        assert set(entry) == {"value", "source"}, fact
        assert isinstance(entry["value"], (bool, int)) and entry["value"] is not None, fact
        assert isinstance(entry["source"], str) and entry["source"], fact
    for fact, entry in documented.items():
        assert entry["source"].startswith("documented:https://"), (fact, entry["source"])
        assert "UNVERIFIED" not in entry["source"], fact
        assert fact not in facts, fact
    for fact, entry in refused.items():
        assert set(entry) == {"why", "source"} and entry["why"] and entry["source"], fact
        assert fact not in facts, fact


def _values(answer):
    return {k: v["value"] for k, v in answer["facts"].items()}


def test_cuda_facts_are_its_driver_answers_and_the_granule_its_document_apart():
    answer = facts_from("cuda", _cuda())
    _well_formed(answer)
    facts = answer["facts"]
    assert _values(answer) == {
        "unified_memory": False, "shared_memory_per_block_bytes": 98304, "compute_units": 80,
        "vmm_granularity_bytes": 2097152, "device_memory_budget_bytes": 34359738368}
    assert "max_buffer_bytes" not in facts and "max_buffer_bytes" not in answer["refused"]   # CUDA states none
    assert facts["shared_memory_per_block_bytes"]["source"].startswith("cuDeviceGetAttribute(")
    assert "97" in facts["shared_memory_per_block_bytes"]["source"]
    assert "16" in facts["compute_units"]["source"]
    assert facts["unified_memory"]["source"] == "cuDeviceGetAttribute(CU_DEVICE_ATTRIBUTE_INTEGRATED=18)"
    assert facts["vmm_granularity_bytes"]["source"].startswith("cuMemGetAllocationGranularity")
    assert facts["device_memory_budget_bytes"]["source"].startswith("nvmlDeviceGetMemoryInfo")
    granule = answer["documented"]["state_page_granule_bytes"]
    assert granule["value"] == 128 and granule["source"].startswith("documented:https://docs.nvidia.com/")


def test_a_cuda_card_without_virtual_memory_management_offers_no_granularity():
    answer = facts_from("cuda", _cuda(vmm_granularity=None))
    assert "vmm_granularity_bytes" not in answer["facts"] and "vmm_granularity_bytes" not in answer["refused"]
    _well_formed(answer)


@pytest.mark.parametrize("call, fact", [("shared_memory_per_block", "shared_memory_per_block_bytes"),
                                        ("multiprocessor_count", "compute_units"),
                                        ("integrated", "unified_memory"),
                                        ("vmm_granularity", "vmm_granularity_bytes")])
def test_a_cuda_driver_call_that_fails_is_refused_by_the_fact_s_name_and_the_others_are_kept(call, fact):
    answer = facts_from("cuda", _cuda(**{call: RuntimeError("CUDA_ERROR_INVALID_DEVICE")}))
    _well_formed(answer)
    assert "CUDA_ERROR_INVALID_DEVICE" in answer["refused"][fact]["why"]
    assert answer["refused"][fact]["source"] == backend_constants.FACT_SOURCES["cuda"][fact]
    whole = facts_from("cuda", _cuda())["facts"]
    assert set(answer["facts"]) == set(whole) - {fact}, set(answer["facts"])   # every other fact still read


@pytest.mark.parametrize("total", [None, 0])
def test_a_cuda_budget_nvml_does_not_answer_is_refused_and_the_granule_and_smem_stay_read(total):
    answer = facts_from("cuda", _cuda(total_bytes=total))
    _well_formed(answer)
    assert "device_memory_budget_bytes" in answer["refused"]
    assert answer["facts"]["shared_memory_per_block_bytes"]["value"] == 98304          # qa m1: not lost with it
    assert answer["documented"]["state_page_granule_bytes"]["value"] == 128


def _hip(**over):
    base = dict(integrated=1, shared_memory_per_block=65536, multiprocessor_count=304, vmm_granularity=2097152,
                cache_line_size=128, total_bytes=206141652992)                 # an MI300X as its runtimes answer
    base.update(over)
    return _Recorded(**base)


@pytest.mark.parametrize("granularity", [2097152, None])
def test_hip_facts_are_its_driver_answers_and_its_cache_line_is_read_through_hsa(granularity):
    answer = facts_from("hip", _hip(vmm_granularity=granularity))
    _well_formed(answer)
    facts = answer["facts"]
    want = {"unified_memory": True, "shared_memory_per_block_bytes": 65536, "compute_units": 304,
            "device_memory_budget_bytes": 206141652992, "state_page_granule_bytes": 128}
    if granularity:
        want["vmm_granularity_bytes"] = granularity
        assert facts["vmm_granularity_bytes"]["source"].startswith("hipMemGetAllocationGranularity(")
    assert _values(answer) == want
    assert facts["state_page_granule_bytes"]["source"] == "hsa_agent_get_info(HSA_AMD_AGENT_INFO_CACHELINE_SIZE)"
    assert facts["unified_memory"]["source"] == "hipDeviceGetAttribute(hipDeviceAttributeIntegrated=16)"
    assert "74" in facts["shared_memory_per_block_bytes"]["source"] and "63" in facts["compute_units"]["source"]
    assert facts["device_memory_budget_bytes"]["source"].startswith("hipMemGetInfo")
    assert answer["documented"] == {} and answer["refused"] == {}
    assert "max_buffer_bytes" not in facts                                      # HIP states none


#: the policy an application states under the HIP cache line (NeuroBrix: config/vendors/policies.yml): the largest
#: line the ROCm documentation gives (128 B on CDNA2; 64 B on MI100)
HIP_LINE_POLICY = {"memory.state_page_granule_bytes": {"per_backend": {"hip": 128}, "source": (
    "https://rocm.docs.amd.com/projects/rocprofiler-compute/en/docs-7.2.3/conceptual/l2-cache.html")}}


def test_a_hip_host_without_hsa_refuses_the_cache_line_alone_and_the_policy_answers_it():
    from nbxtensor.backend.device_files import merged
    from nbxtensor.backend.hsa import HsaUnavailable
    answer = facts_from("hip", _hip(cache_line_size=HsaUnavailable("no HSA runtime library on this host")))
    _well_formed(answer)
    assert "no HSA runtime library" in answer["refused"]["state_page_granule_bytes"]["why"]
    assert answer["facts"]["shared_memory_per_block_bytes"]["value"] == 65536  # the others still read
    out = merged({}, answer, None, HIP_LINE_POLICY, backend="hip", required=["memory.state_page_granule_bytes"])
    assert out["memory"]["state_page_granule_bytes"] == 128
    read = merged({}, facts_from("hip", _hip(cache_line_size=64)), None, HIP_LINE_POLICY, backend="hip")
    assert read["memory"]["state_page_granule_bytes"] == 64                    # read beats the policy


class _Hsa:
    """libhsa-runtime64 as a recording: GPU agents at PCI locations (domain, bus, device) with their cache lines, and a
    CPU agent first (enumeration order is not the HIP order)."""

    def __init__(self, gpus, init_rc=0):
        from nbxtensor.backend import hsa
        self.hsa, self.init_rc, self.calls = hsa, init_rc, []
        self.agents = {1: (0, None, None)}                                     # handle -> (device type, bdf, line)
        for handle, ((domain, bus, dev), line) in enumerate(gpus.items(), start=2):
            self.agents[handle] = (hsa.DEVICE_TYPE_GPU, (domain, (bus << 8) | (dev << 3)), line)

    def hsa_init(self):
        self.calls.append("init")
        return self.init_rc

    def hsa_shut_down(self):
        self.calls.append("shut_down")
        return 0

    def hsa_iterate_agents(self, callback, data):
        for handle in self.agents:
            rc = callback(self.hsa._Agent(handle), data)
            if rc:
                return rc
        return 0

    def hsa_agent_get_info(self, agent, attribute, out):
        kind, where, line = self.agents[agent.handle]
        value = {self.hsa.AGENT_INFO_DEVICE: kind,
                 self.hsa.AMD_AGENT_INFO_DOMAIN: where and where[0],
                 self.hsa.AMD_AGENT_INFO_BDFID: where and where[1],
                 self.hsa.AMD_AGENT_INFO_CACHELINE_SIZE: line}[attribute.value]
        ctypes.cast(out, ctypes.POINTER(ctypes.c_uint32)).contents.value = value
        return 0


def test_hsa_answers_the_cache_line_of_the_agent_at_the_hip_device_s_pci_location():
    from nbxtensor.backend.hsa import HsaAgents, HsaUnavailable
    lib = _Hsa({(0, 0x03, 0): 64, (0, 0x83, 0): 128})
    assert HsaAgents(lib).cacheline_size((0, 0x83, 0)) == 128
    assert HsaAgents(lib).cacheline_size((0, 0x03, 0)) == 64
    assert lib.calls == ["init", "shut_down", "init", "shut_down"]             # opened and closed around each question
    with pytest.raises(HsaUnavailable, match="no GPU agent at PCI 0000:44:00"):
        HsaAgents(lib).cacheline_size((0, 0x44, 0))
    with pytest.raises(HsaUnavailable, match="hsa_init"):
        HsaAgents(_Hsa({}, init_rc=4096)).cacheline_size((0, 0, 0))


def test_a_host_without_the_hsa_library_is_refused_by_name(monkeypatch):
    from nbxtensor.backend import hsa
    monkeypatch.setattr(hsa, "LIBRARIES", ("libhsa-runtime64-not-here.so",))
    with pytest.raises(hsa.HsaUnavailable, match="no HSA runtime library"):
        hsa.HsaAgents()


def test_level_zero_reads_the_cache_line_extension_the_page_size_and_the_largest_allocation():
    raw = dict(integrated=False, shared_memory_per_block=131072, multiprocessor_count=64, total_bytes=17163091968,
               vmm_granularity=65536, max_buffer_bytes=4294959104)
    answer = facts_from("xpu", _Recorded(cache_line_size=64, **raw))
    _well_formed(answer)
    facts = answer["facts"]
    assert _values(answer) == {
        "unified_memory": False, "shared_memory_per_block_bytes": 131072, "compute_units": 64,
        "device_memory_budget_bytes": 17163091968, "state_page_granule_bytes": 64, "vmm_granularity_bytes": 65536,
        "max_buffer_bytes": 4294959104}
    assert facts["state_page_granule_bytes"]["source"].startswith("zeDeviceGetCacheProperties(")
    assert facts["vmm_granularity_bytes"]["source"].startswith("zeVirtualMemQueryPageSize(")
    assert facts["max_buffer_bytes"]["source"] == "zeDeviceGetProperties(maxMemAllocSize)"
    assert answer["documented"] == {}                       # read: the documented line is not handed out beside it
    # a driver without the extension: the documented line, apart from the read facts, with its vendor page
    without = facts_from("xpu", _Recorded(cache_line_size=None, **raw))
    _well_formed(without)
    assert "state_page_granule_bytes" not in without["facts"]
    documented = without["documented"]["state_page_granule_bytes"]
    assert documented["value"] == 64 and documented["source"].startswith("documented:https://www.intel.com/")


def _metal(**over):
    base = dict(has_unified_memory=True, max_threadgroup_memory=32768, working_set_bytes=19069665280,
                max_buffer_bytes=14302248960, heap_aligns={1 << k: 256 for k in range(21)})
    base.update(over)
    return _Recorded(device_answers=base, integrated=base["has_unified_memory"])


def test_metal_facts_are_the_device_s_answers_and_offer_no_cuda_only_fact():
    answer = facts_from("metal", _metal())
    _well_formed(answer)
    assert _values(answer) == {
        "unified_memory": True, "shared_memory_per_block_bytes": 32768, "device_memory_budget_bytes": 19069665280,
        "state_page_granule_bytes": 256, "max_buffer_bytes": 14302248960}
    assert answer["facts"]["state_page_granule_bytes"]["source"].startswith("MTLDevice.heapBufferSizeAndAlign")
    assert answer["facts"]["max_buffer_bytes"]["source"] == "MTLDevice.maxBufferLength"
    assert answer["documented"] == {} and answer["refused"] == {}


def test_a_metal_heap_alignment_that_varies_with_the_length_is_refused_by_name_alone():
    aligns = {1 << k: 256 for k in range(21)}
    aligns[1 << 20] = 16384
    answer = facts_from("metal", _metal(heap_aligns=aligns))
    _well_formed(answer)
    assert "16384" in answer["refused"]["state_page_granule_bytes"]["why"]
    assert answer["facts"]["shared_memory_per_block_bytes"]["value"] == 32768


def test_a_metal_answer_the_device_refuses_is_that_fact_s_refusal_alone():
    from nbxtensor.backend.metal_device import MetalUnavailableError
    answer = facts_from("metal", _metal(max_buffer_bytes=MetalUnavailableError("AttributeError: no maxBufferLength")))
    _well_formed(answer)
    assert "maxBufferLength" in answer["refused"]["max_buffer_bytes"]["why"]
    assert set(answer["facts"]) == {"unified_memory", "shared_memory_per_block_bytes", "device_memory_budget_bytes",
                                    "state_page_granule_bytes"}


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
    answer = device_facts.read(0)
    _well_formed(answer)
    assert answer["refused"] == {} and answer["documented"] == {}
    facts = answer["facts"]
    assert facts["unified_memory"]["value"] is True
    assert facts["shared_memory_per_block_bytes"]["value"] == stated_library["memory"]["max_shared_memory_per_block"]
    # the engine's half of apple_m4_pro.yml (memory.state_page_granule_bytes, MEASURED 2026-10-16 on this chip) and
    # the budget the profile plans in (recommendedMaxWorkingSetSize, MEASURED 2026-10-04: 19 069 665 280)
    assert facts["state_page_granule_bytes"]["value"] == 256
    assert facts["device_memory_budget_bytes"]["value"] == 19069665280
    # maxBufferLength, MEASURED 2026-10-04 on this chip (metal_device.device_limits): 14 302 248 960, the same call
    from nbxtensor.backend.metal_device import device_limit
    assert facts["max_buffer_bytes"]["value"] == device_limit("max_buffer_bytes") == 14302248960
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
