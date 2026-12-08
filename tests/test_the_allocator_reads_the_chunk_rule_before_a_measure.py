"""The allocator reads the chunk RULE (`memory.chunk_rule`) for a memory class it knows, where the hardware profile
states no first-launch measure: no sweep is owed on that class. Red on the base: the allocator refuses by name
(ZERO FALLBACK, no measured `vmm_chunk_bytes`) — the sweep was the only source. A class with no rule keeps its measure,
or is refused, as before."""
import pytest
from types import SimpleNamespace

from nbxtensor.memory import trace_replay
from nbxtensor.memory.allocator import DeviceAllocator

MiB = 1 << 20


def _profile(mb, measured, architecture="volta"):
    return SimpleNamespace(devices=[SimpleNamespace(index=0, memory_mb=mb, measured=measured,
                                                    architecture=architecture)])


@pytest.fixture(autouse=True)
def _card(monkeypatch):
    """The driver's (free, total) of a 16 GB card holding a 306 MiB context: the rule's room (review 1232-1)."""
    monkeypatch.setattr(DeviceAllocator, "mem_get_info", staticmethod(lambda dev: ((16160 - 306) * MiB, 16160 * MiB)))
    # what the process's own blocks hold is no part of the runtime's context: a suite that allocated before this test
    # left live blocks, and the room then read as larger than the card's (the reference Apple Silicon host suite, 23/11)
    monkeypatch.setattr(DeviceAllocator, "_cuda_live_bytes", {})
    # the 16 GB class the rule answers reads its runtime context from its device file (volta's measured 306)
    monkeypatch.setattr("nbxtensor._impl.ops._configs.active_vendor_profile",
                        lambda: {"architecture": "volta", "memory": {"runtime_context_mb": 306}})


def test_the_allocator_reads_the_rule_where_the_profile_states_no_measure(monkeypatch):
    monkeypatch.setattr(trace_replay, "vmm_granularity", lambda dev: 2 * MiB)
    monkeypatch.setattr("nbxtensor._impl.ops.wrappers.get_hardware_profile", lambda: _profile(16160, {}))
    assert DeviceAllocator._vmm_chunk_fact(0) == 32 * MiB       # the 16 GB card's own room bounds it at 59.7 MiB
    # the rule is the answer for its class, over an older sweep's figure
    monkeypatch.setattr("nbxtensor._impl.ops.wrappers.get_hardware_profile",
                        lambda: _profile(16160, {"vmm_chunk_bytes": 16 * MiB}))
    assert DeviceAllocator._vmm_chunk_fact(0) == 32 * MiB


def test_a_class_without_rule_keeps_its_measure_or_is_refused(monkeypatch):
    monkeypatch.setattr(trace_replay, "vmm_granularity", lambda dev: 2 * MiB)
    monkeypatch.setattr("nbxtensor._impl.ops.wrappers.get_hardware_profile",
                        lambda: _profile(24564, {"vmm_chunk_bytes": 32 * MiB}))
    assert DeviceAllocator._vmm_chunk_fact(0) == 32 * MiB
    monkeypatch.setattr("nbxtensor._impl.ops.wrappers.get_hardware_profile", lambda: _profile(24564, {}))
    with pytest.raises(RuntimeError, match="ZERO FALLBACK"):
        DeviceAllocator._vmm_chunk_fact(0)
