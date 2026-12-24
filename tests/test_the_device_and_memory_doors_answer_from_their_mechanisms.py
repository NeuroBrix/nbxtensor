"""The doors an application asks a device question through (`device.available`, `device.properties`,
`memory.release_cached`, `memory.stats`): each answers from the mechanism that holds the fact, unchanged (no new
behaviour: the same numbers the existing readers give). Card-free: the mechanisms are stood in for."""
import pytest

from nbxtensor import device as D
from nbxtensor import memory as M
from nbxtensor.device import Device
from nbxtensor.errors import DeviceNotNamed
from nbxtensor.memory.allocator import DeviceAllocator as A


def test_no_gpu_runtime_means_no_device(monkeypatch):
    from nbxtensor.backend import runtime as R

    def refuse():
        raise R.NoGpuRuntime("no runtime here")
    monkeypatch.setattr(R, "gpu_backend", refuse)
    assert D.available() is False and D.available("metal") is False
    assert D.available("cpu") is True


def test_a_backend_with_no_device_is_not_available(monkeypatch):
    from nbxtensor.backend import runtime as R
    monkeypatch.setattr(R, "gpu_backend", lambda: "cuda")
    monkeypatch.setattr(A, "device_count", staticmethod(lambda: 0))
    assert D.available() is False and D.available("cuda") is False


def test_the_backend_in_force_with_a_device_is_available_and_only_it(monkeypatch):
    from nbxtensor.backend import runtime as R
    monkeypatch.setattr(R, "gpu_backend", lambda: "metal")
    monkeypatch.setattr(A, "device_count", staticmethod(lambda: 1))
    assert D.available() is True and D.available("metal") is True
    assert D.available("cuda") is False


def test_a_kind_the_library_has_no_backend_for_is_refused():
    with pytest.raises(DeviceNotNamed, match="mps"):
        D.available("mps")


def test_empty_cache_of_every_device_is_the_pool_flush(monkeypatch):
    monkeypatch.setattr(A, "release_cached", staticmethod(lambda: 4096))
    assert M.release_cached() == 4096


@pytest.mark.parametrize("device", [1, Device("cuda", 1), Device("metal", 1)])
def test_empty_cache_of_one_device_flushes_that_device_only(monkeypatch, device):
    asked = []
    monkeypatch.setattr(A, "_maybe_init_pool", staticmethod(lambda: None))
    monkeypatch.setattr(A, "_pool_enabled", True)
    monkeypatch.setattr(A, "_pool_flush", staticmethod(lambda dev=None: asked.append(dev) or 512))
    assert M.release_cached(device) == 512 and asked == [1]


def test_empty_cache_with_the_pool_off_frees_nothing(monkeypatch):
    monkeypatch.setattr(A, "_maybe_init_pool", staticmethod(lambda: None))
    monkeypatch.setattr(A, "_pool_enabled", False)
    monkeypatch.setattr(A, "_pool_flush", staticmethod(lambda dev=None: pytest.fail("flushed with the pool off")))
    assert M.release_cached(0) == 0


def test_host_memory_has_no_device_pool_to_empty():
    with pytest.raises(DeviceNotNamed, match="release_host_pinned"):
        M.release_cached(Device("cpu", 0))


def test_stats_are_the_existing_counters_in_one_record(monkeypatch):
    monkeypatch.setattr(A, "bytes_in_use", staticmethod(lambda d=None: {1: 100}[d]))
    monkeypatch.setattr(A, "bytes_peak", staticmethod(lambda d=None: {1: 300}[d]))
    monkeypatch.setattr(A, "pool_cached_bytes", classmethod(lambda cls, d=None: {1: 40}[d]))
    monkeypatch.setattr(A, "host_pinned_allocated", staticmethod(lambda: 7))
    monkeypatch.setattr(A, "host_pinned_peak", staticmethod(lambda: 9))
    s = M.stats(Device("cuda", 1))
    assert (s.device, s.live, s.peak, s.pool_cached, s.host_pinned, s.host_pinned_peak) == (1, 100, 300, 40, 7, 9)
    assert M.stats(1) == s
    with pytest.raises(AttributeError):
        s.live = 0


def test_properties_are_the_device_facts_and_the_target(monkeypatch):
    from nbxtensor.backend import device_facts as F, runtime as R
    monkeypatch.setattr(R, "gpu_backend", lambda: "metal")
    monkeypatch.setattr(F, "read", lambda i=0: {"facts": {"unified_memory": {"value": True, "source": "s"},
                                                          "max_buffer_bytes": {"value": 64, "source": "s"}},
                                                "documented": {}, "refused": {"compute_units": {"why": "w"}}})
    monkeypatch.setattr(D, "target_name", lambda: "metal-apple-m4-pro")
    p = D.properties(0)
    assert p.device == Device("metal", 0) and p.target == "metal-apple-m4-pro"
    assert dict(p.facts) == {"unified_memory": True, "max_buffer_bytes": 64}
    assert dict(p.refused) == {"compute_units": "w"}


def test_reset_for_test_resets_allocator_and_stats():
    M.reset_for_test()
    s = M.stats(0)
    assert s.live == 0

