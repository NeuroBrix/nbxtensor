"""`nbxtensor.tuning.bench_flush_to_allocate` is the library's own figure of what the next timed bench allocates for
its cache flush, on the public surface an engine prices from: the device file's size before the device holds its
scratch, 0 once it does, the new size again when the size in force changes, and per device.
What this test would do if the door were wrong: a fixed size, or the file size while the scratch is held (counted
twice), or the launcher's figure for another device - each assertion below disagrees (red). Card-less: the timer,
the synchronize, the fill and the allocation are stand-ins."""
import pytest

from nbxtensor import tuning


class _Scratch:
    def __init__(self, nbytes):
        self._nbytes = nbytes

    def data_ptr(self):
        return 0


@pytest.fixture
def bench(monkeypatch):
    """`do_bench` with stand-ins; returns a setter for the device in force and one for the file's cache size."""
    from nbxtensor.backend import launcher as L
    from nbxtensor.backend import completion_bound, device_facts
    from nbxtensor.memory.allocator import DeviceAllocator
    from nbxtensor._impl.ops import _configs
    import nbxtensor.tensor as T
    device = {"index": 0}
    monkeypatch.setattr(L, "_BENCH_FLUSH", {}, raising=False)              # this test's own cache
    monkeypatch.setattr(L, "_time_ms", lambda fn, n: 0.01)
    monkeypatch.setattr(DeviceAllocator, "stream_synchronize", staticmethod(lambda *a: None))
    monkeypatch.setattr(DeviceAllocator, "fill_device_bytes", staticmethod(lambda *a: None))
    monkeypatch.setattr(DeviceAllocator, "get_device", staticmethod(lambda: device["index"]))
    monkeypatch.setattr(T, "empty", lambda shape, *a, **k: _Scratch(shape[0] * 4))
    monkeypatch.setattr(completion_bound, "bound_s", lambda: None)
    monkeypatch.setattr(completion_bound, "timed_interval", lambda: (1.0, 256))
    monkeypatch.setattr(device_facts, "driver_cache_bytes", lambda index: None, raising=False)

    def llc(nbytes):
        monkeypatch.setattr(_configs, "active_vendor_profile",
                            lambda: {"_vendor": "v", "_profile": "p", "memory": {"last_level_cache_bytes": nbytes}})

    def run():
        L.do_bench(lambda: None, warmup=1, rep=1, budget_ms=1e9)
    return L, device, llc, run


def test_the_door_is_public_and_answers_an_int():
    assert "bench_flush_to_allocate" in tuning.__all__
    assert tuning.bench_flush_to_allocate.__module__ == "nbxtensor.tuning"


def test_the_file_size_before_the_scratch_is_held_and_zero_after(bench):
    L, _, llc, run = bench
    llc(6 << 20)
    assert tuning.bench_flush_to_allocate() == L.BENCH_FLUSH_CACHE_MULTIPLE * (6 << 20)
    run()
    assert tuning.bench_flush_to_allocate() == 0


def test_a_changed_size_is_priced_again(bench):
    L, _, llc, run = bench
    llc(6 << 20)
    run()
    llc(8 << 20)
    assert tuning.bench_flush_to_allocate() == L.BENCH_FLUSH_CACHE_MULTIPLE * (8 << 20)


def test_a_device_without_its_scratch_is_priced_at_the_file_size(bench):
    L, device, llc, run = bench
    llc(6 << 20)
    run()
    device["index"] = 1
    assert tuning.bench_flush_to_allocate() == L.BENCH_FLUSH_CACHE_MULTIPLE * (6 << 20)
    device["index"] = 0
    assert tuning.bench_flush_to_allocate() == 0
