"""`backend.launcher.do_bench` flushes the device's caches before every timed repetition with ONE scratch per device,
allocated once per process and reused by every call, sized from the device file's last-level cache
(`memory.last_level_cache_bytes`) times one named multiple; `bench_would_swap` and the per-config footprint door count
that same size from the same function.

Before (a runtime sweep of 4 keys on a card with a 6 MB L2): every `do_bench` call allocated a fresh 256 MiB scratch
and zero-filled it before each repetition: 26 927 fills of 256 MiB, 24.7 s of the sweep spent clearing memory forty
times larger than the cache it was meant to evict.

What these tests do if the code is wrong: one allocation per call instead of one per device; a size that does not
follow the device file; a device file without the key; a driver reading larger than the file not refused. Card-free:
the allocation, the fill and the timer are stand-ins."""
import pathlib

import pytest
import yaml

import nbxtensor

DEVICES = pathlib.Path(nbxtensor.__file__).parent / "backend" / "devices"


class _Scratch:
    def __init__(self, nbytes):
        self._nbytes = nbytes

    def data_ptr(self):
        return 0


@pytest.fixture
def bench(monkeypatch):
    """`do_bench` with a stand-in timer, synchronize, fill and allocation: returns the list of allocated sizes."""
    from nbxtensor.backend import launcher as L
    from nbxtensor.memory.allocator import DeviceAllocator
    import nbxtensor.tensor as T
    allocated = []

    def empty(shape, *a, **k):
        allocated.append(shape[0] * 4)
        return _Scratch(shape[0] * 4)
    monkeypatch.setattr(L, "_BENCH_FLUSH", {}, raising=False)              # this test's own cache
    monkeypatch.setattr(L, "_time_ms", lambda fn, n: 0.01)
    monkeypatch.setattr(DeviceAllocator, "stream_synchronize", staticmethod(lambda *a: None))
    monkeypatch.setattr(DeviceAllocator, "fill_device_bytes", staticmethod(lambda *a: None))
    monkeypatch.setattr(DeviceAllocator, "get_device", staticmethod(lambda: 0))
    monkeypatch.setattr(T, "empty", empty)
    from nbxtensor.backend import completion_bound, device_facts
    monkeypatch.setattr(completion_bound, "bound_s", lambda: None)            # the first launch waited in place
    monkeypatch.setattr(completion_bound, "timed_interval", lambda: (1.0, 256))
    monkeypatch.setattr(device_facts, "driver_cache_bytes", lambda index: None, raising=False)
    return allocated


def _in_force(monkeypatch, llc):
    from nbxtensor._impl.ops import _configs
    monkeypatch.setattr(_configs, "active_vendor_profile",
                        lambda: {"_vendor": "v", "_profile": "p", "memory": {"last_level_cache_bytes": llc}})


def test_one_scratch_per_device_across_many_bench_calls(bench, monkeypatch):
    from nbxtensor.backend import launcher as L
    from nbxtensor.memory.allocator import DeviceAllocator
    _in_force(monkeypatch, 6 << 20)
    for _ in range(5):
        L.do_bench(lambda: None, warmup=1, rep=1, budget_ms=1e9)
    assert len(bench) == 1, f"{len(bench)} flush scratches for 5 bench calls on one device"
    monkeypatch.setattr(DeviceAllocator, "get_device", staticmethod(lambda: 1))
    for _ in range(3):
        L.do_bench(lambda: None, warmup=1, rep=1, budget_ms=1e9)
    assert len(bench) == 2, f"{len(bench)} flush scratches for two devices"


def test_the_flush_size_follows_the_device_file(bench, monkeypatch):
    from nbxtensor.backend import launcher as L
    from nbxtensor.ops import autotune_refusals as R
    from nbxtensor.backend import device_facts, host_memory
    _in_force(monkeypatch, 40 << 20)
    want = L.BENCH_FLUSH_CACHE_MULTIPLE * (40 << 20)
    assert L.bench_flush_bytes() == want
    # the memory gates count what the next bench allocates, from the same function: the scratch until it is held
    monkeypatch.setattr(device_facts, "host_shares_memory_with_device", lambda: True)

    class State:
        available_mb = 1.0
    monkeypatch.setattr(host_memory, "memory_state", lambda: State())
    assert L.bench_would_swap((1 << 20) - want + 1)[0] is True
    assert L.bench_would_swap((1 << 20) - want)[0] is False
    assert R.config_footprint_fits(0, 0, available_mb=1e6)[2] == pytest.approx(want / 2 ** 20)
    L.do_bench(lambda: None, warmup=1, rep=1, budget_ms=1e9)
    assert bench == [want]
    # held: the next bench allocates nothing, and the gates count nothing for it
    assert L.bench_would_swap(1 << 20)[0] is False
    assert R.config_footprint_fits(0, 0, available_mb=1e6)[2] == 0


def test_a_device_file_without_the_key_is_refused_by_name(bench, monkeypatch):
    from nbxtensor._impl.ops import _configs
    from nbxtensor.backend import launcher as L
    monkeypatch.setattr(_configs, "active_vendor_profile", lambda: {"_vendor": "v", "_profile": "p", "memory": {}})
    with pytest.raises(L.BenchFlushUndeclared, match=r"v/p.*memory\.last_level_cache_bytes"):
        L.do_bench(lambda: None, warmup=1, rep=1, budget_ms=1e9)
    assert bench == []


def test_a_driver_reading_above_the_file_is_refused_with_both_numbers(bench, monkeypatch):
    from nbxtensor.backend import launcher as L
    from nbxtensor.backend import device_facts
    _in_force(monkeypatch, 6 << 20)
    monkeypatch.setattr(device_facts, "driver_cache_bytes", lambda index: (6 << 20) + 1)
    with pytest.raises(L.BenchFlushUndeclared, match=rf"{6 << 20}.*{(6 << 20) + 1}"):
        L.do_bench(lambda: None, warmup=1, rep=1, budget_ms=1e9)
    assert bench == []
    # a card of the class with a smaller cache than the class's largest is served by the file's value
    monkeypatch.setattr(device_facts, "driver_cache_bytes", lambda index: 4 << 20)
    L.do_bench(lambda: None, warmup=1, rep=1, budget_ms=1e9)
    assert bench == [L.BENCH_FLUSH_CACHE_MULTIPLE * (6 << 20)]


def test_with_no_device_file_in_force_the_generic_entry_sizes_it(bench, monkeypatch):
    from nbxtensor._impl.ops import _configs
    from nbxtensor.backend import device_files, launcher as L
    monkeypatch.setattr(_configs, "active_vendor_profile", lambda: {})
    llc = device_files.unbound()["memory"]["last_level_cache_bytes"]
    assert L.bench_flush_bytes() == L.BENCH_FLUSH_CACHE_MULTIPLE * llc


def test_every_device_file_states_its_last_level_cache():
    files = sorted(DEVICES.rglob("*.yml"))
    assert len(files) > 40
    bad = []
    for f in files:
        value = (yaml.safe_load(f.read_text()).get("memory") or {}).get("last_level_cache_bytes")
        if not (isinstance(value, int) and not isinstance(value, bool) and value > 0):
            bad.append(f"{f.parent.name}/{f.name}: {value!r}")
    assert not bad, f"memory.last_level_cache_bytes missing or not a positive int in {bad}"


def test_the_driver_reading_is_the_backend_s_cache_attribute_and_nothing_on_metal(monkeypatch):
    from nbxtensor.backend import device_facts as F, runtime

    class Answers:
        def __init__(self, index):
            self.index = index

        def cache_size(self):
            return 6 << 20
    monkeypatch.setattr(F, "_ANSWERS", {**F._ANSWERS, "cuda": Answers})
    monkeypatch.setattr(runtime, "gpu_backend", lambda: "cuda")
    assert F.driver_cache_bytes(0) == 6 << 20
    monkeypatch.setattr(runtime, "gpu_backend", lambda: "metal")
    assert F.driver_cache_bytes(0) is None


def test_a_device_reset_drops_the_scratch_and_the_next_bench_allocates_anew(bench, monkeypatch):
    """`reset_caches` (a context released, a runtime replaced) drops the scratch: its pointer belongs to the dead
    context, and a bench that reused it would write through it."""
    from nbxtensor.backend import launcher as L
    _in_force(monkeypatch, 6 << 20)
    L.do_bench(lambda: None, warmup=1, rep=1, budget_ms=1e9)
    L.reset_caches()
    assert L._BENCH_FLUSH == {}
    assert L.bench_flush_to_allocate() == L.BENCH_FLUSH_CACHE_MULTIPLE * (6 << 20)
    L.do_bench(lambda: None, warmup=1, rep=1, budget_ms=1e9)
    assert len(bench) == 2, f"{len(bench)} allocations across a reset: the dead context's scratch was reused"


def test_on_shared_memory_the_swap_door_refuses_a_file_without_the_key_by_name(bench, monkeypatch):
    """The swap door does not answer "no swap" for a flush it cannot size: the named refusal reaches the caller."""
    from nbxtensor._impl.ops import _configs
    from nbxtensor.backend import device_facts, host_memory, launcher as L
    monkeypatch.setattr(_configs, "active_vendor_profile", lambda: {"_vendor": "v", "_profile": "p", "memory": {}})
    monkeypatch.setattr(device_facts, "host_shares_memory_with_device", lambda: True)

    class State:
        available_mb = 1e6
    monkeypatch.setattr(host_memory, "memory_state", lambda: State())
    with pytest.raises(L.BenchFlushUndeclared, match=r"v/p.*memory\.last_level_cache_bytes"):
        L.bench_would_swap(0)


@pytest.mark.parametrize("llc", [True, 0, -1, 6.0, None, "6291456"])
def test_a_size_that_is_not_a_positive_byte_count_is_refused(bench, monkeypatch, llc):
    from nbxtensor.backend import launcher as L
    _in_force(monkeypatch, llc)
    with pytest.raises(L.BenchFlushUndeclared, match=r"positive byte count; read"):
        L.bench_flush_bytes()


def test_a_changed_size_is_allocated_anew_and_counted_by_the_gates(bench, monkeypatch):
    from nbxtensor.backend import launcher as L
    _in_force(monkeypatch, 6 << 20)
    L.do_bench(lambda: None, warmup=1, rep=1, budget_ms=1e9)
    assert L.bench_flush_to_allocate() == 0
    _in_force(monkeypatch, 8 << 20)
    assert L.bench_flush_to_allocate() == L.BENCH_FLUSH_CACHE_MULTIPLE * (8 << 20)
    L.do_bench(lambda: None, warmup=1, rep=1, budget_ms=1e9)
    assert bench == [L.BENCH_FLUSH_CACHE_MULTIPLE * (6 << 20), L.BENCH_FLUSH_CACHE_MULTIPLE * (8 << 20)]
    assert L.bench_flush_to_allocate() == 0


def test_two_threads_at_a_device_s_first_bench_allocate_one_scratch(bench, monkeypatch):
    import threading
    import time
    import nbxtensor.tensor as T
    from nbxtensor.backend import launcher as L
    _in_force(monkeypatch, 6 << 20)
    slow = T.empty

    def empty(*a, **k):
        time.sleep(0.05)                    # the allocation takes long enough for the other thread to arrive
        return slow(*a, **k)
    monkeypatch.setattr(T, "empty", empty)
    start = threading.Barrier(2)
    got = []

    def first_bench():
        start.wait()
        got.append(L._bench_flush_scratch())
    threads = [threading.Thread(target=first_bench) for _ in range(2)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert len(bench) == 1, f"{len(bench)} scratches allocated by two threads for one device"
    assert got[0] is got[1]


def _driver_answering(monkeypatch, answer):
    from nbxtensor.backend import device_facts as F, runtime

    class Answers:
        def __init__(self, index):
            self.index = index

        def cache_size(self):
            return answer()
    monkeypatch.setattr(F, "_ANSWERS", {**F._ANSWERS, "cuda": Answers})
    monkeypatch.setattr(runtime, "gpu_backend", lambda: "cuda")
    return F


def test_a_driver_that_fails_to_answer_is_refused_by_name(monkeypatch):
    """A failed driver call is never read as "no reading": the cross-check would pass silently on a broken driver."""
    def broken():
        raise OSError("driver call returned 999")
    F = _driver_answering(monkeypatch, broken)
    with pytest.raises(F.DeviceFactUnreadable,
                       match=r"cuda device fact 'cache_size'.*OSError: driver call returned 999"):
        F.driver_cache_bytes(0)


@pytest.mark.parametrize("answer", [0, None])
def test_a_driver_reporting_no_cache_is_no_reading(monkeypatch, answer):
    """0 (HIP's "the device has no L2") and None (Level Zero listing no cache) are no reading: the file's value is
    used and nothing is cross-checked, never a size of 0."""
    F = _driver_answering(monkeypatch, lambda: answer)
    assert F.driver_cache_bytes(0) is None


def _no_device():
    # a host without a device cannot answer; the suite would turn its own phrase into a skip, so this one names itself
    raise AssertionError("the device was asked before any device holds a flush scratch")


def test_the_decision_before_any_bench_asks_no_device(bench, monkeypatch):
    """Before any device holds a scratch, what the next bench allocates is the device file's size whichever device it
    runs on: the gates (`bench_flush_to_allocate`, `config_footprint_fits`, `bench_would_swap`) answer from the file
    alone, so a host without a device decides too. The device is asked only once a scratch is held."""
    from nbxtensor.backend import device_facts, host_memory, launcher as L
    from nbxtensor.memory.allocator import DeviceAllocator
    from nbxtensor.ops import autotune_refusals as R
    _in_force(monkeypatch, 6 << 20)
    monkeypatch.setattr(DeviceAllocator, "get_device", staticmethod(_no_device))
    flush = L.BENCH_FLUSH_CACHE_MULTIPLE * (6 << 20)
    assert L.bench_flush_to_allocate() == flush

    fits, _avail, footprint = R.config_footprint_fits(arg_bytes=100 << 20, config_scratch_bytes=0, available_mb=8000)
    assert fits is True and footprint >= (100 << 20) / 2**20

    monkeypatch.setattr(device_facts, "host_shares_memory_with_device", lambda: True)

    class State:
        available_mb = 1.0
    monkeypatch.setattr(host_memory, "memory_state", lambda: State())
    assert L.bench_would_swap(0)[0] is True


def test_once_a_scratch_is_held_the_decision_asks_which_device_runs(bench, monkeypatch):
    from nbxtensor.backend import launcher as L
    _in_force(monkeypatch, 6 << 20)
    L.do_bench(lambda: None, warmup=1, rep=1, budget_ms=1e9)
    assert L.bench_flush_to_allocate() == 0                      # device 0 holds it
    from nbxtensor.memory.allocator import DeviceAllocator
    monkeypatch.setattr(DeviceAllocator, "get_device", staticmethod(lambda: 1))
    assert L.bench_flush_to_allocate() == L.BENCH_FLUSH_CACHE_MULTIPLE * (6 << 20)   # device 1 does not
