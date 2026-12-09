"""The last memory mechanisms of the Triton engine's plan (SEP-c lot 4, plan rows A2 and A4) are library functions:

- `memory.gather_and_pin(held)`: a held piece ({key: (bytes, shape, dtype)}) gathered into ONE page-aligned host block
  laid out as an arena, each entry pointed at its slice, the block page-locked by one call (the library's
  `triton/weight_loader.page_lock_held`, moved);
- `memory.host_tensor_bytes(table, skip)` / `memory.pin_host_tensors(table, skip)`: the bytes of a weight table's host
  tensors, and those tensors page-locked in place (the mechanism of `triton/strategies/zero3._pin_cpu_weights`; when to
  pin stays the strategy's);
- `memory.paged_kv.device_length(cache)` / `device_positions(cache, start, end)`: a cache's length on the device and
  the positions [len + start, len + end) read from it (`triton/kv_cache._device_len` / `_device_positions`).

Each is checked against what the library's code does on the same input (campagnes/2026-12-07_sep_a/l4/proof_part_a.py
runs the library's own functions beside these, bit for bit)."""
import numpy as np
import pytest

from nbxtensor import memory
from nbxtensor.memory.layout import arena_layout


def _held(sizes):
    rng = np.random.default_rng(7)
    return {f"w{i}": (rng.integers(0, 256, n, dtype=np.uint8).tobytes(), (n,), "uint8") for i, n in enumerate(sizes)}


def test_a_held_piece_is_gathered_into_one_block_laid_out_as_an_arena():
    held = _held([3, 1000, 256, 17])
    before = {k: bytes(v[0]) for k, v in held.items()}
    pin = memory.gather_and_pin(held)
    layout = arena_layout([3, 1000, 256, 17])
    views = [held[k][0] for k in held]
    base = np.frombuffer(views[0].obj, np.uint8).ctypes.data if isinstance(views[0], memoryview) else None
    for (key, (view, shape, dtype)), at in zip(held.items(), layout.offsets):
        assert isinstance(view, memoryview) and bytes(view) == before[key]
        assert (shape, dtype) == ((len(before[key]),), "uint8")
        assert np.frombuffer(view, np.uint8).ctypes.data - base == at   # the arena's offsets, in one block
    assert pin.nbytes == layout.total_bytes
    assert pin.status in ("pinned", "unified_memory", "refused", "unsupported", "no_backend")


def test_an_empty_piece_pins_nothing():
    held = {}
    pin = memory.gather_and_pin(held)
    assert held == {} and pin.nbytes == 0


class _HostT:
    """A host tensor as the table holds one: its device, its pin state, its bytes, `pin_host` returning the pinned twin."""
    def __init__(self, n, device="cpu", pinned=False):
        self._device, self._pinned, self._nbytes = device, pinned, n

    def pin_host(self):
        return _HostT(self._nbytes, pinned=True)


def test_the_host_tensors_of_a_table_are_counted_and_pinned_in_place():
    table = {"a": _HostT(100), "b": _HostT(50, pinned=True), "c": _HostT(7, device="cuda:0"), "d": _HostT(30),
             "e": _HostT(1000), "f": object()}
    assert memory.host_tensor_bytes(table, skip=("e",)) == 180
    b, c = table["b"], table["c"]
    assert memory.pin_host_tensors(table, skip=("e",)) == 2
    assert table["a"]._pinned and table["d"]._pinned and not table["e"]._pinned
    assert table["b"] is b and table["c"] is c


class _Cache:
    def __init__(self, lens, batch=1):
        self.lens, self.batch = lens, batch


def test_a_cache_without_a_device_length_has_none():
    from nbxtensor.memory import paged_kv
    assert paged_kv.device_length(object()) is None
    assert paged_kv.device_length(_Cache([])) is None
    assert paged_kv.device_length(_Cache([None])) is None
    assert paged_kv.device_length(_Cache(["len"], batch=2)) is None
    assert paged_kv.device_positions(_Cache([None]), 0, 4) is None
    assert paged_kv.device_length(_Cache(["len"])) == "len"


def test_the_positions_are_the_device_length_plus_the_window():
    import nbxtensor as nt
    from nbxtensor.memory import paged_kv
    try:
        length = nt.tensor([5], dtype="int32")
    except Exception as e:                                  # no device in this process
        pytest.skip(f"no device: {e}")
    pos = paged_kv.device_positions(_Cache([length]), 2, 6)
    assert pos.nbx_dtype.name == "int64" and pos.numpy().tolist() == [7, 8, 9, 10]


def test_a_peak_sampler_keeps_the_largest_reading_from_start_to_stop():
    """`memory.PeakSampler(read, period_s, cache_read)`: the device-peak sampler of a runtime that keeps no peak counter
    (plan row A1, `core/device_utils.SampledDevicePeak`): start reads once, a thread reads every period, stop reads once
    more and returns the largest reading; `cache_read`'s first reading is `cache_start`, its largest `cache_peak`."""
    import threading
    values = iter([10, 50, 20] + [5] * 10_000)
    lock = threading.Lock()

    def read():
        with lock:
            return next(values)
    s = memory.PeakSampler(read, period_s=0.0005).start()
    import time
    time.sleep(0.05)
    assert s.stop() == 50 and s.peak == 50 and s.cache_start is None and s.cache_peak is None
    caches = iter([3, 9, 4] + [1] * 10_000)
    s = memory.PeakSampler(lambda: 1, period_s=0.0005, cache_read=lambda: next(caches)).start()
    time.sleep(0.05)
    assert s.stop() == 1 and s.cache_start == 3 and s.cache_peak == 9


def test_a_peak_sampler_has_no_period_of_its_own():
    with pytest.raises(TypeError):
        memory.PeakSampler(lambda: 0)
    with pytest.raises(ValueError):
        memory.PeakSampler(lambda: 0, period_s=0)
