"""What bounds the allocator: `memory.set_allocator_limit` (its own bytes, the runtime's context outside),
`memory.set_limit` (a card, this process's own context inside), and the address tables a live frozen plan reads, which
the table cache keeps pinned past its cap.

What the tests would do if the code were wrong: a context subtracted from the allocator's bound, or opened to read one
(red); a neighbour's 8 GB counted as this process's context (red); the pool's bytes counted twice (red); a refusal
naming the other door (red); the pins of a table a live plan replays from released at the 257th table (red). On a card
(NBX_CARD_TEST=1): small, large and enormous tensors computed under the bound against NumPy or the closed form."""
import logging
import os
from collections import OrderedDict
from types import SimpleNamespace

import numpy as np
import pytest

import nbxtensor as nt
from nbxtensor import memory
from nbxtensor._impl.ops import wrappers as W
from nbxtensor.backend import frozen_plan, process_memory
from nbxtensor.errors import OutOfDeviceMemory
from nbxtensor.memory import pointer_tables as PT
from nbxtensor.memory.allocator import DeviceAllocator as DA

KB, MB, GB = 1 << 10, 1 << 20, 1 << 30
CARD = 32 * GB


@pytest.fixture
def card(monkeypatch):
    """A 32 GB card in numbers: `used` is the whole card's, `own` what the driver attributes to this process, `live`
    what the allocator holds; `calls` the order they were read in."""
    state = SimpleNamespace(used=0, own=None, calls=[], live={})
    for table in ("_limit_bytes", "_allocator_limit_bytes", "_rung_limit_bytes", "_rung_limit_door", "_pool_cap_bytes"):
        monkeypatch.setattr(DA, table, {})
    monkeypatch.setattr(DA, "_context_unattributed", set())
    monkeypatch.setattr(DA, "_cuda_live_bytes", state.live)

    def mem_get_info(dev=None):
        state.calls.append("mem_get_info")
        return CARD - state.used, CARD

    def process_bytes(dev):
        state.calls.append("process_device_bytes")
        return state.own
    monkeypatch.setattr(DA, "_mem_get_info", staticmethod(mem_get_info))
    monkeypatch.setattr(process_memory, "process_device_bytes", process_bytes)
    return state


# --- set_allocator_limit alone -------------------------------------------------------------------------------------

def test_the_allocator_s_bound_is_the_bytes_given_and_opens_no_context(card):
    card.used = card.own = 500 * MB
    memory.set_allocator_limit(6 * GB)
    assert DA._rung_limit(0) == DA._rung_limit(3) == 6 * GB
    assert card.calls == []                                   # nothing subtracted, nothing asked of the driver


def test_a_device_s_own_bound_wins_over_every_device_s(card):
    memory.set_allocator_limit(6 * GB)
    memory.set_allocator_limit(2 * GB, device=1)
    assert (DA._rung_limit(0), DA._rung_limit(1)) == (6 * GB, 2 * GB)
    memory.set_allocator_limit(None, device=1)                # device 1 states its own: none
    assert (DA._rung_limit(0), DA._rung_limit(1)) == (6 * GB, None)
    memory.set_allocator_limit(None)
    assert DA._rung_limit(0) is None


def test_zero_is_a_bound_and_a_negative_count_is_refused_by_name(card):
    memory.set_allocator_limit(0)
    assert DA._rung_limit(0) == 0
    with pytest.raises(ValueError, match="set_allocator_limit"):
        memory.set_allocator_limit(-1)
    assert DA._rung_limit(0) == 0                             # the refused call changed nothing
    with pytest.raises(ValueError, match="^set_limit"):
        memory.set_limit(-1)


# --- both doors ----------------------------------------------------------------------------------------------------

def test_the_tighter_of_the_two_governs_and_lifting_one_leaves_the_other(card):
    card.used = card.own = 300 * MB
    memory.set_limit(8 * GB)
    memory.set_allocator_limit(6 * GB)
    assert DA._rung_limit(0) == 6 * GB
    memory.set_allocator_limit(8 * GB)                        # now the card less its context is the tighter
    assert DA._rung_limit(0) == 8 * GB - 300 * MB
    memory.set_limit(None)
    assert DA._rung_limit(0) == 8 * GB
    memory.set_limit(4 * GB)
    memory.set_allocator_limit(None)
    assert DA._rung_limit(0) == 4 * GB - 300 * MB


# --- set_limit: the context of THIS process ------------------------------------------------------------------------

def test_a_neighbour_on_the_card_does_not_shrink_the_limit(card):
    card.used, card.own = 8 * GB + 400 * MB, 400 * MB
    memory.set_limit(10 * GB)
    assert DA._rung_limit(0) == 10 * GB - 400 * MB
    assert card.calls == ["mem_get_info", "process_device_bytes"]    # the context is open before its bytes are asked


def test_what_the_allocator_holds_is_not_counted_as_context(card):
    card.used, card.own, card.live[0] = 9 * GB, 500 * MB, 200 * MB
    memory.set_limit(4 * GB)
    assert DA._rung_limit(0) == 4 * GB - 300 * MB


@pytest.mark.parametrize("own", [None, 0])
def test_without_an_account_of_this_process_the_whole_card_is_read_and_said_once(card, caplog, own):
    card.used, card.own, card.live[0] = 700 * MB, own, 200 * MB
    with caplog.at_level(logging.INFO, logger="nbxtensor.memory.allocator"):
        for limit in (4 * GB, 5 * GB):
            memory.set_limit(limit)
            assert DA._rung_limit(0) == limit - 500 * MB
    said = [r.getMessage() for r in caplog.records if "no memory account of this process" in r.getMessage()]
    assert len(said) == 1 and "device 0" in said[0] and "500MB" in said[0]


# --- the pool and the refusal --------------------------------------------------------------------------------------

def test_the_pool_parks_a_fraction_of_the_tighter_bound(card, monkeypatch):
    monkeypatch.setattr(DA, "device_total_bytes", staticmethod(lambda dev: CARD))
    monkeypatch.setattr(W, "get_hardware_profile", lambda: SimpleNamespace(devices=[object()]))
    monkeypatch.setattr(W, "_arch_memory_param", lambda key, default: 0.5)
    assert DA._pool_parked_cap(0) == 16 * GB
    memory.set_allocator_limit(8 * GB)
    assert DA._pool_parked_cap(0) == 4 * GB
    memory.set_limit(6 * GB)
    assert DA._pool_parked_cap(0) == 3 * GB
    memory.set_limit(None)
    memory.set_allocator_limit(None, device=0)
    assert DA._pool_parked_cap(0) == 16 * GB


def test_the_refusal_names_the_door_that_refused(card, monkeypatch):
    monkeypatch.setattr(DA, "clear_last_error", staticmethod(lambda: None))
    dm = SimpleNamespace(mem_get_info=lambda: (0, 31 * GB, CARD))
    card.used = card.own = 300 * MB

    def refusal():
        assert DA._driver_malloc(SimpleNamespace(value=None), 9 * GB, 0) == 2
        return str(DA._oom(0, 9 * GB, 2, dm))
    memory.set_allocator_limit(6 * GB)
    alone = refusal()
    memory.set_limit(8 * GB)
    assert refusal() == alone
    assert alone.startswith(f"GPU malloc failed (error 2) for {9 * GB} bytes [device cuda:0 live_tracked=0MB ")
    assert alone.endswith(" under the imposed limit: 6144MB this process may hold (memory.set_allocator_limit)")
    memory.set_allocator_limit(None)
    assert refusal().endswith(" under the imposed limit: 7892MB this process may hold "
                              "(memory.set_limit less the runtime's context)")
    memory.set_limit(None)
    assert str(DA._oom(0, 9 * GB, 2, dm)).endswith("driver_total=32768MB]")


# --- the address tables a live plan reads --------------------------------------------------------------------------

class _Pin:
    def __init__(self, left, name):
        self.left, self.name = left, name

    def __exit__(self, *_exc):
        self.left.append(self.name)


def _entry(left, name):
    address = SimpleNamespace(_device_idx=0)
    address.storage_root = lambda: address
    tables = PT.PtrTables()
    tables.gate_ptrs, tables.pins = {0: address}, [_Pin(left, name)]
    return tables


@pytest.fixture
def cache(monkeypatch):
    monkeypatch.setattr(PT, "_ptr_cache", OrderedDict())
    live = []
    monkeypatch.setattr(frozen_plan, "_LIVE", live)
    return SimpleNamespace(live=live, left=[])


def _plan_reading(*entries):
    return SimpleNamespace(kept=tuple(e.gate_ptrs[0].storage_root() for e in entries))


def test_a_table_a_live_plan_reads_keeps_its_pins_past_the_cap(cache):
    cap, read = PT._PTR_CACHE_MAXSIZE, _entry(cache.left, "read")
    cache.live.append(_plan_reading(read))
    PT._ptr_cache_put("read", read)
    for i in range(cap + 10):
        PT._ptr_cache_put(i, _entry(cache.left, i))
    assert cache.left == list(range(11))                      # the oldest unread ones, in order, and no more
    assert PT._ptr_cache["read"] is read and read.pins and len(PT._ptr_cache) == cap
    cache.live.clear()                                        # the plan retired: the next insertion lets it go
    PT._ptr_cache_put("next", _entry(cache.left, "next"))
    assert cache.left[11:] == ["read"] and "read" not in PT._ptr_cache and len(PT._ptr_cache) == cap


def test_when_plans_read_every_table_none_is_released_not_even_the_one_inserted(cache):
    cap = PT._PTR_CACHE_MAXSIZE
    held = [_entry(cache.left, i) for i in range(cap)]
    cache.live.append(_plan_reading(*held))
    for i, entry in enumerate(held):
        PT._ptr_cache_put(i, entry)
    fresh = _entry(cache.left, "fresh")
    PT._ptr_cache_put("fresh", fresh)                         # its caller launches with it next
    assert cache.left == [] and fresh.pins and len(PT._ptr_cache) == cap + 1
    cache.live.clear()
    PT._ptr_cache_put("after", _entry(cache.left, "after"))
    assert cache.left == [0, 1] and len(PT._ptr_cache) == cap


def test_a_table_that_pins_nothing_is_evicted_as_before(cache):
    first = _entry(cache.left, "first")
    first.pins = []                                           # CUDA: integers only, the plan keeps their memory itself
    cache.live.append(_plan_reading(first))
    PT._ptr_cache_put("first", first)
    for i in range(PT._PTR_CACHE_MAXSIZE):
        PT._ptr_cache_put(i, _entry(cache.left, i))
    assert "first" not in PT._ptr_cache and cache.left == []


# --- on a card -----------------------------------------------------------------------------------------------------

on_a_card = pytest.mark.skipif(os.environ.get("NBX_CARD_TEST") != "1", reason="NBX_CARD_TEST=1 runs the card's cells")


@pytest.fixture
def bounded(needs_device):
    """`bounded(nbytes, work)`: `work()` done once unbounded, so that its kernels' own tuning (timed on scratch buffers
    the first time a size is met) is over, then the allocator held to `nbytes` more than device 0 holds with its pool
    empty."""
    def bound(nbytes, work):
        work()
        nt.device.synchronize()
        memory.release_cached()
        base = memory.bytes_in_use(0)
        memory.set_allocator_limit(base + nbytes, device=0)
        return base
    try:
        yield bound
    finally:
        memory.set_allocator_limit(None, device=0)
        memory.set_allocator_limit(None)
        memory.set_limit(None)
        memory.release_cached()


def _ramp(nbytes):
    """`nbytes` of float32, rows of 1024: integers up to 250, exact under every sum below."""
    return (np.arange(nbytes // 4, dtype=np.int64) % 251).astype(np.float32).reshape(-1, 1024)


def _filled(nbytes, value):
    return nt.full((nbytes // 4096, 1024), value, dtype=nt.DType.float32, device=0)


def _sums(x):
    return nt.sum(x, dim=1).numpy()


@on_a_card
@pytest.mark.parametrize("nbytes", [4 * KB, 16 * KB, 64 * KB])
def test_small_tensors_are_computed_and_their_blocks_served_again(bounded, nbytes):
    a = _ramp(nbytes) % 17                                    # 1024 products of 16 * 16: far under 2**24, exact
    b = a[:, ::-1].copy()

    def work():
        x, y = nt.from_numpy(a, device=0), nt.from_numpy(b, device=0)
        np.testing.assert_array_equal((x * 2.0 + y).numpy(), a * 2 + b)
        np.testing.assert_array_equal(nt.matmul(x, y.transpose(0, 1)).numpy(),
                                      (a.astype(np.float64) @ b.T.astype(np.float64)).astype(np.float32))
        np.testing.assert_array_equal(_sums(x), a.sum(axis=1))
        return x
    base = bounded(64 * MB, work)
    x = work()
    nt.device.synchronize()
    held = memory.bytes_in_use(0)
    for _ in range(32):                                       # the freed block serves the next of its size
        z = x * 2.0
        del z
    nt.device.synchronize()
    assert memory.bytes_in_use(0) == held <= base + 64 * MB
    np.testing.assert_array_equal(x.numpy(), a)


@on_a_card
def test_a_large_tensor_takes_the_room_of_the_segment_the_pool_had_parked(bounded):
    a = _ramp(56 * MB)

    def first():
        x = _filled(48 * MB, 3.0)
        np.testing.assert_array_equal(_sums(x), np.full(48 * MB // 4096, 3072.0, np.float32))

    def second():
        x = nt.from_numpy(a, device=0)
        np.testing.assert_array_equal(_sums(x), a.sum(axis=1))
        np.testing.assert_array_equal(x.numpy(), a)
        return x
    base = bounded(96 * MB, lambda: (first(), second()) and None)
    first()
    nt.device.synchronize()
    assert memory.bytes_in_use(0) - base >= 48 * MB           # parked: the driver still counts it ours
    kept = second()                                           # 48 + 56 > 96: given back before anything is refused
    assert kept.numel() * 4 <= memory.bytes_in_use(0) - base <= 96 * MB


@on_a_card
def test_an_enormous_tensor_fits_under_the_bound_and_the_next_is_refused_by_name(bounded):
    if memory.device_free_bytes(0) < 1 * GB:
        pytest.skip("needs 1 GB free on device 0")
    rows, step = 256 * MB // 4096, 4096                       # 67 108 864 float32, worked 16 MB at a time
    want = np.repeat(10.0 + np.arange(rows // step), step).astype(np.float32)

    def enormous():
        x = _filled(256 * MB, 5.0)
        for at in range(0, rows, step):
            x[at:at + step] = x[at:at + step] * 2.0 + float(at // step)
        np.testing.assert_array_equal(_sums(x), want * 1024)
        for row in (0, step - 1, step, rows - 1):
            np.testing.assert_array_equal(x[row].numpy(), np.full(1024, want[row], np.float32))
        return x
    base = bounded(320 * MB, enormous)
    x = enormous()
    nt.device.synchronize()
    with pytest.raises(OutOfDeviceMemory, match=r"\(memory\.set_allocator_limit\)"):
        nt.empty((128 * MB // 4,), dtype=nt.DType.float32, device=0)
    assert 256 * MB <= memory.bytes_in_use(0) - base <= 320 * MB
    memory.set_allocator_limit(None, device=0)
    np.testing.assert_array_equal(_sums(_filled(128 * MB, 7.0) * 3.0), np.full(128 * MB // 4096, 21504.0, np.float32))
    np.testing.assert_array_equal(_sums(x), want * 1024)      # untouched by the refusal
