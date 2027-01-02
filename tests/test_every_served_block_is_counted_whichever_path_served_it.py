"""Every block the pool serves is counted, whichever path served it: the allocator (`alloc_device`) or the native module
(`empty`, `empty_like`, an operation's output), which takes from the same free lists without a Python call.

Until 2026-12-24 only the allocator's own path wrote the records: a block freed then served again natively was missing
from `blocks_in_use`, its size was unknown to `inspect.allocation_bytes`, and `pool_cached_bytes` still counted it as
parked, on CUDA and Metal alike (the native path depends on no vendor).

What this test would do if the code were wrong: a natively served block absent from the count or listed at another size,
the parked total not following it out and back, the cap of the pool judged on a drifted total - RED.

Run: python -m pytest tests/test_every_served_block_is_counted_whichever_path_served_it.py"""
import pytest

import nbxtensor as nt
from nbxtensor import inspect as nbx_inspect
from nbxtensor import tensor as _nt
from nbxtensor._impl.shadow import shadowed_card
from nbxtensor.memory import pool as pool_mod
from nbxtensor.memory.allocator import DeviceAllocator as DA

_DEV = 96                       # a device index no host has: the shared list it names is this file's alone
_BASE, _MIB = 0x7C00_0000_0000, 1 << 20


@pytest.fixture
def card_free(monkeypatch):
    """The allocator over a shared native pool holding one free 4 MiB segment of `_DEV`, at addresses nothing issued."""
    monkeypatch.setattr(DA, "_POOL", pool_mod.SegmentPool(on_block=DA._block_reported, shared_native=True))
    for table in ("_cuda_ptr_size", "_cuda_ptr_device", "_cuda_ptr_epoch"):
        monkeypatch.setattr(DA, table, {})
    monkeypatch.setattr(DA, "_pool_parked_cap", staticmethod(lambda dev: 0))
    monkeypatch.setattr(DA, "_pool_enabled", True)
    monkeypatch.setattr(DA, "_pool_enabled_init", True)
    DA._POOL.add_free_segment(_DEV, _BASE, 4 * _MIB, 4 * _MIB)
    yield DA._POOL
    pool_mod._NativePool(_DEV).clear()


def _native_empty(nbytes):
    out = _nt._NATIVE.fast_empty(_nt.Tensor, (nbytes,), _nt.DType.uint8, "cuda", _DEV, 1, 0)
    assert out is not None, "the native path served nothing"
    return out


def test_a_natively_served_block_is_counted_and_leaves_the_count_with_its_owner(card_free):
    a = _native_empty(1000)
    assert DA.blocks_in_use(_DEV) == {_BASE: 1024} == DA.blocks_in_use()
    assert DA.blocks_in_use(_DEV + 1) == {}
    assert DA.pool_cached_bytes(_DEV) == 4 * _MIB - 1024 == DA.pool_cached_bytes()
    assert DA.block_bytes(_BASE) == 1024 == nbx_inspect.allocation_bytes(a)
    b = _nt._NATIVE.fast_empty_like(_nt.Tensor, a, 0)
    assert DA.blocks_in_use(_DEV) == {_BASE: 1024, _BASE + 1024: 1024}
    del a, b
    assert DA.blocks_in_use() == {} and DA.block_bytes(_BASE) is None
    assert DA.pool_cached_bytes(_DEV) == 4 * _MIB and card_free.parked_peak(_DEV) == 4 * _MIB


def test_the_two_paths_keep_one_count(card_free):
    """The block one path gives back is served by the other; each owner's free leaves the other's block counted."""
    p = DA.alloc_device(_MIB, _DEV)
    held = _native_empty(2 * _MIB)
    assert DA.blocks_in_use(_DEV) == {p: _MIB, p + _MIB: 2 * _MIB} and DA.pool_cached_bytes(_DEV) == _MIB
    DA.free_device(p)
    assert DA.blocks_in_use(_DEV) == {p + _MIB: 2 * _MIB} and DA.pool_cached_bytes(_DEV) == 2 * _MIB
    again = _native_empty(_MIB)
    assert DA.block_bytes(int(again.data_ptr())) == _MIB and DA.pool_cached_bytes(_DEV) == _MIB
    del held, again
    assert DA.blocks_in_use() == {} and DA.pool_cached_bytes(_DEV) == 4 * _MIB


def test_the_cap_is_judged_on_the_bytes_really_parked(card_free, monkeypatch):
    """A free over the pool's cap gives segments back; blocks the native path holds are not parked, and evict nothing."""
    given = []
    monkeypatch.setattr(DA, "_pool_parked_cap", staticmethod(lambda dev: 3 * _MIB))
    monkeypatch.setattr(DA, "_segment_to_driver", staticmethod(
        lambda dev, ptr: given.append(ptr) or card_free.drop_segment(dev, ptr)))
    card_free.add_free_segment(_DEV, _BASE + 64 * _MIB, _MIB, _MIB)
    held = _native_empty(3 * _MIB)
    DA.free_device(DA.alloc_device(_MIB, _DEV))
    assert given == [] and DA.pool_cached_bytes(_DEV) == 2 * _MIB
    del held                                            # 5 MiB parked: the next free is over the cap
    DA.free_device(DA.alloc_device(4096, _DEV))
    assert given == [_BASE] and DA.pool_cached_bytes(_DEV) == _MIB


def test_a_stated_parked_total_holds_over_the_native_pool_s_and_is_given_back(card_free):
    held = _native_empty(_MIB)
    with shadowed_card(device=_DEV, live_bytes={_DEV: 9 * _MIB}, cached_bytes={_DEV: 7 * _MIB}):
        assert DA.pool_cached_bytes(_DEV) == 7 * _MIB
    with shadowed_card(device=_DEV, live_bytes={}, cached_bytes={_DEV + 1: _MIB}):
        assert DA.pool_cached_bytes(_DEV) == 0 and DA.pool_cached_bytes() == _MIB
    assert DA.pool_cached_bytes(_DEV) == 3 * _MIB
    del held


def test_a_retired_generation_s_block_is_no_longer_counted(card_free):
    held = _native_empty(_MIB)
    DA.retire_device(_DEV)
    assert DA.blocks_in_use() == {} and DA.block_bytes(_BASE) is None and DA.pool_cached_bytes(_DEV) == 0
    del held
    assert DA.pool_cached_bytes(_DEV) == 0


@pytest.mark.parametrize("serve", ["empty", "empty_like", "operation"])
def test_on_a_device_a_block_served_again_is_counted_to_the_byte(serve):
    if DA.device_count() == 0:          # only a machine without an accelerator skips; any other error fails
        pytest.skip("no accelerator on this machine")
    if not DA.pool_enabled():
        pytest.skip("the pool is off on this machine")
    dev = DA.get_device()
    x = nt.empty((512, 1024), dtype="float32")
    make = {"empty": lambda: nt.empty((512, 1024), dtype="float32"), "empty_like": lambda: _nt.empty_like(x),
            "operation": lambda: x + x}[serve]
    for _ in range(3):                  # the operation's plan is recorded, then replayed natively
        make()
    before, parked = DA.blocks_in_use(dev), DA.pool_cached_bytes(dev)
    out = make()
    ptr, nbytes = int(out.data_ptr()), 512 * 1024 * 4
    after = DA.blocks_in_use(dev)
    assert {p: n for p, n in after.items() if p not in before} == {ptr: nbytes}
    assert set(before) <= set(after) and DA.pool_cached_bytes(dev) == parked - nbytes
    assert nbx_inspect.allocation_bytes(out) == nbytes
    del out
    assert DA.blocks_in_use(dev) == before and DA.pool_cached_bytes(dev) == parked


def test_a_shadowed_card_never_serves_a_block_the_process_parked(card_free):
    """A pool with no range yet let the native paths of `empty` and `empty_like` pop a real parked block inside the
    shadow: a real address among shadow ones, which the shadow's counters never saw (2027-01-01, on a V100)."""
    with nbx_inspect.shadowed_card(device=_DEV, vmm_chunk_bytes=2 * _MIB):
        a = _nt.empty((1000,), dtype=_nt.DType.uint8, device=_DEV)
        b = _nt.empty_like(a)
        for t in (a, b):
            assert not _BASE <= t.data_ptr() < _BASE + 4 * _MIB
            assert nbx_inspect.allocation_bytes(t) >= 1000
        del t, a, b
    assert DA.pool_cached_bytes(_DEV) == 4 * _MIB                 # the parked block is still there, whole
