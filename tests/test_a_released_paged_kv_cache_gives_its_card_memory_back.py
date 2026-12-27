"""`PagedKVCache.release()`: the card memory of a cache no request is using comes back at once, by a public door that
says how many bytes, even while the caller keeps the cache; the next request finds a cache as good as a new one.

What this test would do if the code were wrong: a buffer kept (a scale, a length, a block table), a layer counted at
layer 0's widths, a page freed before the card has read it, a second release that retires replay plans again, a
session's positions dropped under it, spilled positions surviving in host memory -> red. The bookkeeping is proved
without a card; the live memory and the outputs on one."""
import numpy as np
import pytest

import nbxtensor.memory.paged_kv as paged_kv
from nbxtensor.dtype.nbx_dtype import DType
from nbxtensor.memory.allocator import DeviceAllocator
from nbxtensor.memory.host_spill import HostSpill, spill_bytes_per_position
from nbxtensor.memory.paged_kv import PagedKVCache
from nbxtensor.tensor import Tensor

HK, H, PT = 2, 8, 64
WIDTHS = (32, 64, 32)                   # the heads of each layer: narrow, wide, narrow


def _cache(quant="none", card_pages=0, max_len=256, budget=1 << 30, widths=WIDTHS):
    wide = max(widths)
    spill = HostSpill(len(widths), HK, wide, wide, budget) if card_pages else None
    return PagedKVCache(len(widths), HK, wide, wide, max_cache_len=max_len, dtype=DType.float16, page_tokens=PT,
                        async_release=False, card_pages=card_pages, host_spill=spill, kv_quant=quant)


# -- without a card: what is counted, dropped and reset ---------------------------------------------------------------

class _Buffer:
    """What the cache reads of a device buffer: its shape, its bytes and its address."""

    def __init__(self, shape, itemsize):
        self.shape, self._item = shape, itemsize

    def numel(self):
        return int(np.prod(self.shape))

    def element_size(self):
        return self._item

    def nbytes(self):
        return self.numel() * self._item

    def select(self, dim, index):
        return _Buffer(self.shape[1:], self._item)

    def numpy(self):
        return np.ones(self.shape, np.float32)

    def data_ptr(self):
        return id(self)                 # a live Python object, no block starts there: the buffer's own bytes count


@pytest.fixture
def filled(monkeypatch):
    """`filled(cache, granted)`: the cache as a prefill leaves it, on stand-in buffers; the order in which the card is
    synchronised and the pages freed is in `filled.events`."""
    events = []
    monkeypatch.setattr(paged_kv, "sync_devices_of", lambda ts: events.append(("sync", len(list(ts)))))

    def fill(cache, granted=2, batch=1):
        cache.batch, cache.capacity, cache.length = batch, cache.max_cache_len, granted * PT
        cache.pool = paged_kv.PagePool(batch * cache.pages_per_sequence, PT, async_release=False)
        cache.tables = [paged_kv.PageTable(cache.pool) for _ in range(batch)]
        for table in cache.tables:
            table.reserve(granted * PT)
            free = table.free
            table.free = lambda free=free: (events.append(("free",)), free())
        n = cache.pool.num_pages
        for i, w in enumerate(WIDTHS):
            cache.layer_device[i] = 0
            cache._layer_k_dims[i] = cache._layer_v_dims[i] = w
            cache.k_pools[i], cache.v_pools[i] = _Buffer((n, HK, PT, w), 1), _Buffer((n, HK, PT, w), 1)
            cache.k_scales[i], cache.v_scales[i] = _Buffer((n, HK, PT), 4), _Buffer((n, HK, PT), 4)
            cache.k_zps[i], cache.v_zps[i] = _Buffer((n, HK, PT), 4), _Buffer((n, HK, PT), 4)
            cache.lens[i] = _Buffer((batch,), 4)
        cache.block_tables = {0: _Buffer((batch, cache.pages_per_sequence), 4)}
        return cache

    fill.events = events
    return fill


PAGES = 4                               # 256 positions of 64 a page
PAGE_BYTES = sum(2 * HK * PT * w + 4 * HK * PT * 4 for w in WIDTHS)     # codes, then the scales and zero points


@pytest.mark.cardless
def test_release_counts_every_buffer_of_every_layer_and_leaves_a_new_cache(filled):
    cache, fresh, moved = filled(_cache("int8")), _cache("int8"), []
    cache.on_reallocate = lambda uid, old: moved.append((uid, old))
    assert cache.release() == PAGES * PAGE_BYTES + 4 * len(WIDTHS) + 4 * PAGES
    assert moved == [(cache.uid, 0)] and cache.generation == 1
    same = ("batch", "capacity", "length", "spilled", "pool", "tables", "block_tables", "_table_host",
            "_published_pages", "layer_device", "lens", "k_pools", "v_pools", "k_scales", "v_scales",
            "k_zps", "v_zps", "_layer_k_dims", "_layer_v_dims")
    for name in same:
        assert getattr(cache, name) == getattr(fresh, name), name
    assert cache.held_bytes() == 0 and cache.get_cache_len() == 0


@pytest.mark.cardless
def test_release_counts_the_block_the_allocator_served_and_not_the_bytes_the_buffer_asked_for(filled, monkeypatch):
    """The allocator serves whole granules: the first key pool starts a block 4096 bytes larger than itself."""
    cache = filled(_cache("int8"))
    keys = cache.k_pools[0]
    monkeypatch.setitem(DeviceAllocator._cuda_ptr_size, keys.data_ptr(), keys.nbytes() + 4096)
    assert cache.release() == PAGES * PAGE_BYTES + 4 * len(WIDTHS) + 4 * PAGES + 4096


@pytest.mark.cardless
def test_the_card_is_synchronised_before_a_page_is_freed(filled):
    filled(_cache("int8")).release()
    assert [e[0] for e in filled.events] == ["sync", "free"]
    assert filled.events[0][1] == 7 * len(WIDTHS) + 1             # the devices of every buffer, not of layer 0


@pytest.mark.cardless
def test_a_second_release_and_a_cache_never_filled_return_0_and_move_nothing(filled):
    released, never = filled(_cache()), _cache()
    released.release()
    del filled.events[:]
    for cache, generation in ((released, 1), (never, 0)):
        cache.on_reallocate = lambda *a: pytest.fail("no buffer moved")
        assert cache.release() == 0
        assert cache.generation == generation
    assert filled.events == []


@pytest.mark.cardless
def test_a_cache_a_session_holds_is_refused_and_keeps_everything(filled):
    cache = filled(_cache())
    cache.holder = object()
    pools = list(cache.k_pools)
    with pytest.raises(RuntimeError, match="session"):
        cache.release()
    assert cache.k_pools == pools and cache.length == 2 * PT and cache.generation == 0 and filled.events == []
    cache.holder = None
    assert cache.release() > 0


@pytest.mark.cardless
def test_held_bytes_is_the_sum_of_the_layers_own_pages(filled):
    assert filled(_cache("int8"), granted=3).held_bytes() == 3 * PAGE_BYTES


@pytest.mark.cardless
def test_the_spilled_positions_leave_the_host_too(filled):
    cache = filled(_cache(card_pages=2))
    page = np.zeros((1, HK, PT, 32), np.float32)
    cache.host_spill.append(0, page, page)
    cache.spilled = PT
    assert cache.host_spill.nbytes() > 0
    cache.release()
    assert cache.host_spill.nbytes() == 0 and cache.spilled == 0


@pytest.mark.cardless
def test_a_spilled_position_costs_each_layer_its_own_widths():
    """48 layers of 8 heads, 8 of them 512 wide and 40 of them 256: the widest layer's cost times 48 is 1 572 864 bytes,
    what a position really holds is 917 504."""
    widths = [512 if i % 6 == 5 else 256 for i in range(48)]
    assert spill_bytes_per_position(48, 8, 512, 512) == 1_572_864
    assert spill_bytes_per_position(48, 8, widths, widths) == 917_504
    with pytest.raises(ValueError, match="47 widths for 48 layers"):
        spill_bytes_per_position(48, 8, widths[1:], widths)
    spill = HostSpill(48, 8, 512, 512, 917_504 * 10)
    assert spill.position_bytes() == 1_572_864
    for i, w in enumerate(widths):
        spill.fit(i, w, w)
    assert spill.position_bytes() == 917_504 and spill.reach() == 10


@pytest.mark.cardless
def test_spill_bytes_per_position_accepts_any_int_or_1d_sequence_and_refuses_others_by_name():
    from collections.abc import Sequence as AbcSequence

    class _Widths(AbcSequence):
        def __init__(self, items):
            self._items = tuple(items)
        def __getitem__(self, i):
            return self._items[i]
        def __len__(self):
            return len(self._items)

    want = spill_bytes_per_position(2, 8, [256, 512], [256, 512])
    assert spill_bytes_per_position(2, 8, range(256, 768, 256), range(256, 768, 256)) == want
    assert spill_bytes_per_position(2, 8, np.array([256, 512], dtype=np.int32),
                                    np.array([256, 512], dtype=np.int64)) == want
    assert spill_bytes_per_position(2, 8, _Widths([256, 512]), (256, 512)) == want
    assert spill_bytes_per_position(2, 8, np.int64(512), np.array(512, dtype=np.int32)) == 65536

    for bad_len in (range(3), np.array([256]), np.array([256, 512, 1024]), _Widths([256])):
        with pytest.raises(ValueError, match="spill_bytes_per_position:.*for 2 layers"):
            spill_bytes_per_position(2, 8, bad_len, 512)

    with pytest.raises(ValueError, match="spill_bytes_per_position:"):
        spill_bytes_per_position(2, 8, np.array([[256, 512]]), 512)

    for bad_type in ("256", b"25", True, 256.5, None, {0: 256}, np.array([256.0, 512.0]), [256, True]):
        with pytest.raises(TypeError, match="spill_bytes_per_position:"):
            spill_bytes_per_position(2, 8, bad_type, 512)


@pytest.mark.cardless
def test_a_spill_whose_budget_holds_it_at_the_layers_own_widths_is_not_refused(filled, monkeypatch):
    """The budget is one page of positions, exactly: counted at the widest width for a layer still to come, the first
    layer's page is refused."""
    cost = spill_bytes_per_position(len(WIDTHS), HK, WIDTHS, WIDTHS)
    cache = filled(_cache(card_pages=2, budget=PT * cost))
    monkeypatch.setattr(DeviceAllocator, "set_device", lambda *a: None)
    monkeypatch.setattr(cache, "_write_lens", lambda n: None)
    cache._spill(1)
    assert cache.spilled == PT and cache.host_spill.held == [PT] * len(WIDTHS)
    assert cache.host_spill.nbytes() == PT * cost


@pytest.mark.cardless
def test_a_narrower_layer_spills_reads_and_truncates_at_its_own_widths():
    spill = HostSpill(2, HK, 64, 64, 1 << 20)
    rng = np.random.default_rng(3)
    k, v = (rng.standard_normal((2, HK, 4, w)).astype(np.float32) for w in (32, 16))
    spill.append(0, k, v)
    assert spill.k[0].shape[-1] == 32 and spill.v[0].shape[-1] == 16
    assert np.array_equal(spill.k[0][:, :8], k.transpose(1, 0, 2, 3).reshape(HK, 8, 32))
    assert spill.position_bytes() == 4 * HK * (32 + 16 + 64 + 64)
    with pytest.raises(RuntimeError, match="the 8 positions it holds"):
        spill.fit(0, 64, 64)
    with pytest.raises(RuntimeError, match="was made for"):
        spill.fit(1, 128, 64)
    spill.clear()
    spill.fit(0, 64, 64)                                      # an empty layer takes the next request's widths
    assert spill.position_bytes() == 4 * HK * 4 * 64


# -- on a card: the live memory and the outputs ------------------------------------------------------------------------

@pytest.fixture
def card():
    if DeviceAllocator.device_count() == 0:         # only a machine without an accelerator skips; any other error fails
        pytest.skip("no accelerator on this machine")


def _live():
    """Bytes tensors hold on the card: the allocator's count less the blocks parked in its reserve."""
    DeviceAllocator.sync_device()
    return DeviceAllocator.bytes_in_use(0) - DeviceAllocator.pool_cached_bytes(0)


def _dev(a):
    return Tensor.from_numpy(a).to(device="cuda:0")


def _run(cache, seed, prompt, steps, widths=WIDTHS):
    rng, outs = np.random.default_rng(seed), []
    for i, w in enumerate(widths):
        kv = rng.standard_normal((2, 1, HK, prompt, w)).astype(np.float16)
        cache.prefill(i, _dev(kv[0]), _dev(kv[1]))
    for _ in range(steps):
        for i, w in enumerate(widths):
            q, k, v = (rng.standard_normal((1, heads, 1, w)).astype(np.float16) for heads in (H, HK, HK))
            outs.append(cache.decode(i, _dev(q), _dev(k), _dev(v), w ** -0.5).numpy().astype(np.float32))
    return outs


CASES = [("none", 0), ("int8", 0), ("int4_asymmetric", 0), ("fp8", 0), ("none", 1)]


@pytest.mark.parametrize("quant, card_pages", CASES)
def test_the_live_memory_falls_by_what_release_returns_and_the_next_request_is_a_new_cache_s(card, quant, card_pages):
    want = _run(_cache(quant, card_pages), 11, 60, 80)
    _run(_cache(quant, card_pages), 5, 40, 60)       # what a first run allocates for good is allocated
    before = _live()
    cache = _cache(quant, card_pages)                # this reference is kept to the end
    _run(cache, 5, 40, 60)
    assert (cache.spilled > 0) == (card_pages > 0)
    full = _live()
    freed = cache.release()
    assert freed > 0 and full - _live() == freed
    assert _live() == before
    assert cache.release() == 0
    for got, new in zip(_run(cache, 11, 60, 80), want, strict=True):
        assert np.array_equal(got, new)


@pytest.mark.parametrize("quant, atol", [("int8", 0.05), ("fp8", 0.2)])
def test_a_quantised_step_reads_each_layer_at_its_own_widths(card, quant, atol):
    """Layers narrower than the widest: a quantised step answers as the plain cache does, within the quantisation."""
    for got, plain in zip(_run(_cache(quant), 2, 50, 4), _run(_cache(), 2, 50, 4), strict=True):
        assert got.shape == plain.shape and np.abs(got - plain).max() < atol


def test_a_spilled_decode_of_layers_of_different_widths_equals_the_card_that_holds_it_all(card):
    spilled = _cache(card_pages=1)
    got, want = _run(spilled, 4, 50, 100), _run(_cache(), 4, 50, 100)
    assert spilled.spilled > 0
    assert spilled.host_spill.position_bytes() == spill_bytes_per_position(len(WIDTHS), HK, WIDTHS, WIDTHS)
    for g, w in zip(got, want, strict=True):
        assert np.allclose(g, w, rtol=0, atol=2e-3)
