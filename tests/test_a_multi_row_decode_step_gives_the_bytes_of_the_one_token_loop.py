"""`PagedKVCache.decode_rows`: n new positions in one step (a speculative verify pass) append and attend exactly as n
one-token `decode` steps do - row i over the keys [0, len0 + i], reduced in the order a one-token decode at that
length uses (so the bytes are the same, across a split boundary too). What this test would do if the code were wrong:
a row reading a key past its own position, a row split by the grid's count instead of its own (bytes differ at a
256-position boundary), the device length advanced twice or not at all, a rewind after a partial accept leaving stale
rows, a refusal missing (red)."""
import numpy as np
import pytest

from nbxtensor import device as DEV
from nbxtensor.dtype.nbx_dtype import DType
from nbxtensor.memory.allocator import DeviceAllocator
from nbxtensor.memory.paged_kv import PagedKVCache
from nbxtensor.tensor import Tensor

LAYERS, HK, H, D, PT = 2, 2, 8, 64, 64


@pytest.fixture(autouse=True)
def _accelerator():
    if DeviceAllocator.device_count() == 0:
        pytest.skip("no accelerator on this machine")


def _dev(a):
    return Tensor.from_numpy(a).to_device(DEV.current())


def _cache(**kw):
    return PagedKVCache(LAYERS, HK, D, D, max_cache_len=640, dtype=DType.float16, page_tokens=PT,
                        async_release=False, **kw)


def _prefill(cache, prompt, seed=3):
    rng = np.random.default_rng(seed)
    for i in range(LAYERS):
        kv = rng.standard_normal((2, 1, HK, prompt, D)).astype(np.float16)
        cache.prefill(i, _dev(kv[0]), _dev(kv[1]))


def _rows(seed, n):
    rng = np.random.default_rng(seed)
    return [tuple(rng.standard_normal(s).astype(np.float16) for s in ((1, H, n, D), (1, HK, n, D), (1, HK, n, D)))
            for _ in range(LAYERS)]


def _step_rows(cache, per_layer, n):
    return [cache.decode_rows(i, _dev(q), _dev(k), _dev(v), D ** -0.5).numpy() for i, (q, k, v) in enumerate(per_layer)]


def _loop(cache, per_layer, n):
    """The same n positions as n one-token steps (every layer per step, as the engine runs them)."""
    outs = [[] for _ in range(LAYERS)]
    for r in range(n):
        for i, (q, k, v) in enumerate(per_layer):
            outs[i].append(cache.decode(i, _dev(q[:, :, r:r + 1]), _dev(k[:, :, r:r + 1]), _dev(v[:, :, r:r + 1]),
                                        D ** -0.5).numpy())
    return [np.concatenate(o, axis=2) for o in outs]


@pytest.mark.parametrize("n", [2, 3, 5])
@pytest.mark.parametrize("prompt", [40, 253, 255, 512])      # inside a split, across the 256 boundary, past two splits
def test_n_rows_are_n_one_token_steps_bit_for_bit(n, prompt):
    a, b = _cache(), _cache()
    _prefill(a, prompt)
    _prefill(b, prompt)
    per_layer = _rows(7, n)
    got = _step_rows(a, per_layer, n)
    want = _loop(b, per_layer, n)
    for g, w in zip(got, want):
        assert g.shape == w.shape == (1, H, n, D)
        assert g.tobytes() == w.tobytes()
    assert a.get_cache_len() == b.get_cache_len() == prompt + n


def test_one_row_is_the_decode_step():
    a, b = _cache(), _cache()
    _prefill(a, 100)
    _prefill(b, 100)
    per_layer = _rows(9, 1)
    got = _step_rows(a, per_layer, 1)
    want = _loop(b, per_layer, 1)
    assert [g.tobytes() for g in got] == [w.tobytes() for w in want]


def test_a_rewind_after_a_partial_accept_equals_the_loop_that_took_fewer_steps():
    a, b = _cache(), _cache()
    _prefill(a, 250)
    _prefill(b, 250)
    per_layer = _rows(11, 4)
    _step_rows(a, per_layer, 4)
    a.truncate(252)                                           # two of the four rows accepted
    _loop(b, [(q[:, :, :2], k[:, :, :2], v[:, :, :2]) for q, k, v in per_layer], 2)
    nxt = _rows(13, 1)
    got = [a.decode(i, _dev(q), _dev(k), _dev(v), D ** -0.5).numpy() for i, (q, k, v) in enumerate(nxt)]
    want = [b.decode(i, _dev(q), _dev(k), _dev(v), D ** -0.5).numpy() for i, (q, k, v) in enumerate(nxt)]
    assert [g.tobytes() for g in got] == [w.tobytes() for w in want]


def test_what_a_step_cannot_do_is_refused_by_name():
    c = _cache(max_decode_rows=3)
    _prefill(c, 50)
    q, k, v = _rows(1, 4)[0]
    with pytest.raises(RuntimeError, match="at most 3"):
        c.decode_rows(0, _dev(q), _dev(k), _dev(v), 1.0)
    q, k, v = _rows(1, 2)[0]
    q2, k2, v2 = (np.concatenate([x, x]) for x in (q, k, v))
    with pytest.raises(RuntimeError, match="one sequence only"):
        two = _cache()
        _prefill(two, 8)
        two.batch = 2
        two.decode_rows(0, _dev(q2), _dev(k2), _dev(v2), 1.0)
    assert c.clone_empty().max_decode_rows == 3


def _refused(c, match, q_rows=2, kv_rows=2):
    rng = np.random.default_rng(5)
    q = _dev(rng.standard_normal((1, H, q_rows, D)).astype(np.float16))
    k, v = (_dev(rng.standard_normal((1, HK, kv_rows, D)).astype(np.float16)) for _ in range(2))
    with pytest.raises(RuntimeError, match=match):
        c.decode_rows(0, q, k, v, 1.0)


def test_a_spilled_cache_a_quantized_cache_and_a_query_of_other_rows_are_each_refused():
    spilled = _cache()
    _prefill(spilled, 50)
    spilled.spilled = 1
    _refused(spilled, "spills to the host")
    quant = PagedKVCache(LAYERS, HK, D, D, max_cache_len=640, dtype=DType.float16, page_tokens=PT,
                         async_release=False, kv_quant="int8")
    _prefill(quant, 50)
    _refused(quant, "kv_quant")
    plain = _cache()
    _prefill(plain, 50)
    _refused(plain, "q has 1 rows", q_rows=1)
    _refused(plain, "one query row per new position", kv_rows=3)


def test_a_cache_that_spills_to_the_host_is_refused_before_it_reserves():
    """At the card's last page, two more rows would spill the oldest positions to the host, and the rows kernel reads
    the card's pages only: the step is refused before any reserve, nothing spilled, nothing appended, and it has no
    replay key."""
    from nbxtensor.memory.host_spill import HostSpill
    c = _cache(card_pages=1, host_spill=HostSpill(LAYERS, HK, D, D, 1 << 30))
    _prefill(c, PT)                                   # the card's one page, full
    pages = [len(t.pages) for t in c.tables]
    _refused(c, "spills to the host")
    assert (c.spilled, c.length, [len(t.pages) for t in c.tables]) == (0, PT, pages)


def test_a_cache_that_can_spill_is_refused_even_where_this_step_would_not():
    """Below the card's page end two rows still lie in the reserved page and nothing would spill: the rule is the
    cache's (it CAN spill), so the step is refused and has no multi-row replay key, which only the host-spill clause
    decides here (the rows fit the reserved page)."""
    from nbxtensor.memory.host_spill import HostSpill
    c = _cache(card_pages=1, host_spill=HostSpill(LAYERS, HK, D, D, 1 << 30))
    _prefill(c, PT - 4)
    assert c.length + 2 <= len(c.tables[0].pages) * PT
    _refused(c, "spills to the host")
    assert c.length == PT - 4 and c.spilled == 0
    assert c.replay_key(0, rows=2) is None
    plain = _cache()
    _prefill(plain, PT - 4)
    assert plain.replay_key(0, rows=2) is not None                # the same step without a host spill has its key


def test_a_step_that_decode_rows_would_refuse_has_no_replay_key():
    wide = _cache(decode_budget=64)
    _prefill(wide, 50)
    wide.batch = 2
    assert wide.replay_key(0, rows=2) is None
    quant = PagedKVCache(LAYERS, HK, D, D, max_cache_len=640, dtype=DType.float16, page_tokens=PT,
                         async_release=False, kv_quant="int8", decode_budget=64)
    _prefill(quant, 50)
    assert quant.replay_key(0, rows=2) is None and quant.replay_key(0) is not None


def test_the_replay_key_carries_the_rows_and_the_bucket_of_the_last_row():
    from nbxtensor._impl.ops.paged_decode_attn import paged_decode_splits
    c = _cache(decode_budget=64)
    _prefill(c, 254)
    assert len(c.tables[0].pages) * PT >= 257
    one = c.replay_key(0)
    three = c.replay_key(0, rows=3)
    assert one[1] == paged_decode_splits(255) and three[1] == paged_decode_splits(257) == one[1] + 1
    assert three[-1] == 3 and len(three) == len(one) + 1
    c.replay_advance(rows=3)
    assert c.get_cache_len() == 257
    assert c.replay_key(0, rows=c.max_decode_rows + 1) is None
