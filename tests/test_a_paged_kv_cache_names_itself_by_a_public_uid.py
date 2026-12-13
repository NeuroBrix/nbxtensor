"""`PagedKVCache.uid`: the cache's identity, public. An int, distinct for every instance, the same for the whole life of
one, and the very id the cache hands to `on_reallocate` and puts in `replay_key`; no caller reads a private attribute.

What this test would do if the code were wrong: two caches with one uid, a uid that moves when the pools are
reallocated, an `on_reallocate` or a replay key carrying another number than `uid` -> red. Card-less."""
from nbxtensor.dtype.nbx_dtype import DType
from nbxtensor.memory.paged_kv import PagedKVCache


def _cache():
    return PagedKVCache(1, 2, 8, 8, max_cache_len=64, dtype=DType.float16, page_tokens=16, async_release=False)


def test_uid_is_an_int_distinct_per_instance_and_fixed_for_its_life():
    a, b = _cache(), _cache()
    assert isinstance(a.uid, int) and isinstance(b.uid, int)
    assert a.uid != b.uid
    first = a.uid
    a.generation += 1                       # what a reallocation does to the cache
    assert a.uid == first


def test_uid_is_the_id_on_reallocate_is_called_with():
    c = _cache()
    seen = []
    c.on_reallocate = lambda uid, old_generation: seen.append((uid, old_generation))
    c.batch, c.pool, c.tables = 1, None, []
    c._repage()
    assert seen == [(c.uid, 0)]


def test_uid_is_the_id_inside_the_replay_key():
    c = _cache()
    c.pool, c.batch = object(), 1
    c.tables = [type("T", (), {"pages": [0, 1]})()]
    c.spilled = 0
    key = c.replay_key(1)
    assert key is not None and c.uid in key
    assert key[3] == c.uid
