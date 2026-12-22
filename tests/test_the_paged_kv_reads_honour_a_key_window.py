"""A key window on the paged KV reads: the row at position p reads the keys p - window < k <= p, and in a prefill chunk
the positions of one declared span read each other both ways whatever the window.

Card-less: the rule against a plain triple loop, the refusals, the host partial of a window. On the accelerator: every
paged read (one-token decode of each stored form, several rows, a sequence spilled to the host, a prefill chunk whole or
over spilled pages) against a float64 attention that reads exactly the declared keys. What these tests would do if the
code were wrong: a window off by one, a window read from the split instead of the row, a spilled key before the window
still read, a span ignored or applied to its neighbours, a stored form that drops the window silently (red)."""
import numpy as np
import pytest

from nbxtensor.dtype.nbx_dtype import DType
from nbxtensor.memory.allocator import DeviceAllocator
from nbxtensor.memory.host_spill import HostSpill
from nbxtensor.memory.pages import key_window
from nbxtensor.memory.paged_kv import (
    PagedKVCache, _whole_spans, chunk_attention, chunk_mask, readable_keys, require_causal_mask)
from nbxtensor.tensor import Tensor

HK, H, D, PT = 2, 8, 64, 64
SCALE = D ** -0.5


def _loop(queries, keys, window, spans):
    return np.array([[(k <= q and (window is None or k > q - window))
                      or any(lo <= q < hi and lo <= k < hi for lo, hi in spans) for k in keys] for q in queries])


@pytest.mark.parametrize("window, spans", [(None, ()), (1, ()), (4, ()), (4, ((3, 11),)), (None, ((0, 5), (9, 12)))])
@pytest.mark.parametrize("start", [0, 7])
def test_the_readable_keys_are_the_declared_rule(window, spans, start):
    q, k = range(start, start + 13), range(0, 24)
    assert (readable_keys(list(q), list(k), window, spans) == _loop(q, k, window, spans)).all()


def test_a_window_that_is_no_positive_whole_number_is_refused():
    assert key_window(None) == 0 and key_window(512) == 512
    for bad in (0, -3, 2.5, True, False):
        with pytest.raises(ValueError, match="key window"):
            key_window(bad)


def test_a_span_the_chunk_cuts_is_refused_and_one_outside_it_is_not_read():
    assert _whole_spans(((0, 4), (10, 14), (30, 34)), 8, 16) == ((10, 14),)
    assert _whole_spans(((8, 24),), 8, 16) == ((8, 24),)
    assert _whole_spans(((0, 8), (24, 30)), 8, 16) == ()        # one ends where the chunk starts, one starts where it ends
    for cut in ((6, 10), (20, 26), (0, 40)):
        with pytest.raises(RuntimeError, match="two-way span"):
            _whole_spans((cut,), 8, 16)
    with pytest.raises(ValueError, match="holds no position"):
        _whole_spans(((9, 9),), 8, 16)


def _spill(k, v):
    s = HostSpill(1, HK, D, D, 1 << 30)
    s.append(0, k, v)                                               # [pages, H_kv, page_tokens, D]
    return s


@pytest.mark.parametrize("first", [0, 1, 100, 127, 128, 500])
def test_the_host_partial_reads_from_the_window_s_first_position(first):
    rng = np.random.default_rng(first)
    k, v = (rng.standard_normal((2, HK, PT, D)).astype(np.float16) for _ in range(2))
    q = rng.standard_normal((H, D)).astype(np.float32)
    acc, m, l = _spill(k, v).partial(0, q, H // HK, SCALE, first=first)
    if first >= 2 * PT:
        assert np.isneginf(m).all() and not l.any() and not acc.any()
        return
    ks, vs = (x.transpose(1, 0, 2, 3).reshape(HK, 2 * PT, D).astype(np.float64)[:, first:] for x in (k, v))
    for h in range(H):
        s = ks[h // (H // HK)] @ q[h] * SCALE
        p = np.exp(s - s.max())
        np.testing.assert_allclose(acc[h] / l[h], p @ vs[h // (H // HK)] / p.sum(), atol=2e-5)


def _gpu():
    if DeviceAllocator.device_count() == 0:          # only a machine without an accelerator skips; any other error fails
        pytest.skip("no accelerator on this machine")


def _dev(a):
    return Tensor.from_numpy(np.ascontiguousarray(a)).to(device="cuda:0")


def _attend(q, k, v, positions, window, spans=()):
    """float64: q [H, rows, D] at `positions` over k / v [H_kv, T, D]."""
    ok = _loop(positions, range(k.shape[1]), window, spans)
    out = np.empty(q.shape)
    for h in range(q.shape[0]):
        kh, vh = (x[h // (q.shape[0] // k.shape[0])].astype(np.float64) for x in (k, v))
        s = np.where(ok, q[h].astype(np.float64) @ kh.T * SCALE, -np.inf)
        p = np.exp(s - s.max(-1, keepdims=True))
        out[h] = p @ vh / p.sum(-1, keepdims=True)
    return out


def _cache(quant="none", card_pages=0):
    return PagedKVCache(1, HK, D, D, max_cache_len=16 * PT, dtype=DType.float16, page_tokens=PT, async_release=False,
                        kv_quant=quant, card_pages=card_pages,
                        host_spill=HostSpill(1, HK, D, D, 1 << 30) if card_pages else None)


def _rand(rng, *shape):
    return rng.standard_normal(shape).astype(np.float16)


#: the stored form -> the bound of its reads against the float64 attention over the values it was given (a lossy form's
#: own quantization error; the window's effect on these inputs is above 0.05, checked in each test)
BOUND = {"none": 2e-3, "int8": 2e-2, "fp8": 6e-2, "int4_asymmetric": 2e-1}


@pytest.mark.parametrize("quant", sorted(BOUND))
@pytest.mark.parametrize("window", [None, 1, 63, 64, 65, 300, 5000])
def test_a_decode_step_reads_its_window(quant, window):
    _gpu()
    rng, t = np.random.default_rng(5), 700
    k, v = _rand(rng, HK, t + 3, D), _rand(rng, HK, t + 3, D)
    c = _cache(quant)
    c.prefill(0, _dev(k[None, :, :t]), _dev(v[None, :, :t]))
    for p in range(t, t + 3):
        q = _rand(rng, H, 1, D)
        got = c.decode(0, _dev(q[None]), _dev(k[None, :, p:p + 1]), _dev(v[None, :, p:p + 1]), SCALE,
                       window=window).numpy()[0].astype(np.float64)
        want = _attend(q, k[:, :p + 1], v[:, :p + 1], [p], window)
        assert np.sqrt(np.mean((got - want) ** 2)) < BOUND[quant]


@pytest.mark.parametrize("window", [None, 1, 65, 300])
def test_a_bfloat16_decode_step_reads_its_window(window):
    """The same read over a bfloat16 cache (computed there on a card with no bfloat16 unit too): the reference attends
    the values as bfloat16 holds them, and the bound is the output's own rounding."""
    _gpu()
    rng, t = np.random.default_rng(5), 700
    bf16 = lambda a: Tensor.from_numpy(np.ascontiguousarray(a), device=0).to(DType.bfloat16)
    held = lambda a: bf16(a).to(DType.float32).numpy()
    k, v = (rng.standard_normal((HK, t + 3, D)).astype(np.float32) for _ in range(2))
    kh, vh = held(k), held(v)
    c = PagedKVCache(1, HK, D, D, max_cache_len=16 * PT, dtype=DType.bfloat16, page_tokens=PT, async_release=False)
    c.prefill(0, bf16(k[None, :, :t]), bf16(v[None, :, :t]))
    for p in range(t, t + 3):
        q = rng.standard_normal((H, 1, D)).astype(np.float32)
        out = c.decode(0, bf16(q[None]), bf16(k[None, :, p:p + 1]), bf16(v[None, :, p:p + 1]), SCALE, window=window)
        assert out.nbx_dtype == DType.bfloat16
        got = out.to(DType.float32).numpy()[0].astype(np.float64)
        assert np.sqrt(np.mean((got - _attend(held(q), kh[:, :p + 1], vh[:, :p + 1], [p], window)) ** 2)) < 5e-3


def test_a_window_past_the_sequence_gives_the_bytes_of_no_window():
    _gpu()
    rng, t = np.random.default_rng(6), 600
    k, v, q = _rand(rng, 1, HK, t + 1, D), _rand(rng, 1, HK, t + 1, D), _rand(rng, 1, H, 1, D)
    out = []
    for window in (None, t + 1):
        c = _cache()
        c.prefill(0, _dev(k[:, :, :t]), _dev(v[:, :, :t]))
        out.append(c.decode(0, _dev(q), _dev(k[:, :, t:]), _dev(v[:, :, t:]), SCALE, window=window).numpy().tobytes())
    assert out[0] == out[1]


@pytest.mark.parametrize("window", [2, 70, 256])
def test_several_rows_each_read_their_own_window_with_the_one_token_bytes(window):
    _gpu()
    rng, t, n = np.random.default_rng(7), 510, 4                      # crosses a split boundary (512)
    k, v, q = _rand(rng, 1, HK, t + n, D), _rand(rng, 1, HK, t + n, D), _rand(rng, 1, H, n, D)
    a, b = _cache(), _cache()
    for c in (a, b):
        c.prefill(0, _dev(k[:, :, :t]), _dev(v[:, :, :t]))
    rows = a.decode_rows(0, _dev(q), _dev(k[:, :, t:]), _dev(v[:, :, t:]), SCALE, window=window).numpy()
    ones = [b.decode(0, _dev(q[:, :, i:i + 1]), _dev(k[:, :, t + i:t + i + 1]), _dev(v[:, :, t + i:t + i + 1]), SCALE,
                     window=window).numpy() for i in range(n)]
    assert rows.tobytes() == np.concatenate(ones, axis=2).tobytes()
    want = _attend(q[0], k[0], v[0], range(t, t + n), window)
    assert np.abs(rows[0] - want).max() < 1e-2
    c = _cache()
    c.prefill(0, _dev(k[:, :, :t]), _dev(v[:, :, :t]))
    one = c.decode_rows(0, _dev(q[:, :, :1]), _dev(k[:, :, t:t + 1]), _dev(v[:, :, t:t + 1]), SCALE, window=window)
    assert one.numpy().tobytes() == ones[0].tobytes(), "a verify step of one row reads the same window"


def test_layers_of_different_patterns_share_a_chunk_s_memo_and_keep_their_own_mask():
    _gpu()
    memo = {}
    for _ in range(2):
        for window, spans in ((5, ()), (None, ()), (5, ((36, 44),))):
            got = chunk_mask(0, 32, 32, 64, memo, window, spans).numpy()
            assert np.array_equal(got == 0, readable_keys(32 + np.arange(32), np.arange(64), window, spans))
    assert len(memo) == 3, "one mask a pattern, whatever the layers that read it"


@pytest.mark.parametrize("window", [20, 100, 250, None])
def test_a_spilled_sequence_reads_the_same_window(window):
    """Two pages on the card: a window inside them, one that ends in the spilled part, one over all of it."""
    _gpu()
    rng, t = np.random.default_rng(8), 100
    k, v = _rand(rng, HK, 400, D), _rand(rng, HK, 400, D)
    c = _cache(card_pages=2)
    c.prefill(0, _dev(k[None, :, :t]), _dev(v[None, :, :t]))
    for p in range(t, 400):
        q = _rand(rng, H, 1, D)
        got = c.decode(0, _dev(q[None]), _dev(k[None, :, p:p + 1]), _dev(v[None, :, p:p + 1]), SCALE,
                       window=window).numpy()[0]
        assert np.abs(got - _attend(q, k[:, :p + 1], v[:, :p + 1], [p], window)).max() < 1e-2, p
    assert c.spilled > 0


@pytest.mark.parametrize("card_pages", [0, 2])
@pytest.mark.parametrize("window, spans", [(None, ()), (40, ()), (100, ((130, 170),)), (8, ((128, 192), (330, 370))),
                                           (PT + 2, ())])       # the last: a chunk's first row reads one key of a page
def test_a_prefill_chunk_reads_its_window_and_its_two_way_spans(window, spans, card_pages):
    _gpu()
    rng, total, chunk = np.random.default_rng(9), 384, 64
    k, v, q = _rand(rng, HK, total, D), _rand(rng, HK, total, D), _rand(rng, H, total, D)
    c = _cache(card_pages=card_pages)
    for a in range(0, total, chunk):
        b, memo = a + chunk, {}
        c.prefill(0, _dev(k[None, :, a:b]), _dev(v[None, :, a:b]))
        got = chunk_attention(c, 0, _dev(q[None, :, a:b]), a, HK, SCALE, 0.0, memo, window=window,
                              spans=spans).numpy()[0]
        want = _attend(q[:, a:b], k[:, :b], v[:, :b], range(a, b), window, spans)
        assert np.abs(got - want).max() < 1e-2, a
    assert (c.spilled > 0) == bool(card_pages)


def test_a_graph_mask_is_replaced_only_by_the_pattern_the_caller_declares():
    _gpu()
    causal, windowed = (_dev(readable_keys(np.arange(32), np.arange(32), w)) for w in (None, 5))
    spanned = _dev(readable_keys(np.arange(32), np.arange(32), 5, ((4, 12),)))
    require_causal_mask(causal, 32, "layer 0")
    require_causal_mask(windowed, 32, "layer 0", window=5)
    require_causal_mask(spanned, 32, "layer 0", window=5, spans=((104, 112),), start=100)
    for mask, kw in ((causal, {"window": 5}), (windowed, {}), (windowed, {"window": 6}), (spanned, {"window": 5})):
        with pytest.raises(RuntimeError, match="not the causal pattern"):
            require_causal_mask(mask, 32, "layer 0", **kw)


@pytest.mark.parametrize("dtype", [np.float16, np.float32])
@pytest.mark.parametrize("floor", ["inf", "min"])
@pytest.mark.parametrize("window, spans", [(None, ()), (5, ()), (5, ((4, 12), (20, 30)))])
def test_an_additive_graph_mask_is_read_value_by_value(dtype, floor, window, spans):
    """0 where the row reads the key, -inf or the dtype's minimum elsewhere: one other value anywhere is refused."""
    _gpu()
    read = readable_keys(np.arange(33), np.arange(33), window, spans)
    closed = -np.inf if floor == "inf" else np.finfo(dtype).min
    good = np.where(read, 0.0, closed).astype(dtype)[None, None]
    require_causal_mask(_dev(good), 33, "layer 0", window=window, spans=spans)
    for (r, c), value in (((32, 32), 0.5), ((32, 32), closed), ((0, 32), 0.0), ((0, 32), -1.0), ((0, 32), np.nan),
                          ((32, 32), np.nan)):
        bad = good.copy(); bad[0, 0, r, c] = value
        with pytest.raises(RuntimeError, match="not the causal pattern"):
            require_causal_mask(_dev(bad), 33, "layer 0", window=window, spans=spans)
    heads = np.repeat(good, 3, axis=1); heads[0, 2, 7, 7] = closed          # one head's slice differs
    with pytest.raises(RuntimeError, match="not the causal pattern"):
        require_causal_mask(_dev(heads), 33, "layer 0", window=window, spans=spans)
    with pytest.raises(RuntimeError, match="not the causal pattern"):
        require_causal_mask(_dev(good[..., :1]), 33, "layer 0", window=window, spans=spans)
