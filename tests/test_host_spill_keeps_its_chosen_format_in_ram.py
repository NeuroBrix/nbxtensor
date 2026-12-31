"""The host spill keeps the positions a decoding sequence spilled in the format chosen for the cache (float16, bfloat16,
int8, fp8, int4_asymmetric) instead of widening them to float32, and every reader still computes on the same values.
What this test would do if the code were wrong: a spill that takes more bytes than its tariff, codes kept without
their scales, an eviction that moves the codes and not the scales, a decode step that widens the whole sequence, or a
page of one format kept as another's (red)."""
import threading
import tracemalloc

import numpy as np
import pytest

from nbxtensor._impl.ops import host_decode_partial as HDP
from nbxtensor._impl.ops.paged_kv_quant import quantize_pages_numpy
from nbxtensor.backend.cpu import pool
from nbxtensor.dtype.nbx_dtype import DType
from nbxtensor.memory.host_spill import HostSpill, _rounded, spill_bytes_per_position
from nbxtensor.memory.paged_kv import KeyRotation, PagedKVCache, chunk_attention
from nbxtensor.tensor import Tensor
from test_a_paged_kv_cache_evicts_an_interval import _filled, _parts, _rotary, _stored, bench, card, host  # noqa: F401

F16, BF16, F32 = DType.float16, DType.bfloat16, DType.float32
FORMATS = {"float32": (F32, "none"), "float16": (F16, "none"), "bfloat16": (BF16, "none"), "int8": (F16, "int8"),
           "fp8": (F16, "fp8"), "int4": (F16, "int4_asymmetric")}
NARROW = {n: f for n, f in FORMATS.items() if n != "float32"}
every = pytest.mark.parametrize("dtype,kv_quant", FORMATS.values(), ids=FORMATS)
narrow = pytest.mark.parametrize("dtype,kv_quant", NARROW.values(), ids=NARROW)
L, HK, KD, VD, PT = 2, 2, 16, 12, 8


def _fp8_value(c):
    """One E4M3 code by its definition: 1 sign, 4 exponent (bias 7), 3 mantissa bits."""
    e, m = (c >> 3) & 15, c & 7
    v = (1 + m / 8) * 2.0 ** (e - 7) if e else m / 8 * 2.0 ** -6
    return -v if c & 128 else v


_FP8 = np.array([_fp8_value(c) for c in range(256)], np.float32)


def _read(dtype, kv_quant, rows, scales=None, zps=None):
    """The float32 values of kept rows, by the formats' definitions and none of the library's code."""
    if kv_quant == "int8":
        return rows.astype(np.float32) * scales[..., None]
    if kv_quant == "fp8":
        return _FP8[rows] * scales[..., None]
    if kv_quant == "int4_asymmetric":
        both = np.stack([rows & 15, rows >> 4], -1).reshape(*rows.shape[:-1], -1).astype(np.float32)
        return (both - zps[..., None].astype(np.float32)) * scales[..., None]
    return (rows.astype(np.uint32) << 16).view(np.float32) if dtype == BF16 else rows.astype(np.float32)


def _raw(rng, dtype, kv_quant, pages, d, page_tokens=PT):
    """Pages as a card's pools hold them: (rows, scales, zero points)."""
    shape, at = (pages, HK, page_tokens), None
    if kv_quant == "none":
        return _stored((rng.standard_normal((*shape, d)) * 3).astype(np.float32), dtype), None, None
    scales = rng.uniform(1e-3, 2, shape).astype(np.float32)
    if kv_quant == "int8":
        return rng.integers(-127, 128, (*shape, d)).astype(np.int8), scales, None
    if kv_quant == "fp8":
        at = rng.integers(0, 256, (*shape, d)).astype(np.uint8)
        return np.where(at & 127 == 127, 0, at).astype(np.uint8), scales, None            # 127 is E4M3's NaN
    return (rng.integers(0, 256, (*shape, d // 2)).astype(np.uint8), scales,
            rng.integers(0, 16, shape).astype(np.float32))


def _flat(a):
    """[pages, H, P, ...] as one run of positions [H, pages * P, ...]."""
    return None if a is None else np.concatenate(list(a), axis=1)


def _spill(dtype, kv_quant, pages=4, seed=5, budget=1 << 30, page_tokens=PT, dims=(KD, VD)):
    """(a spill of `pages` raw pages a layer, their rows in order [layer][k or v] = (rows, scales, zps))."""
    rng = np.random.default_rng(seed)
    spill = HostSpill(L, HK, *dims, budget, dtype=dtype, kv_quant=kv_quant)
    sent = []
    for i in range(L):
        k, v = (_raw(rng, dtype, kv_quant, pages, d, page_tokens) for d in dims)
        spill.append(i, k[0], v[0], k_scales=k[1], v_scales=v[1], k_zps=k[2], v_zps=v[2])
        sent.append([tuple(_flat(a) for a in part) for part in (k, v)])
    return spill, sent


def _kept(spill, i):
    """Layer i's positions as the spill keeps them: [(k, scales, zps), (v, scales, zps)]."""
    n = spill.held[i]
    cut = [None if a[i] is None else a[i][:, :n] for a in (spill.k, spill.k_scales, spill.k_zps, spill.v,
                                                           spill.v_scales, spill.v_zps)]
    return [tuple(cut[:3]), tuple(cut[3:])]


def _same(got, want):
    for g, w in zip(got, want, strict=True):
        assert (g is None) == (w is None)
        if g is not None:
            assert g.dtype == w.dtype and g.shape == w.shape and g.tobytes() == w.tobytes()


# -- what it costs ----------------------------------------------------------------------------------------------------
@pytest.mark.cardless
def test_a_position_costs_the_bytes_of_its_format():
    k, v, rows = 64, 48, 3 * 5                                                   # 3 layers of 5 KV heads
    want = {"float32": 4 * (k + v), "float16": 2 * (k + v), "bfloat16": 2 * (k + v), "int8": k + v + 2 * 4,
            "fp8": k + v + 2 * 4, "int4": (k + v) // 2 + 2 * (4 + 4)}
    for name, (dtype, kv_quant) in FORMATS.items():
        assert spill_bytes_per_position(3, 5, k, v, dtype=dtype, kv_quant=kv_quant) == rows * want[name], name
    assert spill_bytes_per_position(3, 5, k, v) == rows * want["float32"]        # the default is what it was
    assert spill_bytes_per_position(2, 5, [64, 32], 48, kv_quant="int8") == 5 * (64 + 32 + 2 * 48 + 4 * 4)


@pytest.mark.cardless
@every
def test_the_arrays_it_holds_are_its_tariff(dtype, kv_quant):
    spill, _ = _spill(dtype, kv_quant)
    assert spill.position_bytes() == spill_bytes_per_position(L, HK, KD, VD, dtype=dtype, kv_quant=kv_quant)
    assert spill.nbytes() == 4 * PT * spill.position_bytes()
    assert spill.reach() == (1 << 30) // spill.position_bytes()
    room = HostSpill(L, HK, KD, VD, 10 * spill.position_bytes(), dtype=dtype, kv_quant=kv_quant)
    page = [np.ones((1, HK, PT, d), np.float32) for d in (KD, VD)]
    for i in range(L):
        room.append(i, *page)
    with pytest.raises(RuntimeError, match="host budget"):
        room.append(0, *page)
    assert room.held == [PT, PT] and room.nbytes() <= room.budget_bytes


# -- what it keeps ----------------------------------------------------------------------------------------------------
@pytest.mark.cardless
@every
def test_pages_in_its_format_are_kept_bit_for_bit_and_read_as_their_values(dtype, kv_quant):
    spill, sent = _spill(dtype, kv_quant)
    more, copy = _spill(dtype, kv_quant, seed=6)[1], HostSpill(L, HK, KD, VD, 1 << 30, dtype=dtype, kv_quant=kv_quant)
    for i in range(L):                                             # a second append grows the arrays it already holds
        spill.append(i, *(more[i][w][0][None] for w in (0, 1)),
                     **{f"{n}_{part}": None if more[i][w][at] is None else more[i][w][at][None]
                        for w, n in enumerate("kv") for at, part in ((1, "scales"), (2, "zps"))})
        whole = [tuple(None if a is None else np.concatenate([a, b], 1) for a, b in zip(sent[i][w], more[i][w]))
                 for w in (0, 1)]
        for got, want in zip(_kept(spill, i), whole):
            _same(got, want)
        blocks = list(spill.blocks(i, 5))
        assert [k.shape[1] for k, _ in blocks] == [5] * 12 + [4]
        for w in (0, 1):
            _same([np.concatenate([b[w] for b in blocks], 1)], [_read(dtype, kv_quant, *whole[w])])
        for k, v, ks, vs, kz, vz in spill.blocks(i, 7, stored=True):                   # a clone, bit for bit
            copy.append(i, k[None], v[None], **{n: None if a is None else a[None] for n, a in
                                                zip(("k_scales", "v_scales", "k_zps", "v_zps"), (ks, vs, kz, vz))})
        for got, want in zip(_kept(copy, i), whole):
            _same(got, want)


@pytest.mark.cardless
@every
def test_float_pages_are_converted_to_its_format(dtype, kv_quant):
    x = (np.random.default_rng(3).standard_normal((3, HK, PT, KD)) * 3).astype(np.float32)
    x[0, 0, 0], x[0, 0, 1], x[0, 0, 2] = np.abs(x[0, 0, 0]), -np.abs(x[0, 0, 1]), 0          # rows of one sign, zeros
    spill = HostSpill(1, HK, KD, KD, 1 << 30, dtype=dtype, kv_quant=kv_quant)
    spill.append(0, x, x)
    (k, scales, _), v = _kept(spill, 0)
    _same((k, scales), v[:2])
    got, want = _read(dtype, kv_quant, *_kept(spill, 0)[0]), _flat(x)
    if kv_quant == "none":
        assert k.tobytes() == _stored(want, dtype).tobytes()
        return
    # nearest code: half a step of int8 and int4 (whose zero point is rounded too), 3 bits of mantissa of fp8
    step = np.broadcast_to(scales[..., None], want.shape)
    near = {"int8": step / 2, "int4_asymmetric": step, "fp8": np.maximum(np.abs(want) / 16, step * 2.0 ** -10)}[kv_quant]
    assert (np.abs(got - want) <= near * 1.0001 + 1e-12).all()


# -- what it computes -------------------------------------------------------------------------------------------------
def _attention(q, k, v, groups, scale):
    """The partial in fp64: (acc, m, l) of each query head over every position."""
    k, v = (np.repeat(x.astype(np.float64), groups, 0) for x in (k, v))
    s = np.einsum("hd,hnd->hn", q.astype(np.float64), k) * scale
    m = s.max(1)
    p = np.exp(s - m[:, None])
    return np.einsum("hn,hnd->hd", p, v), m, p.sum(1)


@pytest.mark.cardless
@narrow
@pytest.mark.parametrize("cut", (None, 1), ids=("one thread", "every thread"))
def test_the_decode_step_s_partial_is_the_one_over_its_values(monkeypatch, dtype, kv_quant, cut):
    monkeypatch.setattr(HDP, "SLICE_POSITIONS", 13)
    spill, sent = _spill(dtype, kv_quant, pages=20)
    q = np.random.default_rng(1).standard_normal((HK * 3, KD)).astype(np.float32)
    kind = f"host_decode_partial.{spill.format.name}"
    pool.set_split_threshold(kind, cut or 1 << 40)
    try:
        for first in (0, 1, 37, 159):
            k, v = (_read(dtype, kv_quant, *part)[:, first:] for part in sent[1])
            for got, want in zip(spill.partial(1, q, 3, 0.25, first), _attention(q, k, v, 3, 0.25)):
                assert np.allclose(np.asarray(got).reshape(want.shape), want, rtol=2e-5, atol=2e-5)
        none = spill.partial(1, q, 3, 0.25, 160)
        wide = HostSpill(L, HK, KD, VD, 1 << 30).partial(1, q, 3, 0.25)
        assert [np.asarray(a).tobytes() for a in none] == [np.asarray(a).tobytes() for a in wide]
    finally:
        pool.set_split_threshold(kind, None)
    with pytest.raises(ValueError, match="q "):
        spill.partial(1, q[:, 1:], 3, 0.25)


@pytest.mark.cardless
@narrow
def test_a_decode_step_never_widens_the_sequence(dtype, kv_quant):
    """Counted in bytes while it runs: what the step takes stays a few slices a thread, whatever the sequence."""
    page, dims, n = 1024, (128, 128), 32
    spill, _ = _spill(dtype, kv_quant, pages=n, page_tokens=page, dims=dims)
    q = np.ones((HK, dims[0]), np.float32)
    kind = f"host_decode_partial.{spill.format.name}"
    pool.set_split_threshold(kind, 1 << 40)
    try:
        spill.partial(0, q, 1, 0.1)                                              # imports and tables are not the step's
        tracemalloc.start()
        spill.partial(0, q, 1, 0.1)
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
        pool.set_split_threshold(kind, None)
    whole = 4 * HK * n * page * sum(dims)
    assert peak < 3 * HDP.SLICE_BYTES < whole / 4, (peak, whole)


@pytest.mark.cardless
@narrow
def test_each_thread_reads_slices_within_the_bound(monkeypatch, dtype, kv_quant):
    spill, _ = _spill(dtype, kv_quant, pages=32, page_tokens=64)
    asked, lock, read = [], threading.Lock(), HostSpill._read

    def spy(self, layer, a, b):
        with lock:
            asked.append((a, b))
        return read(self, layer, a, b)
    monkeypatch.setattr(HostSpill, "_read", spy)
    monkeypatch.setattr(HDP, "SLICE_BYTES", 4 * HK * (KD + VD) * 50)
    kind = f"host_decode_partial.{spill.format.name}"
    pool.set_split_threshold(kind, 1)
    try:
        spill.partial(0, np.ones((HK, KD), np.float32), 1, 0.1)
    finally:
        pool.set_split_threshold(kind, None)
    assert max(b - a for a, b in asked) == 50
    assert sorted(x for a, b in asked for x in range(a, b)) == list(range(32 * 64))


# -- what moves -------------------------------------------------------------------------------------------------------
@pytest.mark.cardless
@every
def test_a_cut_and_a_turn_move_every_array_of_a_position(dtype, kv_quant):
    spill, sent = _spill(dtype, kv_quant)
    turn = KeyRotation(1.0 / 100.0 ** (np.arange(KD // 2) / (KD // 2)), "halves")
    spill.truncate(30)
    spill.evict(4, 7)
    keep = np.r_[0:4, 11:30]
    for i in range(L):
        for got, part in zip(_kept(spill, i), sent[i]):
            _same(got, [None if a is None else a[:, keep] for a in part])
    before = [_kept(spill, i) for i in range(L)]
    before = [[tuple(None if a is None else a.copy() for a in part) for part in layer] for layer in before]
    spill.turn_keys(1, 4, 15, turn, -7, F32 if kv_quant != "none" else dtype)
    _same(_kept(spill, 0)[0], before[0][0])
    _same(_kept(spill, 1)[1], before[1][1])
    k, old = _kept(spill, 1)[0], before[1][0]
    for part in (slice(0, 4), slice(15, None)):
        _same([None if a is None else a[:, part] for a in k], [None if a is None else a[:, part] for a in old])
    turned = turn.turn(_read(dtype, kv_quant, *(None if a is None else a[:, 4:15] for a in old)), -7)
    if kv_quant == "none":
        want = (_stored(_rounded(turned, dtype), dtype), None, None)
    else:
        want = quantize_pages_numpy(turned, kv_quant)
    for g, w in zip(k, want):
        assert w is None or np.array_equal(g[:, 4:15], w)
    with pytest.raises(RuntimeError, match="turning positions"):
        spill.turn_keys(1, 4, 24, turn, 1, F32)
    spill.clear()
    assert spill.nbytes() == 0 and spill.length == 0


# -- what it refuses --------------------------------------------------------------------------------------------------
@pytest.mark.cardless
def test_another_format_is_refused_by_name_and_nothing_is_kept():
    for bad in (dict(dtype=DType.int8), dict(dtype="float64"), dict(dtype="half-ish"), dict(kv_quant="int3"),
                dict(kv_quant="int4_asymmetric")):
        with pytest.raises(ValueError, match="ZERO FALLBACK"):
            spill_bytes_per_position(1, 1, 7, 8, **bad)
        with pytest.raises(ValueError, match="ZERO FALLBACK"):
            HostSpill(1, 1, 7, 8, 1 << 20, **bad).position_bytes()
    rng = np.random.default_rng(0)
    pages = {n: _raw(rng, *f, 1, KD) for n, f in FORMATS.items()}
    for name, fmt in FORMATS.items():
        spill = HostSpill(1, HK, KD, KD, 1 << 20, dtype=fmt[0], kv_quant=fmt[1])
        for other, (rows, scales, zps) in pages.items():
            if other == name or rows.dtype.kind == "f" or (name, other) == ("int4", "int4"):
                continue
            with pytest.raises(ValueError):
                spill.append(0, rows, rows, k_scales=scales, v_scales=scales, k_zps=zps, v_zps=zps)
        rows, scales, zps = pages[name]
        if scales is not None:
            for ks, kz in ((None, None), (scales[:, :, 1:], zps), (scales, scales if zps is None else None)):
                with pytest.raises(ValueError):
                    spill.append(0, rows, rows, k_scales=ks, v_scales=scales, k_zps=kz, v_zps=zps)
        with pytest.raises(ValueError):
            spill.append(0, pages["float32"][0], pages["float32"][0][:, :, 1:])
        assert spill.nbytes() == 0 and spill.held == [0]


@pytest.mark.cardless
def test_a_cache_hands_its_pages_to_its_own_format_or_to_float32_only(host):
    assert HostSpill(1, 1, 8, 8, 1, dtype="float16", kv_quant="int8").holds(BF16, "int8")    # codes have no dtype
    cache = _filled(host, length=2 * PT, batch=1, chunk=PT, card_pages=3, kv_quant="int8",
                    host_spill=HostSpill(2, HK, 16, 12, 1 << 30, dtype=F16))
    codes = [_parts(cache, i, "k")[1][0].tobytes() for i in (0, 1)]
    with pytest.raises(RuntimeError, match="a cache in int8 spills to a host spill that keeps float16"):
        cache._spill(1)
    assert cache.spilled == 0 and [_parts(cache, i, "k")[1][0].tobytes() for i in (0, 1)] == codes


# -- in the cache, on the host's twins and on a card -------------------------------------------------------------------
def _cache_pair(put, dtype, kv_quant, length=45):
    options = dict(length=length, batch=1, chunk=PT, dtype=dtype, kv_quant=kv_quant)
    kept = _filled(put, card_pages=3, host_spill=HostSpill(2, HK, 16, 12, 1 << 30, dtype=dtype, kv_quant=kv_quant),
                   **options)
    assert kept.spilled == 3 * PT
    return kept, _filled(put, **options)


def _whole(cache, i, which):
    """Every array of layer `i`'s K or V in the order of the positions, the host's part before the card's."""
    held, spill = cache.length - cache.spilled, cache.host_spill
    pools = (cache.k_pools, cache.k_scales, cache.k_zps) if which == "k" else (cache.v_pools, cache.v_scales, cache.v_zps)
    hosts = None if spill is None else _kept(spill, i)["kv".index(which)]
    out = []
    for at, t in enumerate(p[i] for p in pools):
        if t is None:
            out.append(None)
            continue
        a = np.moveaxis(t.numpy(), 2, 1)
        if a.dtype.kind == "V":
            a = np.ascontiguousarray(a).view(np.uint16)
        a, n = a.reshape((-1,) + a.shape[2:]), np.arange(held)
        a = np.moveaxis(a[np.asarray(cache.tables[0].pages)[n // PT] * PT + n % PT], 0, 1)
        out.append(a if not cache.spilled else np.concatenate([hosts[at].astype(a.dtype), a], 1))
    return out


@narrow
@pytest.mark.parametrize("cut", ((3, 5), (20, 9), (0, 24), (26, 3)), ids=("host", "across", "host part", "card"))
def test_the_cache_s_pages_are_the_ones_of_a_card_that_holds_them_all(bench, request, dtype, kv_quant, cut):  # noqa: F811
    on_card = "card" in request.node.callspec.params.values()
    if kv_quant == "fp8" and not on_card:
        pytest.skip("the host twins of the evict test have no fp8 kernel")
    kept, whole = _cache_pair(bench, dtype, kv_quant)
    for i in (0, 1):
        for which in "kv":
            _same(_whole(kept, i, which), _whole(whole, i, which))
    for cache in (kept, whole):
        cache.evict(*cut, _rotary())
    for i in (0, 1):
        _same(_whole(kept, i, "v"), _whole(whole, i, "v"))
        got, want = _whole(kept, i, "k"), _whole(whole, i, "k")
        a, b = _read(dtype, kv_quant, *got), _read(dtype, kv_quant, *want)
        # a card and the host may round a turned value apart: a value to the dtype's next, a code to the next code
        room = {F16: 2.0 ** -10, BF16: 2.0 ** -7}[dtype] * np.abs(b) + 1e-6 if kv_quant == "none" else (
            np.abs(b) / 8 + want[1][..., None] * 2.0 ** -9 if kv_quant == "fp8" else want[1][..., None] * 1.001)
        assert (np.abs(a - b) <= room).all()
        apart = np.mean(got[0] != want[0])                                         # the stored codes that are not the same
        assert apart == 0 or on_card and (kv_quant == "none" or apart < 0.02), apart


CARD = dict(hk=2, h=8, d=64, pt=64)


def _decoder(dtype, kv_quant, card_pages):
    spill = HostSpill(L, CARD["hk"], CARD["d"], CARD["d"], 1 << 30, dtype=dtype, kv_quant=kv_quant)
    return PagedKVCache(L, CARD["hk"], CARD["d"], CARD["d"], max_cache_len=CARD["pt"], dtype=dtype, kv_quant=kv_quant,
                        page_tokens=CARD["pt"], async_release=False, card_pages=card_pages,
                        host_spill=spill if card_pages else None)


@narrow
def test_a_prompt_and_its_steps_attend_as_on_a_card_that_holds_them_all(card, dtype, kv_quant):  # noqa: F811
    def put(x):
        return Tensor.from_numpy(_stored(x, dtype), dtype=dtype)

    def values(t):
        a = t.numpy()
        return _read(BF16, "none", np.ascontiguousarray(a).view(np.uint16)) if t.nbx_dtype == BF16 else a.astype(np.float32)

    outs, scale = [], CARD["d"] ** -0.5
    for card_pages in (2, 0):
        rng, cache, got = np.random.default_rng(8), _decoder(dtype, kv_quant, card_pages), []
        for start in range(0, 256, 64):
            memo = {}
            for i in range(L):
                q, k, v = (rng.standard_normal((1, h, 64, CARD["d"])).astype(np.float32) for h in (8, 2, 2))
                cache.prefill(i, put(k), put(v))
                got.append(values(chunk_attention(cache, i, put(q), start, 2, scale, 0.0, memo)))
        for _ in range(80):
            for i in range(L):
                q, k, v = (rng.standard_normal((1, h, 1, CARD["d"])).astype(np.float32) for h in (8, 2, 2))
                got.append(values(cache.decode(i, put(q), put(k), put(v), scale)))
        outs.append(got)
        if card_pages:
            assert cache.spilled >= 128 and cache.host_spill.format.name == (kv_quant if kv_quant != "none" else dtype.name)
    atol = 3e-3 if dtype == F16 else 2e-2
    for g, w in zip(*outs, strict=True):
        assert np.allclose(g, w, rtol=0, atol=atol), np.abs(g - w).max()
