"""`PagedKVCache.evict`: positions dropped from inside a paged cache, the later ones moved down and their keys turned.

The reference is a dense one: the positions read before the cut, the kept pieces concatenated, and the keys that moved
turned by the rotary formula in fp64. Values, and every position before the cut, are compared bit for bit. A turned key
is compared element by element with a bound set before any measure: half a unit in the last place of the cache's dtype
(of half a quantization step for a quantized cache), plus 2^-22 of |x| + |y| for the float32 arithmetic of the turn.

Each case runs on two benches. "host" needs no card: the cache's own code runs on host tensors and the four kernels it
launches are written here in numpy. "card" is the real thing.

What this would do if the code were wrong: an angle of the wrong sign, a key moved and not turned, a layer whose length
is not written, a chunk written over positions not yet read, a position before the cut turned, a pool reallocated, the
host's part of a spilled sequence left behind - RED."""
import ctypes
import types

import numpy as np
import pytest

from nbxtensor._impl.ops import attention_wrappers as aw
from nbxtensor._impl.ops import paged_decode_attn
from nbxtensor._impl.ops import paged_kv_quant as pq
from nbxtensor._impl.ops.paged_decode_attn import PAGED_DECODE_SPLIT_ALIGN
from nbxtensor.backend import frozen_plan as FP
from nbxtensor.backend import replay_graph as RG
from nbxtensor.backend import runtime as _rt
from nbxtensor.dtype.nbx_dtype import DType
from nbxtensor.memory import kv_host_pages
from nbxtensor.memory import paged_kv as PK
from nbxtensor.memory.allocator import DeviceAllocator
from nbxtensor.memory.arena import Arena
from nbxtensor.memory.host_spill import HostSpill
from nbxtensor.memory.paged_kv import KeyRotation, PagedKVCache
from nbxtensor.tensor import Tensor

HK, PT = 2, 8
F16, BF16, F32 = DType.float16, DType.bfloat16, DType.float32


# -- host memory: the bytes of a contiguous host tensor, read and written at its address ------------------------------
def _wide(bits):
    """The float32 values of bfloat16 bits."""
    return (bits.astype(np.uint32) << 16).view(np.float32)


def _values(t):
    """A tensor's values (bfloat16 widened), wherever it is."""
    a = t.numpy()
    return _wide(np.ascontiguousarray(a).view(np.uint16)) if t.nbx_dtype == BF16 else np.array(a)


def _stored(x, dtype):
    """Float32 values as an array of the bits `dtype` keeps: bfloat16 to nearest, ties to even, found in fp64."""
    if dtype != BF16:
        return x.astype({F16: np.float16, F32: np.float32, DType.uint8: np.uint8, DType.int8: np.int8}[dtype])
    low = np.ascontiguousarray(x, np.float32).view(np.uint32) >> 16
    down, up = (np.abs(_wide(b).astype(np.float64) - x) for b in (low, low + 1))
    return np.where((up < down) | ((up == down) & (low & 1 == 1)), low + 1, low).astype(np.uint16)


def _memory(t):
    """The bytes of a contiguous host tensor as a writable array of its own shape."""
    kind = {F16: np.float16, BF16: np.uint16, F32: np.float32, DType.int32: np.int32, DType.uint8: np.uint8,
            DType.int8: np.int8}[t.nbx_dtype]
    assert t.is_contiguous()
    raw = (ctypes.c_char * (t.numel() * t.element_size())).from_address(t.data_ptr())
    return np.frombuffer(raw, dtype=kind).reshape(tuple(int(n) for n in t.shape))


def _host(a, dtype=None):
    return Tensor.from_numpy(np.array(a), dtype=dtype, device="cpu")


def _host_zeros(shape, dtype, device):
    return _host(_stored(np.zeros(shape, np.float32), dtype), dtype)


def _at(slots, page_tokens):
    s = _values(slots)
    return s // page_tokens, s % page_tokens


def _append(new, pool, slots):
    page, pos = _at(slots, int(pool.shape[2]))
    _memory(pool)[page, :, pos] = _stored(_values(new), pool.nbx_dtype)


def _gather(pool, table, positions, heads, dtype):
    pages = _values(table)[:, :positions // int(pool.shape[2])]
    a = _values(pool)[pages]                                                         # [B, n, H, P, D]
    a = a.transpose(0, 2, 1, 3, 4).reshape(len(pages), heads, positions, -1)
    return _host(_stored(a, dtype), dtype)


def _turn(keys, cos, sin, interleaved):
    k, c, s = _memory(keys), _values(cos), _values(sin)
    n = len(c)
    x_at, y_at = (slice(0, 2 * n, 2), slice(1, 2 * n, 2)) if interleaved else (slice(0, n), slice(n, 2 * n))
    x, y = k[..., x_at].copy(), k[..., y_at].copy()
    k[..., x_at], k[..., y_at] = x * c - y * s, y * c + x * s
    return keys


def _append_quant(new, pool, scale, zp, slots, kv_quant, head_dim):
    x, (page, pos) = _values(new).astype(np.float32), _at(slots, int(pool.shape[2]))
    if kv_quant == "int8":
        s = np.maximum(np.abs(x).max(-1) / np.float32(127), np.float32(1e-8))
        _memory(pool)[page, :, pos] = np.clip(np.floor(x / s[..., None] + .5), -127, 127).astype(np.int8)
    else:
        low, high = np.minimum(x.min(-1), 0), np.maximum(x.max(-1), 0)
        s = np.maximum((high - low) / np.float32(15), np.float32(1e-8))
        z = np.clip(np.floor(-low / s + .5), 0, 15).astype(np.float32)
        code = np.clip(np.floor(x / s[..., None] + z[..., None] + .5), 0, 15).astype(np.uint8)
        _memory(pool)[page, :, pos] = code[..., ::2] | (code[..., 1::2] << 4)
        _memory(zp)[page, :, pos] = z
    _memory(scale)[page, :, pos] = s


def _gather_quant(pool, scale, zp, table, positions, heads, out_dtype, kv_quant, head_dim):
    x = pq.dequantize_pages_numpy(_values(pool), _values(scale), None if zp is None else _values(zp), kv_quant, F32)
    return _gather(_host(np.ascontiguousarray(x, np.float32)), table, positions, heads, out_dtype)


def _next(table, lens):
    """The slot each sequence's next position has in its last page; the device lengths advance, as in the kernel."""
    n, rows, page = _memory(lens), _values(table), PT
    at = np.array([rows[b, m // page] * page + m % page for b, m in enumerate(n)])
    n += 1
    return _host(at.astype(np.int32))


class _StepAppend:
    """`paged_kv_append_step_kernel`, launched on a grid as a kernel is."""
    def __getitem__(self, grid):
        return self

    def __call__(self, k, v, k_pool, v_pool, table, lens, page_tokens, *strides, **constants):
        assert page_tokens == PT
        slots = _next(table, lens)
        _append(k, k_pool, slots)
        _append(v, v_pool, slots)


def _step_append_quant(k, v, kp, ks, kz, vp, vs, vz, table, lens, page_tokens, kv_quant, k_dim, v_dim, heads):
    slots = _next(table, lens)
    _append_quant(k, kp, ks, kz, slots, kv_quant, k_dim)
    _append_quant(v, vp, vs, vz, slots, kv_quant, v_dim)


@pytest.fixture
def host(monkeypatch):
    """The cache's code on host tensors; answers how a host array becomes its K / V."""
    monkeypatch.setattr(PK, "Tensor", types.SimpleNamespace(from_numpy=_host))
    monkeypatch.setattr(PK, "_nt", types.SimpleNamespace(zeros=_host_zeros))
    monkeypatch.setattr(PK, "_gpu_backend", lambda: "cuda")
    monkeypatch.setattr(DeviceAllocator, "set_device", staticmethod(lambda d: None))
    monkeypatch.setattr(DeviceAllocator, "memcpy", staticmethod(lambda dst, src, n, kind: ctypes.memmove(dst, src, n)))
    for owner, name, twin in ((aw, "paged_kv_append", _append), (aw, "paged_kv_gather", _gather),
                              (aw, "paged_keys_turn", _turn), (pq, "paged_kv_append_quant", _append_quant),
                              (pq, "paged_kv_gather_quant", _gather_quant)):
        monkeypatch.setattr(owner, name, twin)
    # a step only appends here: what it attends is read on a card
    monkeypatch.setattr(_rt, "set_device", lambda t: None)
    monkeypatch.setattr(paged_decode_attn, "paged_kv_append_step_kernel", _StepAppend())
    monkeypatch.setattr(pq, "paged_kv_append_step_quant", _step_append_quant)
    monkeypatch.setattr(PagedKVCache, "_host_partial", lambda *a, **k: None)
    for owner, name in ((aw, "paged_decode_attention"), (pq, "paged_decode_attention_quant")):
        monkeypatch.setattr(owner, name, lambda *a, **k: None)
    return _host


@pytest.fixture
def card():
    if DeviceAllocator.device_count() == 0:         # only a machine without an accelerator skips
        pytest.skip("no accelerator on this machine")
    return lambda a: Tensor.from_numpy(a).to(device="cuda:0")


@pytest.fixture(params=[pytest.param("host", marks=pytest.mark.cardless), "card"])
def bench(request):
    return request.getfixturevalue(request.param)


# -- a cache filled, and read back whole ------------------------------------------------------------------------------
def _filled(put, length=29, dtype=F16, batch=2, k_dims=(16, 8), v_dim=12, chunk=None, page=PT, **options):
    """A cache of `length` positions, its layers' keys of the widths `k_dims`, filled `chunk` positions at a time."""
    rng = np.random.default_rng(11)
    cache = PagedKVCache(len(k_dims), HK, max(k_dims), v_dim, max_cache_len=8 * page, dtype=dtype, page_tokens=page,
                         async_release=False, **options)
    kv = [[(rng.standard_normal((batch, HK, length, d)) * 3).astype(np.float32) for d in (kd, v_dim)] for kd in k_dims]
    for a in range(0, length, chunk or length):
        for i, pair in enumerate(kv):
            cache.prefill(i, *(put(np.ascontiguousarray(x[:, :, a:a + (chunk or length)])) for x in pair))
    assert cache.length == length
    return cache


def _parts(cache, i, which):
    """(host part [H, n, D] or None, card part's buffers [B, m, H, ...]) of layer `i`, in the order of the positions."""
    n = cache.length - cache.spilled
    assert list(_values(cache.lens[i])) == [n] * cache.batch, f"layer {i}'s device length"
    pools, scales, zps = ((cache.k_pools, cache.k_scales, cache.k_zps) if which == "k" else
                          (cache.v_pools, cache.v_scales, cache.v_zps))
    out = []
    for t in (pools[i], scales[i], zps[i]):
        if t is None:
            continue
        a = np.moveaxis(_values(t), 2, 1)                                            # [P, tokens, H, ...]
        a = a.reshape((-1,) + a.shape[2:])
        at = np.arange(n)            # from the pages alone: a table may not know yet the positions the steps appended
        out.append(np.stack([a[np.asarray(tb.pages, dtype=np.int64)[at // cache.page_tokens] * cache.page_tokens
                               + at % cache.page_tokens] for tb in cache.tables]))
    spilled = None
    if cache.spilled:
        assert set(cache.host_spill.held) == {cache.spilled}
        spilled = np.array(getattr(cache.host_spill, which)[i][:, :cache.spilled])
    return spilled, out


def _read(cache, i, which):
    """(values [B, H, length, D] fp32, the quantization step of each position [B, H, length] or None)."""
    spilled, (pool, *q) = _parts(cache, i, which)
    step = None
    if q:
        pool, step = pq.dequantize_pages_numpy(pool, q[0], q[1] if len(q) > 1 else None, cache.kv_quant, F32), q[0]
        step = np.moveaxis(step, 2, 1)
    x = np.moveaxis(pool, 2, 1).astype(np.float32)
    if spilled is not None:
        x = np.concatenate([spilled[None], x], axis=2)
    return x, step


def _ulp(x, dtype):
    digits, least = {F16: (11, -24), BF16: (8, -133), F32: (24, -149)}[dtype]
    exponent = np.frexp(np.maximum(np.abs(x), 2.0 ** -140))[1]
    return np.exp2(np.maximum(exponent - digits, least).astype(np.float64))


def _turned(k, rotary, shift):
    """fp64 keys turned by `shift` positions, and |x| + |y| of each value's pair."""
    k = k.astype(np.float64)
    out, size = k.copy(), np.zeros_like(k)
    n = len(rotary.inv_freq)
    for j, f in enumerate(rotary.inv_freq):
        a, b = (2 * j, 2 * j + 1) if rotary.layout == "interleaved" else (j, n + j)
        c, s = np.cos(shift * f), np.sin(shift * f)
        out[..., a], out[..., b] = k[..., a] * c - k[..., b] * s, k[..., b] * c + k[..., a] * s
        size[..., a] = size[..., b] = np.abs(k[..., a]) + np.abs(k[..., b])
    return out, size


def _cut_and_check(cache, start, count, rotary):
    """One cut against the dense reference; every address and the generation kept."""
    turns = rotary if isinstance(rotary, list) else [rotary] * cache.num_layers
    before = [(_read(cache, i, "k"), _read(cache, i, "v")) for i in range(cache.num_layers)]
    at = [t.data_ptr() for t in cache._buffers()], cache.generation
    length = cache.length
    cache.evict(start, count, rotary)
    assert ([t.data_ptr() for t in cache._buffers()], cache.generation) == at
    assert cache.length == length - count

    def kept(x):
        return np.concatenate([x[:, :, :start], x[:, :, start + count:]], axis=2)
    for i, ((k, _), (v, _)) in enumerate(before):
        (got_k, step), (got_v, _) = _read(cache, i, "k"), _read(cache, i, "v")
        assert got_v.tobytes() == kept(v).tobytes(), f"layer {i}: values"
        want = kept(k)
        assert got_k[:, :, :start].tobytes() == want[:, :, :start].tobytes(), f"layer {i}: keys before the cut"
        got, want = got_k[:, :, start:], want[:, :, start:]
        if turns[i] is None:
            assert got.tobytes() == want.tobytes(), f"layer {i}: keys that only move"
            continue
        want, size = _turned(want, turns[i], -count)
        if step is None:
            rounding = _ulp(np.maximum(np.abs(want), np.abs(got)), cache.dtype) / 2
        elif cache.kv_quant == "fp8":                     # e4m3: 4 significant digits, the least normal 2^-6
            rounding = np.abs(want) * 2.0 ** -4 + step[:, :, start:, None] * 2.0 ** -10
        else:
            rounding = step[:, :, start:, None].astype(np.float64) / 2
        over = np.abs(got - want) - (rounding + 2.0 ** -22 * size)
        assert over.size == 0 or over.max() <= 0, f"layer {i}: a turned key is {over.max():.3e} past its bound"


def _rotary(layout="halves", dims=(16, 8)):
    """Each layer's rotation, its frequencies those of its own width."""
    return [KeyRotation(0.7 * 50.0 ** (-np.arange(0, d, 2) / d), layout) for d in dims]


CUTS = {"a page": [(8, 8)], "inside a page": [(3, 5)], "three in a row": [(3, 5), (0, 4), (10, 7)],
        "across pages": [(5, 14)], "to the end": [(20, 9)], "all": [(0, 29)], "one position": [(6, 1), (6, 1)]}


@pytest.mark.parametrize("cuts", CUTS.values(), ids=CUTS)
@pytest.mark.parametrize("dtype", (F16, BF16), ids=("f16", "bf16"))
@pytest.mark.parametrize("layout", KeyRotation.LAYOUTS)
def test_what_is_kept_is_the_dense_concatenation_with_its_keys_turned(bench, layout, dtype, cuts):
    cache = _filled(bench, dtype=dtype)
    for start, count in cuts:
        _cut_and_check(cache, start, count, _rotary(layout))


def test_a_rotation_over_the_first_values_a_layer_without_one_and_a_cut_that_turns_nothing(bench):
    first = KeyRotation([1.1, 0.3, 0.05], "interleaved", leading=True)
    for rotary in (first, [first, None], None):
        cache = _filled(bench)
        _cut_and_check(cache, 3, 6, rotary)
        _cut_and_check(cache, 7, 9, rotary)


def test_a_long_tail_moves_through_a_copy_of_one_page(bench, monkeypatch):
    """A chunk at a time, in ascending order: what one chunk writes, no later chunk still has to read."""
    chunks = []
    gather = aw.paged_kv_gather
    monkeypatch.setattr(aw, "paged_kv_gather", lambda *a: chunks.append(a[2]) or gather(*a))
    monkeypatch.setattr(kv_host_pages, "kv_stage_bytes", lambda layers, k, v, pages: k + v)
    cache = _filled(bench, length=61)
    for start, count in ((2, 3), (17, 11)):
        _cut_and_check(cache, start, count, _rotary())
    assert set(chunks) == {PT} and len(chunks) > 2 * 2 * 2 * 4


@pytest.mark.parametrize("kv_quant", ("int8", "int4_asymmetric", "fp8"))
def test_a_quantized_cache_moves_its_codes_and_quantizes_a_turned_key_again(request, kv_quant):
    _quantized(request.getfixturevalue("card"), kv_quant)


@pytest.mark.cardless
@pytest.mark.parametrize("kv_quant", ("int8", "int4_asymmetric"))
def test_a_quantized_cache_moves_its_codes_and_quantizes_a_turned_key_again_without_a_card(host, kv_quant):
    _quantized(host, kv_quant)


def _quantized(put, kv_quant):
    cache = _filled(put, kv_quant=kv_quant)
    codes = _parts(cache, 0, "v")[1]
    for start, count in ((3, 5), (0, 4), (10, 7)):
        _cut_and_check(cache, start, count, _rotary())
        codes = [np.delete(c, slice(start, start + count), axis=1) for c in codes]
    assert [c.tobytes() for c in _parts(cache, 0, "v")[1]] == [c.tobytes() for c in codes]
    _cut_and_check(cache, 2, 4, None)


SPILLED = {"on the host": [(3, 5), (0, 2)], "across the border": [(20, 9), (17, 4)], "on the card": [(26, 3)],
           "up to the border": [(16, 8)], "the whole host part": [(0, 24)], "everything": [(0, 45)]}


@pytest.mark.parametrize("cuts", SPILLED.values(), ids=SPILLED)
@pytest.mark.parametrize("dtype,kv_quant", ((F16, "none"), (BF16, "none"), (F16, "int8")), ids=("f16", "bf16", "int8"))
def test_a_sequence_whose_first_positions_are_on_the_host(bench, dtype, kv_quant, cuts):
    if kv_quant != "none":
        return _spilled_quantized(bench, cuts)
    cache = _spilled(bench, dtype)
    for start, count in cuts:
        _cut_and_check(cache, start, count, _rotary())
        for keys in cache.host_spill.k:                          # a key goes back to a card's pool as it reads here
            held = keys[:, :cache.spilled]
            bits = _stored(held, dtype)
            assert np.array_equal(held, _wide(bits) if dtype == BF16 else bits)


def _spilled(put, dtype=F16, length=45, page=PT, **options):
    cache = _filled(put, length=length, batch=1, chunk=page, page=page, dtype=dtype, card_pages=3,
                    host_spill=HostSpill(2, HK, 16, 12, 1 << 30), **options)
    assert cache.spilled == 3 * page
    return cache


def _spilled_quantized(put, cuts):
    """The host's part is not quantized: its values move bit for bit, its keys turn at the cache's own precision; the
    card's part keeps its codes. Read apart, since only the card's positions have a step."""
    cache = _spilled(put, kv_quant="int8")
    for start, count in cuts:
        spilled = cache.spilled
        (host_k, _), (host_v, codes) = _parts(cache, 0, "k"), _parts(cache, 0, "v")
        cache.evict(start, count, _rotary())
        on_host = np.r_[0:min(start, spilled), min(start + count, spilled):spilled]
        assert cache.spilled == len(on_host)
        got_v, got_codes = _parts(cache, 0, "v")
        got_k, _ = _parts(cache, 0, "k")
        gone = slice(max(start, spilled) - spilled, max(start + count, spilled) - spilled)
        assert [c.tobytes() for c in got_codes] == [np.delete(c, gone, axis=1).tobytes() for c in codes]
        if cache.spilled:
            assert got_v.tobytes() == host_v[:, on_host].tobytes()
            want, size = _turned(host_k[:, on_host], _rotary()[0], -count)
            want[:, :start] = host_k[:, on_host][:, :start]
            assert got_k[:, :start].tobytes() == host_k[:, :min(start, cache.spilled)].tobytes()
            assert (np.abs(got_k - want) <= _ulp(np.maximum(np.abs(want), np.abs(got_k)), F16) / 2
                    + 2.0 ** -22 * size).all()


# -- after steps: they move the cache's length and may leave its page tables' behind ----------------------------------
def _page(put):
    return PT if put is _host else PAGED_DECODE_SPLIT_ALIGN         # a card's attention reads whole tiles of a page


def _steps(put, cache, n, rows=1, seed=3):
    """`n` steps of `rows` random positions over the layers of `_filled`."""
    rng = np.random.default_rng(seed)
    for _ in range(n):
        for i, d in enumerate((16, 8)):
            qkv = (put(rng.standard_normal((cache.batch, HK, rows, w)).astype(np.float16)) for w in (d, d, 12))
            (cache.decode if rows == 1 else cache.decode_rows)(i, *qkv, 1.0)


# positions prefilled past three pages, steps for a page of P positions, the cache's options
STEPS = {"one step": (5, lambda P: 1, {}), "to the page's end": (1, lambda P: P - 1, {}),
         "into the next page": (1, lambda P: P + 4, {}), "within the budget": (1, lambda P: 5, {"decode_budget": 7}),
         "past the budget": (1, lambda P: P - 1, {"decode_budget": 3})}


@pytest.mark.parametrize("cut", ("head", "middle", "last"))
@pytest.mark.parametrize("filled,steps,options", STEPS.values(), ids=STEPS)
def test_a_cut_after_decode_steps(bench, filled, steps, options, cut):
    page = _page(bench)
    cache = _filled(bench, length=3 * page + filled, page=page, **options)
    _steps(bench, cache, steps(page))
    start, count = {"head": (0, 2), "middle": (3, 2 * page + 1), "last": (cache.length - 1, 1)}[cut]
    _cut_and_check(cache, start, count, _rotary())
    _steps(bench, cache, 2, seed=4)
    _cut_and_check(cache, 1, 2, _rotary())


@pytest.mark.parametrize("kv_quant", ("int8", "int4_asymmetric"))
def test_a_cut_after_decode_steps_of_a_quantized_cache(bench, kv_quant):
    page = _page(bench)
    cache = _filled(bench, length=3 * page + 1, page=page, kv_quant=kv_quant)
    _steps(bench, cache, page - 1)
    _cut_and_check(cache, 0, 2, _rotary())


@pytest.mark.parametrize("sign", (1, -1), ids=("positive", "negative"))
@pytest.mark.parametrize("kv_quant", ("int8", "int4_asymmetric"))
def test_a_row_of_one_sign_is_quantized_within_half_a_step(bench, kv_quant, sign):
    """Far from 0 the asymmetric range used to leave 0 out: the zero point was held in 0..15 and the row clipped. Both
    writers, a prefill and a step, for the keys and the values."""
    page, rng = _page(bench), np.random.default_rng(5)
    cache = PagedKVCache(1, HK, 16, 12, max_cache_len=2 * page, dtype=F32, page_tokens=page, async_release=False,
                         kv_quant=kv_quant)
    k, v = (sign * rng.uniform(4, 6, (2, HK, 6, d)).astype(np.float32) for d in (16, 12))
    cache.prefill(0, bench(k[:, :, :3].copy()), bench(v[:, :, :3].copy()))
    for t in range(3, 6):
        at = slice(t, t + 1)
        cache.decode(0, bench(k[:, :, at].copy()), bench(k[:, :, at].copy()), bench(v[:, :, at].copy()), 1.0)
    for which, want in (("k", k), ("v", v)):
        got, step = _read(cache, 0, which)
        over = np.abs(got - want) - (step[..., None] / 2 + 2.0 ** -20 * np.abs(want))
        assert over.max() <= 0, f"{which}: {over.max():.3e} past half a step"


@pytest.mark.parametrize("cut", ("host", "border", "card"))
def test_a_cut_after_decode_steps_of_a_spilled_cache(bench, cut):
    """The steps fill the card's last page; the cut is the host's, across its border, or the card's."""
    page = _page(bench)
    cache = _spilled(bench, length=5 * page + 5, page=page)
    _steps(bench, cache, page - 5)
    assert (cache.length, cache.spilled) == (6 * page, 3 * page)
    _cut_and_check(cache, {"host": 2, "border": 3 * page - 2, "card": 3 * page + 1}[cut], 5, _rotary())
    assert cache.spilled == 3 * page - {"host": 5, "border": 2, "card": 0}[cut]
    _steps(bench, cache, 3, seed=4)
    _cut_and_check(cache, 1, 2, _rotary())


def test_a_cut_after_steps_of_several_rows(card):
    page = _page(card)
    cache = _filled(card, length=3 * page + 1, batch=1, page=page, max_decode_rows=4)
    _steps(card, cache, 5, rows=4)
    _cut_and_check(cache, 0, 2, _rotary())


@pytest.mark.cardless
@pytest.mark.parametrize("rows", (1, 3))
@pytest.mark.parametrize("options", ({}, {"decode_budget": 4}), ids=("no budget", "past the budget"))
def test_a_cut_after_replayed_steps(host, options, rows):
    """A replayed step runs its launches and `replay_advance`: no code of the cache sees the positions it appends."""
    cache = _filled(host, length=25, batch=1, **options)
    x = np.random.default_rng(5).standard_normal((2, 2, 6, 1, HK, 16)).astype(np.float32)
    for n in range(0, 6, rows):
        for i, d in enumerate((16, 8)):
            for k, v in zip(x[i, 0, n:n + rows], x[i, 1, n:n + rows]):
                _StepAppend()(host(np.ascontiguousarray(k[..., :d])), host(np.ascontiguousarray(v[..., :12])),
                              cache.k_pools[i], cache.v_pools[i], cache.block_tables[cache.layer_device[i]],
                              cache.lens[i], PT)
        cache.replay_advance(rows)
    assert cache.length == 31
    _cut_and_check(cache, 0, 2, _rotary())


@pytest.mark.parametrize("length", (9, 11, 26))
def test_a_cut_after_steps_from_a_truncated_cache(bench, length):
    page = _page(bench)
    for cache in (_filled(bench, length=4 * page + 1, page=page), _spilled(bench, length=5 * page + 5, page=page)):
        cache.truncate(length)                                       # spilled: inside the host's part
        _steps(bench, cache, 7)
        _cut_and_check(cache, 3, length, _rotary())


@pytest.mark.cardless
@pytest.mark.parametrize("spilled", (False, True), ids=("card", "spilled"))
def test_a_cut_whose_positions_have_no_page_is_refused_before_anything_changes(host, monkeypatch, spilled):
    """Positions counted past the card's pages, and no host spill to take the oldest ones (or one that is full)."""
    if spilled:
        cache = _spilled(host)
        monkeypatch.setattr(cache.host_spill, "fit", lambda *a: (_ for _ in ()).throw(RuntimeError("no host spill")))
    else:
        cache = _filled(host, length=20, batch=1, card_pages=3)
    cache.skip_positions(9)
    cache.holder = holder = object()

    def state():
        return (cache.length, cache.spilled, cache.generation, cache.tables[0].length, list(cache.tables[0].pages),
                list(cache.host_spill.held) if spilled else None, [_values(t).tobytes() for t in cache._buffers()])
    before = state()
    with pytest.raises(RuntimeError, match="no host spill"):
        cache.evict(0, 2, _rotary())
    assert state() == before and cache.holder is holder


# -- what is refused, and what a cut leaves behind --------------------------------------------------------------------
@pytest.mark.cardless
def test_a_wrong_interval_or_rotation_is_an_error_and_changes_nothing(host):
    cache = _filled(host)
    cache.holder = holder = object()
    before = [_parts(cache, i, w)[1][0].tobytes() for i in range(2) for w in "kv"]
    for start, count in ((-1, 2), (0, 0), (4, -1), (25, 5), (29, 1), (30, 1)):
        with pytest.raises(RuntimeError, match=f"evicting {count} positions from {start} of a KV cache that holds 29"):
            cache.evict(start, count)
    with pytest.raises(ValueError, match="1 rotations for 2 layers"):
        cache.evict(0, 1, _rotary()[:1])
    with pytest.raises(ValueError, match="layer 1: 8 frequencies turn 16 values and the keys have 8"):
        cache.evict(0, 1, _rotary()[0])
    with pytest.raises(ValueError, match="layer 0: 4 frequencies turn 8 values and the keys have 16"):
        cache.evict(0, 1, _rotary()[1])
    assert cache.length == 29 and cache.holder is holder
    assert [_parts(cache, i, w)[1][0].tobytes() for i in range(2) for w in "kv"] == before
    cache.evict(0, 1)
    assert cache.holder is None, "the session's token ids no longer name the positions"


@pytest.mark.cardless
def test_the_kernels_in_flight_end_before_the_first_buffer_is_rewritten(host, monkeypatch):
    cache = _filled(host)
    calls = []

    class Fence:
        def record(self):
            calls.append("record")

        def drain(self, reads):
            calls.append(("drain", reads))

    append = aw.paged_kv_append
    monkeypatch.setattr(aw, "paged_kv_append", lambda *a: calls.append("write") or append(*a))
    cache.fence = Fence()
    cache.evict(3, 5, _rotary())
    assert calls[0] == ("drain", cache) and "write" in calls


@pytest.mark.cardless
def test_a_rotation_is_described_whole_by_its_caller():
    for freqs in ([], [[1.0]], [np.nan], [np.inf]):
        with pytest.raises(ValueError, match="one row of finite frequencies"):
            KeyRotation(freqs, "halves")
    with pytest.raises(ValueError, match="layout 'pairs'"):
        KeyRotation([1.0], "pairs")
    with pytest.raises(TypeError):
        KeyRotation([1.0])
    keys = np.array([[1.0, 2.0, 3.0, 4.0]], np.float32)
    quarter = np.pi / 2
    assert np.allclose(KeyRotation([quarter, 0], "halves").turn(keys, 1), [[-3, 2, 1, 4]], atol=1e-6)
    assert np.allclose(KeyRotation([quarter, 0], "interleaved").turn(keys, 1), [[-2, 1, 3, 4]], atol=1e-6)
    assert keys.tolist() == [[1, 2, 3, 4]], "the caller's keys are not written"


@pytest.mark.cardless
def test_the_host_spill_drops_an_interval_or_says_what_it_holds():
    spill = HostSpill(1, 1, 2, 2, 1 << 20)
    x = np.arange(16, dtype=np.float32).reshape(1, 1, 8, 2)
    spill.append(0, x, -x)
    spill.evict(2, 3)
    rows = [0, 1, 5, 6, 7]
    assert spill.length == 5 and (spill.k[0][:, :5] == x[0][:, rows]).all()
    assert (spill.v[0][:, :5] == -x[0][:, rows]).all()
    for start, count in ((-1, 2), (0, 0), (3, 3)):
        with pytest.raises(RuntimeError, match="it holds 5"):
            spill.evict(start, count)


@pytest.mark.cardless
@pytest.mark.parametrize("dtype", (F16, BF16), ids=("f16", "bf16"))
def test_the_host_rounds_a_turned_key_as_the_dtype_does(dtype):
    x = np.random.default_rng(5).standard_normal(4096).astype(np.float32) * 9
    ties = _wide(np.arange(0x3F80, 0x3F90, dtype=np.uint16)) + np.float32(2.0 ** -8)
    x = np.concatenate([x, ties, -ties, np.zeros(1, np.float32)])
    want = _stored(x, dtype)
    assert PK._rounded(x, dtype).tobytes() == (_wide(want) if dtype == BF16 else want.astype(np.float32)).tobytes()


# -- the attention of the next steps, eager and replayed --------------------------------------------------------------
def _dense(q, k, v, scale):
    """fp64: q [H, D] over k / v [T, H_kv, D] -> [H, D_v]."""
    group, out = q.shape[0] // k.shape[1], []
    for h, row in enumerate(q.astype(np.float64)):
        s = k[:, h // group].astype(np.float64) @ row * scale
        p = np.exp(s - s.max())
        out.append(p @ v[:, h // group].astype(np.float64) / p.sum())
    return np.stack(out)


@pytest.mark.parametrize("spilled", (False, True), ids=("card", "spilled"))
def test_the_steps_after_a_cut_attend_as_the_dense_attention_over_what_is_kept(card, spilled):
    """Steps across the next page grants (and spills) after a cut that leaves the host's part off a page's border."""
    page = PAGED_DECODE_SPLIT_ALIGN  # the attention reads whole tiles of a page
    cache = (_spilled(card, length=5 * page + 50, page=page) if spilled else
             _filled(card, length=2 * page - 1, batch=1, page=page))
    before = cache.spilled
    cache.evict(3, 6, _rotary())
    cache.evict(before - 9 if spilled else 20, 7, _rotary())                # spilled: across the host's border
    left, held = cache.length, cache.spilled
    assert held == (before - 9 if spilled else 0)
    rng = np.random.default_rng(23)
    kept = [[_read(cache, i, w)[0][0].transpose(1, 0, 2) for w in "kv"] for i in range(2)]
    for _ in range(26):
        for i, d in enumerate((16, 8)):
            q, k, v = (rng.standard_normal((1, HK * m, 1, n)).astype(np.float16) for m, n in ((2, d), (1, d), (1, 12)))
            out = cache.decode(i, card(q), card(k), card(v), d ** -0.5).numpy()
            kept[i] = [np.concatenate([a, b[0].transpose(1, 0, 2)]) for a, b in zip(kept[i], (k, v))]
            np.testing.assert_allclose(out[0, :, 0], _dense(q[0, :, 0], *kept[i], d ** -0.5), atol=2e-3 * 3)
    assert cache.length == left + 26 and cache.spilled == held + (page if spilled else 0)
    assert spilled or left // page < cache.length // page, "the steps were granted no page"


@pytest.fixture
def recording(monkeypatch):
    """The recording seams, installed as an engine does and taken out after the test."""
    from triton.compiler.compiler import CompiledKernel
    for owner, name, now in ((CompiledKernel, "run", CompiledKernel.__dict__["run"]), (Tensor, "item", Tensor.item),
                             (DeviceAllocator, "_interceptor", DeviceAllocator._interceptor), 
                             (FP, "_INSTALLED", False)):
        monkeypatch.setattr(owner, name, now)
    FP.install_seams()


def test_a_step_recorded_before_the_cuts_replays_the_eager_bytes_after_them(card, recording):
    if _rt.gpu_backend() != "cuda" or not RG.capable():
        pytest.skip("stream capture: one CUDA card")
    rng = np.random.default_rng(31)
    inputs = [card(rng.standard_normal((1, HK * m, 1, n)).astype(np.float16)) for d in (16, 8)
              for m, n in ((2, d), (1, d), (1, 12))]
    arena = Arena(9, num_weights=0, num_inputs=6)
    for slot, t in enumerate(inputs):
        arena[slot] = t
    page = PAGED_DECODE_SPLIT_ALIGN
    length = 2 * page + 22
    replayed, eager = (_filled(card, length=length, batch=1, page=page, initial_cache_len=4 * page) for _ in range(2))

    def step(cache):
        for i, d in enumerate((16, 8)):
            arena[6 + i] = cache.decode(i, *(arena[3 * i + j] for j in range(3)), d ** -0.5)

    def seen(cache):
        return [arena[6 + i].to_host().numpy().tobytes() for i in range(2)] + [
            _read(cache, i, w)[0].tobytes() for i in range(2) for w in "kv"]
    step(replayed)
    own, others, verify = FP.measure(lambda: step(replayed), 0)
    assert FP.room_for(0, own, verify)[0]
    slab, other_slabs = FP.slabs(own, 0, others)
    replayed.truncate(length)
    key = replayed.replay_key(0)
    records, failed, broken = FP.record(lambda: step(replayed), slab, other_slabs)
    assert failed is None and broken is None
    plan = FP.FrozenPlan(records, slab, arena.slots, tuple(range(6)), scan_limit=6)
    plan.output_slots = (6, 7)
    plan.hand_out_outputs(arena)
    replayed.truncate(length)
    try:
        for cut in (None, None, None, (0, 1), (3, 5), None, (page - 4, 7)):  # first: steps the tables do not count
            if cut:
                replayed.evict(*cut, _rotary())
                eager.evict(*cut, _rotary())
            assert replayed.replay_key(0) == key, "the recorded step no longer names this cache"
            plan.replay(arena)
            replayed.replay_advance()
            got = seen(replayed)
            step(eager)
            assert got == seen(eager), f"after the cut {cut}"
    finally:
        FP.retire(plan)
