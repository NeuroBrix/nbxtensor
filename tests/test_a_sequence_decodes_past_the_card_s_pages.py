"""A decoding sequence that outgrows the card's pages spills its oldest pages to host memory (memory/host_spill.py) and
keeps decoding: every step's output equals the same sequence's in a cache whose card holds it all (point 10, the
mid-decode spill). What this test would do if the code were wrong: spilled pages lost or read twice, the card's
positions not shifted (an append over a live page), the host partial left out, a truncation inside the spilled part
keeping stale positions, a prompt past the card's reach spilled before it was written (red)."""
import numpy as np
import pytest

from nbxtensor.dtype.nbx_dtype import DType
from nbxtensor.memory.allocator import DeviceAllocator
from nbxtensor.memory.host_spill import HostSpill
from nbxtensor.memory.paged_kv import PagedKVCache
from nbxtensor.tensor import Tensor

LAYERS, HK, H, D, PT = 2, 2, 8, 64, 64


def _dev(a):
    return Tensor.from_numpy(a).to(device="cuda:0")


def _cache(card_pages, budget=1 << 30):
    spill = HostSpill(LAYERS, HK, D, D, budget) if card_pages else None
    return PagedKVCache(LAYERS, HK, D, D, max_cache_len=PT, dtype=DType.float16, page_tokens=PT,
                              async_release=False, card_pages=card_pages, host_spill=spill)


def _run(cache, rng_seed, prompt, steps, truncate_at=None):
    rng = np.random.default_rng(rng_seed)
    outs = []
    for i in range(LAYERS):
        kv = rng.standard_normal((2, 1, HK, prompt, D)).astype(np.float16)
        cache.prefill(i, _dev(kv[0]), _dev(kv[1]))
    for s in range(steps):
        if truncate_at is not None and s == steps // 2:
            cache.truncate(truncate_at)
        for i in range(LAYERS):
            q, k, v = (rng.standard_normal(shape).astype(np.float16)
                       for shape in ((1, H, 1, D), (1, HK, 1, D), (1, HK, 1, D)))
            outs.append(cache.decode(i, _dev(q), _dev(k), _dev(v), D ** -0.5).numpy().astype(np.float32))
    return outs


@pytest.fixture(autouse=True)
def _accelerator():
    if DeviceAllocator.device_count() == 0:          # only a machine without an accelerator skips; any other error fails
        pytest.skip("no accelerator on this machine")


@pytest.mark.parametrize("prompt, steps, card_pages", [(100, 200, 2), (64, 300, 3), (10, 150, 1)])
def test_every_step_equals_the_card_that_holds_it_all(prompt, steps, card_pages):
    spilled_cache = _cache(card_pages)
    got = _run(spilled_cache, prompt, prompt, steps)
    want = _run(_cache(0), prompt, prompt, steps)
    assert spilled_cache.spilled > 0 and spilled_cache.spilled % PT == 0
    assert spilled_cache.get_cache_len() == prompt + steps
    for g, w in zip(got, want):
        assert np.allclose(g, w, rtol=0, atol=2e-3)


def test_a_truncation_inside_the_spilled_part_keeps_only_the_prefix():
    a = _cache(2)
    got = _run(a, 7, 70, 160, truncate_at=40)          # spilled 64 by step 80, the prefix 40 ends inside it
    want = _run(_cache(0), 7, 70, 160, truncate_at=40)
    assert a.spilled == 40 or a.spilled % PT == 0          # the kept prefix moved the spill point, then it spilled on
    for g, w in zip(got, want):
        assert np.allclose(g, w, rtol=0, atol=2e-3)


def test_past_the_reach_is_refused_by_name():
    with pytest.raises(RuntimeError, match="past the card's reach"):
        _run(_cache(1), 3, 130, 1)                                   # ONE chunk longer than the card.s pages
    with pytest.raises(RuntimeError, match="host budget"):
        _run(_cache(1, budget=LAYERS * HK * 2 * D * 4 * PT), 3, 60, 200)  # one page of host budget
    c = _cache(1)
    _run(c, 5, 60, 100)
    with pytest.raises(RuntimeError, match="not parked"):
        c.tier_length()


def test_a_spilled_step_is_never_replayed():
    """A spilled step runs host code (the host partial): a recorded replay could not reproduce it."""
    c = _cache(1)
    _run(c, 9, 60, 10)
    assert c.spilled > 0 and c.replay_key(0) is None


@pytest.mark.parametrize("prompt, chunk, card_pages", [(400, 64, 2), (300, 100, 3), (256, 64, 1)])
def test_a_prompt_past_the_card_prefills_chunk_by_chunk_as_the_card_that_holds_it_all(prompt, chunk, card_pages):
    """A prompt longer than the card's pages, prefilled in the plan's chunks: each chunk attends over the card's pages
    and the spilled ones (memory/paged_kv._chunk_attention_spilled), equal to the same chunk in a cache holding it all;
    then the decode goes on past it."""
    from nbxtensor.memory.paged_kv import chunk_attention
    rng = np.random.default_rng(prompt + chunk)
    q = rng.standard_normal((1, H, prompt, D)).astype(np.float16)
    k = rng.standard_normal((1, HK, prompt, D)).astype(np.float16)
    v = rng.standard_normal((1, HK, prompt, D)).astype(np.float16)
    outs = {}
    for name, cache in (("spill", _cache(card_pages)), ("whole", _cache(0))):
        got = []
        for a in range(0, prompt, chunk):
            b = min(a + chunk, prompt)
            memo = {}
            for layer in range(LAYERS):
                cache.prefill(layer, _dev(k[:, :, a:b]), _dev(v[:, :, a:b]))
                o = chunk_attention(cache, layer, _dev(q[:, :, a:b]), a, HK, D ** -0.5, 0.0, memo)
                got.append(o.numpy().astype(np.float32))
        tail = _run_decode(cache, 3, 40)
        outs[name] = (got, tail, cache)
    assert outs["spill"][2].spilled > 0
    for g, w in zip(outs["spill"][0] + outs["spill"][1], outs["whole"][0] + outs["whole"][1]):
        assert np.allclose(g, w, rtol=0, atol=3e-3), np.abs(g - w).max()


@pytest.mark.parametrize("which", ["k", "v"])
def test_the_two_parts_of_a_spilled_sequence_are_read_apart_and_are_the_whole(which):
    """The host's blocks then the card's pages, in the order of the positions; the gather of the whole refuses by name."""
    rng = np.random.default_rng(9)
    sent = rng.standard_normal((LAYERS, 2, 1, HK, 4 * PT, D)).astype(np.float16)
    cache, whole = _cache(2), _cache(0)
    for one in (cache, whole):
        for a in range(0, 4 * PT, PT):
            for i in range(LAYERS):
                one.prefill(i, *(_dev(x[:, :, a:a + PT]) for x in sent[i]))
    gone, held = cache.spilled, 4 * PT - cache.spilled
    assert gone >= 2 * PT and held > 0
    for i in range(LAYERS):
        card = cache.gather_card_pages(i, which, held, HK, DType.float16).numpy()
        host = np.concatenate([(k if which == "k" else v) for k, v in cache.host_spill.blocks(i, PT)], axis=-2)
        expected = sent[i][0 if which == "k" else 1]
        assert (card == expected[:, :, gone:]).all() and (host.reshape(1, HK, gone, D) == expected[:, :, :gone]).all()
        assert (whole.gather_card_pages(i, which, 4 * PT, HK, DType.float16).numpy() == expected).all()
        with pytest.raises(RuntimeError, match="gather_card_pages reads the card's part"):
            cache.gather_pages(i, which, held, HK, DType.float16)
        with pytest.raises(RuntimeError, match="the sequence holds"):
            cache.gather_card_pages(i, which, 3 * PT, HK, DType.float16)


def _run_decode(cache, seed, steps):
    rng = np.random.default_rng(seed)
    outs = []
    for _ in range(steps):
        for i in range(LAYERS):
            q, k, v = (rng.standard_normal(s).astype(np.float16) for s in ((1, H, 1, D), (1, HK, 1, D), (1, HK, 1, D)))
            outs.append(cache.decode(i, _dev(q), _dev(k), _dev(v), D ** -0.5).numpy().astype(np.float32))
    return outs


def test_a_chunk_reads_the_spilled_positions_through_the_card_in_blocks_no_larger_than_its_own_keys(monkeypatch):
    """A prefill chunk's many rows over the spilled positions are the card's work: the host partial (the decode step's
    one row) is not asked, and every block handed back holds at most the positions the card part itself reads - so a
    block's scores never exceed the chunk's priced ones (the 79 931-token turn, 2026-11-10: the host partial was half
    of each spilled chunk's 10.5 s)."""
    from nbxtensor.memory.paged_kv import chunk_attention
    prompt, chunk, card_pages = 640, 64, 2
    rng = np.random.default_rng(7)
    q = rng.standard_normal((1, H, prompt, D)).astype(np.float16)
    k = rng.standard_normal((1, HK, prompt, D)).astype(np.float16)
    v = rng.standard_normal((1, HK, prompt, D)).astype(np.float16)
    spill, whole = _cache(card_pages), _cache(0)

    def refuse(*a, **kw):
        raise AssertionError("the host partial was asked for a prefill chunk")
    monkeypatch.setattr(spill.host_spill, "partial", refuse)
    seen, real = [], spill.host_spill.blocks

    def blocks(layer, positions):
        for kb, vb in real(layer, positions):
            seen.append((int(kb.shape[1]), int(positions), spill.host_spill.held[layer]))
            yield kb, vb
    monkeypatch.setattr(spill.host_spill, "blocks", blocks)
    for a in range(0, prompt, chunk):
        memo_s, memo_w = {}, {}
        for layer in range(LAYERS):
            for cache, memo in ((spill, memo_s), (whole, memo_w)):
                cache.prefill(layer, _dev(k[:, :, a:a + chunk]), _dev(v[:, :, a:a + chunk]))
            got = chunk_attention(spill, layer, _dev(q[:, :, a:a + chunk]), a, HK, D ** -0.5, 0.0, memo_s).numpy()
            want = chunk_attention(whole, layer, _dev(q[:, :, a:a + chunk]), a, HK, D ** -0.5, 0.0, memo_w).numpy()
            assert np.allclose(got.astype(np.float32), want.astype(np.float32), rtol=0, atol=3e-3), (a, layer)
    assert spill.spilled > card_pages * PT                                  # more spilled than one block holds
    assert seen and all(n <= card_pages * PT and n <= positions for n, positions, _ in seen)
    assert max(held for _, _, held in seen) > card_pages * PT              # several blocks were needed, and merged


def test_every_upload_of_a_spilled_chunk_selects_the_query_s_device_first(monkeypatch):
    """`Tensor.from_numpy` lands on the CURRENT device and `.to("cuda:N")` moves nothing: a spilled chunk's uploads
    (its blocks, their masks, its merged result) select the query's device themselves instead of trusting whatever a
    call before them left current (found by the reference GPU host reading the contract, 2026-11-10). What this would do if the code
    were wrong: on a cache whose layers live on two cards, a block uploaded to the other card and read as the query's."""
    from nbxtensor.memory import paged_kv
    from nbxtensor.memory.paged_kv import chunk_attention
    prompt, chunk, card_pages = 4 * PT, PT, 1
    rng = np.random.default_rng(3)
    q = rng.standard_normal((1, H, prompt, D)).astype(np.float16)
    k = rng.standard_normal((1, HK, prompt, D)).astype(np.float16)
    v = rng.standard_normal((1, HK, prompt, D)).astype(np.float16)
    cache = _cache(card_pages)
    current, real_set, real_from = [0], DeviceAllocator.set_device, Tensor.from_numpy

    def set_device(d):
        if int(d) not in (98, 99):                                         # the ordinals this test invents, below: a
            real_set(d)                                                    # caller restoring one touches no card
        current[0] = int(d)
    monkeypatch.setattr(DeviceAllocator, "set_device", staticmethod(set_device))
    monkeypatch.setattr(DeviceAllocator, "get_device", staticmethod(lambda: current[0]))   # what an upload asks
    spilled_uploads = []

    real_malloc = DeviceAllocator.alloc_device

    def malloc(nbytes, *a, **kw):                                          # where an upload's memory is taken
        if recording[0] and uploading[0]:
            spilled_uploads.append(current[0])
        return real_malloc(nbytes, *a, **kw)

    def from_numpy(arr, *a, **kw):
        uploading[0] = True
        try:
            return real_from(arr, *a, **kw)
        finally:
            uploading[0] = False
    recording, uploading = [False], [False]
    monkeypatch.setattr(DeviceAllocator, "alloc_device", staticmethod(malloc))
    monkeypatch.setattr(Tensor, "from_numpy", staticmethod(from_numpy))
    real_spilled = paged_kv._chunk_attention_spilled

    def spilled(cache_, layer, qq, *a, **kw):
        qq_dev = int(qq._device_idx)
        current[0] = 98                                                    # whatever was current is forgotten
        recording[0] = True
        try:
            return real_spilled(cache_, layer, qq, *a, **kw)
        finally:
            recording[0] = False
            wanted.append(qq_dev)
    wanted = []
    monkeypatch.setattr(paged_kv, "_chunk_attention_spilled", spilled)
    from nbxtensor._impl.ops import attention_wrappers
    real_attention = attention_wrappers.scaled_dot_product_attention_wrapper

    def attention(*args, **kw):                                            # every attention leaves ANOTHER device
        out = real_attention(*args, **kw)                                  # current, as a cache on two cards may
        current[0] = 99
        return out
    monkeypatch.setattr(attention_wrappers, "scaled_dot_product_attention_wrapper", attention)
    for a in range(0, prompt, chunk):
        memo = {}
        for layer in range(LAYERS):
            q_c, k_c, v_c = (real_from(x[:, :, a:a + chunk], device=0) for x in (q, k, v))   # the caller's, on its card
            cache.prefill(layer, k_c, v_c)
            chunk_attention(cache, layer, q_c, a, HK, D ** -0.5, 0.0, memo)
    assert cache.spilled > 0 and spilled_uploads and wanted
    assert all(u == wanted[0] for u in spilled_uploads), spilled_uploads[:6]
