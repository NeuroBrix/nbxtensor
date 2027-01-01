"""Parking and resuming a prefix go through one staging buffer of bounded size, whatever the number of pages: it held
the whole prefix (46 464 tokens asked a 16 GB card for one buffer of 5.49 GB). The bytes, the host layout, the kernel
and its argument types are those of a single group.

What these tests do if the code is wrong: the buffer grows with the pages (the peak and the size tests), a group
misplaced or a half written again too early (the bits), a page larger than the bound refused, the fence entered per
group, a failure in a later group that leaves the pools pinned (Metal), or a half whose pointers are aligned
otherwise than a single group's (a second compiled kernel)."""
import nbxtensor.tensor as _nt
import numpy as np
import pytest

from nbxtensor.dtype.nbx_dtype import DType
from nbxtensor.memory import kv_host_pages as M
from nbxtensor.memory import kv_stage_bytes
from nbxtensor.memory.allocator import AllocatorInterceptor, DeviceAllocator
from nbxtensor.tensor import Tensor

LAYERS, HEADS, TOKENS, DK, DV = 3, 2, 4, 16, 8
BITS = {1: np.int8, 2: np.int16, 4: np.int32}


def _cards(n):
    try:
        have = DeviceAllocator.device_count()
        if have:
            _nt.zeros((1,), dtype=DType.float16, device=0)
    except Exception as e:                                   # a card-less machine
        pytest.skip(f"no accelerator: {e}")
    if have < n:
        pytest.skip(f"{n} accelerator(s) needed, {have} visible")


def _setup(pages, elem=2, devices=(0,) * LAYERS, pinned=False, page=(HEADS, TOKENS, DK, DV)):
    """(K pools, V pools, host) of `pages` pages of random bits, and the bytes of one page of one layer's K and V."""
    rng = np.random.default_rng(pages)
    pools = []
    heads, tokens, dk, dv = page
    for d in (dk, dv):
        for dev in devices:
            DeviceAllocator.set_device(dev)
            info = np.iinfo(BITS[elem])
            bits = rng.integers(info.min, info.max, (pages, heads, tokens, d), dtype=BITS[elem])
            pools.append(Tensor.from_numpy(bits))
    kb, vb = heads * tokens * dk * elem, heads * tokens * dv * elem
    return pools[:LAYERS], pools[LAYERS:], M.HostPages.fixed(pages, LAYERS, kb, vb, pinned=pinned)


def _page(host, layers=LAYERS):
    return layers * (host.k_page_bytes + host.v_page_bytes)


@pytest.mark.parametrize("elem", [1, 2, 4])
@pytest.mark.parametrize("pinned", [False, True])
@pytest.mark.parametrize("devices", [(0, 0, 0), (0, 0, 1), (0, 1, 0)])
@pytest.mark.parametrize("pages, held", [(1, 4), (4, 4), (5, 4), (8, 4), (9, 4), (10, 5), (5, 1), (3, 0)])
def test_every_group_lands_where_one_copy_put_it(pages, held, devices, pinned, elem):
    """`held` pages fit in the bound (0: not even one). Read back per layer from the host, then from the pools."""
    _cards(max(devices) + 1)
    k, v, host = _setup(pages, elem, devices, pinned)
    try:
        bound = max(1, held * _page(host) + (held > 0))
        want = [p.numpy().copy() for p in (*k, *v)]
        addresses = [p.data_ptr() for p in (*k, *v)]
        order = np.random.default_rng(1)
        for host_pages in (list(range(pages)), [int(x) for x in order.permutation(pages)]):
            for p in range(pages):
                host.page_view(p)[:] = 0
            source = [int(x) for x in order.permutation(pages)]
            target = [int(x) for x in order.permutation(pages)]
            M.offload_gathered(k, v, source, host, host_pages, bound=bound)
            for page, hp in zip(source, host_pages):
                got = host.page_view(hp).tobytes()
                assert got == b"".join(w[page].tobytes() for i in range(LAYERS) for w in (want[i], want[LAYERS + i]))
            M.restore_scattered(k, v, host, host_pages, target, bound=bound)
            now = [p.numpy().copy() for p in (*k, *v)]
            for was, got in zip(want, now):
                assert np.array_equal(got[target], was[source])
            want = now
        assert [p.data_ptr() for p in (*k, *v)] == addresses
    finally:
        host.close()


class _Tally(AllocatorInterceptor):
    """The device bytes asked for and not yet freed, and their highest."""

    def __init__(self):
        self.held, self.peak = {}, 0

    def malloc(self, direct, nbytes, dev_idx, pooled):
        ptr = direct(nbytes, dev_idx, pooled)
        if not self.unmeasured:                     # a cold key's sweep is not the copy's
            self.held[ptr] = nbytes
        self.peak = max(self.peak, sum(self.held.values()))
        return ptr

    def free(self, direct, ptr):
        self.held.pop(ptr, None)
        return direct(ptr)


def _peak(pages, way):
    """The most device bytes one copy of `pages` pages holds beside the pools, as asked of the allocator."""
    k, v, host = _setup(pages)
    ranks, tally = list(range(pages)), _Tally()
    DeviceAllocator.install_interceptor(tally)
    try:
        if way == "park":
            M.offload_gathered(k, v, ranks, host, ranks)
        else:
            M.restore_scattered(k, v, host, ranks, ranks)
    finally:
        DeviceAllocator.remove_interceptor(tally)
        host.close()
    return tally.peak


@pytest.mark.parametrize("way", ["park", "resume"])
def test_the_peak_is_the_same_for_ten_times_the_pages(monkeypatch, way):
    _cards(1)
    kb, vb = HEADS * TOKENS * DK * 2, HEADS * TOKENS * DV * 2
    bound = 40 * LAYERS * (kb + vb)
    monkeypatch.setattr(M, "KV_STAGE_BYTES", bound, raising=False)
    few, many = _peak(50, way), _peak(500, way)
    assert few == many, (few, many)
    assert M.kv_stage_bytes(LAYERS, kb, vb, 50) == M.kv_stage_bytes(LAYERS, kb, vb, 500) == bound
    assert bound <= few <= bound + 1024                      # beside it the page indices and the address tables


def test_the_size_is_said_without_a_card():
    size = lambda pages, bound: kv_stage_bytes(2, 30, 20, pages, bound)             # a page is 100 B
    assert [size(n, 450) for n in (0, 1, 4, 5, 5000)] == [0, 100, 400, 400, 400]
    assert size(7, 99) == 100                                # a page larger than the bound goes alone
    assert kv_stage_bytes(1, 1, 1, 10 ** 12) == M.KV_STAGE_BYTES
    for wrong in ((2, 30, 20, 1, 0), (0, 30, 20, 1), (2, 0, 20, 1), (2, 30, 0, 1), (2, 30, 20, -1)):
        with pytest.raises(ValueError):
            kv_stage_bytes(*wrong)


class _Fence:
    def __init__(self, seen):
        self.seen = seen

    def drain(self, owner):
        self.seen.append(("drain", owner))

    def record(self):
        self.seen.append(("record",))


class _Kernel:
    """The library's kernel, each launch noted (`fail_at`: that launch refused)."""

    def __init__(self, seen, fail_at=None):
        self.kernel, self.seen, self.fail_at, self.count = M._kv_page_rows_kernel, seen, fail_at, 0

    def __getitem__(self, grid):
        def go(*args, **kw):
            self.count += 1
            if self.count == self.fail_at:
                raise RuntimeError("the launch failed")
            self.seen.append(("launch", grid, args[2].data_ptr(), tuple(sorted(map(str, kw.items())))))
            return self.kernel[grid](*args, **kw)
        return go


def test_the_fence_is_entered_once_around_every_group(monkeypatch):
    _cards(1)
    k, v, host = _setup(9)
    seen, ranks = [], list(range(9))
    monkeypatch.setattr(M, "_kv_page_rows_kernel", _Kernel(seen))
    try:
        M.restore_scattered(k, v, host, ranks, ranks, fence=_Fence(seen), owner="me", bound=4 * _page(host))
    finally:
        host.close()
    assert seen[0] == ("drain", "me") and seen[-1] == ("record",)
    launches = seen[1:-1]
    assert [s[0] for s in launches] == ["launch"] * 10       # groups of 2, 2, 2, 2 and 1 pages, K and V
    assert [s[1][0] for s in launches] == [2] * 8 + [1] * 2
    assert len({s[3] for s in launches}) == 2                # K and V rows: the constants of a single group
    halves = [s[2] for s in launches[::2]]
    assert len(set(halves)) == 2 and halves[0::2] == [halves[0]] * 3 and halves[1::2] == [halves[1]] * 2


@pytest.mark.parametrize("held", [2, 3, 4, 5, 6, 7, 10])
@pytest.mark.parametrize("elem, page", [(2, (HEADS, TOKENS, DK, DV)), (1, (1, 3, 8, 4)), (2, (1, 1, 3, 2))])
def test_every_launch_has_the_signature_of_a_single_group(monkeypatch, held, elem, page):
    """A pointer aligned on 16 bytes and one that is not are two compiled kernels. Whatever the pages in a half, odd
    counts and pages of a few bytes included, the launches have the types, alignments and constants of one group."""
    _cards(1)
    from nbxtensor.backend.launcher import specialize_arg
    k, v, host = _setup(23, elem, page=page)
    ranks, real = list(range(23)), M._kv_page_rows_kernel

    class _Signed:
        def __getitem__(self, grid):
            def go(*args, **kw):
                signed.add((*map(specialize_arg, args), *sorted(map(str, kw.items()))))
                return real[grid](*args, **kw)
            return go
    monkeypatch.setattr(M, "_kv_page_rows_kernel", _Signed())
    signatures = []
    try:
        for pages in (23, held):
            signed = set()
            M.offload_gathered(k, v, ranks, host, ranks, bound=pages * _page(host))
            M.restore_scattered(k, v, host, ranks, ranks, bound=pages * _page(host))
            signatures.append(signed)
    finally:
        host.close()
    assert signatures[0] == signatures[1]
    assert len(signatures[0]) == 4                           # K and V, both ways


def test_pages_that_fit_go_in_one_group(monkeypatch):
    _cards(1)
    k, v, host = _setup(4)
    seen, ranks = [], list(range(4))
    monkeypatch.setattr(M, "_kv_page_rows_kernel", _Kernel(seen))
    try:
        M.offload_gathered(k, v, ranks, host, ranks, bound=4 * _page(host))
        M.restore_scattered(k, v, host, ranks, ranks, bound=4 * _page(host))
    finally:
        host.close()
    assert [s[1][0] for s in seen] == [4] * 4                # K and V, both ways


@pytest.mark.parametrize("way", ["park", "resume"])
def test_a_half_is_used_again_only_after_its_event(monkeypatch, way):
    """Every host copy of a half waits for the event recorded after that half's last kernels, and (parking) a half is
    gathered again only once the host has taken its bytes."""
    _cards(1)
    from nbxtensor.memory import streams
    k, v, host = _setup(9)
    seen, ranks, real = [], list(range(9)), M._stage_copy

    class _Event(streams.Event):
        __slots__ = ()

        def record(self, stream=None):
            seen.append(("record", id(self)))
            super().record(stream)

        def synchronize(self):
            seen.append(("wait", id(self)))
            super().synchronize()

    def copy(dst, src, nbytes, kind):
        if nbytes >= _page(host):                            # the pages, not their indices
            seen.append(("copy", src if way == "park" else dst))
        real(dst, src, nbytes, kind)
    monkeypatch.setattr(streams, "Event", _Event)
    monkeypatch.setattr(M, "_stage_copy", copy)
    monkeypatch.setattr(M, "_kv_page_rows_kernel", _Kernel(seen))
    try:
        if way == "park":
            M.offload_gathered(k, v, ranks, host, ranks, bound=4 * _page(host))
        else:
            M.restore_scattered(k, v, host, ranks, ranks, bound=4 * _page(host))
    finally:
        host.close()
    event_of, half, waited, full = {}, None, set(), set()
    copies = 0
    for step in seen:
        if step[0] == "launch":
            half = step[2]
            assert way == "resume" or half not in full, "gathered over bytes the host has not taken"
        elif step[0] == "record":
            event_of[half] = step[1]
            waited.discard(step[1])
            full.add(half)
        elif step[0] == "wait":
            waited.add(step[1])
        else:
            assert step[1] not in event_of or event_of[step[1]] in waited, "copied before its kernels were done"
            full.discard(step[1])
            copies += 1
    assert copies == 5 and len(event_of) == 2


@pytest.mark.parametrize("way", ["park", "resume"])
def test_a_failure_in_a_later_group_releases_the_pools(monkeypatch, way):
    _cards(1)
    k, v, host = _setup(9)
    ranks, held, waits = list(range(9)), [], []
    real = M._address_table

    class _Pin:
        def __init__(self, pin):
            self.pin = pin                                   # Metal's own, None elsewhere

        def __exit__(self, *a):
            if self.pin is not None:
                self.pin.__exit__(*a)
            held.remove(self)
            waits.append("released")

    def table(pools):
        out, pin = real(pools)
        held.append(_Pin(pin))
        return out, held[-1]
    sync = DeviceAllocator.device_synchronize
    monkeypatch.setattr(M, "_address_table", table)
    monkeypatch.setattr(M, "_kv_page_rows_kernel", _Kernel([], fail_at=6))
    monkeypatch.setattr(DeviceAllocator, "device_synchronize",
                        staticmethod(lambda d: (waits.append("sync"), sync(d))[1]))
    seen = []
    try:
        with pytest.raises(RuntimeError, match="the launch failed"):
            if way == "park":
                M.offload_gathered(k, v, ranks, host, ranks, bound=4 * _page(host))
            else:
                M.restore_scattered(k, v, host, ranks, ranks, fence=_Fence(seen), bound=4 * _page(host))
    finally:
        host.close()
    assert not held and waits[-3:] == ["sync", "released", "released"]
    assert ("record",) not in seen


def test_the_paged_cache_hands_the_bound_down(monkeypatch):
    """`PagedKVCache.tier_offload` and `tier_restore` give their `bound` to the gathered copies, None when not given."""
    from types import SimpleNamespace
    from nbxtensor.memory.paged_kv import PagedKVCache
    seen = []
    monkeypatch.setattr(M, "offload_gathered", lambda *a: seen.append(a))
    monkeypatch.setattr(M, "restore_scattered", lambda *a: seen.append(a))
    cache = SimpleNamespace(kv_quant="none", k_pools=["k"], v_pools=["v"], fence="fence", _page_bytes=len)
    for bound in ((), (77,)):
        PagedKVCache.tier_offload(cache, [1], "host", [2], *bound)
        PagedKVCache.tier_restore(cache, "host", [2], [1], *bound)
    assert seen == [x for b in (None, 77) for x in ((["k"], ["v"], [1], "host", [2], b),
                                                   (["k"], ["v"], "host", [2], [1], "fence", cache, b))]
