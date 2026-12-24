"""The KV host tier's raw pages and copies, for the Triton engine's paged cache (memory/paged_kv.py) - the mechanism
half of the tier whose bookkeeping is memory/kv_host_tier.py (reste_apres_064 point 10).

A host page holds one page index of EVERY layer's K and V, contiguous: [layer][K page bytes, V page bytes]. Its memory is
page-locked (the device's host allocation) when the engine asks for it - a discrete card, whose copies then run as DMA -
and ordinary pageable host memory otherwise: on unified memory the device's own host allocation is a GPU buffer counted
in the GPU working set, which is the scarce figure there (the engine decides from the machine's profile; this module
takes `pinned` as given). A page's K (or V) of one layer is `pool[page]`, a contiguous block of the layer's pool
`[pages, kv_heads, page_tokens, D]`: one copy per layer and per K/V. Offload waits for the device first (the pages may
still be written by queued kernels); restore writes into the pools in place (their addresses never move: replay plans
point at them), inside the cache's fence when it has one. Zero torch (R33)."""
from __future__ import annotations

import ctypes
from typing import Optional, Sequence

import numpy as np

from nbxtensor.memory.allocator import DeviceAllocator
from nbxtensor._impl.kernel_identity import kernel_identity
from nbxtensor.backend.runtime import gpu_backend as _gpu_backend

_H2D, _D2H = 1, 2


class HostPages:
    """Host pages of `num_layers` layers' K pages of `k_page_bytes` and V pages of `v_page_bytes`, allocated in SLICES
    of `slice_pages` as they are needed (`grow`), never beyond `max_pages`: the budget is a ceiling, what is held is what
    the tier parked (a whole budget locked at the first park was ~240 GB page-locked on the rack, ~0.6 s/GB: the reference GPU host's
    review 2026-11-09 21:19). A page lives in one slice; pages of one slice are contiguous (`contiguous`)."""

    def __init__(self, slice_pages: int, max_pages: int, num_layers: int, k_page_bytes: int, v_page_bytes: int,
                 pinned: bool):
        if slice_pages <= 0 or max_pages <= 0 or num_layers <= 0 or k_page_bytes <= 0 or v_page_bytes <= 0:
            raise ValueError(f"HostPages: slices of {slice_pages} of at most {max_pages} pages of {num_layers} layers "
                             f"x ({k_page_bytes} + {v_page_bytes}) B")
        self.slice_pages, self.max_pages, self.num_layers = int(slice_pages), int(max_pages), int(num_layers)
        self.k_page_bytes, self.v_page_bytes = int(k_page_bytes), int(v_page_bytes)
        self.page_bytes = self.num_layers * (self.k_page_bytes + self.v_page_bytes)
        self.pinned = bool(pinned)
        self._slices = []                                   # [(numpy uint8 buffer, pinned pointer or 0, pages)]

    @classmethod
    def fixed(cls, capacity: int, num_layers: int, k_page_bytes: int, v_page_bytes: int, pinned: bool) -> "HostPages":
        """`capacity` pages allocated at once, one slice."""
        host = cls(capacity, capacity, num_layers, k_page_bytes, v_page_bytes, pinned)
        host.grow()
        return host

    @property
    def capacity(self) -> int:
        """Pages allocated now."""
        return sum(n for _, _, n in self._slices)

    def nbytes(self) -> int:
        """Host bytes its slices hold now."""
        return self.capacity * self.page_bytes

    def grow(self) -> int:
        """One more slice (the last one cut at `max_pages`); returns the pages added, 0 at the ceiling."""
        n = min(self.slice_pages, self.max_pages - self.capacity)
        if n <= 0:
            return 0
        nb = n * self.page_bytes
        ptr = DeviceAllocator.malloc_host_pinned(nb) if self.pinned else 0
        buf = np.ctypeslib.as_array((ctypes.c_uint8 * nb).from_address(ptr)) if self.pinned else np.empty(nb, np.uint8)
        self._slices.append((buf, ptr, n))
        return n

    def shrink(self) -> int:
        """The last slice freed (the caller knows it holds no parked page); returns the pages removed."""
        if not self._slices:
            return 0
        _, ptr, n = self._slices.pop()
        if ptr:
            DeviceAllocator.free_host_pinned(ptr)
        return n

    def _locate(self, host_page: int):
        if not 0 <= host_page < self.capacity:
            raise IndexError(f"HostPages: host page {host_page} outside 0..{self.capacity - 1}")
        for i, (buf, _, n) in enumerate(self._slices):
            if host_page < n:
                return i, buf, host_page
            host_page -= n

    def contiguous(self, a: int, b: int) -> bool:
        """Host pages `a` and `b` live in one slice (their bytes are one block)."""
        return self._locate(a)[0] == self._locate(b)[0]

    def page_view(self, host_page: int) -> np.ndarray:
        _, buf, i = self._locate(host_page)
        return buf[i * self.page_bytes:(i + 1) * self.page_bytes]

    def address(self, host_page: int, layer: int, which: str) -> int:
        _, buf, i = self._locate(host_page)
        off = i * self.page_bytes + layer * (self.k_page_bytes + self.v_page_bytes)
        return buf.ctypes.data + off + (self.k_page_bytes if which == "v" else 0)

    def close(self) -> None:
        while self._slices:
            self.shrink()


def _page_bytes(pool) -> int:
    return (pool.numel() // int(pool.shape[0])) * pool.element_size()


def offload(k_pools: Sequence, v_pools: Sequence, pages: Sequence[int], host: HostPages,
            host_pages: Sequence[int]) -> None:
    """Copy each device page of `pages` (every layer's K and V) into the host page of the same rank in `host_pages`."""
    if len(pages) != len(host_pages):
        raise ValueError(f"kv_host_pages.offload: {len(pages)} device pages, {len(host_pages)} host pages")
    for i in range(host.num_layers):
        for which, pools, nb in (("k", k_pools, host.k_page_bytes), ("v", v_pools, host.v_page_bytes)):
            if _page_bytes(pools[i]) > nb:
                raise ValueError(f"kv_host_pages: layer {i}'s {which} page is {_page_bytes(pools[i])} B, the host "
                                 f"page holds {nb}")
    devices = {int(p._device_idx) for p in (*k_pools, *v_pools)}
    for d in devices:                                    # queued kernels may still write the pages
        DeviceAllocator.device_synchronize(d)
    for page, hp in zip(pages, host_pages):
        for i in range(host.num_layers):
            DeviceAllocator.set_device(k_pools[i]._device_idx)
            kb_i, vb_i = _page_bytes(k_pools[i]), _page_bytes(v_pools[i])
            DeviceAllocator.memcpy(host.address(hp, i, "k"), k_pools[i].data_ptr() + int(page) * kb_i, kb_i, _D2H)
            DeviceAllocator.memcpy(host.address(hp, i, "v"), v_pools[i].data_ptr() + int(page) * vb_i, vb_i, _D2H)


def restore(k_pools: Sequence, v_pools: Sequence, host: HostPages, host_pages: Sequence[int],
            pages: Sequence[int], fence=None, owner=None) -> None:
    """Copy each host page of `host_pages` back into the device page of the same rank in `pages`, in place; inside
    `fence` (drain before, record after) when the cache has one."""
    if len(pages) != len(host_pages):
        raise ValueError(f"kv_host_pages.restore: {len(host_pages)} host pages, {len(pages)} device pages")
    if fence is not None:
        fence.drain(owner)
    for hp, page in zip(host_pages, pages):
        for i in range(host.num_layers):
            DeviceAllocator.set_device(k_pools[i]._device_idx)
            kb_i, vb_i = _page_bytes(k_pools[i]), _page_bytes(v_pools[i])
            DeviceAllocator.memcpy(k_pools[i].data_ptr() + int(page) * kb_i, host.address(hp, i, "k"), kb_i, _H2D)
            DeviceAllocator.memcpy(v_pools[i].data_ptr() + int(page) * vb_i, host.address(hp, i, "v"), vb_i, _H2D)
    if fence is not None:
        fence.record()


# ---------------------------------------------------------------------------------------------------------------------
# Gathered copies: on a discrete card, one memcpy per page and per contiguous run of a device's layers, the pages first
# gathered on the device by one kernel per K and V. The per-layer copies above cost ~30-40 us of call each (V100 PCIe,
# 125 TinyLlama pages = 5 500 copies of 8 KB: 150-230 ms), one contiguous copy of the same 43 MB 7-21 ms (measured
# 2026-11-09, campaigns 2026_11_09_release_063/kv_host_timing). Which path a machine takes is the engine's choice from its
# profile (discrete or unified memory); both are bit-exact.

_NBX_BITS = {1: "int8", 2: "int16", 4: "int32"}

from nbxtensor.backend.launcher import install as _install_launcher

# every kernel[grid] of this module goes through the library's launcher (ops/wrappers.py does the same at import): left
# to Triton's default driver, the first launch of a fresh process met Triton's own Metal driver, which refuses an
# Tensor argument ('Arg 0: expected an MPS tensor', the reference Apple Silicon host 2026-11-09 21:20), and on CUDA upstream's torch-importing one.
# Kept at module top level; returns False cleanly when Triton is absent or broken.
_install_launcher()

try:
    import triton
    import triton.language as tl
except Exception:
    # PyTorch (--compiled) installs without triton (or with a broken/partial triton-windows install)
    # still import `HostPages` from this module; the gathered Triton kernel below is only used by
    # the Triton engine's paged KV cache.
    triton = None
    tl = None

if triton is not None:

    _BITS = {1: tl.int8, 2: tl.int16, 4: tl.int32}        # the element's bits, copied as an integer of its size

    @kernel_identity("kv_host_pages.page_rows")
    @triton.jit
    def _kv_page_rows_kernel(table_ptr, pages_ptr, stage_ptr, page_elems, row_len, stage_page_elems, layer_elems, base,
                             TO_STAGE: tl.constexpr, ELEM: tl.constexpr, BLOCK: tl.constexpr):
        """One program per (page rank, layer slot, row): the row's `row_len` elements of pool[page] (the layer's pool read
        through its address in `table`) copied, bits unchanged, to or from the staging buffer laid out as host pages
        [page rank][layer slot][K, V] (`base`: the K or V offset inside a layer slot)."""
        r = tl.program_id(0).to(tl.int64)
        s = tl.program_id(1).to(tl.int64)
        row = tl.program_id(2).to(tl.int64)
        page = tl.load(pages_ptr + r).to(tl.int64)
        pool = tl.cast(tl.load(table_ptr + s), tl.pointer_type(ELEM), bitcast=True)
        offs = tl.arange(0, BLOCK)
        m = offs < row_len
        pool_at = pool + page * page_elems + row * row_len + offs
        stage_at = stage_ptr + r * stage_page_elems + s * layer_elems + base + row * row_len + offs
        if TO_STAGE:
            tl.store(stage_at, tl.load(pool_at, mask=m), mask=m)
        else:
            tl.store(pool_at, tl.load(stage_at, mask=m), mask=m)
else:
    _BITS = {}
    _kv_page_rows_kernel = None


def _layer_runs(k_pools):
    """{device: [(first layer, last layer + 1), ...]}: each device's layers as contiguous runs (a pipeline split keeps
    a device's layers contiguous; any other placement still works, one run per layer)."""
    runs = {}
    for i, pool in enumerate(k_pools):
        d = int(pool._device_idx)
        cur = runs.setdefault(d, [])
        if cur and cur[-1][1] == i:
            cur[-1] = (cur[-1][0], i + 1)
        else:
            cur.append((i, i + 1))
    return runs


def _copies(host_pages, runs, num_layers, contiguous=lambda a, b: True):
    """The host copies, (first rank, end rank, first layer, end layer, layers before it in a rank's staging slice): one per rank
    and run; consecutive host pages merged into one copy when the card holds every layer (one run (0, num_layers))."""
    if runs == [(0, num_layers)]:
        r0 = 0
        for r in range(1, len(host_pages) + 1):
            if (r == len(host_pages) or host_pages[r] != host_pages[r - 1] + 1
                    or not contiguous(host_pages[r - 1], host_pages[r])):
                yield r0, r, 0, num_layers, 0
                r0 = r
        return
    for r in range(len(host_pages)):
        off = 0
        for a, b in runs:
            yield r, r + 1, a, b, off
            off += b - a


def _address_table(pools):
    """The device addresses a shader reads for `pools` (Metal: the pinned wraps' GPU addresses, under a pin the caller
    releases; elsewhere their data pointers), as an int64 table on the current device."""
    from nbxtensor.backend.runtime import gpu_backend
    from nbxtensor.tensor import Tensor
    if gpu_backend() != "metal":
        return Tensor.from_numpy(np.array([p.data_ptr() for p in pools], dtype=np.int64)), None
    from nbxtensor.backend.triton_ext_driver import pinned_addresses, pinned_gpu_address
    pin = pinned_addresses(*pools)
    pin.__enter__()
    try:
        return Tensor.from_numpy(np.array([pinned_gpu_address(p.data_ptr()) for p in pools], dtype=np.int64)), pin
    except BaseException:                                    # no caller holds the pin yet
        pin.__exit__(None, None, None)
        raise


#: The device bytes a gathered copy goes through unless its caller gives another bound. A library setting, chosen on
#: measure, 2026-12-24: 1.5 GiB of pages of 1.75 and 7 MiB parked and resumed, 7 rounds, median time over that of one
#: buffer for the whole transfer. V100 16 GB, pinned host pages, two series: 128 MiB 1.005 to 1.017, then 1.015 to 1.044
#: (7.4 ms at most) with the host processor overloaded; 64 MiB 1.021 to 1.037, then 1.043 to 1.073; 256 MiB 1.000 to
#: 1.011, then 0.998 to 1.032, for twice the memory. Apple M4 Pro: 128 MiB 0.86 to 0.91, 64 MiB 0.91 to 0.97. The loss
#: of up to 4.4 % is accepted: a prefix resumes in a bounded buffer, not in a second copy of itself on the card.
KV_STAGE_BYTES = 128 << 20


def kv_stage_bytes(layers: int, k_page_bytes: int, v_page_bytes: int, pages: int, bound: Optional[int] = None) -> int:
    """The bytes of the staging buffer one card allocates to gather or scatter `pages` pages of its `layers` layers
    (`offload_gathered`, `restore_scattered`), nothing allocated: the whole pages that fit in `bound` (None:
    `KV_STAGE_BYTES`), at least one page and at most `pages`. The same for any number of pages past one buffer."""
    bound = KV_STAGE_BYTES if bound is None else int(bound)
    if bound <= 0:
        raise ValueError(f"kv_host_pages.kv_stage_bytes: a bound of {bound} B holds nothing")
    if layers <= 0 or k_page_bytes <= 0 or v_page_bytes <= 0 or pages < 0:
        raise ValueError(f"kv_host_pages.kv_stage_bytes: {pages} pages of {layers} layers x ({k_page_bytes} + "
                         f"{v_page_bytes}) B")
    page = int(layers) * (int(k_page_bytes) + int(v_page_bytes))
    return min(int(pages), max(1, bound // page)) * page


def _stage_copy(dst: int, src: int, nbytes: int, kind: int) -> None:
    """One copy between the host and a staging buffer whose own kernels are done. Metal's `memcpy` first waits for every
    queue, the other half's kernels included; its device bytes are host bytes, so they are moved without that wait."""
    if _gpu_backend() == "metal":
        ctypes.memmove(dst, src, nbytes)
    else:
        DeviceAllocator.memcpy(dst, src, nbytes, kind)


def _gathered(k_pools, v_pools, host: HostPages, pages, host_pages, to_host: bool, fence=None, owner=None,
              bound: Optional[int] = None) -> None:
    """The pages copied group by group through one staging buffer per card (`kv_stage_bytes`). Past one buffer it works
    as two halves in turn (as one when a half would not start on 16 bytes): the device gathers (or scatters) one while
    the host copies the other, and a half is written again only once the event recorded after its kernels is reached
    and its host copy is done."""
    if triton is None or _kv_page_rows_kernel is None:
        raise ModuleNotFoundError("No module named 'triton'", name="triton")
    from nbxtensor.backend.runtime import set_device as launch_on     # Triton's driver on the tensor's device
    from nbxtensor.dtype.nbx_dtype import DType
    from nbxtensor.memory.streams import Event
    import nbxtensor.tensor as _nt
    if len(pages) != len(host_pages):
        raise ValueError(f"kv_host_pages: {len(pages)} device pages, {len(host_pages)} host pages")
    elem = k_pools[0].element_size()
    if elem not in _BITS or any(p.element_size() != elem for p in (*k_pools, *v_pools)):
        raise ValueError(f"kv_host_pages: pools of element sizes {sorted({p.element_size() for p in (*k_pools, *v_pools)})}"
                         f" - one size of 1, 2 or 4 bytes is copied as its bits")
    for i in range(host.num_layers):
        for which, pools, nb in (("k", k_pools, host.k_page_bytes), ("v", v_pools, host.v_page_bytes)):
            if _page_bytes(pools[i]) != nb or not pools[i].is_contiguous():
                raise ValueError(f"kv_host_pages: layer {i}'s {which} pool ({_page_bytes(pools[i])} B a page, "
                                 f"contiguous {pools[i].is_contiguous()}) is not the host page's {nb} B contiguous page")
    kb, vb = host.k_page_bytes, host.v_page_bytes
    pages, host_pages = [int(p) for p in pages], list(host_pages)
    card_runs = _layer_runs(k_pools)
    sizes = {dev: kv_stage_bytes(sum(b - a for a, b in runs), kb, vb, len(pages), bound)
             for dev, runs in card_runs.items()}
    if not pages:
        return
    if not to_host and fence is not None:
        fence.drain(owner)
    for dev, runs in card_runs.items():
        DeviceAllocator.set_device(dev)
        layers = [i for a, b in runs for i in range(a, b)]
        seg = len(layers) * (kb + vb)                        # this card's slice of one host page
        fit = sizes[dev] // seg                              # the pages the buffer holds
        # a pointer aligned on 16 bytes and one that is not are two compiled kernels: both halves start aligned, the
        # pages' (else the buffer stays whole) and their indices' (a row of an even count)
        halves = 2 if len(pages) > fit > 1 and fit // 2 * seg % 16 == 0 else 1
        group = fit // halves
        done = [Event() for _ in range(halves)]              # reached once the half's last kernels are
        if to_host:
            DeviceAllocator.device_synchronize(dev)          # queued kernels may still write the pages
        stage = _nt.empty((sizes[dev] // elem,), dtype=getattr(DType, _NBX_BITS[elem]),
                         device=f"{_gpu_backend()}:{dev}")
        ids = _nt.empty((halves, group + group % 2), dtype=DType.int64, device=stage.device)
        sides, pins = [], []                                 # (address table, page bytes, base, rows, row length)

        def launch(h, g):
            """The kernels of the group from rank `g`, to or from half `h`."""
            group_ids = np.asarray(pages[g:g + group], dtype=np.int64)
            _stage_copy(ids[h].data_ptr(), group_ids.ctypes.data, group_ids.nbytes, _H2D)
            for table, nb, base, rows, row_len in sides:
                launch_on(stage)                             # the launch contract (backend/runtime.set_device)
                _kv_page_rows_kernel[(len(group_ids), len(layers), rows)](
                    table, ids[h], stage[h * group * seg // elem:], nb // elem, row_len, seg // elem,
                    (kb + vb) // elem, base // elem, TO_STAGE=to_host, ELEM=_BITS[elem],
                    BLOCK=triton.next_power_of_2(row_len))
            done[h].record()

        def host_copies(h, g):
            """The host's side of the group from rank `g`, in half `h`, once the half's kernels are done."""
            done[h].synchronize()
            held = host_pages[g:g + group]
            for r0, r1, a, b, off in _copies(held, runs, host.num_layers, host.contiguous):
                # host pages r0..r1-1 are consecutive and this card holds every layer: the staging IS their layout
                nbytes = (r1 - r0 - 1) * seg + (b - a) * (kb + vb)
                h_addr = host.address(held[r0], a, "k")
                d_addr = stage.data_ptr() + (h * group + r0) * seg + off * (kb + vb)
                if to_host:
                    _stage_copy(h_addr, d_addr, nbytes, _D2H)
                else:
                    _stage_copy(d_addr, h_addr, nbytes, _H2D)

        try:
            for pools, nb, base in ((k_pools, kb, 0), (v_pools, vb, kb)):
                table, pin = _address_table([pools[i] for i in layers])
                pins.append(pin)
                shape = pools[layers[0]].shape
                sides.append((table, nb, base, int(np.prod(shape[1:-1])), int(shape[-1])))
            starts = range(0, len(pages), group)
            if to_host:
                for i, g in enumerate(starts):
                    launch(i % halves, g)
                    if i + 1 >= halves:                      # the oldest group in the buffer leaves it
                        host_copies((i + 1) % halves, starts[i + 1 - halves])
                if halves == 2:
                    host_copies(i % halves, g)
            else:
                for i, g in enumerate(starts):
                    host_copies(i % halves, g)
                    launch(i % halves, g)
        finally:
            try:
                DeviceAllocator.device_synchronize(dev)      # the kernels read the buffer, the tables and the pools
            finally:
                for pin in pins:
                    if pin is not None:
                        pin.__exit__(None, None, None)
                for event in done:
                    event.close()
    if not to_host and fence is not None:
        fence.record()


def offload_gathered(k_pools: Sequence, v_pools: Sequence, pages: Sequence[int], host: HostPages,
                     host_pages: Sequence[int], bound: Optional[int] = None) -> None:
    """`offload`, the pages gathered on the device first (one kernel per K and V) and copied to the host once per page
    and per contiguous run of a device's layers, through a staging buffer of `kv_stage_bytes`
    (`bound`: its largest size)."""
    _gathered(k_pools, v_pools, host, pages, host_pages, to_host=True, bound=bound)


def restore_scattered(k_pools: Sequence, v_pools: Sequence, host: HostPages, host_pages: Sequence[int],
                      pages: Sequence[int], fence=None, owner=None, bound: Optional[int] = None) -> None:
    """`restore`, the host pages copied to the device once per page and per run of a device's layers, then scattered
    into the pools in place (one kernel per K and V), inside `fence` when the cache has one, through a staging buffer of
    `kv_stage_bytes` (`bound`: its largest size)."""
    _gathered(k_pools, v_pools, host, pages, host_pages, to_host=False, fence=fence, owner=owner, bound=bound)


__all__ = [
    "HostPages",
    "KV_STAGE_BYTES",
    "kv_stage_bytes",
    "offload",
    "restore",
    "offload_gathered",
    "restore_scattered",
]
