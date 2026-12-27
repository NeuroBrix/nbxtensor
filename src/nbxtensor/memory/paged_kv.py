"""The paged KV cache on the device (the engine's state engine step 2, docs/design/state-engine.md §4.3.1).

The decoder's K / V live in fixed-size pages of one pool per layer, granted as each sequence grows, never at max_len:
per layer a K pool and a V pool `[num_pages, kv_heads, page_tokens, D]` (Tensor), one PagePool for the cache and one
PageTable per sequence (memory/pages.py, read by the engine's compiled cache too). The kernels are
kernels/ops/paged_decode_attn.py.

What a recorded replay needs is kept: every buffer a kernel reads has a fixed address for the cache's lifetime, and a
decode step takes no host input - its append reads the write position from the layer's DEVICE length and the page from
the block table, and a second launch advances the length (the B3 contract of the contiguous cache). The host keeps the
lengths as the control-flow authority (split sizing, page growth). A request reserves its pages at prefill for the prompt
and its decode budget; a sequence that outgrows them is granted more and the block table is rewritten in place.

Each layer's pools and length live on the card that runs the layer (the device of the K it first appends - a plan that
spreads the decoder over several cards, pipeline_parallel, runs its layers there), and every such card holds its own copy
of the block table, all rewritten together. One device for the whole cache made a layer on another card read pages on
the first one: Ming-Lite-Omni-1.5 triton on four V100-16GB, an illegal memory access at its first decode (2026-10-27).

Zero torch (R33): Tensor and Triton only.
"""
from __future__ import annotations

import nbxtensor.tensor as _nt
from typing import Dict, List, Optional, Tuple

import numpy as np

from nbxtensor.memory.pages import PagePool, PageTable, block_table as _block_table, key_window
from nbxtensor.tensor import Tensor
from nbxtensor.dtype.convert import bf16_bits_to_f32, f32_to_bf16_bits
from nbxtensor.dtype.nbx_dtype import DType
from nbxtensor.memory.allocator import DeviceAllocator
from nbxtensor.memory.deferred_frees import sync_devices_of
from nbxtensor.backend.runtime import gpu_backend as _gpu_backend


class KeyRotation:
    """The rotary position encoding a model gave its keys, as `PagedKVCache.evict` needs it to move them.

    `inv_freq`: the model's own frequencies, in radians a position, one per pair of values (scaled ones as the model
    scaled them; the library has no default). `layout`: "halves" (pair i is the values i and n + i, n frequencies) or
    "interleaved" (2i and 2i + 1). `leading`: the frequencies cover only the first 2 n values of a key and the others
    carry no position (a partial rotary); without it a head dimension other than 2 n is refused."""

    LAYOUTS = ("halves", "interleaved")

    def __init__(self, inv_freq, layout: str, leading: bool = False):
        self.inv_freq = np.array(inv_freq, dtype=np.float64)
        if self.inv_freq.ndim != 1 or not self.inv_freq.size or not np.isfinite(self.inv_freq).all():
            raise ValueError(f"KeyRotation: inv_freq must be one row of finite frequencies, got shape "
                             f"{self.inv_freq.shape}")
        if layout not in self.LAYOUTS:
            raise ValueError(f"KeyRotation: layout {layout!r} is none of {self.LAYOUTS}")
        self.layout, self.leading = layout, bool(leading)

    def check(self, head_dim: int, where: str) -> None:
        """Refuse a head dimension these frequencies do not describe."""
        turned = 2 * self.inv_freq.size
        if turned > head_dim or (turned < head_dim and not self.leading):
            raise ValueError(f"ZERO FALLBACK: {where}: {self.inv_freq.size} frequencies turn {turned} values and the "
                             f"keys have {head_dim} (a rotary over the first values only is `leading`)")

    def angles(self, shift: int) -> Tuple[np.ndarray, np.ndarray]:
        """(cos, sin) in float32 of `shift` positions, one per frequency."""
        a = int(shift) * self.inv_freq
        return np.cos(a).astype(np.float32), np.sin(a).astype(np.float32)

    def turn(self, keys: np.ndarray, shift: int) -> np.ndarray:
        """Host keys `[..., D]` turned by `shift` positions, in float32: a new array."""
        n = self.inv_freq.size
        cos, sin = self.angles(shift)
        out = np.array(keys, dtype=np.float32)
        x_at, y_at = ((slice(0, 2 * n, 2), slice(1, 2 * n, 2)) if self.layout == "interleaved"
                      else (slice(0, n), slice(n, 2 * n)))
        x, y = out[..., x_at].copy(), out[..., y_at].copy()
        out[..., x_at], out[..., y_at] = x * cos - y * sin, y * cos + x * sin
        return out


def _rounded(x: np.ndarray, dtype) -> np.ndarray:
    """Float32 values at the precision of `dtype`, still float32: what a card's pool of that dtype would hold."""
    if dtype == DType.float16:
        return x.astype(np.float16).astype(np.float32)
    return bf16_bits_to_f32(f32_to_bf16_bits(x)) if dtype == DType.bfloat16 else x


class PagedKVCache:
    """Per-layer paged K / V for a batch of decoding sequences. `fence` (optional, `record()` / `drain(...)`): taken
    around the host's in-place rewrites of the fixed device buffers on a device whose queue may still read them
    (§4.3.1); None on CUDA, where the host write is stream-ordered after the kernels already launched."""

    paged = True

    def __init__(self, num_layers: int, num_kv_heads: int, k_head_dim: int, v_head_dim: int, max_cache_len: int,
                 dtype: DType, page_tokens: int, async_release: bool, window_ceiling: int = 0,
                 decode_budget: int = 0, initial_cache_len: int = 0, fence=None, card_pages: int = 0, host_spill=None,
                 kv_quant: str = "none", max_decode_rows: int = 0):
        """Initialize paged KV cache storage, optional host spill, and KV quantization mode. `max_decode_rows`: the
        most new positions one `decode_rows` step may bring (0: the library's `PAGED_DECODE_MAX_ROWS`)."""
        from nbxtensor._impl.ops.paged_decode_attn import PAGED_DECODE_MAX_ROWS
        self.max_decode_rows = int(max_decode_rows or PAGED_DECODE_MAX_ROWS)
        if page_tokens <= 0 or max_cache_len <= 0:
            raise ValueError(f"PagedKVCache: page_tokens {page_tokens}, max_cache_len {max_cache_len}")
        self.num_layers = int(num_layers)
        self.num_kv_heads = int(num_kv_heads)
        self.k_head_dim = int(k_head_dim)
        self.v_head_dim = int(v_head_dim)
        self.max_cache_len = int(max_cache_len)
        self.dtype = dtype
        self.page_tokens = int(page_tokens)
        self.window_ceiling = int(window_ceiling or 0)
        self.decode_budget = int(decode_budget or 0)
        self.initial_cache_len = int(initial_cache_len or 0)
        self.fence = fence
        # the mid-decode spill (memory/host_spill.py): at most `card_pages` pages per sequence on the card (0: no bound
        # but the pools'), the oldest whole pages moved to `host_spill` past it; `spilled` positions live there, the
        # card's tables and device lengths count from it
        self.card_pages = int(card_pages or 0)
        self.host_spill = host_spill
        self.spilled = 0
        self.async_release = bool(async_release)   # the vendor file's memory.async_release, never assumed
        self.batch = 0
        self.layer_device: List[Optional[int]] = [None] * self.num_layers   # the card each layer runs on
        self.block_tables: Dict[int, Tensor] = {}                         # device -> int32 [B, pages_per_seq]
        self._table_host: Optional[np.ndarray] = None                       # the table every copy holds
        self.pool: Optional[PagePool] = None
        self.tables: List[PageTable] = []
        from nbxtensor._impl.ops.paged_kv_quant import validate_kv_quant_mode
        self.kv_quant = validate_kv_quant_mode(kv_quant, self.k_head_dim, self.v_head_dim)
        self.k_pools: List[Optional[Tensor]] = [None] * self.num_layers
        self._layer_k_dims: List[int] = [self.k_head_dim] * self.num_layers
        self._layer_v_dims: List[int] = [self.v_head_dim] * self.num_layers
        self.v_pools: List[Optional[Tensor]] = [None] * self.num_layers
        self.k_scales: List[Optional[Tensor]] = [None] * self.num_layers
        self.v_scales: List[Optional[Tensor]] = [None] * self.num_layers
        self.k_zps: List[Optional[Tensor]] = [None] * self.num_layers
        self.v_zps: List[Optional[Tensor]] = [None] * self.num_layers
        self.lens: List[Optional[Tensor]] = [None] * self.num_layers   # device int32 [B] per layer
        self.length = 0                                                     # host authority: positions held
        self._published_pages = -1
        self.capacity = 0                                                   # positions per sequence the pools hold
        self._uid = next(PagedKVCache._uids)
        self.generation = 0                                                 # moves when the pools are reallocated
        self.regrowths = 0
        self.holder = None      # the serving session whose positions the cache holds (memory.kv_session), or None
        # called (uid, the generation that ended) when the pools are reallocated: their addresses moved, and whatever a
        # caller recorded against them (an engine's replay plans) is retired there; None: nothing is recorded
        self.on_reallocate = None

    # -- allocation ---------------------------------------------------------------------------------------------------
    import itertools as _itertools
    _uids = _itertools.count(1)

    @property
    def uid(self) -> int:
        """This cache's identity among the caches of the process: unique per instance, fixed for its life. It is the id
        `on_reallocate` is called with and the one inside `replay_key`, so a caller that records anything against the
        cache (an engine's replay plans) names it by this and never by a private attribute."""
        return self._uid

    @property
    def pages_per_sequence(self) -> int:
        return -(-self.capacity // self.page_tokens)

    def _ensure(self, layer_idx: int, k, v=None) -> None:
        """The page pool, at the first prefill: `batch` sequences of `capacity` positions - the plan's initial size
        (serve plans) or its cache - granted page by page as sequences grow; a request needing more grows them
        (`_grow`). Then the layer's own buffers on its card (`_ensure_layer`)."""
        batch = int(k.shape[0])
        if self.pool is not None:
            if batch == self.batch:
                self._ensure_layer(layer_idx, k, v)
                return
            if self.length != 0:
                raise RuntimeError(f"ZERO FALLBACK: the paged KV cache holds {self.batch} sequences mid-request "
                                   f"({self.length} positions), and a step brought {batch}")
            # A new request of another batch (a serving process: requests of any batch): the cache holds
            # no position, so it re-pages for the new batch - pools, tables, lengths and block table rebuilt exactly as
            # at a first prefill. Addresses move: the generation moves once and every replay plan recorded under the
            # previous one is retired, as `_grow` does (maintainer 2026-10-21 12:15: never refuse what can run).
            self._repage()
        self.batch = batch
        self.capacity = self.initial_cache_len or self.max_cache_len
        num_pages = batch * self.pages_per_sequence
        self.pool = PagePool(num_pages, self.page_tokens, async_release=self.async_release)
        self.tables = [PageTable(self.pool) for _ in range(batch)]
        self._table_host = np.full((batch, self.pages_per_sequence), -1, dtype=np.int32)
        self._ensure_layer(layer_idx, k, v)

    def _ensure_layer(self, layer_idx: int, k, v=None) -> None:
        """Layer `layer_idx`'s pools and length on the card of `k` - its card for the cache's lifetime - and that
        card's copy of the block table. A layer whose K arrives on another card than its pages is refused by name."""
        dev = int(k._device_idx)
        have = self.layer_device[layer_idx]
        if have is not None:
            if have != dev:
                raise RuntimeError(f"ZERO FALLBACK: the paged KV cache holds layer {layer_idx}'s pages on cuda:{have} "
                                   f"and its K arrives on cuda:{dev}")
            return
        DeviceAllocator.set_device(dev)
        self.layer_device[layer_idx] = dev
        kd = int(k.shape[-1]) if getattr(k, 'ndim', 0) in (3, 4) else self.k_head_dim
        vd = int(v.shape[-1]) if (v is not None and getattr(v, 'ndim', 0) in (3, 4)) else (
            kd if self.k_head_dim == self.v_head_dim else self.v_head_dim)
        if kd > self.k_head_dim or vd > self.v_head_dim:
            raise RuntimeError(f'ZERO FALLBACK: layer {layer_idx} head dims ({kd}, {vd}) exceed planned KV cache ({self.k_head_dim}, {self.v_head_dim})')
        self._layer_k_dims[layer_idx] = kd
        self._layer_v_dims[layer_idx] = vd
        kp, vp, ks, vs, kz, vz = self._new_pools(self.pool.num_pages, dev, k_head_dim=kd, v_head_dim=vd)
        self.k_pools[layer_idx], self.v_pools[layer_idx] = kp, vp
        self.k_scales[layer_idx], self.v_scales[layer_idx] = ks, vs
        self.k_zps[layer_idx], self.v_zps[layer_idx] = kz, vz
        self.lens[layer_idx] = Tensor.from_numpy(np.full((self.batch,), self.length, dtype=np.int32))
        if dev not in self.block_tables:
            self.block_tables[dev] = Tensor.from_numpy(self._table_host)

    def _buffers(self) -> List[Tensor]:
        """Every device buffer the cache holds: each layer's keys, values, scales, zero points and length, then each
        card's block table."""
        per_layer = (self.k_pools, self.v_pools, self.k_scales, self.v_scales, self.k_zps, self.v_zps, self.lens)
        return [t for kind in per_layer for t in kind if t is not None] + list(self.block_tables.values())

    def _repage(self) -> None:
        """Drop every device buffer (the cache is empty) once no launched kernel can still read one, so `_ensure`
        allocates them anew: for another batch, or for the request after a `release`."""
        buffers = self._buffers()
        if buffers:
            sync_devices_of(buffers)
        del buffers
        if self.fence is not None:
            self.fence.drain(self)
        for tbl in self.tables:
            tbl.free()
        self.pool, self.tables = None, []
        self.k_pools = [None] * self.num_layers
        self.v_pools = [None] * self.num_layers
        self.k_scales = [None] * self.num_layers
        self.v_scales = [None] * self.num_layers
        self.k_zps = [None] * self.num_layers
        self.v_zps = [None] * self.num_layers
        self.lens = [None] * self.num_layers
        self.layer_device = [None] * self.num_layers
        self.block_tables, self._table_host = {}, None
        self._published_pages = -1
        old_gen, uid = self.generation, self._uid
        self.generation += 1
        if self.on_reallocate is not None:
            self.on_reallocate(uid, old_gen)

    def _new_pools(self, num_pages: int, device: int, k_head_dim: Optional[int] = None, v_head_dim: Optional[int] = None):
        """Allocate K/V device pools and optional quantization scale and zero-point tensors."""
        dev = f"{_gpu_backend()}:{device}"
        eff_k = int(k_head_dim) if k_head_dim is not None else self.k_head_dim
        eff_v = int(v_head_dim) if v_head_dim is not None else self.v_head_dim
        if self.kv_quant == "none":
            return (_nt.zeros((num_pages, self.num_kv_heads, self.page_tokens, eff_k), dtype=self.dtype, device=dev),
                    _nt.zeros((num_pages, self.num_kv_heads, self.page_tokens, eff_v), dtype=self.dtype, device=dev),
                    None, None, None, None)
        is_int4 = self.kv_quant == "int4_asymmetric"
        p_dt = DType.uint8 if is_int4 or self.kv_quant == "fp8" else DType.int8       # fp8: e4m3fn codes, a byte a value
        kd = eff_k // 2 if is_int4 else eff_k
        vd = eff_v // 2 if is_int4 else eff_v
        kp = _nt.zeros((num_pages, self.num_kv_heads, self.page_tokens, kd), dtype=p_dt, device=dev)
        vp = _nt.zeros((num_pages, self.num_kv_heads, self.page_tokens, vd), dtype=p_dt, device=dev)
        ks = _nt.zeros((num_pages, self.num_kv_heads, self.page_tokens), dtype=DType.float32, device=dev)
        vs = _nt.zeros((num_pages, self.num_kv_heads, self.page_tokens), dtype=DType.float32, device=dev)
        kz = _nt.zeros((num_pages, self.num_kv_heads, self.page_tokens), dtype=DType.float32, device=dev) if is_int4 else None
        vz = _nt.zeros((num_pages, self.num_kv_heads, self.page_tokens), dtype=DType.float32, device=dev) if is_int4 else None
        return kp, vp, ks, vs, kz, vz

    def _grow(self, positions: int) -> None:
        """Every sequence may hold `positions`: the pools reallocated at that size with the pages held copied in place
        (page ids unchanged), the block table widened. Addresses change, so the generation moves once and every
        replay plan recorded under the previous one is retired (their tuples bake the old addresses)."""
        old_pages = self.pool.num_pages
        self.capacity = int(positions)
        new_pages = self.batch * self.pages_per_sequence
        self.pool.grow(new_pages - old_pages)
        for i in range(self.num_layers):
            dev = self.layer_device[i]
            if dev is None:
                continue                    # its buffers are made at its first prefill, at the grown size
            DeviceAllocator.set_device(dev)
            kp, vp, ks, vs, kz, vz = self._new_pools(new_pages, dev, k_head_dim=self._layer_k_dims[i], v_head_dim=self._layer_v_dims[i])
            for dst, src in ((kp, self.k_pools[i]), (vp, self.v_pools[i]),
                             (ks, self.k_scales[i]), (vs, self.v_scales[i]),
                             (kz, self.k_zps[i]), (vz, self.v_zps[i])):
                if dst is not None and src is not None:
                    DeviceAllocator.memcpy(dst.data_ptr(), src.data_ptr(), src.numel() * src.element_size(), 3)
            self.k_pools[i], self.v_pools[i] = kp, vp
            self.k_scales[i], self.v_scales[i] = ks, vs
            self.k_zps[i], self.v_zps[i] = kz, vz
        self._table_host = np.full((self.batch, self.pages_per_sequence), -1, dtype=np.int32)
        for dev in list(self.block_tables):
            DeviceAllocator.set_device(dev)
            self.block_tables[dev] = Tensor.from_numpy(self._table_host)
        self._published_pages = -1
        old_gen, uid = self.generation, self._uid
        self.generation += 1
        self.regrowths += 1
        if self.on_reallocate is not None:
            self.on_reallocate(uid, old_gen)

    def _write_in_place(self, dst: Tensor, host: np.ndarray) -> None:
        """Rewrite a fixed device buffer's contents (its address never changes: replay tuples point at it)."""
        if self.fence is not None:
            self.fence.drain(self)
        DeviceAllocator.set_device(dst._device_idx)
        src = Tensor.from_numpy(np.ascontiguousarray(host))
        DeviceAllocator.memcpy(dst.data_ptr(), src.data_ptr(), host.nbytes, 3)
        if self.fence is not None:
            self.fence.record()

    def _reserve(self, length: int) -> None:
        """Every sequence holds `length` positions' pages, the pools grown first when they cannot; the block table
        republished when a page was granted. Past `card_pages`, the oldest pages spill to the host first."""
        card = int(length) - self.spilled
        if self.card_pages and -(-card // self.page_tokens) > self.card_pages:
            # only whole pages already written move (a reservation also covers positions not yet appended); the
            # reservation is capped at the card's pages and each step checks its own positions fit (_fits)
            written = (self.length - self.spilled) // self.page_tokens
            movable = min(-(-card // self.page_tokens) - self.card_pages, written)
            if movable:
                self._spill(movable)
            card = min(int(length) - self.spilled, self.card_pages * self.page_tokens)
        if card > self.capacity:
            if -(-card // self.page_tokens) > self.pages_per_sequence:
                self._grow(card)
            else:                            # more positions in the pages it has (a spilled card's cap): no new page
                self.capacity = card
        for t in self.tables:
            t.reserve(card)
        if len(self.tables[0].pages) != self._published_pages:
            rows, width = _block_table(self.tables)
            table = np.full((self.batch, self.pages_per_sequence), -1, dtype=np.int32)
            table[:, :width] = np.asarray(rows, dtype=np.int32).reshape(self.batch, width)
            self._table_host = table
            for bt in self.block_tables.values():       # every card's copy, together
                self._write_in_place(bt, table)
            self._published_pages = len(self.tables[0].pages)

    def _spill(self, pages: int) -> None:
        """Move each sequence's `pages` oldest pages to the host spill (every layer, converted once there); their ids
        are reused for the newest positions (the pools never reallocate: replay addresses stay), the card's positions
        and device lengths shift by the spilled count."""
        if self.host_spill is None:
            raise RuntimeError(f"ZERO FALLBACK: the sequence needs more than the card's {self.card_pages} pages of "
                               f"{self.page_tokens} positions and this cache has no host spill - past the cache's reach")
        if self.batch != 1:
            raise RuntimeError(f"ZERO FALLBACK: the mid-decode spill holds one sequence; this batch has {self.batch}")
        if self.fence is not None:
            self.fence.drain(self)
        table = self.tables[0]
        moved = table.pages[:pages]
        for i in range(self.num_layers):        # every layer's widths before the first page: the reach is the real one
            if self.k_pools[i] is not None:
                self.host_spill.fit(i, self._layer_k_dims[i], self._layer_v_dims[i])
        for i in range(self.num_layers):
            if self.k_pools[i] is None:
                continue
            DeviceAllocator.set_device(self.layer_device[i])
            k = np.stack([self.k_pools[i].select(0, p).numpy() for p in moved])
            v = np.stack([self.v_pools[i].select(0, p).numpy() for p in moved])
            if self.kv_quant != "none":
                from nbxtensor._impl.ops.paged_kv_quant import dequantize_pages_numpy
                ks_np = np.stack([self.k_scales[i].select(0, p).numpy() for p in moved])
                vs_np = np.stack([self.v_scales[i].select(0, p).numpy() for p in moved])
                kz_np = np.stack([self.k_zps[i].select(0, p).numpy() for p in moved]) if self.k_zps[i] is not None else None
                vz_np = np.stack([self.v_zps[i].select(0, p).numpy() for p in moved]) if self.v_zps[i] is not None else None
                k = dequantize_pages_numpy(k, ks_np, kz_np, self.kv_quant, self.dtype)
                v = dequantize_pages_numpy(v, vs_np, vz_np, self.kv_quant, self.dtype)
            elif self.dtype == DType.bfloat16:          # numpy has no such dtype: the bits, widened
                k, v = (bf16_bits_to_f32(x) for x in (k, v))
            self.host_spill.append(i, k, v)
        n = pages * self.page_tokens
        table.pages = table.pages[pages:] + moved
        table.length = max(table.length - n, 0)
        self.spilled += n
        self._published_pages = -1                       # same page count, new order: republish
        self._write_lens(self.length)

    def _fits(self, end: int) -> None:
        """Positions up to `end` (exclusive) can be written: on the card after any spill."""
        if self.card_pages and end - self.spilled > self.card_pages * self.page_tokens:
            raise RuntimeError(f"ZERO FALLBACK: writing up to position {end} with {self.spilled} spilled and the card's "
                               f"{self.card_pages} pages of {self.page_tokens} - a prefill chunk larger than the card's "
                               f"pages (past the card's reach in one chunk: the plan's chunk must fit them)")

    def capacity_for(self, prompt_end: int) -> int:
        """Positions per sequence the pools hold once a request whose prompt ends at `prompt_end` is prefilled: the
        current capacity (first: the plan's initial size, else its cache) or the request's need when larger."""
        base = self.capacity or self.initial_cache_len or self.max_cache_len
        return max(base, self._request_length(prompt_end))

    def _request_length(self, prompt_end: int) -> int:
        """Positions a request reserves at its prefill - the contiguous cache's prompt-aware rule (S1
        TINYLLAMA-KVCAP, 2026-09-01): the prompt and its decode budget, at least the plan's size; bounded by the
        model's window, and a prompt reaching the window is the model's own limit, refused by name."""
        if self.window_ceiling and prompt_end >= self.window_ceiling:
            raise RuntimeError(f"Prompt length {prompt_end} reaches the model's context window "
                               f"({self.window_ceiling} positions) - this is the model's own limit, not an engine budget.")
        need = prompt_end + self.decode_budget if self.decode_budget else prompt_end + 1
        if self.window_ceiling:
            need = min(need, self.window_ceiling)
        return need

    # -- the steps ----------------------------------------------------------------------------------------------------
    def prefill(self, layer_idx: int, k, v, real: Optional[int] = None) -> None:
        """Append a prompt's K / V `[B, H_kv, T, D]` (positions length .. length+T-1). Layer 0 starts the request's
        reservation: the prompt and its decode budget. `real`: the chunk's real rows when its last rows pad a planned
        chunk (the request's length is the real one; the padding rows still get their slots, overwritten later)."""
        from nbxtensor._impl.ops import attention_wrappers as _nbx_attention_wrappers  # the family the moved names live in (M2 split)
        self._ensure(layer_idx, k, v)
        t = int(k.shape[2])
        if layer_idx == 0:
            real_t = t if real is None else int(real)
            self._reserve(max(self._request_length(self.length + real_t), self.length + t))
            self._fits(self.length + t)
        start = self.length
        DeviceAllocator.set_device(self.layer_device[layer_idx])     # the slots go to the layer's card
        for b in range(self.batch):
            slots = np.asarray(self.tables[b].slots(range(start - self.spilled, start + t - self.spilled)), dtype=np.int32)
            dev_slots = Tensor.from_numpy(slots)
            if self.kv_quant == "none":
                _nbx_attention_wrappers.paged_kv_append(k[b].permute(1, 0, 2), self.k_pools[layer_idx], dev_slots)
                _nbx_attention_wrappers.paged_kv_append(v[b].permute(1, 0, 2), self.v_pools[layer_idx], dev_slots)
            else:
                from nbxtensor._impl.ops.paged_kv_quant import paged_kv_append_quant
                paged_kv_append_quant(k[b].permute(1, 0, 2), self.k_pools[layer_idx], self.k_scales[layer_idx], self.k_zps[layer_idx], dev_slots, self.kv_quant, self._layer_k_dims[layer_idx])
                paged_kv_append_quant(v[b].permute(1, 0, 2), self.v_pools[layer_idx], self.v_scales[layer_idx], self.v_zps[layer_idx], dev_slots, self.kv_quant, self._layer_v_dims[layer_idx])
        self._write_in_place(self.lens[layer_idx], np.full((self.batch,), start + t - self.spilled, dtype=np.int32))
        if layer_idx == self.num_layers - 1:
            self.length = start + t

    def decode(self, layer_idx: int, q, k, v, scale: float, q_round=None, q_scale=None, k_scale=None, window=None):
        """One decode step of one layer: append its new K / V `[B, H_kv, 1, D]` at the device length, advance it, and
        attend `q [B, H, 1, D]` over the sequence's pages. `window`: the step at position p reads the keys
        p - window < k <= p only, spilled ones included (None: every key). Returns `[B, H, 1, D_v]`."""
        import triton
        from nbxtensor._impl.ops import attention_wrappers as _nbx_attention_wrappers  # the family the moved names live in (M2 split)
        from nbxtensor.backend.runtime import set_device
        from nbxtensor._impl.ops.paged_decode_attn import paged_kv_append_step_kernel
        if int(k.shape[2]) != 1:
            raise RuntimeError(f"PagedKVCache.decode: {int(k.shape[2])} new positions - a decode step brings one")
        new_len = self.length + 1
        if layer_idx == 0 and new_len > self.spilled + len(self.tables[0].pages) * self.page_tokens:
            self._reserve(new_len)                              # past the request's reservation: one more page
            self._fits(new_len)
        reach = key_window(window)
        first = max(new_len - reach, 0) if reach else 0         # the first position this step reads
        k2, v2 = _step_rows(k), _step_rows(v)
        kp, vp, lens = self.k_pools[layer_idx], self.v_pools[layer_idx], self.lens[layer_idx]
        bt = self.block_tables[self.layer_device[layer_idx]]
        eff_scale = float(scale) * (float(k_scale) if k_scale is not None else 1.0)
        if self.kv_quant == "none":
            set_device(kp)
            paged_kv_append_step_kernel[(self.batch, 1)](
                k2, v2, kp, vp, bt, lens, self.page_tokens,
                k2.stride(0), k2.stride(1), v2.stride(0), v2.stride(1),
                kp.stride(0), kp.stride(1), kp.stride(2),
                vp.stride(0), vp.stride(1), vp.stride(2),
                bt.stride(0),
                BLOCK_D=max(triton.next_power_of_2(max(self._layer_k_dims[layer_idx], self._layer_v_dims[layer_idx])), 16),
                D_K=self._layer_k_dims[layer_idx], D_V=self._layer_v_dims[layer_idx],
                ADVANCE_LENS=True, NUM_KV_HEADS=self.num_kv_heads, num_warps=1)
            host = self._host_partial(layer_idx, q, eff_scale, q_round, q_scale=q_scale, first=first) if self.spilled else None
            out = _nbx_attention_wrappers.paged_decode_attention(q, kp, vp, bt, lens, scale, new_len - self.spilled,
                                                                 q_round=q_round, host_partial=host,
                                                                 q_scale=q_scale, k_scale=k_scale, window=window)
        else:
            from nbxtensor._impl.ops.paged_kv_quant import paged_kv_append_step_quant, paged_decode_attention_quant
            ks, kz = self.k_scales[layer_idx], self.k_zps[layer_idx]
            vs, vz = self.v_scales[layer_idx], self.v_zps[layer_idx]
            paged_kv_append_step_quant(k2, v2, kp, ks, kz, vp, vs, vz, bt, lens, self.page_tokens,
                                       self.kv_quant, self._layer_k_dims[layer_idx], self._layer_v_dims[layer_idx], self.num_kv_heads)
            host = self._host_partial(layer_idx, q, eff_scale, q_round, q_scale=q_scale, first=first) if self.spilled else None
            out = paged_decode_attention_quant(q, kp, ks, kz, vp, vs, vz, bt, lens, scale, new_len - self.spilled,
                                               self.kv_quant, self._layer_k_dims[layer_idx], self._layer_v_dims[layer_idx],
                                               q_round=q_round, host_partial=host, q_scale=q_scale, k_scale_scalar=k_scale,
                                               window=window)
        if layer_idx == self.num_layers - 1:
            self.length = new_len
        return out

    def decode_rows(self, layer_idx: int, q, k, v, scale: float, q_round=None, q_scale=None, k_scale=None, window=None):
        """A multi-row decode step of one layer (a speculative verify pass): append its `n` new K / V `[B, H_kv, n, D]` at
        the device length, advance it by `n`, and attend `q [B, H, n, D]` so that row i reads the keys `[0, len0 + i]`
        (causal inside the n rows, the whole cache before them; under a `window`, its last `window` keys). Returns `[B, H, n, D_v]`. One row is `decode`, unchanged.
        Each row reduces exactly as a one-token decode at its length would, so the attention bytes are the one-token
        loop's. Refused by name: one sequence only, no cache that spills to the host, no quantized KV, `n` above
        `max_decode_rows`."""
        n = int(k.shape[2])
        if n == 1:
            return self.decode(layer_idx, q, k, v, scale, q_round=q_round, q_scale=q_scale, k_scale=k_scale, window=window)
        import triton
        from nbxtensor._impl.ops import attention_wrappers as _nbx_attention_wrappers
        from nbxtensor.backend.runtime import set_device
        from nbxtensor._impl.ops.paged_decode_attn import paged_kv_append_rows_kernel
        if n < 1 or n > self.max_decode_rows:
            raise RuntimeError(f"PagedKVCache.decode_rows: {n} new positions - this cache declares at most {self.max_decode_rows}")
        if int(q.shape[2]) != n or int(v.shape[2]) != n:
            raise RuntimeError(f"PagedKVCache.decode_rows: q has {int(q.shape[2])} rows, k {n}, v {int(v.shape[2])} - "
                               f"one query row per new position")
        if self.batch != 1:
            raise RuntimeError(f"PagedKVCache.decode_rows: {n} rows over a batch of {self.batch} - one sequence only")
        if self.spilled or self.host_spill is not None:
            # refused BEFORE any reserve: a reservation past the card's pages spills the oldest positions to the host,
            # and the rows kernel and its attention read the card's pages only, so they would drop out of the pass
            raise RuntimeError("PagedKVCache.decode_rows: a cache that spills to the host runs host code - one row at "
                               "a time (`decode`)")
        if self.kv_quant != "none":
            raise RuntimeError(f"PagedKVCache.decode_rows: kv_quant {self.kv_quant!r} - several rows need the fp cache")
        new_len = self.length + n
        if layer_idx == 0 and new_len > self.spilled + len(self.tables[0].pages) * self.page_tokens:
            self._reserve(new_len)                              # past the request's reservation: more pages
            self._fits(new_len)
        kp, vp, lens = self.k_pools[layer_idx], self.v_pools[layer_idx], self.lens[layer_idx]
        bt = self.block_tables[self.layer_device[layer_idx]]
        k = k if k.stride(3) == 1 else k.contiguous()
        v = v if v.stride(3) == 1 else v.contiguous()
        set_device(kp)
        paged_kv_append_rows_kernel[(self.batch,)](
            k, v, kp, vp, bt, lens, self.page_tokens,
            k.stride(0), k.stride(1), k.stride(2), v.stride(0), v.stride(1), v.stride(2),
            kp.stride(0), kp.stride(1), kp.stride(2),
            vp.stride(0), vp.stride(1), vp.stride(2),
            bt.stride(0),
            BLOCK_D=max(triton.next_power_of_2(max(self._layer_k_dims[layer_idx], self._layer_v_dims[layer_idx])), 16),
            D_K=self._layer_k_dims[layer_idx], D_V=self._layer_v_dims[layer_idx], ROWS=n, NUM_KV_HEADS=self.num_kv_heads, num_warps=1)
        out = _nbx_attention_wrappers.paged_decode_attention(q, kp, vp, bt, lens, scale, new_len - self.spilled,
                                                             q_round=q_round, q_scale=q_scale, k_scale=k_scale, window=window)
        if layer_idx == self.num_layers - 1:
            self.length = new_len
        return out

    def _host_partial(self, layer_idx: int, q, scale: float, q_round, q_scale=None, first: int = 0):
        """The partial of the spilled positions from `first` on for this step's query rows, q read as the card reads it (rounded to q_round)."""
        heads = int(q.shape[1])
        qh = (q.to(q_round) if q_round is not None and q.nbx_dtype != q_round else q).to(DType.float32).numpy()
        if q_scale is not None:
            qh = qh * np.float32(q_scale)
        return self.host_spill.partial(layer_idx, qh.reshape(heads, -1), heads // self.num_kv_heads, scale, first=first)

    # -- a session's cache between turns (memory/kv_session.py) --------------------------------------------------
    def truncate(self, length: int) -> None:
        """Keep the first `length` positions (a session's matched prefix, or a padded chunk's real end): the host and
        every layer's device length move back; the pages stay granted and the dropped slots are overwritten next."""
        length = int(length)
        if length < 0 or length > self.length:
            raise RuntimeError(f"ZERO FALLBACK: truncating the KV cache to {length} positions; it holds {self.length}")
        if length == self.length:
            return
        if length < self.spilled:                        # the kept prefix ends inside the host's positions
            self.host_spill.truncate(length)
            self.spilled = length
            for t in self.tables:
                t.length = 0
        self.length = length
        if self.pool is not None:
            self._write_lens(length)

    def evict(self, start: int, count: int, rotary=None) -> None:
        """Drop the positions `[start, start + count)` of every sequence and every layer; the later ones move down by
        `count`, in order, and the length becomes `length - count`. The positions before `start` are not touched.

        Values only move. Keys move and, with `rotary`, are turned by `-count` positions, so they read as if they had
        been written at their new position: a `KeyRotation`, or one entry per layer (None: that layer's keys carry no
        position). The turn is computed in float32 from the stored key and rounded to the cache's dtype. A quantized
        cache moves its codes and scales as they are; a turned key is quantized again by the same append, which adds at
        most half a quantization step a cut.

        Every buffer keeps its address and its generation, so a recorded step replays after a cut. Positions already
        spilled to the host are cut there. The cache leaves the session that filled it (`holder`): the token ids the
        session kept no longer name these positions."""
        start, count = int(start), int(count)
        end = start + count
        if start < 0 or count <= 0 or end > self.length:
            raise RuntimeError(f"ZERO FALLBACK: evicting {count} positions from {start} of a KV cache that holds "
                               f"{self.length}")
        turns = list(rotary) if isinstance(rotary, (list, tuple)) else [rotary] * self.num_layers
        if len(turns) != self.num_layers:
            raise ValueError(f"PagedKVCache.evict: {len(turns)} rotations for {self.num_layers} layers")
        for i, turn in enumerate(turns):
            if turn is not None:
                turn.check(self._layer_k_dims[i], f"PagedKVCache.evict, layer {i}")
        if self.pool is not None:
            if self.fence is not None:
                self.fence.drain(self)
            # a step inside a granted page moved the length alone: the page tables count its positions from here, or
            # refuse them while nothing has changed
            self._reserve(self.length)
        self.holder = None
        if self.pool is not None:
            spilled = self.spilled
            if end <= spilled:
                self.host_spill.evict(start, count)
                self.spilled = spilled - count
            elif start < spilled:
                self.host_spill.truncate(start)
                self.spilled = start
            source, target = max(end, spilled) - spilled, max(start, self.spilled) - self.spilled
            for i, turn in enumerate(turns):
                if turn is not None and start < self.spilled:
                    self._turn_spilled(i, start, turn, -count)
                if self.k_pools[i] is not None:
                    self._shift_card(i, source, target, self.length - spilled, turn, -count)
        self.length -= count
        if self.pool is not None:
            self._write_lens(self.length)

    def _turn_spilled(self, layer_idx: int, start: int, turn: KeyRotation, shift: int) -> None:
        """Layer `layer_idx`'s spilled keys from `start` on, turned by `shift` positions where they are."""
        dtype = self.dtype if self.kv_quant == "none" or self.dtype == DType.float16 else DType.float32
        keys = self.host_spill.k[layer_idx]
        for a in range(start, self.spilled, self.page_tokens):
            b = min(a + self.page_tokens, self.spilled)
            keys[:, a:b] = _rounded(turn.turn(keys[:, a:b], shift), dtype)

    def _shift_card(self, layer_idx: int, source: int, target: int, held: int, turn, shift: int) -> None:
        """Layer `layer_idx`'s card positions `[source, held)` to `target` on (`target <= source`), the keys turned by
        `shift` positions. In ascending order through a bounded copy (`KV_STAGE_BYTES`): a chunk is read whole before
        any of it is written, and what a write covers was read by this chunk or an earlier one."""
        from nbxtensor._impl.ops import attention_wrappers as aw
        from nbxtensor._impl.ops.paged_kv_quant import paged_kv_append_quant, paged_kv_gather_quant
        from nbxtensor.memory.kv_host_pages import kv_stage_bytes
        i, tokens = layer_idx, self.page_tokens
        moves = source != target
        if source >= held or not (moves or turn is not None):
            return
        device = self.layer_device[i]
        DeviceAllocator.set_device(device)
        d_k = self._layer_k_dims[i]
        plain = []                                       # the buffers that move as they are, a quantized cache's codes
        if moves:                                        # with their scales and zero points
            plain = [self.v_pools[i], self.v_scales[i], self.v_zps[i]]
            if turn is None:
                plain += [self.k_pools[i], self.k_scales[i], self.k_zps[i]]
            plain = [t if t.dim() == 4 else t.unsqueeze(-1) for t in plain if t is not None]
        if turn is not None:
            cos, sin = (Tensor.from_numpy(t) for t in turn.angles(shift))
        widest = max([d_k * 4] + [int(t.shape[3]) * t.element_size() for t in plain])
        page_bytes = self.batch * self.num_kv_heads * tokens * widest
        # a grid axis holds at most 65535 positions (the quantized gather's third)
        pages = min(kv_stage_bytes(1, page_bytes, page_bytes, len(self.tables[0].pages)) // (2 * page_bytes),
                    max(1, 65535 // tokens))
        a = source
        while a < held:
            first = a // tokens
            b = min((first + pages) * tokens, held)
            window = -(-b // tokens) - first
            table = self.block_tables[device].narrow(1, first, window)
            to = target + a - source
            slots = [Tensor.from_numpy(np.asarray(t.slots(range(to, to + b - a)), dtype=np.int32)) for t in self.tables]
            lead = a - first * tokens
            for pool in plain:
                x = aw.paged_kv_gather(pool, table, window * tokens, self.num_kv_heads, pool.nbx_dtype)
                for row, s in enumerate(slots):
                    aw.paged_kv_append(x[row].narrow(1, lead, b - a).permute(1, 0, 2), pool, s)
            if turn is not None:
                pool, scale, zp = self.k_pools[i], self.k_scales[i], self.k_zps[i]
                if self.kv_quant == "none":
                    x = aw.paged_kv_gather(pool, table, window * tokens, self.num_kv_heads, DType.float32)
                else:
                    x = paged_kv_gather_quant(pool, scale, zp, table, window * tokens, self.num_kv_heads,
                                              DType.float32, self.kv_quant, d_k)
                aw.paged_keys_turn(x, cos, sin, turn.layout == "interleaved")
                for row, s in enumerate(slots):
                    new = x[row].narrow(1, lead, b - a).permute(1, 0, 2)
                    if self.kv_quant == "none":
                        aw.paged_kv_append(new, pool, s)
                    else:
                        paged_kv_append_quant(new, pool, scale, zp, s, self.kv_quant, d_k)
            a = b

    def gather_pages(self, layer_idx: int, which: str, positions: int, heads: int, dtype) -> Tensor:
        """Layer `layer_idx`'s K (`which` "k") or V ("v") of every sequence over its first `positions` positions, a
        whole number of pages, contiguous `[B, heads, positions, D]` in `dtype` (`paged_kv_gather`). The pages must be
        granted (a prefill reserved them)."""
        if self.spilled:
            raise RuntimeError(f"ZERO FALLBACK: gathering layer {layer_idx}'s pages of a sequence whose first "
                               f"{self.spilled} positions spilled to the host (gather_card_pages reads the card's part, "
                               f"host_spill.blocks the other)")
        return self.gather_card_pages(layer_idx, which, positions, heads, dtype)

    def gather_card_pages(self, layer_idx: int, which: str, positions: int, heads: int, dtype) -> Tensor:
        """`gather_pages` of the part of the sequence the card holds: its first `positions` positions counted from
        `spilled`, the first of the sequence's that did not go to the host (`host_spill.blocks` reads those before it)."""
        from nbxtensor._impl.ops import attention_wrappers as _aw
        if positions > len(self.tables[0].pages) * self.page_tokens:
            raise RuntimeError(f"ZERO FALLBACK: gathering {positions} positions of layer {layer_idx}; the sequence "
                               f"holds {len(self.tables[0].pages)} pages of {self.page_tokens}")
        pool = (self.k_pools if which == "k" else self.v_pools)[layer_idx]
        DeviceAllocator.set_device(self.layer_device[layer_idx])
        if self.kv_quant == "none":
            return _aw.paged_kv_gather(pool, self.block_tables[self.layer_device[layer_idx]], positions, heads, dtype)
        from nbxtensor._impl.ops.paged_kv_quant import paged_kv_gather_quant
        scale = (self.k_scales if which == "k" else self.v_scales)[layer_idx]
        zp = (self.k_zps if which == "k" else self.v_zps)[layer_idx]
        hd = self._layer_k_dims[layer_idx] if which == "k" else self._layer_v_dims[layer_idx]
        return paged_kv_gather_quant(pool, scale, zp, self.block_tables[self.layer_device[layer_idx]], positions, heads, dtype, self.kv_quant, hd)

    # -- the interceptor's protocol (triton/kv_cache.py: the cache answers for its own state) -----------------------
    def get_cache_len(self) -> int:
        return self.length

    def _write_lens(self, value: int) -> None:
        """Every layer's device length for the sequence's `value` positions: the card's share of them."""
        arr = np.full((self.batch,), int(value) - self.spilled, dtype=np.int32)
        for i in range(self.num_layers):
            if self.lens[i] is not None:
                self._write_in_place(self.lens[i], arr)

    def skip_positions(self, n: int) -> None:
        """A census shadow skips `n` positions: the host length and every layer's device length move."""
        self.length += int(n)
        if self.pool is not None:
            self._write_lens(self.length)

    def replay_key(self, bucket: int, rows: int = 1):
        """The decode step's replay-bucket contribution, or None when a recorded replay could not reproduce it: the next
        position must lie in a page already reserved (a replayed step runs no host code, so it grants no page). The key
        carries the split count (the read's grid) and the pools' identity (uid, generation): a growth reallocates them
        and retires every plan recorded against the old addresses."""
        from nbxtensor._impl.ops.paged_decode_attn import paged_decode_splits
        if self.pool is None or not self.tables or self.spilled:
            return None                                  # a spilled step runs host code: no recorded replay
        nxt = self.length + int(rows)                    # the last of the step's `rows` positions
        if nxt > len(self.tables[0].pages) * self.page_tokens:
            return None
        if rows > 1 and (self.batch != 1 or self.kv_quant != "none" or rows > self.max_decode_rows
                         or self.host_spill is not None):
            return None                                  # `decode_rows` would refuse it: no plan to record
        key = ("kv_decode_paged", paged_decode_splits(nxt), self.batch, self._uid, self.generation)
        return key if rows == 1 else key + (int(rows),)

    def replay_host_mark(self) -> int:
        """The host length: what a replay must know moved during its recorded run (the last layer's decode moves it)."""
        return self.length

    def replay_advance(self, rows: int = 1) -> None:
        """The replayed launches appended `rows` positions per layer and advanced every device length: mirror it."""
        self.length += int(rows)

    def replay_restore(self) -> None:
        """Rewind every device length to the host authority before the verify pass's normal re-run."""
        if self.pool is not None:
            self._write_lens(self.length)

    def replay_lens_snapshot(self):
        """Every layer's device lengths as they are now (a host copy): a tail-replay verify (`replay.maybe_run`) rewinds
        exactly what its replay advanced - `replay_restore` writes the host length to EVERY layer, which also rewound
        the head's layers that ran directly and had already advanced (their next step then overwrote a position)."""
        import ctypes as _c
        if self.pool is None:
            return None
        snap = []
        for i in range(self.num_layers):
            if self.lens[i] is None:
                snap.append(None)
                continue
            b = (_c.c_int32 * self.batch)()
            DeviceAllocator.set_device(self.layer_device[i])
            DeviceAllocator.memcpy(_c.addressof(b), self.lens[i].data_ptr(), 4 * self.batch, 2)
            snap.append(np.frombuffer(bytes(b), dtype=np.int32).copy())
        return snap

    def replay_lens_restore(self, snap) -> None:
        if snap is None:
            return
        for i, arr in enumerate(snap):
            if arr is not None:
                self._write_in_place(self.lens[i], arr)

    def replay_position_diag(self):
        """(device length of layer 0's first sequence, host length), or None."""
        import ctypes as _c
        if self.pool is None:
            return None
        b = (_c.c_int32 * 1)()
        DeviceAllocator.set_device(self.layer_device[0])
        DeviceAllocator.memcpy(_c.addressof(b), self.lens[0].data_ptr(), 4, 2)
        return int(b[0]), self.length

    def clone_empty(self) -> "PagedKVCache":
        """An empty cache of this geometry - a decode branch (a CFG negative context)."""
        twin = PagedKVCache(self.num_layers, self.num_kv_heads, self.k_head_dim, self.v_head_dim,
                                  self.max_cache_len, self.dtype, self.page_tokens, self.async_release,
                                  self.window_ceiling, self.decode_budget, self.initial_cache_len, self.fence,
                                  self.card_pages, kv_quant=self.kv_quant, max_decode_rows=self.max_decode_rows)        # no host spill of its own: past the card, refused by name
        twin.on_reallocate = self.on_reallocate
        return twin

    # -- lifetime -----------------------------------------------------------------------------------------------------

    # -- the host tier's protocol (memory/kv_host_tier.py, kv_host_pages.py; one sequence: a serving session) ---------
    @staticmethod
    def _page_bytes(t) -> int:
        """Return byte size of a single page slice in a pool, scale, or zero-point tensor."""
        return 0 if t is None else (t.numel() // int(t.shape[0]) * t.element_size())

    def tier_layout(self):
        """(layers, K page bytes, V page bytes) of one page index, once every layer's pools exist."""
        if any(p is None for p in self.k_pools):
            raise RuntimeError("ZERO FALLBACK: the KV host tier read the cache's layout before every layer prefilled")
        kb = max(self._page_bytes(self.k_pools[i]) + self._page_bytes(self.k_scales[i]) + self._page_bytes(self.k_zps[i]) for i in range(self.num_layers))
        vb = max(self._page_bytes(self.v_pools[i]) + self._page_bytes(self.v_scales[i]) + self._page_bytes(self.v_zps[i]) for i in range(self.num_layers))
        return self.num_layers, kb, vb

    def tier_length(self) -> int:
        if self.spilled:
            raise RuntimeError(f"ZERO FALLBACK: the KV host tier reads a sequence whose first {self.spilled} positions "
                               f"spilled mid-decode - a spilled conversation is not parked")
        return self.length

    def _require_all_layers_placed(self) -> None:
        """Refuse host-tier access if any layer has not been prefilled onto a device."""
        if any(d is None or kp is None for d, kp in zip(self.layer_device, self.k_pools)):
            raise RuntimeError("ZERO FALLBACK: the KV host tier accessed a page before every layer prefilled")

    def tier_offload(self, pages, host, host_pages, bound: Optional[int] = None) -> None:
        """Copy device KV pages (and quantization metadata) to host tier pages; `bound`: the largest staging buffer of
        layers of one size (`kv_host_pages.kv_stage_bytes`; the other copies take none)."""
        if self.kv_quant == "none":
            uniform = (len({self._page_bytes(p) for p in self.k_pools}) == 1
                       and len({self._page_bytes(p) for p in self.v_pools}) == 1)
            from nbxtensor.memory.kv_host_pages import offload, offload_gathered
            if uniform:
                offload_gathered(self.k_pools, self.v_pools, pages, host, host_pages, bound)
            else:
                offload(self.k_pools, self.v_pools, pages, host, host_pages)
            return
        self._require_all_layers_placed()
        for dev in sorted({int(d) for d in self.layer_device}):
            DeviceAllocator.set_device(dev)
            DeviceAllocator.sync_device()
        # per-layer/per-tensor copies (unmeasured vs gathered)
        for dev_p, hp in zip(pages, host_pages):
            for i in range(self.num_layers):
                DeviceAllocator.set_device(self.layer_device[i])
                for which, tensors in (
                    ("k", (self.k_pools[i], self.k_scales[i], self.k_zps[i])),
                    ("v", (self.v_pools[i], self.v_scales[i], self.v_zps[i])),
                ):
                    addr = host.address(hp, i, which)
                    for ten in tensors:
                        if ten is None:
                            continue
                        nb = self._page_bytes(ten)
                        DeviceAllocator.memcpy(addr, ten.data_ptr() + int(dev_p) * nb, nb, 2)
                        addr += nb

    def tier_restore(self, host, host_pages, pages, bound: Optional[int] = None) -> None:
        """Restore host tier pages (and quantization metadata) back onto device KV pools; `bound`: as
        `tier_offload`'s."""
        if self.kv_quant == "none":
            uniform = (len({self._page_bytes(p) for p in self.k_pools}) == 1
                       and len({self._page_bytes(p) for p in self.v_pools}) == 1)
            from nbxtensor.memory.kv_host_pages import restore, restore_scattered
            if uniform:
                restore_scattered(self.k_pools, self.v_pools, host, host_pages, pages, self.fence, self, bound)
            else:
                restore(self.k_pools, self.v_pools, host, host_pages, pages, self.fence, self)
            return
        self._require_all_layers_placed()
        if self.fence is not None:
            self.fence.drain(self)
        # per-layer/per-tensor copies (unmeasured vs gathered)
        for hp, dev_p in zip(host_pages, pages):
            for i in range(self.num_layers):
                DeviceAllocator.set_device(self.layer_device[i])
                for which, tensors in (
                    ("k", (self.k_pools[i], self.k_scales[i], self.k_zps[i])),
                    ("v", (self.v_pools[i], self.v_scales[i], self.v_zps[i])),
                ):
                    addr = host.address(hp, i, which)
                    for ten in tensors:
                        if ten is None:
                            continue
                        nb = self._page_bytes(ten)
                        DeviceAllocator.memcpy(ten.data_ptr() + int(dev_p) * nb, addr, nb, 1)
                        addr += nb

    def tier_resume(self, length: int) -> None:
        """The sequence holds `length` positions restored from the host: their pages granted, the lengths moved."""
        self._reserve(int(length))
        self.length = int(length)
        self._write_lens(self.length)

    def clear(self) -> None:
        """The request ends: its pages back to the pool (at once on CUDA), the lengths to zero. Buffers keep their
        addresses."""
        for t in self.tables:
            t.free()
        self.length = 0
        self.spilled = 0
        if self.host_spill is not None:
            self.host_spill.clear()
        self._published_pages = -1
        if self.pool is not None:
            self._write_lens(0)

    def held_bytes(self) -> int:
        """Bytes the granted pages hold, each layer at its own widths (never max_len unless granted). The buffers
        themselves are larger: what `release` gives back."""
        if self.pool is None:
            return 0
        granted = self.pool.num_pages - self.pool.free_pages
        paged = (self.k_pools, self.k_scales, self.k_zps, self.v_pools, self.v_scales, self.v_zps)
        return granted * sum(self._page_bytes(t) for kind in paged for t in kind)

    def release(self) -> int:
        """Give the cache's device memory back, and return the bytes its buffers occupied: every layer's keys, values,
        scales, zero points and length, and each card's block table, as the allocator served them. For a cache no
        request is using; what it held is gone (its spilled positions in host memory too), and it stays usable: the
        next prefill allocates it as a new cache.

        The cache drops the buffers itself, so the memory comes back at once even while the caller keeps the cache.
        Every card holding one is synchronised first. A freed block goes where any tensor's does: to the allocator's
        reserve, where the next allocation takes it (`nbxtensor.memory.release_cached` hands the reserve to the
        driver), or straight to the driver when the reserve is off. The addresses end, so the generation moves and
        `on_reallocate` is called once. A cache that holds no buffer returns 0 and nothing moves.

        Refused by name while a session names the cache its own (`holder`): its next turn would match positions that
        are gone. The session forgets first (`KVSession.forget`).

        Example::

            freed = cache.release()    # bytes; a second call returns 0
        """
        if self.holder is not None:
            raise RuntimeError(f"ZERO FALLBACK: releasing a KV cache whose {self.length} positions a session still "
                               f"holds - the session forgets them first (KVSession.forget)")
        if self.pool is None:
            return 0
        freed = sum(DeviceAllocator.block_bytes(t.data_ptr()) or t.nbytes() for t in self._buffers())
        self.length = self.spilled = 0
        if self.host_spill is not None:
            self.host_spill.clear()
        self._repage()
        self.batch = self.capacity = 0
        self._layer_k_dims = [self.k_head_dim] * self.num_layers
        self._layer_v_dims = [self.v_head_dim] * self.num_layers
        return freed


def device_length(cache):
    """The cache's length on the device (its first layer's `lens` entry, a device int tensor the launches read), or
    None when it keeps none: no `lens`, an empty or unset first entry, or a batch above one (one length per sequence)."""
    lens = getattr(cache, "lens", None)
    if bool(lens) and lens[0] is not None and getattr(cache, "batch", 1) == 1:
        return lens[0]
    return None


def device_positions(cache, start: int, end: int):
    """The positions [len + start, len + end) as a device int64 tensor, `len` the cache's device length before this
    step appends (`device_length`), or None without one: a launch reads the position instead of baking it, so a
    replayed step is exact.

    Example::

        pos = paged_kv.device_positions(cache, 0, 1)    # a decode step's position, read on the device
        if pos is None:
            ...                                         # the caller's host-side position
    """
    length = device_length(cache)
    if length is None:
        return None
    from nbxtensor._impl.ops.dispatch import dispatch
    from nbxtensor._impl.ops import elementwise_wrappers as _ew
    ar = dispatch("arange")(start, end, dtype=DType.int64)
    return _ew.add(ar, length.to(DType.int64))


def _step_rows(x):
    """A decode step's K or V `[B, H, 1, D]` as the `[B, H, D]` the append kernel reads through its batch and head
    strides: the one position selected (a view), copied only when D itself is strided."""
    rows = x.select(2, 0)
    return rows if rows.stride(2) == 1 else rows.contiguous()


def keys_seq_major(q, k, pre_transposed=None):
    """Keys `k` in the [B, H, S, D] order of the queries `q` an attention reads them against. `pre_transposed`, the
    graph's recorded answer, decides when given (True: k is [B, H, D, S] and is transposed into a new tensor); without
    it a k whose shape is q's with its last two axes swapped is transposed, and the square case (S == D: both layouts
    have one shape) is refused by name rather than guessed. Anything but two rank-4 tensors is returned as is."""
    if k.ndim != 4 or q.ndim != 4:
        return k
    if pre_transposed is not None:
        return k.transpose(2, 3).contiguous() if pre_transposed else k
    if k.shape[2] != q.shape[3] or k.shape[3] != q.shape[2]:
        return k
    if k.shape[2] == q.shape[2]:
        raise RuntimeError(
            f"KV interceptor: K is square {tuple(k.shape)} with seq_len == head_dim, so its layout cannot be read "
            f"from its shape and none was recorded. Refusing to guess.")
    return k.transpose(2, 3).contiguous()


def one_head_per_group(t, kv_heads: int, group: int):
    """Keys or values whose `kv_heads` heads were each repeated `group` times to meet the query heads (grouped-query
    attention), [B, kv_heads * group, S, D], read back as their `kv_heads` heads: [B, kv_heads, S, D], a view (the
    first head of each group)."""
    b, _, s, d = t.shape
    return t.view(b, kv_heads, group, s, d).select(2, 0)


def readable_keys(queries, keys, window=None, spans=()):
    """[len(queries), len(keys)] bool: whether the row at each query position reads the key at each key position.
    Causal (k <= q); under a `window`, k > q - window as well; then, whatever the distance, the positions of one span
    `(first, past_last)` read each other both ways. Positions are the sequence's own."""
    q, k = np.asarray(queries)[:, None], np.asarray(keys)[None, :]
    ok = k <= q
    reach = key_window(window)
    if reach:
        ok = ok & (k > q - reach)
    for lo, hi in spans:
        ok = ok | ((q >= lo) & (q < hi) & (k >= lo) & (k < hi))
    return ok


def _whole_spans(spans, start: int, rows: int) -> Tuple[Tuple[int, int], ...]:
    """The spans this chunk holds whole; a span the chunk cuts is refused by name (its first rows would have to read
    keys that are not in the cache yet)."""
    kept = []
    for lo, hi in spans:
        lo, hi = int(lo), int(hi)
        if hi <= lo:
            raise ValueError(f"ZERO FALLBACK: the two-way span ({lo}, {hi}) holds no position")
        if hi <= start or lo >= start + rows:
            continue
        if lo < start or hi > start + rows:
            raise RuntimeError(f"ZERO FALLBACK: a prefill chunk of positions {start} .. {start + rows - 1} cuts the "
                               f"two-way span {lo} .. {hi - 1}; the chunk must hold it whole")
        kept.append((lo, hi))
    return tuple(kept)


def chunk_mask(device_idx: int, start: int, rows: int, keys: int, memo: Dict, window=None, spans=()) -> Tensor:
    """A prefill chunk's additive attention mask [rows, keys] (fp32): 0 where key j <= start + i (causal, bottom-right
    at the cached length), -inf elsewhere - the values the causal bias adds - which also masks the whole pages' keys
    past the true end. `window` and `spans`: `readable_keys`. One per device, window and spans in `memo` (the
    caller's, per chunk): every layer of that kind reads it."""
    where = (device_idx, key_window(window), tuple(spans))
    m = memo.get(where)
    if m is None:
        host = np.where(readable_keys(start + np.arange(rows), np.arange(keys), window, spans), 0.0, -np.inf)
        DeviceAllocator.set_device(device_idx)
        m = Tensor.from_numpy(host.astype(np.float32))
        memo[where] = m
    return m


#: the bytes per element of a band the proof below holds at once beside the mask it reads (its boolean rule and
#: comparisons): the bands are sized so that they never exceed the mask's own bytes
_PROOF_BYTES_PER_ELEMENT = 8


def _reads_the_pattern(m, rows: int, start: int, window, spans) -> bool:
    """Whether every [rows, rows] slice of the mask `m` holds `readable_keys` over positions start .. start + rows - 1
    (bool: True where the row reads the key; additive: exactly 0 there, -inf or its dtype's minimum elsewhere), read
    where the mask lives in bands of rows, one scalar read back a band."""
    import nbxtensor as nt
    reach = key_window(window)
    flat = m.contiguous().view(-1, rows, rows)
    keys = nt.arange(start, start + rows, dtype=DType.int32, device=m.device).view(1, 1, rows)
    band = max(1, rows * m.element_size() // _PROOF_BYTES_PER_ELEMENT)
    for a in range(0, rows, band):
        n = min(band, rows - a)
        at = nt.arange(start + a, start + a + n, dtype=DType.int32, device=m.device).view(1, n, 1)
        read = nt.le(keys, at)
        if reach:
            read = nt.logical_and(read, nt.gt(keys, nt.sub(at, reach)))
        for lo, hi in spans:
            row, key = (nt.logical_and(nt.ge(x, lo), nt.lt(x, hi)) for x in (at, keys))
            read = nt.logical_or(read, nt.logical_and(row, key))
        got = flat.narrow(1, a, n)
        if m.nbx_dtype == DType.bool_:
            wrong = nt.ne(got, read)
        else:
            closed = nt.le(got, float(np.finfo(np.float16).min))
            wrong = nt.logical_or(nt.ne(nt.eq(got, 0.0), read), nt.eq(closed, read))
        if bool(nt.any(wrong).item()):
            return False
    return True


def require_causal_mask(attn_mask, rows: int, where: str, window=None, spans=(), start: int = 0) -> None:
    """A graph's own prefill mask may be replaced by the chunk's only when it IS, over the chunk's rows, the pattern the
    caller declares: causal, under its `window` and two-way `spans` when it has them (`readable_keys`, the chunk's
    first position being `start`). Any other mask (padding, an undeclared window, a bias) has no reading over the
    cached keys, refused by name. Read on the device at every call: a mask's address is no proof of its content, a
    released buffer serves the next layer's mask."""
    if attn_mask is None:
        return
    spans = _whole_spans(spans, start, rows)
    if tuple(int(x) for x in attn_mask.shape[-2:]) != (rows, rows) or not _reads_the_pattern(
            attn_mask, rows, int(start), window, spans):
        raise RuntimeError(f"ZERO FALLBACK: a prefill chunk's attention ({where}) carries a graph mask "
                           f"{tuple(attn_mask.shape)} that is not the causal pattern over its {rows} rows (window "
                           f"{window}, two-way spans {list(spans)}); it has no reading over the cached keys")


def chunk_attention(cache: "PagedKVCache", layer_idx: int, q, start: int, heads: int, scale, dropout_p,
                    memo: Dict, contract_half: bool = False, window=None, spans=()):
    """A prefill chunk of q's rows at cached position `start` (its K/V already appended) attending over the cache's
    keys gathered as WHOLE PAGES: every key read back from the pages (the cache's dtype, widened exactly to the
    query's), the key length rounded up to whole pages, the explicit 0/-inf mask (`chunk_mask`) - then the existing
    attention, unchanged. `heads`: the query heads when the graph handed expanded K/V, else the KV heads.
    `contract_half`: the attention output's store width the caller decided (False: conservative), given to every
    attention this chunk runs (`scaled_dot_product_attention_wrapper`). `window`: a row reads its last `window` keys only
    (None: every one before it); `spans`: position ranges (first, past_last) whose rows read each other both ways,
    whatever the window - each whole inside this chunk, or outside it."""
    from nbxtensor._impl.ops.attention_wrappers import scaled_dot_product_attention_wrapper
    rows = int(q.shape[2])
    spans = _whole_spans(spans, int(start), rows)
    if cache.spilled:
        return _chunk_attention_spilled(cache, layer_idx, q, start, heads, scale, dropout_p, memo, contract_half,
                                        window, spans)
    keys = -(-(int(start) + rows) // cache.page_tokens) * cache.page_tokens
    kg = cache.gather_pages(layer_idx, "k", keys, heads, q._dtype)
    vg = cache.gather_pages(layer_idx, "v", keys, heads, q._dtype)
    mask = chunk_mask(int(q._device_idx), int(start), rows, keys, memo, window, spans)
    return scaled_dot_product_attention_wrapper(q, kg, vg, attn_mask=mask, dropout_p=dropout_p, is_causal=False,
                                                scale=scale, k_pre_transposed=False, contract_half=contract_half)


def _chunk_attention_spilled(cache: "PagedKVCache", layer_idx: int, q, start: int, heads: int, scale, dropout_p,
                             memo: Dict, contract_half: bool = False, window=None, spans=()):
    """A prefill chunk of a sequence whose first `cache.spilled` positions live in host memory (memory/host_spill.py):
    the card's part through the same attention over its own pages, with its rows' log-sum-exp (return_lse); the
    spilled positions (all precede the chunk: no key masked) through the SAME attention on the card, handed back in
    blocks of at most the card part's own key count, the KV heads unexpanded in the query's dtype - a block never
    takes more than the card part does - each with its log-sum-exp; the parts merged by log-sum-exp in a fixed order - exact. One
    sequence. (The spilled part used to be the host partial: 32 x 128 query rows over 14 336 positions cost
    85-122 ms a layer on a Xeon Gold 6230, 40 threads - half of a 10.5 s chunk of the 79 931-token turn measured
    2026-11-10; the host partial stays the decode step's, one row.)"""
    from nbxtensor._impl.ops.attention_wrappers import scaled_dot_product_attention_wrapper
    if int(q.shape[0]) != 1:
        raise RuntimeError(f"ZERO FALLBACK: a spilled prefill chunk holds one sequence; this one has {int(q.shape[0])}")
    rows, nheads = int(q.shape[2]), int(q.shape[1])
    dev = int(q._device_idx)
    card_start = int(start) - cache.spilled
    keys = -(-(card_start + rows) // cache.page_tokens) * cache.page_tokens
    kg = cache.gather_card_pages(layer_idx, "k", keys, heads, q._dtype)
    vg = cache.gather_card_pages(layer_idx, "v", keys, heads, q._dtype)
    # the card's keys start at position cache.spilled: the window reads distances, the spans move with them
    mask = chunk_mask(int(dev), card_start, rows, keys, memo, window,
                      tuple((lo - cache.spilled, hi - cache.spilled) for lo, hi in spans))

    def host(pair):                                                        # (out, lse) of one part, on the host
        out, lse = pair
        return (out.to(DType.float32).numpy().reshape(nheads * rows, -1).astype(np.float64),
                lse.numpy().reshape(nheads * rows).astype(np.float64))
    parts = [host(scaled_dot_product_attention_wrapper(q, kg, vg, attn_mask=mask, dropout_p=dropout_p, is_causal=False,
                                                       scale=scale, k_pre_transposed=False, return_lse=True,
                                                       contract_half=contract_half))]
    del kg, vg
    host_dtype = {DType.float16: np.float16, DType.float32: np.float32}.get(q._dtype)

    def up(x):                             # a block [H_kv, n, D] on the card in q's dtype: the KV heads, unexpanded
        if host_dtype is not None:         # (the attention reads its groups itself), cast on the host - the bytes
            return Tensor.from_numpy(np.ascontiguousarray(x[None], dtype=host_dtype), device=dev)
        return Tensor.from_numpy(np.ascontiguousarray(x[None]), device=dev).to(q._dtype)   # numpy has no such dtype
    reach, first = key_window(window), 0                                   # the block's first position
    for kb, vb in cache.host_spill.blocks(layer_idx, keys):
        n = int(kb.shape[1])
        if reach and first + n <= int(start) - reach + 1:                  # wholly before the first row's window
            first += n
            continue
        key = ("spill_block", dev, n, reach, first if reach else 0)
        open_ = memo.get(key)                                              # without a window every key of a block is
        if open_ is None:                                                  # read: zeros, the mask's own form
            read = readable_keys(int(start) + np.arange(rows), first + np.arange(n), window)
            open_ = memo[key] = Tensor.from_numpy(np.where(read, 0.0, -np.inf).astype(np.float32), device=dev)
        first += n
        kd = up(kb)                        # one after the other: never K and V both in the wider dtype
        vd = up(vb)
        parts.append(host(scaled_dot_product_attention_wrapper(q, kd, vd, attn_mask=open_, dropout_p=dropout_p,
                                                               is_causal=False, scale=scale, k_pre_transposed=False,
                                                               return_lse=True, contract_half=contract_half)))
    out, lse = parts[0]
    with np.errstate(invalid="ignore"):
        for o2, l2 in parts[1:]:                                           # fixed order: deterministic
            top = np.maximum(lse, l2)
            safe = np.where(np.isneginf(top), 0.0, top)
            w1 = np.where(np.isneginf(lse), 0.0, np.exp(lse - safe))
            w2 = np.where(np.isneginf(l2), 0.0, np.exp(l2 - safe))
            den = w1 + w2
            out = np.where(den[:, None] > 0, (out * w1[:, None] + o2 * w2[:, None]) / np.where(den > 0, den, 1.0)[:, None], 0.0)
            lse = np.where(den > 0, safe + np.log(np.where(den > 0, den, 1.0)), -np.inf)
    res = Tensor.from_numpy(out.astype(np.float32).reshape(1, nheads, rows, -1), device=dev)
    return res.to(q._dtype) if q._dtype != DType.float32 else res

__all__ = [
    "PagedKVCache",
    "KeyRotation",
    "device_length",
    "device_positions",
    "keys_seq_major",
    "one_head_per_group",
    "readable_keys",
    "chunk_mask",
    "require_causal_mask",
    "chunk_attention",
]
