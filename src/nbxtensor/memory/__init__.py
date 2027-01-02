"""Memory: slot storage, and (as the move proceeds) allocators, pools and transfers. The names below are the
application's door to them: each answers from the module that holds the mechanism."""


from dataclasses import dataclass
from typing import Optional

# (a tie refused by name: `nbxtensor.errors.TiedWeightsRefused`)


def set_limit(nbytes, device=None) -> None:
    """Hold this process to a card of `nbytes` bytes on `device` (an ordinal; None: every device), or lift the limit
    (`nbytes` None): the allocator refuses what such a card refuses and its pool parks a fraction of the limit
    (`DeviceAllocator.set_limit`). Optional; absent, the physical card is the limit."""
    from nbxtensor.memory.allocator import DeviceAllocator
    DeviceAllocator.set_limit(nbytes, device)


def set_allocator_limit(nbytes, device=None) -> None:
    """Bound the bytes the allocator itself holds from the driver on `device` (an ordinal; None: every device), the
    runtime's context outside, or lift that bound (`nbytes` None). `set_limit` states the size of a card and subtracts the
    runtime's context from it; this states the allocator's share as it is. Both set, the tighter governs; lifting one
    leaves the other (`DeviceAllocator.set_allocator_limit`)."""
    from nbxtensor.memory.allocator import DeviceAllocator
    DeviceAllocator.set_allocator_limit(nbytes, device)


def release_weights(weights: dict) -> bool:
    """A loaded weight set released after its devices drain (`memory_pool.release_weights`): True when it was the
    library's, False and untouched otherwise."""
    from nbxtensor.memory.memory_pool import release_weights as release
    return release(weights)


def pin_host_buffer(buffer=None, *, address=None, nbytes=None):
    """Page-lock a host buffer the application already holds (a numpy array, bytes, or `address=`/`nbytes=`) for the
    device in force: a named `HostPin` (`status`, `pinned`, `device_visible`, `reason`), never an exception on a
    driver's refusal - the caller keeps the bytes pageable (`host_pin.pin_host_buffer`)."""
    from nbxtensor.memory.host_pin import pin_host_buffer as pin
    return pin(buffer, address=address, nbytes=nbytes)


def unpin_host_buffer(pin):
    """Give back what `pin_host_buffer` page-locked: a named `HostPin`, never raised (`host_pin.unpin_host_buffer`)."""
    from nbxtensor.memory.host_pin import unpin_host_buffer as unpin
    return unpin(pin)


def gather_and_pin(held):
    """Gather a held piece ({key: (bytes, shape, dtype)}) into one page-aligned host block laid out as an arena, point
    each entry at its slice, and page-lock the block with one call: a named `HostPin` (`gathered_pin.gather_and_pin`)."""
    from nbxtensor.memory.gathered_pin import gather_and_pin as gather
    return gather(held)


def host_tensor_bytes(table, skip=()) -> int:
    """The bytes of a weight table's host tensors, keys in `skip` left out (`host_tensors.host_tensor_bytes`)."""
    from nbxtensor.memory.host_tensors import host_tensor_bytes as count
    return count(table, skip)


def pin_host_tensors(table, skip=()) -> int:
    """Page-lock a weight table's host tensors in place, keys in `skip` left out; how many were replaced by their
    pinned twin (`host_tensors.pin_host_tensors`)."""
    from nbxtensor.memory.host_tensors import pin_host_tensors as pin
    return pin(table, skip)


def join_weights(held: dict, loaded: dict) -> dict:
    """`loaded` with its arenas joined to `held`'s, to update `held` with (`memory_pool.join_weights`)."""
    from nbxtensor.memory.memory_pool import join_weights as join
    return join(held, loaded)


def bind_tied(weights: dict, param: str, source_weights: dict, source_key: str, *, shape=None, dtype=None):
    """`weights[param]` made the tensor `source_weights[source_key]`: an alias, no copy, the source's arenas kept
    alive while it is loaded, re-bound by table and key across the tables' `release_weights` and `join_weights`; a
    missing key, a shape or a dtype that differs refused by name (`tied.bind_tied`)."""
    from nbxtensor.memory.tied import bind_tied as bind
    return bind(weights, param, source_weights, source_key, shape=shape, dtype=dtype)


def tied_params(weights: dict) -> frozenset:
    """The entries of a table that are another table's tensor, aliased now or due at the next bind or reload: the
    ones a loader need not read (`tied.tied_params`)."""
    from nbxtensor.memory.tied import tied_params as tied
    return tied(weights)


def weight_bytes(*tables) -> int:
    """The bytes the tables hold, each allocation once: a tie 0 while its source is loaded, the arenas it keeps once
    the source is released (`tied.weight_bytes`)."""
    from nbxtensor.memory.tied import weight_bytes as count
    return count(*tables)


def pool_enabled() -> bool:
    """Whether the allocator parks a freed block in its pool: what it does now, so False inside
    `inspect.without_pool`; before its first allocation, what `NBX_ALLOC_POOL` asks (`pool.parks_freed_blocks`)."""
    from nbxtensor.memory.allocator import DeviceAllocator
    from nbxtensor.memory.pool import parks_freed_blocks
    return DeviceAllocator._pool_enabled if DeviceAllocator._pool_enabled_init else parks_freed_blocks()


def pool_parked_cap_bytes(vendor: str, architecture: str, total_bytes: float) -> int:
    """The bytes the pool may keep parked on such a device, 0 unbounded (`pool.parked_cap_bytes`)."""
    from nbxtensor.memory.pool import parked_cap_bytes
    return parked_cap_bytes(vendor, architecture, total_bytes)


def pool_fit_slack(vendor: str, architecture: str) -> float:
    """The most the pool hands out beyond a request, as a fraction of it (`pool.fit_slack`)."""
    from nbxtensor.memory.pool import fit_slack
    return fit_slack(vendor, architecture)


# --- the allocator's figures and the pool's controls (R3, 2026-11-13): an application reads and steers them here,
# never through `DeviceAllocator` itself. Each answers from `memory.allocator.DeviceAllocator`, same arguments.

def _allocator():
    from nbxtensor.memory.allocator import DeviceAllocator
    return DeviceAllocator


def bytes_in_use(device_idx=None) -> int:
    """Live bytes the allocator handed out on `device_idx` (None: every device)."""
    return _allocator().bytes_in_use(device_idx)


def bytes_peak(device_idx=None) -> int:
    """The highest live bytes the allocator handed out on `device_idx` since its last `reset_bytes_peak` (None: the
    sum over every device)."""
    return _allocator().bytes_peak(device_idx)


def reset_bytes_peak(device_idx=None) -> None:
    """Restart `bytes_peak` from the live bytes on `device_idx` (None: every device)."""
    _allocator().reset_bytes_peak(device_idx)


def pool_cached_bytes(device_idx=None) -> int:
    """Bytes the pool keeps parked in free blocks on `device_idx` (None: every device); counted in
    `bytes_in_use`."""
    return _allocator().pool_cached_bytes(device_idx)


def pool_stats() -> dict:
    """A copy of the pool's counters since the process began: hits (`exact`, `fit`), `miss`, `flushes`, `evictions`
    and the bytes they returned."""
    return _allocator().pool_stats()


def blocks_in_use(device_idx=None) -> dict:
    """{address: bytes} of every block a tensor holds on `device_idx` (None: every device), the pool's free blocks
    not in it."""
    return _allocator().blocks_in_use(device_idx)


def device_free_bytes(device_idx=None) -> int:
    """The driver's free bytes on `device_idx` (None: the current device), the pool's parked bytes included; a refusal
    raises `DeviceQueryFailed`."""
    return _allocator().device_free_bytes(device_idx)


def device_total_bytes(device_idx=None) -> int:
    """The device's total memory on `device_idx` (None: the current device); a refusal raises `DeviceQueryFailed`."""
    return _allocator().device_total_bytes(device_idx)


def free_memory_mb(index: int):
    """The driver's free memory on device `index`, in MB; a refusal raises `DeviceQueryFailed`."""
    return _allocator().free_memory_mb(index)


def driver_bytes_peak():
    """The most one device held at once since the process started (live driver bytes, the pool's cache included);
    None where the backend keeps no such count."""
    return _allocator().driver_bytes_peak()


def host_pinned_allocated() -> int:
    """Live bytes of pinned host memory the allocator handed out."""
    return _allocator().host_pinned_allocated()


def release_host_pinned() -> int:
    """Release all cached unused pinned host buffers back to the backend; returns bytes freed."""
    from nbxtensor.memory.pinned_pool import release_host_pinned as _empty
    return _empty()


def host_pinned_pool_stats() -> dict:
    """Counters and byte totals of the default `HostPinnedPool`."""
    from nbxtensor.memory.pinned_pool import host_pinned_pool_stats as _stats
    return _stats()


def host_pinned_pool():
    """Return the process-wide default `HostPinnedPool`."""
    from nbxtensor.memory.pinned_pool import host_pinned_pool as _get
    return _get()


from nbxtensor.memory.pinned_pool import HostPinnedPool  # noqa: E402
from nbxtensor.memory.streams import Event, Stream, copy_async  # noqa: E402
from nbxtensor.memory.peak_sampler import PeakSampler  # noqa: E402  (threading only: no device opened)


def release_cached(device=None) -> int:
    """Every block the pool keeps parked on `device` (`Device` or ordinal; None: every device) given back to the
    driver; returns bytes freed (0 with the pool off)."""
    if device is None:
        return _allocator().release_cached()
    from nbxtensor.device import _ordinal
    return _allocator().release_cached(_ordinal(device, "memory.release_cached", "memory.release_host_pinned()"))


def release_operation_caches(device=None) -> int:
    """Between two requests: what the operations keep on `device` (`Device` or ordinal; None: every card this process
    holds memory on) from one call to the next, given back to the driver with the pool's free blocks; returns the bytes
    the driver got back.

    Waits for the card's kernels, forgets the attention masks (a causal mask of 32768 tokens in float16 is 2 GiB), the
    widened rotary tables, the experts' address tables and the bench's flush scratch, then `return_to_driver`. The next
    call that needs one builds it again, with the same bytes. The launches replayed for single operations point into the
    masks: they are dropped on every card and recorded again at their next call, no kernel compiled again.

    Kept: the context, the caller's tensors, every `FrozenPlan` and the masks or tables it reads (`retire` gives them
    back), the shape and stride arrays, the fault word, the random state, the pinned host memory. A "cpu" device is
    refused naming `release_host_pinned`; a call while a frozen plan is being recorded is refused (`RuntimeError`),
    nothing forgotten."""
    from nbxtensor.memory import device_context
    if device is None:
        return device_context.release_operation_caches()
    from nbxtensor.device import _ordinal
    return device_context.release_operation_caches(
        _ordinal(device, "memory.release_operation_caches", "memory.release_host_pinned()"))


def reset_for_test() -> None:
    """Reset allocator pool state between unit tests without touching private allocator attributes."""
    _allocator().reset_for_test()


@dataclass(frozen=True)
class AllocatorStats:
    """One reading of the allocator's counters, plain ints (`memory.stats`): the `device` read (None: every device),
    its `live` bytes handed out, their `peak` since the last `reset_bytes_peak`, the bytes the pool keeps parked
    there (`pool_cached`, counted in `live`), and the process's pinned host bytes now and at their highest
    (`host_pinned`, `host_pinned_peak`)."""

    device: Optional[int]
    live: int
    peak: int
    pool_cached: int
    host_pinned: int
    host_pinned_peak: int


def stats(device=None) -> AllocatorStats:
    """The allocator's counters for `device` (a `Device` or the runtime's ordinal; None: every device) in one record:
    the same numbers `bytes_in_use`, `bytes_peak`, `pool_cached_bytes`, `host_pinned_allocated` and the
    pinned peak answer one by one. A "cpu" device is refused naming `host_pinned_allocated`."""
    dev = None
    if device is not None:
        from nbxtensor.device import _ordinal
        dev = _ordinal(device, "memory.stats", "memory.host_pinned_allocated()")
    a = _allocator()
    return AllocatorStats(device=dev, live=a.bytes_in_use(dev), peak=a.bytes_peak(dev),
                          pool_cached=a.pool_cached_bytes(dev), host_pinned=a.host_pinned_allocated(),
                          host_pinned_peak=a.host_pinned_peak())


def return_to_driver(dev: int) -> None:
    """After a card's work ends, its cached free memory back to the driver (the expandable range's free chunks and
    the pool's wholly free segments), with the per-thread stack the driver grew for a kernel that spills."""
    _allocator().return_to_driver(dev)


def open_window(device_idx: int) -> int:
    """Start watching what this process holds from the driver on `device_idx`; a token for `close_window`."""
    return _allocator().open_window(device_idx)


def window_start(token: int):
    """What this process held from the driver when the window `token` opened; None for a token never opened."""
    return _allocator().window_start(token)


def close_window(device_idx: int, token: int):
    """The most this process held from the driver on `device_idx` since `open_window` gave `token`, the window
    closed; None for a token not open there."""
    return _allocator().close_window(device_idx, token)


def register_idle_reclaimer(reclaim) -> None:
    """`reclaim(dev) -> bytes` called when an allocation on `dev` is refused after the pool's flush, to release memory
    held idle outside the pool, the allocation then tried once more; registered once."""
    _allocator().register_idle_reclaimer(reclaim)


def weight_arenas():
    """A weight set's memory, to count, allocate and pin (`memory_pool.WeightArenas`)."""
    from nbxtensor.memory.memory_pool import WeightArenas
    return WeightArenas()


#: the application's door to the library's memory (resolved where they live)
__all__ = ["set_limit", "set_allocator_limit", "release_weights", "pin_host_buffer", "unpin_host_buffer",
           "gather_and_pin", "host_tensor_bytes", "pin_host_tensors", "join_weights", "bind_tied", "tied_params", "weight_bytes",
           "pool_enabled", "pool_parked_cap_bytes", "pool_fit_slack", "bytes_in_use", "bytes_peak",
           "reset_bytes_peak", "pool_cached_bytes", "pool_stats", "blocks_in_use", "device_free_bytes",
           "device_total_bytes", "free_memory_mb", "driver_bytes_peak", "host_pinned_allocated",
           "release_host_pinned", "host_pinned_pool_stats", "host_pinned_pool", "release_cached",
           "release_operation_caches",
           "reset_for_test", "PagedKVCache", "KeyRotation", "AllocatorStats", "stats", "return_to_driver", "open_window",
           "window_start", "close_window", "register_idle_reclaimer", "weight_arenas", "HostPinnedPool",
           "Event", "Stream", "copy_async", "PeakSampler", "SlotStore", "slot_store", "end_store_request",
           "release_store", "store_held_bytes", "store_contents", "StackedSlabPromotion",
           "release_flow_memory", "break_aliases", "parse_device_idx", "parse_device_idxs", "needs_move",
           "transfer_tensor", "StepStabilizer", "ExpertSlotStore", "HeldExperts", "HostSpill", "HostPages",
           "KV_STAGE_BYTES", "kv_stage_bytes", "VALID_KV_QUANT_MODES",
           "DeferredFrees", "arena_layout", "tensor_nbytes", "keys_seq_major", "one_head_per_group",
           "held_ids", "chunk_rows", "host_memory_state", "oom_advice",
           "shadow_launch", "spill_bytes_per_position", "kv_host_tier", "HostPagePool", "PrefixIndex",
           "host_tier_pages", "sequence_pages", "KVSession", "block_upload", "pool_simulate",
           "chunk_rule", "paged_kv"]


def __getattr__(name):
    """`SlotStore`, its lifecycle (`memory.slot_stores`), and `StackedSlabPromotion`, read only when asked."""
    if name == "StackedSlabPromotion":
        from nbxtensor._impl.ops.moe_fused import StackedSlabPromotion
        return StackedSlabPromotion
    if name == "PagedKVCache":
        from nbxtensor.memory.paged_kv import PagedKVCache
        return PagedKVCache
    _EXTRA = {
        "release_flow_memory": "nbxtensor.memory.memory_pool",
        "break_aliases": "nbxtensor.memory.memory_pool",
        "parse_device_idx": "nbxtensor.memory.device_transfer",
        "parse_device_idxs": "nbxtensor.memory.device_transfer",
        "needs_move": "nbxtensor.memory.device_transfer",
        "transfer_tensor": "nbxtensor.memory.device_transfer",
        "StepStabilizer": "nbxtensor.memory.step_stabilizer",
        "ExpertSlotStore": "nbxtensor.memory.expert_slots",
        "HeldExperts": "nbxtensor.memory.expert_slots",
        "HostSpill": "nbxtensor.memory.host_spill",
        "HostPages": "nbxtensor.memory.kv_host_pages",
        "KV_STAGE_BYTES": "nbxtensor.memory.kv_host_pages",
        "kv_stage_bytes": "nbxtensor.memory.kv_host_pages",
        "VALID_KV_QUANT_MODES": "nbxtensor._impl.ops.paged_kv_quant",
        "DeferredFrees": "nbxtensor.memory.deferred_frees",
        "arena_layout": "nbxtensor.memory.layout",
        "tensor_nbytes": "nbxtensor.memory.layout",
        "KeyRotation": "nbxtensor.memory.paged_kv",
        "keys_seq_major": "nbxtensor.memory.paged_kv",
        "one_head_per_group": "nbxtensor.memory.paged_kv",
        "held_ids": "nbxtensor.memory.kv_session",
        "chunk_rows": "nbxtensor.memory.kv_session",
    }
    if name in _EXTRA:
        import importlib as _imp
        return getattr(_imp.import_module(_EXTRA[name]), name)
    if name == "host_memory_state":
        from nbxtensor.backend.host_memory import memory_state
        return memory_state
    if name == "oom_advice":
        import importlib as _imp
        return _imp.import_module("nbxtensor.memory.oom_advice")
    if name == "shadow_launch":
        from nbxtensor._impl.shadow import shadow_launch as _shadow_launch
        return _shadow_launch
    if name == "spill_bytes_per_position":
        from nbxtensor.memory.host_spill import spill_bytes_per_position as _fn
        return _fn
    if name == "kv_host_tier":
        import importlib as _imp
        return _imp.import_module("nbxtensor.memory.kv_host_tier")
    if name in ("HostPagePool", "PrefixIndex", "host_tier_pages", "sequence_pages"):
        from nbxtensor.memory import kv_host_tier as _tier
        return getattr(_tier, name)
    if name == "KVSession":
        from nbxtensor.memory.kv_session import KVSession as _cls
        return _cls
    if name == "block_upload":
        import importlib as _imp
        return _imp.import_module("nbxtensor.memory.block_upload")
    if name == "chunk_rule":
        import importlib as _imp
        return _imp.import_module("nbxtensor.memory.chunk_rule")
    if name == "paged_kv":
        import importlib as _imp
        return _imp.import_module("nbxtensor.memory.paged_kv")
    if name == "pool_simulate":
        from nbxtensor.memory.pool import simulate as _fn
        return _fn
    import importlib
    stores = importlib.import_module("nbxtensor.memory.slot_stores")
    if name in stores.__all__:
        return getattr(stores, name)
    raise AttributeError(f"module 'nbxtensor.memory' has no attribute {name!r}")
