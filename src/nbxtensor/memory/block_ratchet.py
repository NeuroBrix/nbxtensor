"""The memory half of streaming a model's blocks through a device: a window of blocks on the device, the rest on the host.

A model larger than its device runs block after block. Each block's weights wait in host memory (`host_blocks`, page-
locked so their copies are asynchronous); before a block runs they are copied up (`prefetch`), the compute is ordered
after the copy (`wait`), and once it has run they are dropped from the device (`evict`), except the blocks the caller
keeps there for the whole run (`resident`). Which blocks stay, in what order they run and how far ahead to copy are
the caller's plan; binding a block's device copies (or its host originals, after an eviction) to the ops that read
them is the caller's executor's. This module is the moves.

The order of an eviction matters and is the caller's to keep: rebind the ops to `host_originals(block)` first, then
`evict(block)`, which drops the device copies and waits for the device, so the next allocation sees the freed memory
and no op still reads it.
"""
from __future__ import annotations

from typing import Any, Dict, FrozenSet, Iterable, List, Mapping, Optional

from nbxtensor.memory.prefetch import LayerPrefetcher

__all__ = ["BlockRatchet"]


class BlockRatchet:
    """Blocks of host tensors copied to a device through a `LayerPrefetcher`, dropped again when the caller is done.

    `host_blocks`: {block: {tensor name: host tensor}}; `resident`: the blocks that stay on the device across passes
    (`end_pass` keeps them). The ratchet owns the prefetcher it is given and closes it with `close()`."""

    def __init__(self, prefetcher: LayerPrefetcher, host_blocks: Mapping[int, Mapping[str, Any]],
                 resident: Iterable[int] = ()):
        self._prefetcher = prefetcher
        self._host = {b: {k: t for k, t in ts.items() if t is not None} for b, ts in host_blocks.items()}
        self._resident: FrozenSet[int] = frozenset(resident)
        self._on_device: Dict[int, Dict[str, Any]] = {}

    @property
    def prefetcher(self) -> LayerPrefetcher:
        return self._prefetcher

    @property
    def resident(self) -> FrozenSet[int]:
        return self._resident

    def on_device(self, block: int) -> Optional[Dict[str, Any]]:
        """`block`'s device copies, or None when it is not on the device."""
        return self._on_device.get(block)

    @property
    def blocks_on_device(self) -> List[int]:
        return list(self._on_device)

    def prefetch(self, block: int) -> Optional[Dict[str, Any]]:
        """Start copying `block` to the device (a block already there is left as it is); its device copies, or None
        for a block the ratchet does not hold."""
        if block in self._on_device:
            return self._on_device[block]
        host = self._host.get(block)
        if host is None:
            return None
        moved = self._prefetcher.prefetch(block, host)
        self._on_device[block] = moved
        return moved

    def wait(self, block: int, compute_stream: Any = None) -> Dict[str, Any]:
        """`block`'s device copies, once `compute_stream` is ordered after their copy (the host waits with no
        stream)."""
        return self._prefetcher.wait(block, compute_stream=compute_stream)

    def host_originals(self, block: int) -> Dict[str, Any]:
        """`block`'s host tensors, to rebind its ops to before `evict(block)`."""
        return dict(self._host.get(block, {}))

    def evict(self, block: int) -> bool:
        """Drop `block`'s device copies, then wait for the device so the freed memory is free for what follows. False
        when the block was not on the device (nothing is done)."""
        if block not in self._on_device:
            return False
        self._on_device.pop(block)
        self._prefetcher.drop(block)
        from nbxtensor.memory.block_upload import wait_device
        wait_device()
        return True

    def streamed_on_device(self) -> List[int]:
        """The blocks on the device that are not resident: the ones a pass's end evicts."""
        return [b for b in self._on_device if b not in self._resident]

    def end_pass(self) -> None:
        """Forget every copy not waited for, but the resident blocks' (call it after evicting `streamed_on_device()`)."""
        self._prefetcher.clear(keep=self._resident)

    def close(self) -> None:
        """Forget every block's device copies and close the prefetcher."""
        self._on_device.clear()
        self._prefetcher.close()
