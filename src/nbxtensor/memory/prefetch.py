"""Host-to-device copies of a model's weights, a few layers ahead of the compute.

A model streamed through a device smaller than its weights runs layer after layer; while layer L computes, the
weights of layers L+1 .. L+depth are copied up on a separate copy stream, so the copy hides behind the compute
(double, or N-, buffering). `LayerPrefetcher` keeps those copies keyed by the caller's keys (layer or block indices).
How deep to look ahead and which layers to stream are the caller's decisions (its memory plan); this module is the
move.

Where there is nothing to overlap no copy stream is opened and every copy is synchronous:
* a look-ahead depth of 0;
* a device that shares the host's memory (`backend.device_facts.host_shares_memory_with_device`): a "copy" there
  moves nothing a stream could hide;
* a host target, or a host tensor that is not page-locked (a stream copy of pageable memory is not asynchronous).
"""
from __future__ import annotations

from typing import Any, Dict, Hashable, Iterable, List, Mapping, Optional, Sequence, Tuple, Union
from nbxtensor.backend.runtime import gpu_backend as _gpu_backend

__all__ = ["LayerPrefetcher"]


def _target(device: Union[str, int]) -> Tuple[str, int]:
    """`("<backend>:N", N)` for an ordinal or a device text; `("cpu", 0)` for the host."""
    if isinstance(device, int) and not isinstance(device, bool):
        return f"{_gpu_backend()}:{device}", device
    text = str(device).strip().lower()
    kind, _, tail = text.partition(":")
    if kind == "cpu":
        return "cpu", 0
    if not tail:
        return f"{kind}:0", 0
    if not tail.isdigit():
        raise ValueError(f"LayerPrefetcher: device {device!r} names no ordinal")
    return text, int(tail)


def _on_host(t: Any) -> bool:
    return getattr(t, "_device", None) == "cpu"


def _copy_now(t: Any, device_str: str, device_idx: int) -> Any:
    """A synchronous copy: the library's host-to-device upload for a device target, the host move otherwise."""
    return t.to("cpu") if device_str == "cpu" else t.to_device(device_idx)


class LayerPrefetcher:
    """Copies of host tensors to a device, `depth` keys ahead, on one copy stream of its own.

    `prefetch(key, host_tensors)` starts the copies of one key's tensors (a tensor already on a device is kept as it
    is) and returns them; `wait(key, compute_stream)` makes `compute_stream` wait for them (the host waits when no
    stream is given); `drop(key)` forgets one key, `clear(keep)` all but `keep`, `close()` everything and the copy
    stream. A key prefetched twice returns its first copies.
    """

    def __init__(self, depth: int, device: Union[str, int]):
        depth = int(depth)
        if depth < 0:
            raise ValueError(f"LayerPrefetcher: the look-ahead depth is >= 0, got {depth}")
        self._depth = depth
        self._device_str, self._device_idx = _target(device)
        self._buffers: Dict[Hashable, Dict[str, Any]] = {}
        self._events: Dict[Hashable, Any] = {}
        self._stream = None
        self._closed = False
        if depth >= 1 and self._device_str != "cpu":
            from nbxtensor.backend.device_facts import host_shares_memory_with_device
            if not host_shares_memory_with_device():
                from nbxtensor.memory.streams import Stream
                self._stream = Stream(self._device_idx)

    @property
    def depth(self) -> int:
        """How many keys ahead the caller asked to copy."""
        return self._depth

    @property
    def device(self) -> str:
        return self._device_str

    @property
    def device_idx(self) -> int:
        return self._device_idx

    @property
    def copy_stream_handle(self) -> int:
        """The copy stream's handle; 0 when every copy is synchronous."""
        return int(self._stream) if self._stream is not None else 0

    @property
    def cached_keys(self) -> Tuple[Hashable, ...]:
        return tuple(self._buffers)

    def __contains__(self, key: Hashable) -> bool:
        return key in self._buffers

    def __len__(self) -> int:
        return len(self._buffers)

    def next_keys(self, ordered_keys: Sequence[Hashable], current_key: Hashable) -> List[Hashable]:
        """The first `depth` keys of `ordered_keys` above `current_key`, in their order."""
        if self._depth <= 0:
            return []
        upcoming: List[Hashable] = []
        for k in ordered_keys:
            if k > current_key:
                upcoming.append(k)
                if len(upcoming) >= self._depth:
                    break
        return upcoming

    def prefetch(self, key: Hashable, host_tensors: Mapping[str, Any],
                 device: Optional[Union[str, int]] = None) -> Dict[str, Any]:
        """Start the copies of `host_tensors` (None entries skipped) to `device` (the prefetcher's by default): on the
        copy stream for a page-locked host tensor, synchronously for the others. Returns {name: device tensor}."""
        if key in self._buffers:
            return self._buffers[key]
        dev_str, dev_idx = _target(device) if device is not None else (self._device_str, self._device_idx)
        moved: Dict[str, Any] = {}
        enqueued = False
        for name, t in host_tensors.items():
            if t is None:
                continue
            if not _on_host(t):
                moved[name] = t
            elif self._stream is not None and bool(getattr(t, "is_pinned", False)):
                moved[name] = t.to(dev_str, non_blocking=True, stream=self._stream)
                enqueued = True
            else:
                moved[name] = _copy_now(t, dev_str, dev_idx)
        self._buffers[key] = moved
        if enqueued:
            self._events[key] = self._stream.mark()
        return moved

    def wait(self, key: Hashable, compute_stream: Any = None) -> Dict[str, Any]:
        """`key`'s copies, once `compute_stream` is ordered after them (or the host waited, with no stream)."""
        event = self._events.pop(key, None)
        if event is not None:
            try:
                if compute_stream is not None:
                    compute_stream.after(event)
                else:
                    event.synchronize()
            finally:
                event.close()
        return self._buffers.get(key, {})

    def drop(self, key: Hashable) -> None:
        """Forget `key`'s copies and any copy not waited for."""
        event = self._events.pop(key, None)
        if event is not None:
            event.close()
        self._buffers.pop(key, None)

    def clear(self, keep: Optional[Iterable[Hashable]] = None) -> None:
        """Forget every key's copies but `keep`'s."""
        keep_set = set(keep) if keep is not None else set()
        for key in [k for k in self._events if k not in keep_set]:
            self._events.pop(key).close()
        for key in [k for k in self._buffers if k not in keep_set]:
            self._buffers.pop(key)

    def close(self) -> None:
        """Forget everything and close the copy stream; a second call does nothing."""
        if self._closed:
            return
        self._closed = True
        self.clear()
        stream, self._stream = self._stream, None
        if stream is not None:
            stream.close()

    def __enter__(self) -> "LayerPrefetcher":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> bool:
        self.close()
        return False
