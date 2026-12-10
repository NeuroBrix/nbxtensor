"""Device-resident RNG state (`int64[2]` `[seed, offset]`) for graph-capturable draws."""
from __future__ import annotations

import secrets
from typing import Any, Dict, Tuple

import numpy as np

from nbxtensor.tensor import Tensor

_DEVICE_STATES: Dict[Tuple[str, int], Tensor] = {}
_PENDING_SEEDS: Dict[Tuple[str, int], int] = {}


def _device_key(device: Any = None) -> Tuple[str, int]:
    """Normalize `device` to `(kind, index)` without opening a device runtime."""
    if device is None:
        return ("cuda", 0)
    if hasattr(device, "kind") and hasattr(device, "index"):
        return (str(device.kind), int(device.index))
    s = str(device)
    if ":" in s:
        kind, idx = s.split(":", 1)
        return (kind, int(idx))
    return (s, 0)


def _default_seed() -> int:
    return int(secrets.randbits(63))


def device_rng_state(device: Any = None) -> Tensor:
    """Return the persistent `int64[2]` device-resident `[seed, offset]` tensor for `device`."""
    key = _device_key(device)
    state = _DEVICE_STATES.get(key)
    if state is None:
        seed = _PENDING_SEEDS.pop(key, _default_seed())
        target = f"{key[0]}:{key[1]}"
        arr = np.array([int(seed), 0], dtype=np.int64)
        state = Tensor.from_numpy(arr, device=target)
        _DEVICE_STATES[key] = state
    return state


def manual_seed(seed: int, device: Any = None) -> None:
    """Set the device RNG seed and reset offset to 0 in place, preserving the buffer address."""
    key = _device_key(device)
    s = int(seed)
    state = _DEVICE_STATES.get(key)
    if state is not None:
        fresh = Tensor.from_numpy(np.array([s, 0], dtype=np.int64), device=state.device)
        state.copy_(fresh)
    else:
        _PENDING_SEEDS[key] = s


def is_rng_graph_capturable() -> bool:
    """Return True when device random number generators maintain their state in a persistent device buffer suitable for graph capture."""
    return True


__all__ = ["device_rng_state", "is_rng_graph_capturable", "manual_seed"]
