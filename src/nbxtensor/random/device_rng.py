"""Device-resident RNG state (`int64[2]` `[seed, offset]`) for graph-capturable draws."""
from __future__ import annotations

import secrets
from typing import Any, Dict, Optional, Tuple

import numpy as np

from nbxtensor.tensor import Tensor

_DEVICE_STATES: Dict[Tuple[str, int], Tensor] = {}
_PENDING_SEEDS: Dict[Tuple[str, int], int] = {}
_SEED_MASK_31 = 0x7FFFFFFF


def _default_device_pair() -> Tuple[str, int]:
    """Resolve the active backend kind and current ordinal."""
    from nbxtensor import device as _dev
    return (str(_dev.gpu_backend()), int(_dev.current()))


def _device_key(device: Any = None) -> Tuple[str, int]:
    """Normalize `device` to `(kind, index)`: None is the active backend's current card, an integer that card of it."""
    if device is None:
        return _default_device_pair()
    if isinstance(device, (int, np.integer)):
        return (_default_device_pair()[0], int(device))
    if hasattr(device, "kind") and hasattr(device, "index"):
        return (str(device.kind), int(device.index))
    s = str(device)
    if ":" in s:
        kind, idx = s.split(":", 1)
        return (kind, int(idx))
    return (s, 0)


def _default_seed() -> int:
    return int(secrets.randbits(31))


def device_rng_state(device: Any = None) -> Tensor:
    """Return the persistent `int64[2]` device-resident `[seed, offset]` tensor for `device`."""
    key = _device_key(device)
    state = _DEVICE_STATES.get(key)
    if state is None:
        seed = _PENDING_SEEDS.pop(key, _default_seed()) & _SEED_MASK_31
        target = f"{key[0]}:{key[1]}"
        arr = np.array([int(seed), 0], dtype=np.int64)
        state = Tensor.from_numpy(arr, device=target)
        _DEVICE_STATES[key] = state
    return state


def manual_seed(seed: int, device: Any = None) -> None:
    """Seed the device-resident RNG state (`[seed, 0]`) in place, preserving the buffer address.

    This seeds only the device-resident RNG state used by graph-capturable device draws (not the
    host run stream `nbxtensor.random.set_run_seed` or pinned draw). The seed is reduced modulo
    `2**31` to match the 32-bit Philox seed width; the Philox offset wraps modulo `2**32`.
    """
    key = _device_key(device)
    s = int(seed) & _SEED_MASK_31
    state = _DEVICE_STATES.get(key)
    if state is not None:
        fresh = Tensor.from_numpy(np.array([s, 0], dtype=np.int64), device=state.device)
        state.copy_(fresh)
    else:
        _PENDING_SEEDS[key] = s


def drop_device_states() -> None:
    """Drop every device's state: the runtime that allocated them is being dropped
    (`metal_device.reset_runtime_for_tests`). The next draw starts from a new state, on a seed of its own."""
    _DEVICE_STATES.clear()


def drop_device_state(device_idx: Optional[int]) -> None:
    """Drop the state of one device, the other devices' kept: that device's context was given back to the driver
    (`DeviceAllocator.retire_device`), and the state's address died with it. The next draw there starts from a new
    state, on a seed of its own unless `manual_seed` gives one first. None: every device's (`drop_device_states`)."""
    if device_idx is None:
        return drop_device_states()
    for key in [k for k in _DEVICE_STATES if k[1] == int(device_idx)]:
        del _DEVICE_STATES[key]


def is_rng_graph_capturable() -> bool:
    """Return True when device RNG draws use the persistent device state without host run-stream or pin overrides."""
    from nbxtensor.random import rng_pin, rng_stream
    if rng_stream.active() or rng_pin.pinned_seed() is not None:
        return False
    return True


__all__ = [
    "device_rng_state", "is_rng_graph_capturable", "manual_seed", "drop_device_state",
    "drop_device_states",
]
