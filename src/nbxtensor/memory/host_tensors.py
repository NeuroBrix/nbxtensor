"""The host tensors of a weight table: their bytes, and their page-locking in place.

One responsibility: the memory half of pinning a weight table for direct transfers. Whether a table is pinned at all
(the host's RAM against the table's size, weights that are views of a container's files) is the caller's decision; this
module counts and pins.

Contract
  host_tensor_bytes(table, skip=()) -> int   the bytes of the table's tensors held in host memory (pinned or not)
  pin_host_tensors(table, skip=()) -> int    each host tensor not yet pinned replaced in `table` by its page-locked
                                             twin (`pin_host`); the number replaced. Device tensors, pinned ones and
                                             entries that are not tensors are left as they are.
A key in `skip` is neither counted nor pinned. A tensor here is anything carrying the library's host fields (`_device`,
`_nbytes`, `_pinned`, `pin_host`): an NBXTensor or a quantized weight. Torch-free.
"""
from __future__ import annotations

from typing import Collection, MutableMapping

__all__ = ["host_tensor_bytes", "pin_host_tensors"]


def _on_host(t) -> bool:
    return hasattr(t, "_device") and getattr(t, "_device", None) == "cpu"


def host_tensor_bytes(table: MutableMapping, skip: Collection = ()) -> int:
    """The bytes of `table`'s host tensors, keys in `skip` left out (a quantized weight counts its packed bytes)."""
    return sum(t._nbytes for k, t in table.items() if k not in skip and _on_host(t))


def pin_host_tensors(table: MutableMapping, skip: Collection = ()) -> int:
    """Page-lock `table`'s host tensors in place (each replaced by its pinned twin), keys in `skip` left out; returns
    how many were replaced.

    Example::

        if nbxtensor.memory.host_tensor_bytes(weights) <= budget:      # the caller's rule
            nbxtensor.memory.pin_host_tensors(weights)                 # weights[k] now pinned where it was pageable
    """
    pinned = 0
    for name in list(table):
        tensor = table[name]
        if name not in skip and _on_host(tensor) and not getattr(tensor, "_pinned", False):
            table[name] = tensor.pin_host()
            pinned += 1
    return pinned
