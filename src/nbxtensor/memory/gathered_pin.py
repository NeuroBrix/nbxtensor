"""A held piece gathered into one host block and page-locked by one call.

One responsibility: page-lock a set of host weights held as bytes with one driver call, not one per weight. Pinning
each weight's own small buffer would cost a call per weight, and a buffer sharing its pages with its neighbour's is
refused as already registered; one block avoids both.

Contract
  gather_and_pin(held) -> HostPin    `held`: {key: (bytes, shape, dtype)}, the library's held form (`io.safetensors.
                                     place_held` reads it). Each entry is rewritten in place to (its slice of the
                                     block, shape, dtype): the same bytes. The answer is `pin_host_buffer`'s named
                                     `HostPin` over the whole block; refused or unsupported, the block serves pageable.
Layout: the block is laid out as the library lays out an arena (`layout.arena_layout`), in the mapping's order.
Memory: the block is anonymous memory (`mmap`, page-aligned) whose pages exist once written; each weight is written into
it and its own buffer dropped with its old entry, so the host holds the piece once plus one weight, never twice.
Torch-free.
"""
from __future__ import annotations

import mmap
from typing import MutableMapping

from nbxtensor.memory.host_pin import HostPin, pin_host_buffer
from nbxtensor.memory.layout import arena_layout

__all__ = ["gather_and_pin"]


def gather_and_pin(held: MutableMapping) -> HostPin:
    """Gather the held piece `held` ({key: (bytes, shape, dtype)}) into one page-aligned host block laid out as an
    arena, point each entry at its slice (the same bytes), and page-lock the block: `pin_host_buffer`'s named answer.

    Example::

        held = {"w": (raw_bytes, (4096, 4096), NBXDtype.float16)}
        pin = nbxtensor.memory.gather_and_pin(held)      # held["w"][0] is now a slice of one page-locked block
        if not pin.device_visible:
            ...                                          # pin.reason says why; the bytes serve pageable
    """
    sizes = [memoryview(raw).nbytes for raw, _, _ in held.values()]
    layout = arena_layout(sizes)
    block = memoryview(mmap.mmap(-1, layout.total_bytes) if layout.total_bytes else bytearray())  # pages zero on use
    for n, at, key in zip(sizes, layout.offsets, list(held)):
        raw, shape, dtype = held[key]
        block[at:at + n] = raw                                # its held form: bytes, one byte per element
        held[key] = (block[at:at + n], shape, dtype)         # the weight's own buffer goes with its old entry
        del raw
    return pin_host_buffer(block)
