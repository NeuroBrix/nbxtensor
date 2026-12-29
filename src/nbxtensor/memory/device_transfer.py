"""Triton-side device utilities - device-string parsing and cross-device
Tensor transfer, shared by the compiled (TritonSequence) and op-by-op
(triton_sequential) execution paths.

Pipeline-parallel placement shards a component's weights across GPUs (block N
on cuda:i, block N+k on cuda:j). At a stage boundary the activation produced on
the previous stage's device must be moved to the next stage's device before the
op runs: a D2D `memcpy`, here. R33-pure (DeviceAllocator +
Tensor only; no torch). Extracted from `sequence.py:_transfer_tensor` /
`_needs_move` so both modes share ONE implementation (R30 parity by
construction). Model-agnostic.

`parse_device_idx` / `parse_device_idxs` are the SINGLE triton-side device-
string parsers (brick-consolidation E1). They replace six divergent
`_parse_device_idx` copies that lived in the triton flow handlers, which
disagreed on every non-trivial form of the Prism device string:

  - the fast path `device.split(":")[-1]` returned the LAST ordinal for a
    bare comma list ("cuda:2,cuda:3" → 3) while the compound branch of the
    same copies returned the FIRST for the fgp-prefixed form
    ("fgp:cuda:0,cuda:1" → 0);
  - three copies had no compound branch at all and silently returned 0 for
    every "fgp:"/"tp:" string (wrong device whenever the primary was not
    cuda:0);
  - one naive copy (`int(s.split(":")[1])`) CRASHED with ValueError on any
    compound string.

Canonical semantics here: the primary device is the FIRST device ordinal named, whatever its kind,
in the string ("fgp:cuda:1,cuda:2" → 1, "cuda:2,cuda:3" → 2), a bare integer
string is accepted as an ordinal, and anything unparseable (bare "cuda",
"cpu") resolves to 0 - the behaviour every flow copy converged on for the
degenerate forms.
"""

import re
from typing import List

from nbxtensor.device import Device, _kinds
from nbxtensor.tensor import Tensor
from nbxtensor.memory.allocator import DeviceAllocator

#: an ordinal after any device kind, the makers' other names for one included ("mps", "rocm")
_ORDINAL_RE = re.compile(rf"\b(?:{'|'.join([k for k in _kinds() if k != 'cpu'] + list(Device._KIND_ALIASES))}):(\d+)")


def parse_device_idxs(device) -> List[int]:
    """All device ordinals, of any kind, named in a device string, in order of appearance.

    Handles every Prism device-string form: "cuda:2" → [2], "zero3:hip:1" → [1],
    "fgp:cuda:0,cuda:1" → [0, 1], "tp:cuda:2,cuda:3" → [2, 3],
    "cuda" / "cpu" / None → [].
    """
    return [int(m) for m in _ORDINAL_RE.findall(str(device))]


def parse_device_idx(device) -> int:
    """Primary (FIRST) device ordinal of a Prism device string.

    "cuda:2" → 2, "fgp:cuda:1,cuda:2" → 1, "cuda:2,cuda:3" → 2, "3" → 3,
    "cuda" / "cpu" / unparseable → 0. Never raises - the flow handlers feed
    this straight into `DeviceAllocator.set_device` at setup time and every
    historical copy resolved degenerate strings to device 0.
    """
    idxs = parse_device_idxs(device)
    if idxs:
        return idxs[0]
    try:
        return int(str(device).strip())
    except (ValueError, TypeError):
        return 0


def needs_move(t: Tensor, target_dev: int) -> bool:
    """True iff `t` must be transferred to land on card target_dev.

    1. CPU source (zero3 offload) → must H2D (even if `_device_idx` is 0).
    2. Another card → must D2D.
    3. Already on target → no-op.
    """
    if getattr(t, "_device", "cuda") == "cpu":
        return True
    return t._device_idx != target_dev


def _copy_between_cards(tensor: Tensor, target_dev: int) -> Tensor:
    """A copy of card tensor `tensor` on ANOTHER card, `target_dev`: the one card-to-card copy of the library, asked by
    `transfer_tensor` and `Tensor.to_device`. The target card is the current one when it returns.

    The copy is posted on the target card's queue, which is not ordered with the source card's, and the host waits for
    neither (`DeviceAllocator.memcpy_direct`). Two waits make it right:

    - the source card finishes first, so that the copy never reads values a kernel is still writing;
    - the target card finishes before the return, so that the source may die at once: its block goes back to the pool of
      its card, where the next kernel would write over what the copy still reads.

    A view that is not one dense span is laid out contiguous on the source card, made current first: a launch joins the
    queue of the current card.
    """
    source_dev = tensor._device_idx
    DeviceAllocator.set_device(source_dev)
    source = tensor if tensor.spans_densely() else tensor.contiguous()
    ptr = 0
    if source._nbytes > 0:
        # Without the grant the driver stages every peer copy through host memory, whatever link the cards have
        # (measured 2026-09-03: 48 ms against 5.5 ms on a 34 MB stage boundary). Remembered per pair of cards.
        DeviceAllocator.ensure_peer_access(source_dev, target_dev)
        DeviceAllocator.sync_device()
    DeviceAllocator.set_device(target_dev)
    if source._nbytes > 0:
        ptr = DeviceAllocator.alloc_device(source._nbytes)
        DeviceAllocator.memcpy(ptr, source.data_ptr(), source._nbytes, kind=3)
        DeviceAllocator.sync_device()
    return Tensor(ptr, source._shape, source._strides, source._dtype, "cuda", owns_data=True, device_idx=target_dev)


def transfer_tensor(tensor: Tensor, target_dev: int) -> Tensor:
    """Copy a Tensor to card target_dev, preserving shape/strides/dtype.

    kind=1 (H2D) for a CPU source (zero3), kind=3 (D2D) for a cross-GPU move, which `_copy_between_cards` makes: it
    waits for the source card before the copy and for the target card after it.

    Stride handling - dense-window rule (P-TRITON-MLA root fix): the flat
    ``memcpy(tensor._nbytes)`` from ``data_ptr()`` is only meaningful when
    the view's elements tile exactly one dense span from data_ptr()
    (`Tensor.spans_densely`, the one definition - it also refuses an
    overlapping view whose span happens to equal its numel). For such views (contiguous tensors, the zero3
    pre-transposed weight ``.t()``, dim-0 narrows) the strides are carried
    over unchanged - the historical contract, preserved byte-for-byte.
    Every OTHER view - interior narrow/slice (span > numel, offset
    window), step>1 de-interleave slices, broadcast/expand (stride-0,
    span < numel) - is materialised via ``.contiguous()`` on the SOURCE
    device first. The old code only materialised the expand case; an
    interior/strided view was flat-copied and its original strides
    re-attached over an nbytes-sized allocation - the strides address a
    window FAR LARGER than the allocation, so the first downstream kernel
    reading the view walks past the end of the new buffer - async illegal
    memory access (error 700) surfacing a few launches later. Proven at
    the DeepSeek-Coder-V2-Lite pipeline_parallel boundary (block.13 MLA
    rope q/k de-interleave: a [1,16,23,64] narrow-of-transpose view,
    strides addressing a 70528-element span over a 23552-element
    allocation → 2/3 of reads OOB → strided_copy fault surfacing at
    aten.cat::91, BOTH triton modes - this helper is shared by
    _run_multi_device and the triton_sequential per-op transfer block).
    """
    if tensor._device != "cpu" and tensor._device_idx != target_dev:
        return _copy_between_cards(tensor, target_dev)
    if not tensor.spans_densely():
        tensor = tensor.contiguous()
    kind = 1 if tensor._device == "cpu" else 3
    DeviceAllocator.set_device(target_dev)
    if kind == 3:
        DeviceAllocator.sync_device()        # a copy on one card waits for what was launched on it
    if tensor._nbytes > 0:
        dst_raw_ptr = DeviceAllocator.alloc_device(tensor._nbytes)
        DeviceAllocator.memcpy(dst_raw_ptr, tensor.data_ptr(),
                               tensor._nbytes, kind=kind)
    else:
        dst_raw_ptr = 0
    return Tensor(
        dst_raw_ptr, tensor._shape, tensor._strides, tensor._dtype,
        "cuda", owns_data=True, device_idx=target_dev, offset=0)

__all__ = [
    "parse_device_idxs",
    "parse_device_idx",
    "needs_move",
    "transfer_tensor",
]
