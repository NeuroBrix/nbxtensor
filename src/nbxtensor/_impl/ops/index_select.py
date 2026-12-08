# Rewritten by NeuroBrix (Copyright NeuroBrix, Apache-2.0); derived from FlagGems (Apache-2.0), original notice kept
# Change: rewritten as a pure Triton kernel with no PyTorch import.
# Original notice: the provenance statement in the docstring below, unchanged, and THIRD_PARTY_NOTICES.md.
"""Index select — pure @triton.jit kernel.

Extracted from FlagGems (FlagOpen/FlagGems) index_select.py.
2D grid: rows x index blocks, with bounds checking.
"""

import triton
import nbxtensor._impl.ops._launch_seam  # noqa: F401  this module's launches go through nbxtensor's launcher
import triton.language as tl

from nbxtensor._impl.ops.ew_tile import synthetic, tile_dependent, tile_independent  # noqa: F401  (ops/ew_tile.py)
from nbxtensor._impl.kernel_identity import kernel_identity


#: The contract this kernel enforces: the message the wrapper registers as the kernel's fault code (`backend/faults.fault_channel`).
INDEX_SELECT_OOB = "index_select: index out of range"


@kernel_identity("index_select")
@triton.jit
def index_select_kernel(
    inp, out, M, N, index, index_len, fault_ptr,
    FAULT_CODE: tl.constexpr,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr,
):
    """An out-of-range index is refused by name exactly where torch's index_select raises, through
    the fault word (`backend/faults.fault_channel`), ARMED on every backend: each out-of-range lane stores its
    code, predicated on that lane, and the word is read at the next sync or device-to-host read. No `debug=True`
    and no `tl.device_assert`: Triton's debug mode also arms its integer-overflow sanitizer over the index
    arithmetic, a hot-path cost (2026-12-03).
    The FlagGems port skipped the store instead, leaving the output
    element as whatever the allocation held — silent, and invisible to
    a byte gate whose two sides share the defect
    (D-GATHER-SCATTER-OOB-SILENT, promoted to correctness 2026-09-02).

    (History: a device assert is discarded on Metal, measured 2026-09-10. This
    kernel never went out of bounds there — its load and its store are
    both masked by `index_valid_mask` — so what survived was exactly the
    FlagGems silence it was written to end: the output element stayed
    whatever the pool held. `FAULT_CODE` closes it. A non-zero code
    makes the kernel report through the fault word, which
    `check_device_faults` raises on at the next host observation; the
    wrapper passes 0 where the assert is honoured, and then not one
    instruction of it is emitted."""
    pid_x = tl.program_id(axis=0).to(tl.int64)
    pid_y = tl.program_id(axis=1).to(tl.int64)
    rows_offsets = pid_x * BLOCK_M + tl.arange(0, BLOCK_M)[:, None]
    rows_mask = rows_offsets < M
    cols_offsets = pid_y * BLOCK_N + tl.arange(0, BLOCK_N)

    out_mask = rows_mask & (cols_offsets[None, :] < index_len)

    indices = tl.load(index + cols_offsets, mask=(cols_offsets < index_len), other=0)
    # torch semantics: a NEGATIVE index counts from the end (index + N).
    # The FlagGems port treated it as invalid and SKIPPED the store, leaving
    # the output element as whatever the allocation held — zeros on a fresh
    # cudaMalloc, stale data under the allocator pool (HAT's
    # relative_position_index_OCA carries negative entries; pool gate
    # 2026-09-02: the two HAT upscaler PNGs differed pool on vs off).
    indices = tl.where(indices < 0, indices + N, indices)
    valid_lower_bound = indices >= 0
    valid_upper_bound = indices < N
    index_valid_mask = valid_lower_bound & valid_upper_bound
    # Masked lanes loaded `other=0` and are in range by construction.
    if FAULT_CODE != 0:
        # Lanes past `index_len` loaded `other=0` and are in range by
        # construction; they must not report. Reduce to one scalar so the
        # store below is a single conditional word, not a vector.
        live = cols_offsets < index_len
        _bad = live & (index_valid_mask == 0)                  # the failing lanes: each stores the code, predicated
        _zero = tl.zeros_like(_bad).to(tl.int32)
        tl.store(fault_ptr + _zero, _zero + FAULT_CODE, mask=_bad)

    inp_off = rows_offsets * N + indices[None, :]
    out_off = rows_offsets * index_len + cols_offsets[None, :]

    final_mask = out_mask & index_valid_mask[None, :]
    selected = tl.load(inp + inp_off, mask=final_mask, other=0.0)
    tl.store(out + out_off, selected, mask=final_mask)


def _index_select_mid_recipe(S):
    """The synthetic launch of `index_select_mid_kernel` (`ops/ew_synthetic.py`): inner = the ladder's count, outer,
    N and index_len small and honouring their specialization. `inp` is the contiguous (outer, N, inner) the kernel
    reads, outer * N * inner elements; `out` the (outer, index_len, inner) it writes, its total = outer * index_len *
    inner elements; `index` index_len indices in [0, N) (in range: no fault is reported); `fault_ptr` the call
    site's one-word channel (`backend/faults.fault_channel`), zeroed. The grid is the call site's: cdiv(total, tile)
    on one axis."""
    from nbxtensor._impl.ops.elementwise_launch import per_tile
    inner = S.n
    outer = S.int("outer", 2)
    n = S.int("N", 3)
    length = S.int("index_len", 2)
    total = outer * length * inner
    return ({"inner": inner, "outer": outer, "N": n, "index_len": length,
             "inp": S.buf("inp", outer * n * inner), "out": S.buf("out", total),
             "index": S.index("index", length, n), "fault_ptr": S.values("fault_ptr", [0])}, (per_tile(total),))


_index_select_mid_recipe.count = "inner"
_index_select_mid_recipe.description = "index_select_mid(inner, outer x index_len of N, in-range indices)"


@synthetic(_index_select_mid_recipe)
@tile_independent
@kernel_identity("index_select.mid")
@triton.jit
def index_select_mid_kernel(
    inp, out, outer, N, inner, index, index_len, fault_ptr,
    FAULT_CODE: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """Gather along a MIDDLE axis of a contiguous input read as (outer, N, inner): the output
    (outer, index_len, inner) is written in its final layout, so the wrapper needs neither the
    movedim copy before the gather nor the permute copy after it (the copy lever, 2026-09-07:
    88 strided copies a decode token on TinyLlama for 44 gathers). Same values as the
    last-axis kernel — a gather moves bytes, it computes nothing. The same out-of-range trap.

    The refusal is the fault word (`backend/faults.fault_channel`), ARMED on every backend: each out-of-range lane stores its
    code, predicated on that lane, and the word is read at the next sync or device-to-host read. No `debug=True`
    and no `tl.device_assert`: Triton's debug mode also arms its integer-overflow sanitizer over the index
    arithmetic, a hot-path cost (2026-12-03). This kernel once arrived carrying only a
    device assert, which Metal discards — so on Apple this path gathered an
    out-of-range index in silence while its own docstring promised a trap. It
    was not caught by the merge (no conflict: the two works touched different
    lines) and not by a count (164 against 150 reads like noise). The failure
    register named it: `test_out_of_range_index_is_refused_by_name[index_select]`
    appeared in the NEW column the first time this path was exercised.

    A guard written in good faith that does not cover the path added beside it
    is the same class as a guard that never fires."""
    pid = tl.program_id(axis=0).to(tl.int64)
    e = pid.to(tl.int64) * BLOCK + tl.arange(0, BLOCK)   # 64-bit from the program id (register 58)
    total = outer * index_len * inner
    mask = e < total
    per_outer = index_len * inner
    o = e // per_outer
    rem = e - o * per_outer
    i = rem // inner
    r = rem - i * inner
    idx = tl.load(index + i, mask=mask, other=0)
    idx = tl.where(idx < 0, idx + N, idx)
    valid = (idx >= 0) & (idx < N)
    if FAULT_CODE != 0:
        # Lanes past `total` loaded `other=0` and are in range by construction;
        # they must not report. Reduced to one scalar so the store is a single
        # conditional word rather than a vector.
        _bad = mask & (valid == 0)                  # the failing lanes: each stores the code, predicated
        _zero = tl.zeros_like(_bad).to(tl.int32)
        tl.store(fault_ptr + _zero, _zero + FAULT_CODE, mask=_bad)
    src = o * (N * inner) + idx * inner + r
    v = tl.load(inp + src, mask=mask & valid, other=0.0)
    tl.store(out + e, v, mask=mask & valid)
