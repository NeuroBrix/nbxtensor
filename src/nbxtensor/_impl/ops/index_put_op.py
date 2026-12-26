"""index_put - pure @triton.jit kernel.

Scatter-write `values` into `out` at positions given by a single 1-D
advanced index tensor on the leading dim (the form decomposed-ATen
emits for MoE-v2 expert-output aggregation, KV-cache indexed writes,
and post-`aten::nonzero` masked scatter):

    out[idx[s], t] = values[s, t]              (ACCUMULATE == 0)
    out[idx[s], t] += values[s, t]             (ACCUMULATE == 1)

`idx` may have any shape S (flattened, numel = Sn); `t` ranges over
the flattened tail `x.shape[1:]` (numel = T).  `out` is contiguous so
the leading-dim stride is exactly T.  Duplicate indices follow torch
semantics: summed when accumulating, last-writer-wins (unspecified
order) otherwise.  The wrapper sums 64-bit integers, and the narrower
ones it widens to them, through `scatter_owner_kernel` instead: not
every device has a 64-bit atomic add.

Index decomposition logic mirrors `index_add_op.py` (FlagGems
lineage, Apache-2.0).
"""

import triton
import nbxtensor._impl.ops._launch_seam  # noqa: F401  this module's launches go through nbxtensor's launcher
import triton.language as tl

from nbxtensor._impl.ops.ew_tile import synthetic, tile_dependent, tile_independent  # noqa: F401  (ops/ew_tile.py)
from nbxtensor._impl.kernel_identity import kernel_identity


#: The contract this kernel enforces: the message the wrapper registers as the kernel's fault code (`backend/faults.fault_channel`).
INDEX_PUT_OOB = "index_put: index out of range"


def _index_put_recipe(S):
    """The synthetic launch of `index_put_kernel` (`ops/ew_synthetic.py`): N = the ladder's count values written into
    an `out` of R rows of T (both small, honouring their specialization): `idx_ptr` holds cdiv(N, T) row indices in
    [0, R) (every one in range: no fault is reported), `out_ptr` is (R - 1) * T + min(N, T) elements (the furthest
    element an in-range row and a tail position below min(N, T) reach), `val_ptr` N values, or the one value
    VAL_SCALAR broadcasts; `fault_ptr` the call site's one-word channel (`backend/faults.fault_channel`), zeroed. The
    grid is the call site's: cdiv(N, tile) on one axis."""
    n = S.n
    t = S.int("T", 3)
    r = S.int("R", 4)
    scalar = bool(S.attr("VAL_SCALAR")[1])
    return ({"N": n, "T": t, "R": r, "idx_ptr": S.index("idx_ptr", -(-n // t), r),
             "out_ptr": S.buf("out_ptr", (r - 1) * t + min(n, t)), "val_ptr": S.buf("val_ptr", 1 if scalar else n),
             "fault_ptr": S.values("fault_ptr", [0])}, None)


_index_put_recipe.count = "N"
_index_put_recipe.description = "index_put(N values into R rows of T, in-range rows)"


@synthetic(_index_put_recipe)
@tile_dependent("duplicate indices write one address (an accumulate, or the last writer)")
@kernel_identity("index_put")
@triton.jit
def index_put_kernel(
    out_ptr, idx_ptr, val_ptr,
    T, N, R, fault_ptr,
    FAULT_CODE: tl.constexpr,
    VAL_SCALAR: tl.constexpr,
    ACCUMULATE: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    """out[idx[off // T], off % T] {=|+=} values[off]  for off < N.

    `R` = rows of `out` (its leading dim). A negative index counts from
    the end (torch semantics); an index still out of [0, R) after that
    is refused by name, through the fault word (`backend/faults.fault_channel`), ARMED on every backend: each out-of-range lane stores its
    code, predicated on that lane, and the word is read at the next sync or device-to-host read. No `debug=True`
    and no `tl.device_assert`: Triton's debug mode also arms its integer-overflow sanitizer over the index
    arithmetic, a hot-path cost (2026-12-03),
    where torch's index_put raises - the FlagGems-lineage kernel wrote
    through it to memory outside the tensor, silently
    (D-GATHER-SCATTER-OOB-SILENT, promoted to correctness 2026-09-02).

    (History: a device assert is discarded on Metal, measured 2026-09-10.) Here
    that was not a wrong value, it was the WRITE ITSELF: the store's mask
    was `off < N` alone, so `dst = row * T + t` with an out-of-range row
    wrote outside the tensor - 8 floats past the end of a 24-float
    tensor in the eight-float reproducer. Two things close it. The
    address is made legal before it is used, so nothing outside the
    tensor is touched in the interval before the refusal arrives (on
    CUDA the assert halts the thread first, so it changes nothing
    there); and `FAULT_CODE`, a compile-time constant, carries the
    refusal itself through the fault word, which `check_device_faults`
    raises on at the next host observation. The wrapper passes 0 where
    the assert is honoured, and then not one instruction of it is
    emitted.
    """
    pid = tl.program_id(0).to(tl.int64)
    off = pid.to(tl.int64) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)   # 64-bit from the program id: the product itself wraps past 2^31 elements (register 58)
    mask = off < N

    s = off // T                       # which index entry (row in idx)
    t = off % T                        # offset within the flattened tail
    row = tl.load(idx_ptr + s, mask=mask, other=0).to(tl.int64)
    row = tl.where(row < 0, row + R, row)
    # Masked lanes loaded `other=0` and are in range by construction.
    row_valid = (row >= 0) & (row < R)
    if FAULT_CODE != 0:
        # Lanes past N loaded `other=0`; they must not report (and `R == 0`
        # would make even row 0 invalid, so `mask` has to gate this).
        _bad = mask & (row_valid == 0)                  # the failing lanes: each stores the code, predicated
        _zero = tl.zeros_like(_bad).to(tl.int32)
        tl.store(fault_ptr + _zero, _zero + FAULT_CODE, mask=_bad)
    # A legal address, so no memory outside the tensor is touched before the
    # refusal is observed. Not a rescue: the run refuses either way.
    dst = tl.where(row_valid, row, 0) * T + t

    if VAL_SCALAR:
        # All lanes read element 0 (off * 0 keeps it a vector for masking).
        v = tl.load(val_ptr + off * 0, mask=mask, other=0.0)
    else:
        v = tl.load(val_ptr + off, mask=mask, other=0.0)

    if ACCUMULATE:
        tl.atomic_add(out_ptr + dst, v, mask=mask & row_valid)
    else:
        tl.store(out_ptr + dst, v, mask=mask & row_valid)
