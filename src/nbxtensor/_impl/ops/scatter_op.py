# Rewritten by NeuroBrix (Copyright NeuroBrix, Apache-2.0); derived from FlagGems (Apache-2.0), original notice kept
# Change: rewritten as a pure Triton kernel with no PyTorch import.
# Original notice: the provenance statement in the docstring below, unchanged, and THIRD_PARTY_NOTICES.md.
"""Scatter along dim - pure @triton.jit kernel.

Approach from FlagGems: work on flattened index space. For each element,
decompose into (outer, dim, inner), load the scatter index, then store
(or atomic_add) into the destination at the indexed position.

scatter: dst[outer][index[outer][dim][inner]][inner] = src[outer][dim][inner]
scatter_add: dst[...] += src[...]
"""

import triton
import nbxtensor._impl.ops._launch_seam  # noqa: F401  this module's launches go through nbxtensor's launcher
import triton.language as tl

from nbxtensor._impl.ops.ew_tile import synthetic, tile_dependent, tile_independent  # noqa: F401  (ops/ew_tile.py)
from nbxtensor._impl.kernel_identity import kernel_identity

#: The contracts these kernels enforce: aten's 0 <= index < size along `dim` (an index outside is refused, never
#: wrapped, never written past the output), each the message the wrapper registers as the kernel's fault code (`backend/faults.fault_channel`).
SCATTER_OOB = "scatter: index out of range"
SCATTER_ADD_OOB = "scatter_add: index out of range"
SCATTER_REDUCE_OOB = "scatter_reduce: index out of range"



def _merged_stride(t, dims, ishape):
    """The one stride walking `dims` (flattened over the index's extents) through `t`, or None when none does."""
    live = [d for d in dims if ishape[d] > 1]
    if not live:
        return 0
    step = t.stride(live[-1])
    for d in live:
        inside = 1
        for e in range(d + 1, live[-1] + 1):
            inside *= ishape[e]
        if t.stride(d) != step * inside:
            return None
    return step


def reached_region(t, dim, index, bounded_on_dim=False):
    """The view of `t` an `index` smaller than it on dims other than `dim` can reach (on `dim` too when
    `bounded_on_dim`), when no single stride a group walks `t` itself; None when `collapsed_strides` answers for `t`,
    by its strides or by its refusal of an index larger than `t`. A contiguous copy of the view is always walked: its
    extents are the index's own on every dim of both groups."""
    n, ishape = index.ndim, tuple(index.shape)
    if t.ndim != n or any(ishape[d] > t.shape[d] for d in range(n) if d != dim or bounded_on_dim):
        return None
    if None not in (_merged_stride(t, range(dim), ishape), _merged_stride(t, range(dim + 1, n), ishape)):
        return None
    for d in range(n):
        if d != dim:
            t = t.narrow(d, 0, ishape[d])
    return t


def collapsed_strides(t, dim, index, op="scatter", bounded_on_dim=False):
    """The (outer, dim, inner) strides of the operand `t` as the kernels of this file (and gather's) address it: the
    walk is the INDEX's own positions, its flat position decomposed into outer (every dim before `dim`, flattened over
    the index's extents), dim, and inner (every dim after, flattened over the index's extents), and `t` is reached
    through its own strides at the index's coordinates. aten's contract: index.size(d) <= t.size(d) on every d other
    than `dim` (on `dim` too when `bounded_on_dim`, scatter's src). A collapsed group of dims is addressed by one stride
    exactly when `t`'s offset over it is linear in the flattened index position: an index dim of extent 1 always sits
    at 0 and costs nothing, so the group's stride is `t`'s stride on its innermost dim of index extent > 1, and every
    other such dim must step `t` by that stride times the index extents inside it. On a contiguous `t` that means: the
    same extent as the index on every dim after the group's outermost dim of index extent > 1, up to its innermost one.
    A layout breaking it (for example dim 2, index (2, 2, 1, 2) of (2, 3, 3, 2)) cannot be walked by the merged
    arithmetic and is refused by name, never addressed wrongly: the wrappers walk its `reached_region` instead."""
    n = index.ndim
    shape, ishape = tuple(t.shape), tuple(index.shape)
    if t.ndim != n or any(ishape[d] > shape[d] for d in range(n) if d != dim or bounded_on_dim):
        raise RuntimeError(
            f"ZERO FALLBACK: {op} along dim {dim} reaches a tensor of shape {shape} through an index of shape {ishape}:"
            f" the index must have the tensor's rank and no larger an extent on any dim"
            f"{'' if bounded_on_dim else f' other than {dim}'}")

    outer, inner = _merged_stride(t, range(dim), ishape), _merged_stride(t, range(dim + 1, n), ishape)
    if outer is None or inner is None:
        group = "before" if outer is None else "after"
        raise RuntimeError(
            f"ZERO FALLBACK: {op} along dim {dim} cannot walk a tensor of shape {shape} (strides "
            f"{tuple(t.stride(d) for d in range(n))}) through an index of shape {ishape}: on the dims {group} {dim} "
            f"the tensor's extent differs from the index's after the group's outermost dim of index extent > 1, so no "
            f"single (outer, dim, inner) stride addresses it exactly")
    return outer, t.stride(dim), inner


def _scatter_recipe(S):
    """The synthetic launch of the scatter kernels of this file - one signature: `scatter_kernel`, `scatter_add_kernel`,
    `scatter_reduce_amax_kernel`, `scatter_reduce_amin_kernel` (`ops/ew_synthetic.py`): N = the ladder's count
    positions of the index and of the source, read as (outer, dim_size, inner_size) with dim_size and inner_size small
    and honouring their specialization (outer = cdiv(N, dim_size * inner_size), the last outer slab partial, as N's
    own tail); `index` and `src` laid out over (outer, dim_size, inner_size), `out` over (outer,
    SYNTH_INDEXED_EXTENT, inner_size), each through its stride parameters (`gather_op.radix_strides`). Each buffer's
    extent is 1 + the largest offset the kernel forms over its N positions (`gather_op.flat_reach`), the output's
    with the largest index an in-range index can take; every index drawn in [0, SYNTH_INDEXED_EXTENT), the bound
    `index_bound` that extent. The grid is the call site's: cdiv(N, tile) on one axis."""
    from nbxtensor._impl.ops.gather_op import SYNTH_INDEXED_EXTENT, flat_reach, outer_kept_at_zero, radix_strides
    n, k = S.n, SYNTH_INDEXED_EXTENT
    bound = S.int("index_bound", k)     # the variant's own specialization of the bound; every index drawn below it
    inner = S.int("inner_size", 3)
    dim = S.int("dim_size", 2)
    inner = outer_kept_at_zero(S, ["idx_stride_outer", "src_stride_outer", "out_stride_outer"], inner, dim)
    outer = -(-n // (dim * inner))
    io, idd, ii = radix_strides(S, ["idx_stride_outer", "idx_stride_dim", "idx_stride_inner"], [outer, dim, inner])
    so, sd, si = radix_strides(S, ["src_stride_outer", "src_stride_dim", "src_stride_inner"], [outer, dim, inner])
    oo, ok, oi = radix_strides(S, ["out_stride_outer", "out_dim_stride", "out_stride_inner"], [outer, k, inner])
    args = {"N": n, "outer_size": S.int("outer_size", outer), "dim_size": dim, "inner_size": inner,
            "idx_stride_outer": io, "idx_stride_dim": idd, "idx_stride_inner": ii,
            "src_stride_outer": so, "src_stride_dim": sd, "src_stride_inner": si,
            "out_stride_outer": oo, "out_dim_stride": ok, "out_stride_inner": oi, "index_bound": bound}
    args["index"] = S.index("index", flat_reach(n, dim, inner, io, idd, ii), min(k, bound))
    args["src"] = S.buf("src", flat_reach(n, dim, inner, so, sd, si))
    args["out"] = S.buf("out", flat_reach(n, dim, inner, oo, 0, oi) + (k - 1) * ok)
    return args, None


_scatter_recipe.count = "N"
_scatter_recipe.description = "scatter(N over (outer, dim_size, inner_size), indices < 3)"


@synthetic(_scatter_recipe)
@tile_dependent("duplicate indices write one address: the last writer wins, an order")
@kernel_identity("scatter")
@triton.jit
def scatter_kernel(
    src, index, out,
    N,
    out_dim_stride,
    src_stride_outer, src_stride_dim, src_stride_inner,
    idx_stride_outer, idx_stride_dim, idx_stride_inner,
    out_stride_outer, out_stride_inner,
    outer_size, dim_size, inner_size,
    index_bound, fault_ptr,
    FAULT_CODE: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    """Scatter: out[outer][index_val][inner] = src[outer][dim][inner]."""
    pid = tl.program_id(0).to(tl.int64)
    offset = pid.to(tl.int64) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)   # 64-bit from the program id: the product itself wraps past 2^31 elements (register 58)
    mask = offset < N

    inner_idx = offset % inner_size
    temp = offset // inner_size
    dim_idx = temp % dim_size
    outer_idx = temp // dim_size

    # Load scatter index
    idx_offset = outer_idx * idx_stride_outer + dim_idx * idx_stride_dim + inner_idx * idx_stride_inner
    cur_index = tl.load(index + idx_offset, mask=mask, other=0)
    # aten's contract 0 <= index < index_bound (the output's extent on dim). A lane outside is refused by name through
    # the fault word, armed on every backend (`backend/faults.fault_channel`: no debug=True, no device assert), and is
    # masked off so nothing is written past the output before the refusal arrives at the next sync.
    in_range = (cur_index >= 0) & (cur_index < index_bound)
    if FAULT_CODE != 0:
        _bad = mask & (in_range == 0)                  # the failing lanes: each stores the code, predicated
        _zero = tl.zeros_like(_bad).to(tl.int32)
        tl.store(fault_ptr + _zero, _zero + FAULT_CODE, mask=_bad)
    mask = mask & in_range

    # Load source value
    src_offset = outer_idx * src_stride_outer + dim_idx * src_stride_dim + inner_idx * src_stride_inner
    val = tl.load(src + src_offset, mask=mask, other=0.0)

    # Store to output at scattered position
    out_offset = outer_idx * out_stride_outer + cur_index * out_dim_stride + inner_idx * out_stride_inner
    tl.store(out + out_offset, val, mask=mask)

@synthetic(_scatter_recipe)
@tile_dependent("two lanes may add into one address (an atomic accumulate)")
@kernel_identity("scatter.add")
@triton.jit
def scatter_add_kernel(
    src, index, out,
    N,
    out_dim_stride,
    src_stride_outer, src_stride_dim, src_stride_inner,
    idx_stride_outer, idx_stride_dim, idx_stride_inner,
    out_stride_outer, out_stride_inner,
    outer_size, dim_size, inner_size,
    index_bound, fault_ptr,
    FAULT_CODE: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    """Scatter add: out[outer][index_val][inner] += src[outer][dim][inner]."""
    pid = tl.program_id(0).to(tl.int64)
    offset = pid.to(tl.int64) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)   # 64-bit from the program id: the product itself wraps past 2^31 elements (register 58)
    mask = offset < N

    inner_idx = offset % inner_size
    temp = offset // inner_size
    dim_idx = temp % dim_size
    outer_idx = temp // dim_size

    idx_offset = outer_idx * idx_stride_outer + dim_idx * idx_stride_dim + inner_idx * idx_stride_inner
    cur_index = tl.load(index + idx_offset, mask=mask, other=0)
    # aten's contract 0 <= index < index_bound (the output's extent on dim). A lane outside is refused by name through
    # the fault word, armed on every backend (`backend/faults.fault_channel`: no debug=True, no device assert), and is
    # masked off so nothing is written past the output before the refusal arrives at the next sync.
    in_range = (cur_index >= 0) & (cur_index < index_bound)
    if FAULT_CODE != 0:
        _bad = mask & (in_range == 0)                  # the failing lanes: each stores the code, predicated
        _zero = tl.zeros_like(_bad).to(tl.int32)
        tl.store(fault_ptr + _zero, _zero + FAULT_CODE, mask=_bad)
    mask = mask & in_range

    src_offset = outer_idx * src_stride_outer + dim_idx * src_stride_dim + inner_idx * src_stride_inner
    val = tl.load(src + src_offset, mask=mask, other=0.0)

    out_offset = outer_idx * out_stride_outer + cur_index * out_dim_stride + inner_idx * out_stride_inner
    tl.atomic_add(out + out_offset, val, mask=mask)

# ═══════════════════════════════════════════════════════════════════════════════
# scatter_reduce kernels - amax, amin using Triton native atomics
# ═══════════════════════════════════════════════════════════════════════════════

@synthetic(_scatter_recipe)
@tile_dependent("two lanes may reduce into one address (an atomic max)")
@kernel_identity("scatter.reduce_amax")
@triton.jit
def scatter_reduce_amax_kernel(
    src, index, out,
    N,
    out_dim_stride,
    src_stride_outer, src_stride_dim, src_stride_inner,
    idx_stride_outer, idx_stride_dim, idx_stride_inner,
    out_stride_outer, out_stride_inner,
    outer_size, dim_size, inner_size,
    index_bound, fault_ptr,
    FAULT_CODE: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    """scatter_reduce with reduce='amax': atomic max."""
    pid = tl.program_id(0).to(tl.int64)
    offset = pid.to(tl.int64) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)   # 64-bit from the program id: the product itself wraps past 2^31 elements (register 58)
    mask = offset < N

    inner_idx = offset % inner_size
    temp = offset // inner_size
    dim_idx = temp % dim_size
    outer_idx = temp // dim_size

    idx_offset = outer_idx * idx_stride_outer + dim_idx * idx_stride_dim + inner_idx * idx_stride_inner
    cur_index = tl.load(index + idx_offset, mask=mask, other=0)
    # aten's contract 0 <= index < index_bound (the output's extent on dim). A lane outside is refused by name through
    # the fault word, armed on every backend (`backend/faults.fault_channel`: no debug=True, no device assert), and is
    # masked off so nothing is written past the output before the refusal arrives at the next sync.
    in_range = (cur_index >= 0) & (cur_index < index_bound)
    if FAULT_CODE != 0:
        _bad = mask & (in_range == 0)                  # the failing lanes: each stores the code, predicated
        _zero = tl.zeros_like(_bad).to(tl.int32)
        tl.store(fault_ptr + _zero, _zero + FAULT_CODE, mask=_bad)
    mask = mask & in_range

    src_offset = outer_idx * src_stride_outer + dim_idx * src_stride_dim + inner_idx * src_stride_inner
    val = tl.load(src + src_offset, mask=mask, other=0.0)

    out_offset = outer_idx * out_stride_outer + cur_index * out_dim_stride + inner_idx * out_stride_inner
    tl.atomic_max(out + out_offset, val, mask=mask)

@synthetic(_scatter_recipe)
@tile_dependent("two lanes may reduce into one address (an atomic min)")
@kernel_identity("scatter.reduce_amin")
@triton.jit
def scatter_reduce_amin_kernel(
    src, index, out,
    N,
    out_dim_stride,
    src_stride_outer, src_stride_dim, src_stride_inner,
    idx_stride_outer, idx_stride_dim, idx_stride_inner,
    out_stride_outer, out_stride_inner,
    outer_size, dim_size, inner_size,
    index_bound, fault_ptr,
    FAULT_CODE: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    """scatter_reduce with reduce='amin': atomic min."""
    pid = tl.program_id(0).to(tl.int64)
    offset = pid.to(tl.int64) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)   # 64-bit from the program id: the product itself wraps past 2^31 elements (register 58)
    mask = offset < N

    inner_idx = offset % inner_size
    temp = offset // inner_size
    dim_idx = temp % dim_size
    outer_idx = temp // dim_size

    idx_offset = outer_idx * idx_stride_outer + dim_idx * idx_stride_dim + inner_idx * idx_stride_inner
    cur_index = tl.load(index + idx_offset, mask=mask, other=0)
    # aten's contract 0 <= index < index_bound (the output's extent on dim). A lane outside is refused by name through
    # the fault word, armed on every backend (`backend/faults.fault_channel`: no debug=True, no device assert), and is
    # masked off so nothing is written past the output before the refusal arrives at the next sync.
    in_range = (cur_index >= 0) & (cur_index < index_bound)
    if FAULT_CODE != 0:
        _bad = mask & (in_range == 0)                  # the failing lanes: each stores the code, predicated
        _zero = tl.zeros_like(_bad).to(tl.int32)
        tl.store(fault_ptr + _zero, _zero + FAULT_CODE, mask=_bad)
    mask = mask & in_range

    src_offset = outer_idx * src_stride_outer + dim_idx * src_stride_dim + inner_idx * src_stride_inner
    val = tl.load(src + src_offset, mask=mask, other=0.0)

    out_offset = outer_idx * out_stride_outer + cur_index * out_dim_stride + inner_idx * out_stride_inner
    tl.atomic_min(out + out_offset, val, mask=mask)


# ═══════════════════════════════════════════════════════════════════════════════
# scatter_add / scatter_reduce without atomics - one owner per output cell
# ═══════════════════════════════════════════════════════════════════════════════

#: The modes of `scatter_owner_kernel`, its MODE constexpr.
OWNER_MODES = {"sum": 0, "add": 0, "amax": 1, "amin": 2, "prod": 3}

#: The dtypes the scatter accumulations reduce by `scatter_owner_kernel`: 64-bit integers. A device without 64-bit
#: atomics cannot compile the atomic kernels for them (Metal: no 64-bit atomic add, "PassManager::run failed"), and an
#: integer sum, maximum or minimum is exact whatever the order, so the owner fold gives the atomic kernels' answer on
#: every device that has them: one path, no device test.
OWNER_DTYPES = ("int64",)

#: The dtypes whose maximum and minimum are reduced by `scatter_owner_kernel` too: the 16-bit floats. Triton has no
#: atomic maximum or minimum on them (`tl.atomic_max`: a 16-bit element is refused at the compile), and an extremum is
#: exact whatever the order. Their sum keeps the atomic kernel, whose 16-bit add exists.
OWNER_EXTREMUM_DTYPES = ("float16", "bfloat16")


def reduced_by_owner(mode: str, dtype: str) -> bool:
    """Whether a scatter that reduces `dtype` (its library name) by `mode` runs one owner per output cell."""
    return mode == "prod" or dtype in OWNER_DTYPES or (OWNER_MODES[mode] != OWNER_MODES["sum"] and dtype in OWNER_EXTREMUM_DTYPES)


def _scatter_owner_recipe(S):
    """The synthetic launch of `scatter_owner_kernel` (`ops/ew_synthetic.py`): inner_size = the ladder's count, 2
    outer slabs in the grid, dim_size source positions and index_bound destinations (small, honouring their
    specialization). `index` and `src` are laid out over (outer, dim_size, inner_size), `out` over (outer, index_bound,
    inner_size), each through its stride parameters (`gather_op.radix_strides`), every index drawn in
    [0, index_bound). Each buffer's extent is 1 + the largest offset the kernel forms, in closed form (every stride
    positive): `index` over `outer_size` slabs, because the first program's out-of-range scan reads all of them, `src`
    and `out` over the grid's slabs. A wide value the kernel dereferences thus sizes a buffer past `SMALL` and the
    variant is refused by name. The grid is the call site's: outer * index_bound x cdiv(inner_size, tile) on one
    axis."""
    from nbxtensor._impl.ops.elementwise_launch import per_tile
    from nbxtensor._impl.ops.gather_op import radix_strides
    inner, outer = S.n, 2
    dim = S.int("dim_size", 3)
    bound = S.int("index_bound", 2)
    slabs = S.int("outer_size", outer)
    io, idd, ii = radix_strides(S, ["idx_stride_outer", "idx_stride_dim", "idx_stride_inner"], [outer, dim, inner])
    so, sd, si = radix_strides(S, ["src_stride_outer", "src_stride_dim", "src_stride_inner"], [outer, dim, inner])
    oo, ok, oi = radix_strides(S, ["out_stride_outer", "out_dim_stride", "out_stride_inner"], [outer, bound, inner])

    def reach(n_outer, n_dim, s_outer, s_dim, s_inner):
        return (int(n_outer) - 1) * s_outer + (int(n_dim) - 1) * s_dim + (int(inner) - 1) * s_inner + 1

    args = {"outer_size": slabs, "dim_size": dim, "inner_size": inner, "index_bound": bound,
            "idx_stride_outer": io, "idx_stride_dim": idd, "idx_stride_inner": ii,
            "src_stride_outer": so, "src_stride_dim": sd, "src_stride_inner": si,
            "out_stride_outer": oo, "out_dim_stride": ok, "out_stride_inner": oi}
    args["index"] = S.index("index", reach(max(outer, slabs), dim, io, idd, ii), bound)
    args["src"] = S.buf("src", reach(outer, dim, so, sd, si))
    args["out"] = S.buf("out", reach(outer, bound, oo, ok, oi))
    return args, (per_tile(inner, times=outer * bound),)


_scatter_owner_recipe.count = "inner_size"
_scatter_owner_recipe.description = "scatter_owner(inner_size, outer 2 x index_bound destinations, dim_size sources)"


@synthetic(_scatter_owner_recipe)
@tile_independent
@kernel_identity("scatter.owner")
@triton.jit
def scatter_owner_kernel(
    src, index, out,
    outer_size, dim_size, inner_size, index_bound,
    src_stride_outer, src_stride_dim, src_stride_inner,
    idx_stride_outer, idx_stride_dim, idx_stride_inner,
    out_stride_outer, out_dim_stride, out_stride_inner,
    fault_ptr,
    FAULT_CODE: tl.constexpr,
    MODE: tl.constexpr,
    INNER_BLOCK: tl.constexpr,
):
    """One program == one (outer, destination, inner-tile) cell of `out`, which already holds the starting values:

    out[o, d, i] = reduce(out[o, d, i], src[o, m, i] for every m, ascending, with index[o, m, i] == d)

    MODE 0 sums, 1 keeps the maximum, 2 the minimum (a NaN met is the result, as aten's). No atomics: the program owning
    a cell is the only one writing it.
    A cell of `out` past the index's inner extent is never a destination and is not touched."""
    n_tiles = (inner_size + INNER_BLOCK - 1) // INNER_BLOCK
    pid = tl.program_id(0).to(tl.int64)
    tile = pid % n_tiles
    tmp = pid // n_tiles
    d = tmp % index_bound
    o = tmp // index_bound

    inner = tile * INNER_BLOCK + tl.arange(0, INNER_BLOCK)
    live = inner < inner_size

    # aten's contract 0 <= index < index_bound: a source whose destination lies outside has no owner and would be
    # dropped. It is refused by name through the fault word, armed on every backend: ONE program (the first cell)
    # scans the whole index once, INNER_BLOCK positions at a time, each failing position storing the code.
    if FAULT_CODE != 0:
        if pid == 0:
            n = outer_size * dim_size * inner_size
            for f0 in range(0, n, INNER_BLOCK):
                f = f0 + tl.arange(0, INNER_BLOCK).to(tl.int64)
                ok = f < n
                fi = f % inner_size
                ft = f // inner_size
                at = (ft // dim_size) * idx_stride_outer + (ft % dim_size) * idx_stride_dim + fi * idx_stride_inner
                v = tl.load(index + at, mask=ok, other=0).to(tl.int64)
                _bad = ok & ((v < 0) | (v >= index_bound))
                _zero = tl.zeros_like(_bad).to(tl.int32)
                tl.store(fault_ptr + _zero, _zero + FAULT_CODE, mask=_bad)

    out_at = o * out_stride_outer + d * out_dim_stride + inner * out_stride_inner
    acc = tl.load(out + out_at, mask=live, other=0)
    idx_o = o * idx_stride_outer + inner * idx_stride_inner
    src_o = o * src_stride_outer + inner * src_stride_inner
    for m in range(0, dim_size):
        dest = tl.load(index + idx_o + m * idx_stride_dim, mask=live, other=-1).to(tl.int64)
        hit = live & (dest == d)
        v = tl.load(src + src_o + m * src_stride_dim, mask=hit, other=0)
        if MODE == 0:
            r = acc + v
        elif MODE == 1:
            r = tl.maximum(acc, v, tl.PropagateNan.ALL)
        elif MODE == 2:
            r = tl.minimum(acc, v, tl.PropagateNan.ALL)
        else:
            r = acc * v
        acc = tl.where(hit, r.to(acc.dtype), acc)          # Triton's extremum of two bf16 is an fp32
    tl.store(out + out_at, acc, mask=live)
