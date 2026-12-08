"""Device-side MoE token alignment — a stable counting sort, deterministic, linear in the routing's length.

Replaces the host moe_align (D2H of topk_ids -> numpy bincount/scatter -> H2D of tables) with Triton kernels so the
whole routing pipeline stays on device. Two independent wins:

1. Replay eligibility (P-REPLAY-KV-DECODE): the host align was a D2H read of router output per MoE layer per step — a
   structural plan-breaker (recorded H2D tables would replay ONE step's expert choice forever). Device-side, the
   recorded launches recompute the tables from the CURRENT router output at every replay.
2. Sync elimination: 48 D2H round-trips per decode step disappear from the MoE band.

The sort (`launch`, four launches, no atomics):
1. `moe_align_count_kernel` — grid over chunks of CH flat pairs: each program counts its contiguous chunk per expert.
2. `moe_align_scan_kernel` — one program: per expert, the exclusive prefix of the chunk counts (each chunk's base
   rank per expert), the per-expert totals, padded to the block, and their exclusive prefix (the experts' offsets)
   with the padded total.
3. `moe_align_stage2_kernel` — the sentinel fill and each block's owning expert (unchanged).
4. `moe_align_scatter_kernel` — grid over tiles of BLKT pairs: a pair's rank is its chunk's base for its expert plus
   the earlier pairs of the same expert INSIDE its chunk; the pair's index goes to offsets[expert] + rank.
rank(i) = #{j < i : id_j = id_i} is the unique stable-sort position: the token order inside an expert is the
routing's order, the host sort's exactly (the byte gate against the kernels this replaced, whose stage 3 counted the
same number over the WHOLE routing in every program — n^2 compares, 285 ms per launch at n = 229 376 on an M4 Pro).
Here every program's work is bounded by its chunk: count O(CH x BE), scatter O(CH x BLKT), scan O(n / CH x BE).
vLLM's atomic rank assignment is NOT reproduced: atomics permute tokens within an expert run-to-run.

Outputs are sized on the shape-derived worst case min(n * BS, n + E * (BS - 1)) rounded up to BS — the true total lives
ONLY in the device scalar. All launch tuples are constant per shape class by construction.
"""

import triton
import nbxtensor._impl.ops._launch_seam  # noqa: F401  this module's launches go through nbxtensor's launcher
import triton.language as tl

from nbxtensor._impl.ops._configs import fits_shared_memory, nbx_autotune
from nbxtensor._impl.kernel_identity import kernel_identity

#: The flat pairs one counting program owns: the partition of the routing the count, the scan and the scatter share
#: (a result-free choice: any power of two at least the widest tile gives the same integers). 1 024 keeps the scatter's
#: in-chunk walk short (at most 1 024 compares per pair) and the scan's rows few (2 048 at 2 M pairs).
CHUNK = 1024

# The tile widths and warps of each kernel, candidates the certification measures per key. Every candidate computes
# the same integers: the choice is speed only.
_COUNT_CONFIGS = [triton.Config({'BT': bt, 'BF': bf}, num_warps=w, num_stages=1)
                  for bt in (32, 64, 128, 256) for bf in (16, 32, 64, 128, 256) for w in (2, 4, 8)]
_SCAN_CONFIGS = [triton.Config({'BP': bp, 'BF': bf}, num_warps=w, num_stages=1)
                 for bp in (16, 32, 64, 128) for bf in (16, 32, 64, 128, 256) for w in (2, 4, 8)]
_STAGE2_CONFIGS = [triton.Config({'BLK': blk, 'BF': bf}, num_warps=w, num_stages=1)
                   for blk in (64, 128, 256) for bf in (16, 32, 64, 128, 256) for w in (2, 4, 8)]
_SCATTER_CONFIGS = [triton.Config({'BLKT': t, 'BN': bn}, num_warps=w, num_stages=1)
                    for t in (32, 64, 128) for bn in (32, 64, 128) for w in (2, 4, 8)]


def _fits(blocks) -> bool:
    """Whether the kernel's widest int32 block fits the device's shared memory per block (a cross-warp reduction
    stages its block there; Metal, 32 KB: a [128, 128] block asked 65 536 bytes, Qwen3-30B-A3B)."""
    return fits_shared_memory(4 * max(a * b for a, b in blocks))


def _prune_count(configs, named_args, **kwargs):
    """An expert chunk dividing the experts' padded count, a pair tile dividing the chunk, blocks that fit."""
    a = {**named_args, **kwargs}                    # a constexpr arrives among the launch's keywords
    be, ch = int(a['BE']), int(a['CH'])
    return [c for c in configs if c.kwargs['BF'] <= be and c.kwargs['BT'] <= ch
            and _fits(((c.kwargs['BF'], c.kwargs['BT']),))]


def _prune_scan(configs, named_args, **kwargs):
    """An expert chunk dividing the experts' padded count, blocks that fit (the scan's tile and its prefix)."""
    be = int({**named_args, **kwargs}['BE'])
    return [c for c in configs if c.kwargs['BF'] <= be
            and _fits(((c.kwargs['BP'], c.kwargs['BF']), (be, c.kwargs['BF'])))]


def _prune_stage2(configs, named_args, **kwargs):
    """Positions per program a whole number of blocks, an expert chunk dividing the padded count, blocks that fit."""
    a = {**named_args, **kwargs}
    be, bs = int(a['BE']), int(a['BS'])
    return [c for c in configs if c.kwargs['BF'] <= be and c.kwargs['BLK'] % bs == 0
            and _fits(((c.kwargs['BLK'], c.kwargs['BF']),))]


def _prune_scatter(configs, named_args, **kwargs):
    """Tiles dividing the chunk (a tile never straddles two chunks), the rank matrix [BLKT, BN] fits."""
    ch = int({**named_args, **kwargs}['CH'])
    return [c for c in configs if c.kwargs['BLKT'] <= ch and c.kwargs['BN'] <= ch
            and _fits(((c.kwargs['BLKT'], c.kwargs['BN']),))]


@nbx_autotune(configs=_COUNT_CONFIGS, key=['BE', 'E', 'N_BUCKET'],
              prune_configs_by={'early_config_prune': _prune_count}, cache_results=True)
@kernel_identity("moe_align.count")
@triton.jit
def moe_align_count_kernel(
    topk_ids_ptr,        # [n] int64 — flat expert index per (token, k)
    counts_ptr,          # [P, BE] int64 out — pairs of each expert in each chunk
    n,
    N_BUCKET,            # the layer's (token, expert) pairs' class (`launch_keys.moe_align_classes`): the key's (unused here)
    BE: tl.constexpr,    # padded expert count (pow2 >= E)
    E: tl.constexpr,     # true expert count (the key's)
    CH: tl.constexpr,    # pairs per chunk (`CHUNK`)
    BT: tl.constexpr,    # pair tile width (divides CH)
    BF: tl.constexpr,    # expert chunk width (divides BE)
):
    """Grid over chunks: program p counts the pairs [p * CH, min((p + 1) * CH, n)) per expert, in tiles of BT pairs
    and BF experts. Ids outside [0, BE) match no expert; those in [E, BE) are counted in columns the scan never
    reads."""
    pid = tl.program_id(0).to(tl.int64)
    c0 = pid * CH
    c1 = tl.minimum(c0 + CH, n)
    # the loop bound is a count and stays 32-bit (the Metal lowering refuses a 64-bit bound); the addresses stay 64-bit
    span = (c1 - c0).to(tl.int32)
    # a loop, never an unroll: each expert chunk builds its tile, and unrolled BE / BF times a wide tile at few warps
    # compiled for minutes (BE 256, a [256, 64] tile at 2 warps: past a 120 s compile bound on a V100)
    for f0 in range(0, BE, BF):
        f = f0 + tl.arange(0, BF)
        counts = tl.zeros((BF,), dtype=tl.int32)
        for s in range(0, span, BT):
            t = c0 + s + tl.arange(0, BT)
            ids = tl.load(topk_ids_ptr + t, mask=t < c1, other=-1)
            m = (ids[None, :] == f[:, None]) & (t[None, :] < c1)
            counts += tl.sum(m.to(tl.int32), axis=1)
        tl.store(counts_ptr + pid * BE + f, counts.to(tl.int64))


@nbx_autotune(configs=_SCAN_CONFIGS, key=['BS', 'BE', 'E', 'N_BUCKET'],
              prune_configs_by={'early_config_prune': _prune_scan}, cache_results=True)
@kernel_identity("moe_align.scan")
@triton.jit
def moe_align_scan_kernel(
    counts_ptr,          # [P, BE] int64 — the chunks' counts
    base_ptr,            # [P, BE] int64 out — each chunk's base rank per expert (exclusive prefix over chunks)
    offsets_ptr,         # [E] int64 out — exclusive padded starts
    padded_ptr,          # [E] int64 out — per-expert padded count
    num_post_pad_ptr,    # [1] int64 out — total padded entries
    P,                   # chunks
    N_BUCKET,            # the autotune key's length class (unused in the body)
    BS: tl.constexpr,    # block size (fused kernel BLOCK_SIZE_M)
    BE: tl.constexpr,
    E: tl.constexpr,
    BP: tl.constexpr,    # chunk rows per step
    BF: tl.constexpr,    # expert chunk width (divides BE)
):
    """Single program, over expert chunks of BF: the chunks' counts read BP rows at a time, their exclusive prefix
    down the chunks stored as the bases, the running totals carried; then, as the replaced stage 1 did from the
    pairs, the padded counts and their exclusive prefix over the experts (a masked triangular sum) and the total."""
    e = tl.arange(0, BE)
    excl = tl.zeros((BE,), dtype=tl.int32)
    total = tl.sum(tl.zeros((BF,), dtype=tl.int32), axis=0)
    for f0 in range(0, BE, BF):                     # a loop, never an unroll (the count's note)
        f = f0 + tl.arange(0, BF)
        running = tl.zeros((BF,), dtype=tl.int32)
        for p0 in range(0, P, BP):
            p = p0 + tl.arange(0, BP)
            m = (p < P)[:, None]
            at = p[:, None].to(tl.int64) * BE + f[None, :]
            c = tl.load(counts_ptr + at, mask=m, other=0).to(tl.int32)
            tl.store(base_ptr + at, (running[None, :] + tl.cumsum(c, axis=0) - c).to(tl.int64), mask=m)
            running += tl.sum(c, axis=0)
        padded = ((running + BS - 1) // BS) * BS
        mask_f = f < E
        tl.store(padded_ptr + f, padded.to(tl.int64), mask=mask_f)
        total += tl.sum(tl.where(mask_f, padded, 0), axis=0)
        tri = f[None, :] < e[:, None]
        excl += tl.sum(tl.where(tri, padded[None, :], 0), axis=1)
    tl.store(offsets_ptr + e, excl.to(tl.int64), mask=e < E)
    tl.store(num_post_pad_ptr, total.to(tl.int64))


@nbx_autotune(configs=_STAGE2_CONFIGS, key=['BS', 'BE', 'E', 'N_BUCKET'],
              prune_configs_by={'early_config_prune': _prune_stage2}, cache_results=True)
@kernel_identity("moe_align.stage2")
@triton.jit
def moe_align_stage2_kernel(
    offsets_ptr,         # [E] int64
    padded_ptr,          # [E] int64
    sorted_ids_ptr,      # [max_total] int64 out — sentinel-filled here
    expert_ids_ptr,      # [max_blocks] int64 out — expert per block, -1 pad
    n,
    max_total,
    N_BUCKET,            # the autotune key's length class (unused in the body)
    BS: tl.constexpr,
    BE: tl.constexpr,
    E: tl.constexpr,
    BLK: tl.constexpr,   # positions per program (multiple of BS)
    BF: tl.constexpr,    # expert chunk width (divides BE)
):
    """Grid over output positions: sentinel-fill sorted ids and resolve
    each block's owning expert (offsets[e] <= block_start < offsets[e]
    + padded[e]); blocks past the true total get -1 and are skipped by
    the fused kernels' num_tokens_post_padded early-exit anyway. The
    experts are read in chunks of BF ([BLK, BF] blocks, the key's certified
    configuration among those that fit, as stage 1)."""
    pid = tl.program_id(0).to(tl.int64)
    p = pid * BLK + tl.arange(0, BLK)
    in_p = p < max_total
    tl.store(sorted_ids_ptr + p, tl.zeros((BLK,), dtype=tl.int64) + n,
             mask=in_p)
    b = p // BS
    pb = (b * BS).to(tl.int64)
    eid = tl.zeros((BLK,), dtype=tl.int32)
    hits = tl.zeros((BLK,), dtype=tl.int32)
    for f0 in range(0, BE, BF):                     # a loop, never an unroll (the count's note)
        e = f0 + tl.arange(0, BF)
        mask_e = e < E
        offs = tl.load(offsets_ptr + e, mask=mask_e, other=0)
        padd = tl.load(padded_ptr + e, mask=mask_e, other=0)
        m = (pb[:, None] >= offs[None, :]) \
            & (pb[:, None] < (offs + padd)[None, :]) & mask_e[None, :]
        eid += tl.sum(tl.where(m, e[None, :], 0), axis=1)
        hits += tl.sum(m.to(tl.int32), axis=1)
    eid = tl.where(hits > 0, eid, -1)
    write_b = in_p & (p % BS == 0)
    tl.store(expert_ids_ptr + b, eid.to(tl.int64), mask=write_b)


@nbx_autotune(configs=_SCATTER_CONFIGS, key=['E', 'N_BUCKET'],
              prune_configs_by={'early_config_prune': _prune_scatter}, cache_results=True)
@kernel_identity("moe_align.scatter")
@triton.jit
def moe_align_scatter_kernel(
    topk_ids_ptr,        # [n] int64
    base_ptr,            # [P, BE] int64 — each chunk's base rank per expert
    offsets_ptr,         # [E] int64
    sorted_ids_ptr,      # [max_total] int64 — scatter over the sentinels
    n,
    N_BUCKET,            # the autotune key's length class (unused in the body)
    BE: tl.constexpr,
    E: tl.constexpr,     # true expert count (out-of-range ids skipped, mirroring the host scatter's bounds check)
    CH: tl.constexpr,    # pairs per chunk (`CHUNK`, the count's partition)
    BLKT: tl.constexpr,  # pairs per program (divides CH)
    BN: tl.constexpr,    # comparison chunk width
):
    """Grid over tiles of pairs: rank = the chunk's base for the pair's expert + #earlier pairs of the same expert in
    the chunk -> scatter the pair's index to offsets[expert] + rank. Order-preserving, no atomics. MUST launch after
    stage 2 (stream-serialized): it overwrites sentinel positions."""
    pid = tl.program_id(0).to(tl.int64)
    t0 = pid * BLKT
    i = t0 + tl.arange(0, BLKT)
    in_i = i < n
    my = tl.load(topk_ids_ptr + i, mask=in_i, other=-1)
    in_i = in_i & (my >= 0) & (my < E)
    chunk = t0 // CH
    rank = tl.load(base_ptr + chunk * BE + my, mask=in_i, other=0).to(tl.int32)
    lo = chunk * CH
    # the loop bound is a count and stays 32-bit (the Metal lowering refuses a 64-bit bound); the addresses stay 64-bit
    span = (t0 + BLKT - lo).to(tl.int32)
    for s in range(0, span, BN):
        j = lo + s + tl.arange(0, BN)
        idj = tl.load(topk_ids_ptr + j, mask=j < n, other=-2)
        m = (idj[None, :] == my[:, None]) & (j[None, :] < i[:, None])
        rank += tl.sum(m.to(tl.int32), axis=1)
    off_e = tl.load(offsets_ptr + my, mask=in_i, other=0)
    pos = off_e + rank
    tl.store(sorted_ids_ptr + pos, i.to(tl.int64), mask=in_i)


def launch(ids, counts, base, offsets, padded, sorted_ids, expert_ids, num_post_pad, n, max_total, BS, BE, E, nb,
           CH=CHUNK):
    """The four launches of the alignment on the caller's buffers (any the launcher takes): `ids` [n] int64, the
    workspaces `counts` and `base` [cdiv(n, CH) * BE] int64 and `offsets`, `padded` [E] int64; the outputs
    `sorted_ids` [max_total], `expert_ids` [max_total // BS], `num_post_pad` [1], all int64. `nb` is the keys' length
    class (`launch_keys.moe_align_classes`); `CH` the chunk (the library's `CHUNK`; a test may give another power of
    two, the integers are the same)."""
    P = triton.cdiv(n, CH)
    moe_align_count_kernel[(P,)](ids, counts, n, nb, BE=BE, E=E, CH=CH)
    moe_align_scan_kernel[(1,)](counts, base, offsets, padded, num_post_pad, P, nb, BS=BS, BE=BE, E=E)
    moe_align_stage2_kernel[lambda META: (triton.cdiv(max_total, META["BLK"]),)](
        offsets, padded, sorted_ids, expert_ids, n, max_total, nb, BS=BS, BE=BE, E=E)
    moe_align_scatter_kernel[lambda META: (triton.cdiv(n, META["BLKT"]),)](
        ids, base, offsets, sorted_ids, n, nb, BE=BE, E=E, CH=CH)
