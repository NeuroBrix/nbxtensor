"""The routing alignment AS IT WAS before the stable counting sort (nbxtensor main 2298755, `ops/moe_align.py`), kept
here frozen as the reference the replacement is met BYTE FOR BYTE against: stage 1 (one program, per-expert counts,
padded counts, exclusive offsets) and stage 3 (each token ranked among ALL earlier tokens of its expert: n^2 compares),
copied verbatim but for the tuning decorator (one configuration given at the launch; every configuration computes the
same integers). Stage 2 is the library's own, unchanged by the replacement, looked up on the module at each launch so
a test can pin it. Also: the routing draw and the plain numpy reference (a stable argsort) both tests use."""
import numpy as np
import triton
import triton.language as tl

import nbxtensor._impl.ops._launch_seam  # noqa: F401  launches through nbxtensor's launcher on a device
from nbxtensor._impl.ops import moe_align as MA


@triton.jit
def before_stage1_kernel(topk_ids_ptr, offsets_ptr, padded_ptr, num_post_pad_ptr, n, N_BUCKET,
                         BS: tl.constexpr, BE: tl.constexpr, E: tl.constexpr, BT: tl.constexpr, BF: tl.constexpr):
    e = tl.arange(0, BE)
    excl = tl.zeros((BE,), dtype=tl.int32)
    total = tl.sum(tl.zeros((BF,), dtype=tl.int32), axis=0)
    for f0 in tl.static_range(0, BE, BF):
        f = f0 + tl.arange(0, BF)
        counts = tl.zeros((BF,), dtype=tl.int32)
        for start in range(0, n, BT):
            t = start + tl.arange(0, BT)
            ids = tl.load(topk_ids_ptr + t, mask=t < n, other=-1)
            m = (ids[None, :] == f[:, None]) & (t[None, :] < n)
            counts += tl.sum(m.to(tl.int32), axis=1)
        padded = ((counts + BS - 1) // BS) * BS
        mask_f = f < E
        tl.store(padded_ptr + f, padded.to(tl.int64), mask=mask_f)
        total += tl.sum(tl.where(mask_f, padded, 0), axis=0)
        tri = f[None, :] < e[:, None]
        excl += tl.sum(tl.where(tri, padded[None, :], 0), axis=1)
    tl.store(offsets_ptr + e, excl.to(tl.int64), mask=e < E)
    tl.store(num_post_pad_ptr, total.to(tl.int64))


@triton.jit
def before_stage3_kernel(topk_ids_ptr, offsets_ptr, sorted_ids_ptr, n, N_BUCKET,
                         E: tl.constexpr, BLKT: tl.constexpr, BN: tl.constexpr):
    pid = tl.program_id(0).to(tl.int64)
    i = pid * BLKT + tl.arange(0, BLKT)
    in_i = i < n
    my = tl.load(topk_ids_ptr + i, mask=in_i, other=-1)
    in_i = in_i & (my >= 0) & (my < E)
    rank = tl.zeros((BLKT,), dtype=tl.int32)
    for start in range(0, n, BN):
        j = start + tl.arange(0, BN)
        idj = tl.load(topk_ids_ptr + j, mask=j < n, other=-2)
        m = (idj[None, :] == my[:, None]) & (j[None, :] < i[:, None])
        rank += tl.sum(m.to(tl.int32), axis=1)
    off_e = tl.load(offsets_ptr + my, mask=in_i, other=0)
    pos = off_e + rank
    tl.store(sorted_ids_ptr + pos, i.to(tl.int64), mask=in_i)


# The launcher routes a kernel by the module it was written in (`launcher._is_ours`); these were written in
# `nbxtensor._impl.ops.moe_align` and keep that home, so a device launch takes the library's own path as they did.
for _k in (before_stage1_kernel, before_stage3_kernel):
    _k.fn.__module__ = "nbxtensor._impl.ops.moe_align"


def launch_before(ids, offsets, padded, npad, sorted_ids, expert_ids, n, max_total, BS, BE, E, nb,
                  s1=(32, 16, 4), s3=(32, 32, 2)):
    """The three launches as the wrapper made them before; s1 = (BT, BF, warps), s3 = (BLKT, BN, warps) (s3's
    default is the Apple 1M class's certified choice)."""
    bt, bf, w1 = s1
    before_stage1_kernel[(1,)](ids, offsets, padded, npad, n, nb, BS=BS, BE=BE, E=E, BT=bt, BF=min(bf, BE),
                               num_warps=w1, num_stages=1)
    MA.moe_align_stage2_kernel[lambda META: (triton.cdiv(max_total, META["BLK"]),)](
        offsets, padded, sorted_ids, expert_ids, n, max_total, nb, BS=BS, BE=BE, E=E)
    blkt, bn, w3 = s3
    before_stage3_kernel[(triton.cdiv(n, blkt),)](ids, offsets, sorted_ids, n, nb, E=E, BLKT=blkt, BN=bn,
                                                  num_warps=w3, num_stages=1)


def sizes(n, bs, E):
    """(max_total, max_blocks) as the wrapper sizes its outputs: the worst case min(n*BS, n + E*(BS-1)) rounded up."""
    bound = min(n * bs, n + E * (bs - 1))
    max_total = -(-bound // bs) * bs
    return max_total, max_total // bs


def draw(tokens, top_k, E, mode, seed):
    """[tokens * top_k] int64 routing ids, each token's top_k experts distinct, as a router gives them. mode:
    'uniform' (every expert, ties everywhere); 'hot' (expert 3 % E in every token: many tokens to one expert);
    'sparse' (only the first max(top_k, 3) experts used: the others empty); 'oob' (uniform, a few ids out of range:
    negative and >= E, which both kernels skip)."""
    rng = np.random.default_rng(seed)
    score = rng.random((tokens, E))
    if mode == "hot":
        score[:, 3 % E] += 2.0
    elif mode == "sparse":
        score[:, :max(top_k, 3)] += 2.0
    ids = np.argsort(-score, axis=1, kind="stable")[:, :top_k].reshape(-1).astype(np.int64)
    if mode == "oob" and ids.size > 2:
        at = rng.choice(ids.size, size=max(1, ids.size // 50), replace=False)
        ids[at] = np.where(rng.random(at.size) < 0.5, -1, E + (at % 3))
    return np.ascontiguousarray(ids)


def reference(ids, bs, E):
    """(sorted_ids, expert_ids, num_post_pad) of the wrapper, written plainly: each expert's token positions in token
    order (numpy's STABLE argsort), padded to bs with the sentinel n; each block's owning expert, -1 past the total."""
    n = ids.size
    max_total, max_blocks = sizes(n, bs, E)
    ok = (ids >= 0) & (ids < E)
    counts = np.bincount(ids[ok], minlength=E)
    padded = -(-counts // bs) * bs
    offsets = np.concatenate([[0], np.cumsum(padded)[:-1]]).astype(np.int64)
    order = np.argsort(np.where(ok, ids, E), kind="stable")[:int(ok.sum())]
    sorted_ids = np.full(max_total, n, dtype=np.int64)
    expert_ids = np.full(max_blocks, -1, dtype=np.int64)
    at = 0
    for e in range(E):
        c = int(counts[e])
        sorted_ids[offsets[e]:offsets[e] + c] = order[at:at + c]
        expert_ids[offsets[e] // bs:(offsets[e] + padded[e]) // bs] = e
        at += c
    return sorted_ids, expert_ids, np.array([padded.sum()], dtype=np.int64)
