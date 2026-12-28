"""The two passes of an exact tiled group norm on the Triton engine (`core/strategies/tiled_norm.py`'s Tensor twin):
the statistics of each (sample, group) over the WHOLE input, then a slice normalised with them.

`group_norm_stats_kernel` is the first pass of `groupnorm.group_norm_forward_kernel` alone - the same fp32 sum and
sum of squares, var = ss/n - mean^2 - without writing the normalised tensor (a stretch sliced along the axis holds its
input whole, never a whole output beside it). `group_norm_apply_kernel` is its second pass on a slice, reading the
given statistics.

An input held in slices takes its statistics from partial sums: `group_norm_partial_sums_kernel` is the first pass's
walk over ONE slice (its sum and sum of squares), and `group_norm_from_sums_kernel` adds the slices' sums - compensated
(Neumaier): added plainly in fp32, 256 slices of 2^27 elements a group came out further from fp64 than the whole pass -
and applies the first pass's formula to the totals. Both share `_group_sums` / `_statistics` with the whole pass.

One program per (sample, group); the walk is a fixed chunk (no autotune key: nothing to certify), so
the summation order is fixed.

Pure @triton.jit (R33).
"""

import triton
import nbxtensor._impl.ops._launch_seam  # noqa: F401  this module's launches go through nbxtensor's launcher
import triton.language as tl
from nbxtensor._impl.kernel_identity import kernel_identity

#: the chunk a program walks its group by - fixed, so the statistics' summation order is
TILED_NORM_BLOCK = 4096
TILED_NORM_WARPS = 8


@kernel_identity("group_norm_tiled.group_sums")
@triton.jit
def _group_sums(X, pid, group_size, C, HW, num_groups, BLOCK_SIZE: tl.constexpr):
    """(sum, sum of squares) in fp32 of the (sample, group) `pid` of X."""
    batch_idx = pid // num_groups
    group_idx = pid % num_groups
    base = batch_idx * C * HW + group_idx * group_size * HW
    hidden = group_size * HW
    block = tl.arange(0, BLOCK_SIZE)
    s = tl.zeros((), dtype=tl.float32)
    ss = tl.zeros((), dtype=tl.float32)
    for off in tl.range(0, hidden, BLOCK_SIZE):
        idx = off + block
        mask = idx < hidden
        x = tl.load(X + base + idx, mask=mask, other=0.0).to(tl.float32)
        s += tl.sum(x)
        ss += tl.sum(x * x)
    return s, ss


@kernel_identity("group_norm_tiled.statistics")
@triton.jit
def _statistics(s, ss, count, eps):
    """(mean, 1 / sqrt(var + eps)) of `count` elements from their sum and sum of squares."""
    inv_n = 1.0 / count
    mean = s * inv_n
    var = ss * inv_n - mean * mean
    return mean, 1.0 / tl.sqrt(var + eps)


@kernel_identity("group_norm_tiled.stats")
@triton.jit
def group_norm_stats_kernel(X, Mean, Rstd, group_size, C, HW, num_groups, eps, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0).to(tl.int64)
    s, ss = _group_sums(X, pid, group_size, C, HW, num_groups, BLOCK_SIZE)
    mean, rstd = _statistics(s, ss, group_size * HW, eps)
    tl.store(Mean + pid, mean)
    tl.store(Rstd + pid, rstd)


@kernel_identity("group_norm_tiled.partial_sums")
@triton.jit
def group_norm_partial_sums_kernel(X, Sum, SumSq, group_size, C, HW, num_groups, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0).to(tl.int64)
    s, ss = _group_sums(X, pid, group_size, C, HW, num_groups, BLOCK_SIZE)
    tl.store(Sum + pid, s)
    tl.store(SumSq + pid, ss)


@kernel_identity("group_norm_tiled.compensated_total")
@triton.jit
def _compensated_total(P, pid, cells, slices):
    """The sum of P[k * cells + pid] over the slices k, the rounding of each addition carried beside it."""
    total = tl.zeros((), dtype=tl.float32)
    lost = tl.zeros((), dtype=tl.float32)
    for k in tl.range(0, slices):
        x = tl.load(P + k * cells + pid)
        t = total + x
        lost += tl.where(tl.abs(total) >= tl.abs(x), (total - t) + x, (x - t) + total)
        total = t
    return total + lost


@kernel_identity("group_norm_tiled.from_sums")
@triton.jit
def group_norm_from_sums_kernel(Sum, SumSq, Mean, Rstd, cells, slices, count, eps):
    pid = tl.program_id(0).to(tl.int64)
    mean, rstd = _statistics(_compensated_total(Sum, pid, cells, slices),
                             _compensated_total(SumSq, pid, cells, slices), count, eps)
    tl.store(Mean + pid, mean)
    tl.store(Rstd + pid, rstd)


@kernel_identity("group_norm_tiled.apply")
@triton.jit
def group_norm_apply_kernel(X, Y, W, B, Mean, Rstd, group_size, C, HW, num_groups,
                            scale_by_weight: tl.constexpr, add_bias: tl.constexpr, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0).to(tl.int64)
    batch_idx = pid // num_groups
    group_idx = pid % num_groups
    chan_start = group_idx * group_size
    base = batch_idx * C * HW + chan_start * HW
    hidden = group_size * HW
    mean = tl.load(Mean + pid)
    rstd = tl.load(Rstd + pid)
    block = tl.arange(0, BLOCK_SIZE)
    for off in tl.range(0, hidden, BLOCK_SIZE):
        idx = off + block
        mask = idx < hidden
        x = tl.load(X + base + idx, mask=mask, other=0.0).to(tl.float32)
        y = (x - mean) * rstd
        if scale_by_weight or add_bias:
            chan = chan_start + idx // HW
            if scale_by_weight:
                y = y * tl.load(W + chan, mask=mask, other=1.0).to(tl.float32)
            if add_bias:
                y = y + tl.load(B + chan, mask=mask, other=0.0).to(tl.float32)
        tl.store(Y + base + idx, y.to(Y.dtype.element_ty), mask=mask)
