# Rewritten by NeuroBrix (Copyright NeuroBrix, Apache-2.0); derived from attorch (MIT), original notice kept
# Change: rewritten as a pure Triton kernel with no PyTorch import, its launch configurations certified through nbxtensor's own autotune.
# Original notice: the provenance statement in the docstring below, unchanged, and THIRD_PARTY_NOTICES.md.
"""Softmax - pure @triton.jit kernel. Ported from attorch (MIT)."""

import triton
import nbxtensor._impl.ops._launch_seam  # noqa: F401  this module's launches go through nbxtensor's launcher
import triton.language as tl
from triton import next_power_of_2

from nbxtensor._impl.ops._configs import nbx_autotune
from nbxtensor._impl.ops.fixed_order import row_sum_fixed_order
from nbxtensor._impl.kernel_identity import kernel_identity


def _softmax_configs():
    """The candidates the certifier proves (certified per key since 2026-10-19 instead of a hand table): rows per program x warps. The
    one the kernel ran before certification is among them (1 row, 4 warps for a row of 64 or more; up to 128 rows for
    a short row). No candidate changes a bit: a row's sum is taken in one fixed pairwise order
    (`ops.fixed_order.row_sum_fixed_order`), so the choice a run-time sweep makes for a key the directory does not certify cannot
    change an answer from one run to the next."""
    return [triton.Config({'BLOCK_SIZE_BATCH': rows}, num_warps=warps)
            for rows in (1, 2, 4, 8, 16, 32, 64, 128) for warps in (1, 2, 4, 8)]


def _prune_softmax(configs, named_args, **kwargs):
    """A program holds rows x the padded row: at most what the kernel already holds for ONE row - the longest row it
    accepts (`launch_keys.SOFTMAX_FUSED_MAX_FEAT`, beyond which the looped kernel runs) - and at most the backend's
    reduce-tile cap (`nbx_tensor.reduce_tile_max`, the profile's, where the lowering refuses beyond); never more rows
    than exist. (The cap alone is far above the register budget on CUDA: 128 rows of a 2048-padded row compiled for
    minutes per candidate, 2026-10-20.)"""
    from nbxtensor.backend.capabilities import reduce_tile_max
    from nbxtensor.ops.launch_keys import SOFTMAX_FUSED_MAX_FEAT
    feat = next_power_of_2(int(named_args['feat_dim']))
    rows = int(named_args['batch_dim'])
    budget = min(reduce_tile_max(), SOFTMAX_FUSED_MAX_FEAT)
    from nbxtensor._impl.ops._configs import fits_thread_registers
    keep = [c for c in configs
            if c.kwargs['BLOCK_SIZE_BATCH'] * feat <= max(budget, feat) and c.kwargs['BLOCK_SIZE_BATCH'] <= max(1, rows)
            and fits_thread_registers(c.kwargs['BLOCK_SIZE_BATCH'] * feat, c.num_warps)]
    return keep or [max(configs, key=lambda c: c.num_warps)]


@nbx_autotune(configs=_softmax_configs(), key=['BATCH_BUCKET', 'FEAT_BUCKET', 'log'],
              prune_configs_by={'early_config_prune': _prune_softmax}, cache_results=True)
@triton.heuristics({
    'BLOCK_SIZE_FEAT': lambda args: next_power_of_2(args['feat_dim']),
})
@kernel_identity("softmax.forward", padded_row=True)
@triton.jit
def softmax_forward_kernel(
    input_ptr, output_ptr,
    batch_dim, feat_dim, BATCH_BUCKET, FEAT_BUCKET,
    input_batch_stride, input_feat_stride,
    output_batch_stride, output_feat_stride,
    log: tl.constexpr,
    BLOCK_SIZE_BATCH: tl.constexpr,
    BLOCK_SIZE_FEAT: tl.constexpr,
    safe: tl.constexpr = False,
):
    """Softmax forward (or log_softmax if log=True). `safe` (aten::_safe_softmax): a row whose entries are all -inf
    gives 0 instead of NaN, every other row the same bits; it is no part of the tuning key.

    input: [batch_dim, feat_dim]
    output: [batch_dim, feat_dim]
    """
    batch_pid = tl.program_id(0).to(tl.int64)

    batch_offset = batch_pid * BLOCK_SIZE_BATCH + tl.arange(0, BLOCK_SIZE_BATCH)
    feat_offset = tl.arange(0, BLOCK_SIZE_FEAT)

    batch_mask = batch_offset < batch_dim
    feat_mask = feat_offset < feat_dim

    input_ptr += (input_batch_stride * batch_offset[:, None] +
                  input_feat_stride * feat_offset[None, :])
    output_ptr += (output_batch_stride * batch_offset[:, None] +
                   output_feat_stride * feat_offset[None, :])

    inp = tl.load(input_ptr,
                  mask=batch_mask[:, None] & feat_mask[None, :],
                  other=-float('inf')).to(tl.float32)

    # Numerical stability: subtract max
    row_max = tl.max(inp, axis=1)[:, None]
    if safe:
        # -inf - (-inf) is NaN: a row without a value above -inf is shifted by 0, a NaN beside -inf stays one
        row_max = tl.where(row_max == -float('inf'), 0.0, row_max)
    inp -= row_max
    numerator = tl.exp(inp)
    denominator = row_sum_fixed_order(numerator, BLOCK_SIZE_BATCH, BLOCK_SIZE_FEAT)[:, None]
    if safe:
        # 0 only for a row all -inf: any other holds exp(0) = 1 or a NaN
        denominator = tl.where(denominator == 0.0, 1.0, denominator)

    if log:
        output = inp - tl.log(denominator)
    else:
        output = numerator / denominator

    tl.store(output_ptr, output,
             mask=batch_mask[:, None] & feat_mask[None, :])


def _looped_softmax_configs():
    """The candidates the certifier proves for the looped kernel (chantier 1): the tile a row is scanned by x warps.
    The one it ran before certification is among them (4 096 columns, 4 warps) - a certified winner equal to it changes
    no bit; another tile or warp count changes the order of a row's running max and sum."""
    return [triton.Config({'TILE_FEAT': tile}, num_warps=warps)
            for tile in (1024, 2048, 4096, 8192, 16384) for warps in (2, 4, 8)]


def _prune_looped_softmax(configs, named_args, **kwargs):
    """A tile no wider than the backend's reduce-tile cap (`nbx_tensor.reduce_tile_max`, the profile's, where the
    lowering refuses beyond) nor than the padded row it scans (a wider tile only masks)."""
    from nbxtensor.backend.capabilities import reduce_tile_max
    cap = min(reduce_tile_max(), next_power_of_2(int(named_args['feat_dim'])))
    keep = [c for c in configs if c.kwargs['TILE_FEAT'] <= cap]
    return keep or configs[:1]


@nbx_autotune(configs=_looped_softmax_configs(), key=['BATCH_BUCKET', 'FEAT_BUCKET', 'log'],
              prune_configs_by={'early_config_prune': _prune_looped_softmax}, cache_results=True)
@kernel_identity("softmax.forward_looped", padded_row=True)
@triton.jit
def softmax_forward_looped_kernel(
    input_ptr, output_ptr,
    feat_dim, BATCH_BUCKET, FEAT_BUCKET,
    input_batch_stride, input_feat_stride,
    output_batch_stride, output_feat_stride,
    log: tl.constexpr,
    TILE_FEAT: tl.constexpr,
    safe: tl.constexpr = False,
):
    """Online two-pass softmax for rows too large for one register tile.

    One program per row; the row is scanned in TILE_FEAT chunks with a
    running max / rescaled running sum (pass 1), then normalized and
    stored (pass 2). Register footprint is bounded by TILE_FEAT
    regardless of feat_dim.

    Why this exists: the single-tile kernel above sizes its tile as
    next_power_of_2(feat_dim). At vocab-scale rows (e.g. 151936 →
    262144-element tile) it spills to CUDA local memory, and the driver
    allocates the local pool DEVICE-WIDE at launch - per-thread frame ×
    max resident threads (163,840 on V100) ≈ 2 GiB, measured. The launch
    itself then fails with CUDA_ERROR_OUT_OF_MEMORY whenever the device
    cannot serve that hidden allocation (D9 warm-daemon incident,
    2026-07-27). Bounded tiles keep the frame register-resident, so the
    launch has no local-memory cost at any feat_dim.

    `safe` (aten::_safe_softmax): a row whose entries are all -inf gives 0
    instead of NaN; it is no part of the tuning key.
    """
    row = tl.program_id(0).to(tl.int64)
    in_row = input_ptr + row * input_batch_stride
    out_row = output_ptr + row * output_batch_stride

    running_max = tl.full((1,), -float('inf'), tl.float32)
    running_sum = tl.zeros((1,), tl.float32)
    for start in range(0, feat_dim, TILE_FEAT):
        offs = start + tl.arange(0, TILE_FEAT)
        mask = offs < feat_dim
        x = tl.load(in_row + offs * input_feat_stride, mask=mask,
                    other=-float('inf')).to(tl.float32)
        new_max = tl.maximum(running_max, tl.max(x, axis=0))
        # -inf guard (online-softmax idiom): while every element seen so
        # far is -inf (top-k/top-p masking routinely -inf-fills whole
        # leading tiles of an unsorted vocab row), new_max stays -inf and
        # both exp arguments would be -inf - (-inf) = NaN, poisoning the
        # running sum for the entire row. Pin alpha to 1 and the shifted
        # tile to -inf (exp → 0) until the first finite value arrives.
        # Fully -inf rows still yield NaN in pass 2 - parity with the
        # single-tile kernel, guarded downstream by the samplers - unless
        # `safe`, which gives them 0.
        seen_only_neginf = new_max == -float('inf')
        alpha = tl.where(seen_only_neginf, 1.0,
                         tl.exp(running_max - new_max))
        # `safe` keeps x itself there: all -inf, or a NaN the maximum passed
        # over, which must reach the sum.
        shifted = tl.where(seen_only_neginf, x if safe else -float('inf'), x - new_max)
        running_sum = running_sum * alpha + tl.sum(tl.exp(shifted), axis=0)
        running_max = new_max

    if safe:
        running_max = tl.where(running_max == -float('inf'), 0.0, running_max)
        running_sum = tl.where(running_sum == 0.0, 1.0, running_sum)

    for start in range(0, feat_dim, TILE_FEAT):
        offs = start + tl.arange(0, TILE_FEAT)
        mask = offs < feat_dim
        x = tl.load(in_row + offs * input_feat_stride, mask=mask,
                    other=-float('inf')).to(tl.float32)
        if log:
            y = x - running_max - tl.log(running_sum)
        else:
            y = tl.exp(x - running_max) / running_sum
        tl.store(out_row + offs * output_feat_stride, y, mask=mask)
