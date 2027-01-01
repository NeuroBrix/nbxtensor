# Rewritten by NeuroBrix (Copyright NeuroBrix, Apache-2.0); derived from FlagGems (Apache-2.0), original notice kept
# Change: rewritten as a pure Triton kernel with no PyTorch import.
# Original notice: the provenance statement in the docstring below, unchanged, and THIRD_PARTY_NOTICES.md.
"""Vector norm - pure @triton.jit kernels.

Computes L2, L1, L0 (count non-zero), Linf (max abs), L-inf (min abs),
and general Lp norms.

Two kernel variants:
  - Row-wise: input is [M, N], computes norm over N for each of M rows
  - Flat (two-pass): input is flat [M], first pass reduces blocks, second
    pass reduces block results to scalar

Extracted from FlagGems reference (vector_norm.py).
"""

import triton
import nbxtensor._impl.ops._launch_seam  # noqa: F401  this module's launches go through nbxtensor's launcher
import triton.language as tl
from nbxtensor._impl.kernel_identity import kernel_identity


# ---------------------------------------------------------------------------
# Row-wise kernels: input [M, N] -> output [M]
# ---------------------------------------------------------------------------

@kernel_identity("vector_norm.l2_norm")
@triton.jit
def l2_norm_kernel(
    X, Out,
    M, N,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    """L2 norm per row: out[m] = sqrt(sum(x[m,:]^2))."""
    pid = tl.program_id(0).to(tl.int64) * BLOCK_M + tl.arange(0, BLOCK_M)[:, None]
    X = X + pid * N
    Out = Out + pid
    row_mask = pid < M

    _sum = tl.zeros([BLOCK_M, BLOCK_N], dtype=tl.float32)
    for off in range(0, N, BLOCK_N):
        cols = off + tl.arange(0, BLOCK_N)[None, :]
        col_mask = cols < N
        mask = row_mask & col_mask
        a = tl.load(X + cols, mask=mask, other=0.0).to(tl.float32)
        _sum += a * a

    s = tl.sum(_sum, axis=1)
    out = tl.sqrt(s)[:, None]
    tl.store(Out, out, mask=row_mask)


@kernel_identity("vector_norm.l1_norm")
@triton.jit
def l1_norm_kernel(
    X, Out,
    M, N,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    """L1 norm per row: out[m] = sum(|x[m,:]|)."""
    pid = tl.program_id(0).to(tl.int64) * BLOCK_M + tl.arange(0, BLOCK_M)[:, None]
    X = X + pid * N
    Out = Out + pid
    row_mask = pid < M

    _sum = tl.zeros([BLOCK_M, BLOCK_N], dtype=tl.float32)
    for off in range(0, N, BLOCK_N):
        cols = off + tl.arange(0, BLOCK_N)[None, :]
        col_mask = cols < N
        mask = row_mask & col_mask
        a = tl.load(X + cols, mask=mask, other=0.0).to(tl.float32)
        _sum += tl.abs(a)

    s = tl.sum(_sum, axis=1)
    out = s[:, None]
    tl.store(Out, out, mask=row_mask)


@kernel_identity("vector_norm.linf_norm")
@triton.jit
def linf_norm_kernel(
    X, Out,
    M, N,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    """L-infinity norm per row: out[m] = max(|x[m,:]|)."""
    pid = tl.program_id(0).to(tl.int64) * BLOCK_M + tl.arange(0, BLOCK_M)[:, None]
    X = X + pid * N
    Out = Out + pid
    row_mask = pid < M

    _max = tl.zeros([BLOCK_M, BLOCK_N], dtype=tl.float32)
    for off in range(0, N, BLOCK_N):
        cols = off + tl.arange(0, BLOCK_N)[None, :]
        col_mask = cols < N
        mask = row_mask & col_mask
        a = tl.load(X + cols, mask=mask, other=0.0).to(tl.float32)
        _max = tl.maximum(tl.abs(a), _max)

    m = tl.max(_max, axis=1)
    out = m[:, None]
    tl.store(Out, out, mask=row_mask)


@kernel_identity("vector_norm.lneginf_norm")
@triton.jit
def lneginf_norm_kernel(
    X, Out,
    M, N,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    """Negative L-infinity norm per row: out[m] = min(|x[m,:]|), NaN when the row holds one. The magnitudes are ordered
    by their fp32 bits without the sign (an Apple GPU compares a subnormal as zero); a NaN is put under them all."""
    pid = tl.program_id(0).to(tl.int64) * BLOCK_M + tl.arange(0, BLOCK_M)[:, None]
    X = X + pid * N
    Out = Out + pid
    row_mask = pid < M

    _min = tl.zeros([BLOCK_M, BLOCK_N], dtype=tl.int32) + 0x7F800000
    for off in range(0, N, BLOCK_N):
        cols = off + tl.arange(0, BLOCK_N)[None, :]
        col_mask = cols < N
        mask = row_mask & col_mask
        a = tl.load(X + cols, mask=mask, other=0.0).to(tl.float32)
        bits = a.to(tl.int32, bitcast=True) & 0x7FFFFFFF
        bits = tl.where(bits > 0x7F800000, -1, bits)
        _min = tl.minimum(_min, tl.where(mask, bits, 0x7F800000))

    m = tl.min(_min, axis=1)
    out = tl.where(m < 0, 0x7FC00000, m).to(tl.float32, bitcast=True)[:, None]
    tl.store(Out, out, mask=row_mask)


@kernel_identity("vector_norm.l0_norm")
@triton.jit
def l0_norm_kernel(
    X, Out,
    M, N,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    """L0 norm per row: out[m] = count(x[m,:] != 0)."""
    pid = tl.program_id(0).to(tl.int64) * BLOCK_M + tl.arange(0, BLOCK_M)[:, None]
    X = X + pid * N
    Out = Out + pid
    row_mask = pid < M

    _sum = tl.zeros([BLOCK_M, BLOCK_N], dtype=tl.float32)
    for off in range(0, N, BLOCK_N):
        cols = off + tl.arange(0, BLOCK_N)[None, :]
        col_mask = cols < N
        mask = row_mask & col_mask
        a = tl.load(X + cols, mask=mask, other=0.0).to(tl.float32)
        _sum += tl.where(a != 0, 1.0, 0.0)

    s = tl.sum(_sum, axis=1)
    out = s[:, None]
    tl.store(Out, out, mask=row_mask)


@kernel_identity("vector_norm.lp_norm")
@triton.jit(do_not_specialize=['ord'])
def lp_norm_kernel(
    X, Out,
    M, N,
    ord,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    """General Lp norm per row: out[m] = sum(|x[m,:]|^p)^(1/p)."""
    pid = tl.program_id(0).to(tl.int64) * BLOCK_M + tl.arange(0, BLOCK_M)[:, None]
    X = X + pid * N
    Out = Out + pid
    row_mask = pid < M

    _sum = tl.zeros([BLOCK_M, BLOCK_N], dtype=tl.float32)
    for off in range(0, N, BLOCK_N):
        cols = off + tl.arange(0, BLOCK_N)[None, :]
        col_mask = cols < N
        mask = row_mask & col_mask
        a = tl.load(X + cols, mask=mask, other=0.0).to(tl.float32)
        # |a|**ord for ord > 0 and a >= 0: exp/log is exact enough and portable.
        # `libdevice.pow` is NVIDIA-only and fails to lower elsewhere.
        _sum += tl.exp(ord * tl.log(tl.abs(a) + 1e-38))

    s = tl.sum(_sum, axis=1)
    out = tl.exp((1.0 / ord) * tl.log(s + 1e-38))[:, None]
    tl.store(Out, out, mask=row_mask)


# ---------------------------------------------------------------------------
# Flat two-pass kernels: input [M] -> scalar
# ---------------------------------------------------------------------------

@kernel_identity("vector_norm.l2_norm_pass1")
@triton.jit
def l2_norm_pass1_kernel(
    X, Mid,
    M,
    BLOCK_SIZE: tl.constexpr,
):
    """First pass of flat L2 norm: each block computes partial sum of squares."""
    pid = tl.program_id(0).to(tl.int64)
    offset = pid.to(tl.int64) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)   # 64-bit from the program id: the product itself wraps past 2^31 elements (register 58)
    mask = offset < M

    x = tl.load(X + offset, mask=mask, other=0.0).to(tl.float32)
    mid = tl.sum(x * x)
    tl.store(Mid + pid, mid)


@kernel_identity("vector_norm.l2_norm_pass2")
@triton.jit
def l2_norm_pass2_kernel(
    Mid, Out,
    MID_SIZE,
    BLOCK_MID: tl.constexpr,
):
    """Second pass: reduce partial sums and take sqrt."""
    offset = tl.arange(0, BLOCK_MID)
    mask = offset < MID_SIZE
    mid = tl.load(Mid + offset, mask=mask, other=0.0).to(tl.float32)
    out = tl.sqrt(tl.sum(mid))
    tl.store(Out, out)


@kernel_identity("vector_norm.linf_norm_pass1")
@triton.jit
def linf_norm_pass1_kernel(
    X, Mid,
    M,
    BLOCK_SIZE: tl.constexpr,
):
    """First pass of flat Linf norm: each block computes partial max abs."""
    pid = tl.program_id(0).to(tl.int64)
    offset = pid.to(tl.int64) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)   # 64-bit from the program id: the product itself wraps past 2^31 elements (register 58)
    mask = offset < M

    x = tl.load(X + offset, mask=mask, other=0.0).to(tl.float32)
    mid = tl.max(tl.abs(x))
    tl.store(Mid + pid, mid)


@kernel_identity("vector_norm.linf_norm_pass2")
@triton.jit
def linf_norm_pass2_kernel(
    Mid, Out,
    MID_SIZE,
    BLOCK_MID: tl.constexpr,
):
    """Second pass: reduce partial maxes."""
    offset = tl.arange(0, BLOCK_MID)
    mask = offset < MID_SIZE
    mid = tl.load(Mid + offset, mask=mask, other=0.0).to(tl.float32)
    out = tl.max(mid)
    tl.store(Out, out)
