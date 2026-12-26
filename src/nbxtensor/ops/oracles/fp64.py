"""The kernel families' float64 references for a certification, whole or on windows of their output, and a kernel's
output measured against one.

A reference must not share an implementation with the kernels it checks: numpy in float64, no Triton, no torch. A
reference is computed WHOLE while it costs at most `ORACLE_MAX_MACS` multiply-adds (or, for the row-wise families, that
many bytes of float64), and on WINDOWS of the output above it: the first, middle and last rows of a product or a row
op, the corners and the centre of a convolution's plane on its first, middle and last batch element. A kernel
configuration's arithmetic is the same at every output position (one tile shape, one accumulation order) and a tiling or
boundary fault reaches an edge, so a window carries the same per-element bound at a fraction of the cost (a whole
44 544 x 3 072 x 8 192 product in float64 held 155 GB of host memory and eighty cores, 2026-09-21).

An operand is read through `values`: a bf16 operand is carried as its bits (numpy has no bfloat16) and decoded exactly
to float32 here. The deviation (`oracle_deviation`) is max |out - ref| over the reference's own magnitude, measured on
the windows only, and a windowed reference reads only its windows off the device (`deviation_against`).

Moved from the NeuroBrix certifier (2026-11-12), which keeps which keys, at which tolerance, under which protocol.
"""
from __future__ import annotations

from functools import partial
from typing import Any, Callable, Iterable, List, Optional, Tuple

import numpy as np

from nbxtensor.dtype.convert import bf16_bits_to_f32, f32_to_bf16_bits

__all__ = ["ORACLE_MAX_MACS", "ROW_F64_ARRAYS", "values", "f64", "row_windows", "conv_windows", "gemv_rows",
           "Exact", "WindowedOracle", "RowWindowedOracle", "HostWindows", "oracle_rows", "conv_out_hw", "conv2d_oracle",
           "matmul_oracle", "moe_oracle", "attention_oracle", "softmax_oracle", "gemv_oracle", "rownorm_oracle",
           "row_reduce_oracle", "groupnorm_oracle", "conv_oracle", "head_windows", "HeadWindowedOracle",
           "delta_rule_oracle", "moe_route_oracle", "host_values", "materialise", "deviation_against",
           "causal_conv1d_oracle",
           "oracle_deviation",
           "sum_in_fp32", "Bracketed", "delta_rule_prepare_oracle", "delta_rule_state_oracle",
           "delta_rule_output_oracle", "LaunchVariant", "WithOutputs"]

#: The cost under which a reference is computed whole: multiply-adds for a product or a convolution, bytes of float64
#: for a row-wise family (read at call time: a caller may lower it).
ORACLE_MAX_MACS = 2_000_000_000

#: The full-size float64 arrays a row-wise reference holds per element of its window (the row, its shifted or centred
#: values, the result): a softmax does a few operations per element, so it is windowed by its BYTES, never as one
#: multiply-add (priced at one, a 131 072 x 4 096 key computed 17 GB of float64 whole, 2026-10-21).
ROW_F64_ARRAYS = 3


def values(a) -> np.ndarray:
    """An operand's NUMBERS as a plain array: a bf16 operand (tagged `key_dtype == "bf16"`, its bits in a uint16 array)
    decoded exactly to float32, any other operand as it is."""
    if getattr(a, "key_dtype", None) == "bf16":
        return bf16_bits_to_f32(np.asarray(a))
    return np.asarray(a)


def f64(a) -> np.ndarray:
    """An operand's numbers in float64."""
    return values(a).astype(np.float64)


def sum_in_fp32(a, b) -> np.ndarray:
    """`a + b` as a fused residual kernel forms it: each operand widened to float32 (exact for fp16, bf16 and fp32), the
    sum rounded to float32 once, the result returned in float64. The reference adds where the kernel adds. The difference
    from `f64(a) + f64(b)` is below a millionth of the normalised row (operands that nearly cancel add exactly in float32),
    so this is faithfulness to the kernel, not a tolerance matter."""
    return (f64(a).astype(np.float32) + f64(b).astype(np.float32)).astype(np.float64)


def _host_has_room(more: int) -> bool:
    """Whether the host can hold `more` bytes and still have `ORACLE_MAX_MACS` bytes free for the arrays a window is
    computed with (`host_memory.memory_state`, read now). A host whose free memory cannot be read has no room."""
    from nbxtensor.backend.host_memory import memory_state
    free_mb = memory_state().available_mb
    return free_mb is not None and free_mb * 2 ** 20 >= more + ORACLE_MAX_MACS


def _distinct(wins: list) -> list:
    seen, out = set(), []
    for w in wins:
        if w not in seen:
            seen.add(w)
            out.append(w)
    return out


def row_windows(m: int, n: int, k: int, cap: Optional[int] = None) -> Optional[List[Tuple[int, int]]]:
    """None when an m x n x k product fits the cap (`ORACLE_MAX_MACS` by default); else the row windows its reference
    is computed on - the first rows, the middle rows, the last rows - each of at most cap/3 multiply-adds."""
    cap = ORACLE_MAX_MACS if cap is None else cap
    if m * n * k <= cap:
        return None
    rows = max(1, min(m, int(cap / 3 // max(1, n * k))))
    return _distinct([(0, rows), ((m - rows) // 2, (m - rows) // 2 + rows), (m - rows, m)])


def conv_windows(n, oh, ow, ci_g, co, kh, kw) -> Optional[list]:
    """None when a convolution's whole reference fits `ORACLE_MAX_MACS`; else the (batch, r0, r1, c0, c1) windows of
    its output - the top-left corner of the first batch element, the centre of the middle one, the bottom-right corner
    of the last - each of at most cap/3 multiply-adds."""
    cap = ORACLE_MAX_MACS
    per_position = ci_g * co * kh * kw
    if n * oh * ow * per_position <= cap:
        return None
    budget = max(1, int(cap / 3 // per_position))
    side = max(1, int(budget ** 0.5))
    rh, rw = min(oh, side), min(ow, side)
    if rh * rw > budget:
        rw = max(1, budget // rh)
    return _distinct([(0, 0, rh, 0, rw),
                      (n // 2, (oh - rh) // 2, (oh - rh) // 2 + rh, (ow - rw) // 2, (ow - rw) // 2 + rw),
                      (n - 1, oh - rh, oh, ow - rw, ow)])


def gemv_rows(n: int, k: int) -> int:
    """The matrix rows the GEMV reference casts to float64 at once: all of them under a third of the cap in bytes,
    else that third's worth of rows."""
    return max(1, min(n, int(ORACLE_MAX_MACS / 3 // max(1, k * 8))))


class Exact:
    """A reference of integers, met exactly: the deviation is 0 where every value equals, else inf."""
    describe = "exact integers"

    def __init__(self, ref):
        self.ref = np.asarray(ref, dtype=np.int64).reshape(-1)

    def slices(self, out):
        got = np.asarray(out).astype(np.int64).reshape(-1)
        if got.shape != self.ref.shape:
            return [(np.ones(1), np.zeros(1))]
        return [((got != self.ref).astype(np.float64), np.zeros(got.shape))]


class WindowedOracle:
    """The float64 reference on windows of a convolution's output; a result is measured on those windows only, and
    `describe` names them."""

    def __init__(self, blocks, oh, ow, n):
        self.blocks = blocks                              # [(window, float64 array [1, co, rh, rw])]
        self.describe = (f"on {len(blocks)} window(s) of the output (" +
                         "; ".join(f"batch {w[0]} rows {w[1]}-{w[2]} cols {w[3]}-{w[4]}" for w, _ in blocks) +
                         f") of {n}x{oh}x{ow}")

    def slices(self, out):
        for (ni, r0, r1, c0, c1), ref in self.blocks:
            yield out[ni:ni + 1, :, r0:r1, c0:c1], ref

    def device_slices(self, t):
        """The same windows, cut on the tensor WHERE IT LIVES: never the whole output across to the host for three
        small windows of it (1.73 GB a candidate on a 49x128x96x720 convolution)."""
        for (ni, r0, r1, c0, c1), ref in self.blocks:
            yield materialise(t[ni:ni + 1, :, r0:r1, c0:c1]), ref


class RowWindowedOracle:
    """The float64 reference on row windows of an output whose rows are its second-to-last axis (a product's [M, N] or
    [B, M, N], an attention's [B, H, Tq, D], a row op's [rows, feat]); measured on those rows only. A row REDUCTION's
    output is one value a row ([rows]): its rows are the LAST axis (`row_axis=-1`).

    A block's reference is an array, or a function of no argument that computes it, called when its window is measured.
    Where the host has room for all of them (`_host_has_room`, read once, when the first is computed) each is kept for
    the next candidates of the key. Elsewhere it is let go before the next window, so one reference is held at a time,
    computed again for each candidate: held together, the three of a 16 777 216 x 128 row norm kept its key 361 MiB over
    an 18 GB Mac (Sana 4K's decoder, 2026-12-22)."""

    def __init__(self, blocks, m, row_axis: int = -2):
        if row_axis not in (-1, -2):
            raise ValueError(f"a row window cuts the last or the second-to-last axis, not {row_axis}")
        self.blocks = blocks                              # [((r0, r1), float64 array [..., r1-r0, N] or [r1-r0], or its function)]
        self.row_axis = row_axis
        self._kept = {}                                   # block index -> its computed reference (host with room)
        self._keeps: Optional[bool] = None                # None until the first reference is computed
        self.describe = (f"on {len(blocks)} row window(s) of the output (" +
                         "; ".join(f"rows {r0}-{r1}" for (r0, r1), _ in blocks) + f") of {m} rows")

    def _cut(self, rank: int, r0: int, r1: int) -> tuple:
        tail = (slice(r0, r1),) if self.row_axis == -1 else (slice(r0, r1), slice(None))
        return (slice(None),) * (rank - len(tail)) + tail

    def slices(self, out):
        yield from self._measured(lambda r0, r1: out[self._cut(np.ndim(out), r0, r1)])

    def device_slices(self, t):
        """The same row windows, cut on the tensor where it lives, whatever its rank."""
        yield from self._measured(lambda r0, r1: materialise(t[self._cut(len(tuple(t.shape)), r0, r1)]))

    def _reference(self, at: int, block) -> np.ndarray:
        """Block `at`'s reference: the array given, the one kept, or computed now (and kept where the host has room)."""
        if not callable(block):
            return block
        if at in self._kept:
            return self._kept[at]
        ref = block()
        if self._keeps is None:
            size = sum(a.nbytes for a in (ref, getattr(ref, "lo", None), getattr(ref, "hi", None)) if a is not None)
            self._keeps = _host_has_room(size * (len(self.blocks) - 1))         # this one is already held
        if self._keeps:
            self._kept[at] = ref
        return ref

    def _measured(self, piece: Callable[[int, int], Any]):
        """(the output's rows, their reference) a window: the reference first, its working arrays gone before the rows
        are cut; where the host has no room, nothing of a window is held once the next is asked for."""
        for at, ((r0, r1), block) in enumerate(self.blocks):
            ref = self._reference(at, block)
            yield piece(r0, r1), ref
            del ref


class HostWindows:
    """The rows of a host draw a row-windowed reference reads, and nothing else, as numbers: built from the draw before
    it is dropped (on a unified-memory device the draw and its device copy share one pool), read as `x[r0:r1, :]`.
    With `added`, a second draw of x's shape: the rows of their sum (`sum_in_fp32`), formed on those rows only."""

    def __init__(self, x, wins, added=None):
        self.shape = tuple(x.shape)
        self._rows = {(int(r0), int(r1)): np.array(values(x[r0:r1])) if added is None else
                      sum_in_fp32(x[r0:r1], added[r0:r1]) for r0, r1 in wins}

    def __getitem__(self, idx):
        rs = idx[0] if isinstance(idx, tuple) else idx
        return self._rows[(int(rs.start), int(rs.stop))]


def oracle_rows(x, added=None):
    """What a row-windowed reference keeps of a host draw: the draw itself when it reads it whole, else only the rows of
    its windows (`HostWindows`). With `added`, the same of the sum of two draws as a kernel forms it (`sum_in_fp32`):
    only the rows read are summed. Summed whole, a 163 840 x 8 192 residual norm made a 10.7 GB float64 array for the
    6 % of its rows the reference reads (2026-12-26)."""
    m, n = x.shape[-2], x.shape[-1]
    wins = row_windows(m, n, ROW_F64_ARRAYS * 8)
    if wins is None:
        return x if added is None else sum_in_fp32(x, added)
    return HostWindows(x, wins, added)


def _by_rows(rows: Callable[[int, int], np.ndarray], m: int, n: int) -> Callable[[], Any]:
    """A row-wise reference: `rows(r0, r1)` whole under the cap in bytes, on row windows above it, each window's
    computed when it is measured."""
    wins = row_windows(m, n, ROW_F64_ARRAYS * 8)
    if wins is None:
        return lambda: rows(0, m)
    return lambda: RowWindowedOracle([((r0, r1), partial(rows, r0, r1)) for (r0, r1) in wins], m)


def conv_out_hw(h, wd, kh, kw, stride, padding, dilation) -> Tuple[int, int]:
    """The (height, width) a 2D convolution of an h x wd input by a kh x kw kernel produces."""
    sh, sw = stride
    ph, pw = padding
    dh, dw = dilation
    return (h + 2 * ph - dh * (kh - 1) - 1) // sh + 1, (wd + 2 * pw - dw * (kw - 1) - 1) // sw + 1


def conv2d_oracle(x, w, stride, padding, dilation, groups, window=None) -> np.ndarray:
    """Direct convolution in float64 (NCHW, OIHW) through `conv2d_fp64.conv2d_reference_window`; `window` = (n_idx,
    r0, r1, c0, c1) computes that output block only. The input is read slab by slab, so a bf16 operand is decoded on
    the window's receptive field only."""
    from nbxtensor.ops.oracles.conv2d_fp64 import conv2d_reference_window
    return conv2d_reference_window(None, f64(w), stride=stride, padding=padding, dilation=dilation,
                                   groups=groups, window=window, shape=x.shape,
                                   slab_of=lambda n0, n1, u0, u1, v0, v1: f64(x[n0:n1, :, u0:u1, v0:v1]))


def matmul_oracle(a, b, bias=None) -> Callable[[], Any]:
    """The reference of a (..., M, K) x (..., K, N) product (+ bias over N, or a [..., M, N] bias), whole under the cap,
    row-windowed above it: b is cast to float64 once for all the windows, a and a per-row bias on each window's rows."""
    m, k = a.shape[-2], a.shape[-1]
    n = b.shape[-1]
    batch = int(np.prod(a.shape[:-2])) if a.ndim > 2 else 1

    def whole():
        r = f64(a) @ f64(b)
        return r if bias is None else r + f64(bias)
    if row_windows(m * batch, n, k) is None:
        return whole
    wins = row_windows(m, n, k, cap=max(1, ORACLE_MAX_MACS // batch)) or [(0, m)]

    def windowed():
        blocks, b64 = [], f64(b)
        for (r0, r1) in wins:
            r = f64(a[..., r0:r1, :]) @ b64
            if bias is not None:
                r = r + f64(bias[..., r0:r1, :] if bias.ndim >= 2 and bias.shape[-2] == m else bias)
            blocks.append(((r0, r1), r))
        return RowWindowedOracle(blocks, m)
    return windowed


def moe_oracle(x, ws, score, route, mul) -> Callable[[], Any]:
    """The reference of a grouped MoE product: each (token, expert) pair's row times its expert's weights [N, K] (times
    its routed weight when `mul`), on row windows of the pairs above the cap; per window its activations in float64,
    gathered per expert, one expert's weights at a time."""
    nv, K = int(x.shape[0]), int(x.shape[1])
    N = int(ws[0].shape[0])

    def window(r0, r1):
        xs, rt = f64(x[r0:r1]), route[r0:r1]
        y = np.empty((r1 - r0, N), dtype=np.float64)
        for e in np.unique(rt):
            idx = np.nonzero(rt == e)[0]
            y[idx] = xs[idx] @ f64(ws[int(e)]).T
        return y * f64(score[r0:r1])[:, None] if mul else y

    def build():
        wins = row_windows(nv, N, K)
        if wins is None:
            return window(0, nv)
        return RowWindowedOracle([((r0, r1), window(r0, r1)) for r0, r1 in wins], nv)
    return build


def attention_oracle(q, k, v, mask, scale) -> Callable[[], Any]:
    """The reference of softmax(q k^T * scale + mask) v over [B, H, Tq, D] (`attention_fp64`), on query-row windows
    above the cap (a query row costs its Tk scores and their Tk x D products)."""
    from nbxtensor.ops.oracles.attention_fp64 import attention_fp64
    tq, hd, tk = q.shape[-2], q.shape[-1], k.shape[-2]
    wins = row_windows(tq, hd, 2 * tk)
    if wins is None:
        return lambda: attention_fp64(q, k, v, scale, [(0, tq)], mask, values)[0][1]
    return lambda: RowWindowedOracle(attention_fp64(q, k, v, scale, wins, mask, values), tq)


def softmax_oracle(x, log: bool) -> Callable[[], Any]:
    """The reference of a row softmax (or log-softmax) of x [rows, feat]."""
    def rows(r0, r1):
        z = f64(x[r0:r1, :])
        z = z - z.max(axis=-1, keepdims=True)
        if log:
            return z - np.log(np.exp(z).sum(axis=-1, keepdims=True))
        e = np.exp(z)
        return e / e.sum(axis=-1, keepdims=True)
    return _by_rows(rows, x.shape[-2], x.shape[-1])


def gemv_oracle(mat, vec, bias=None) -> Callable[[], np.ndarray]:
    """The reference of mat [N, K] @ vec [K] (+ bias [N]): every output row, the matrix cast a block of rows at a time
    (`gemv_rows`) so a vocabulary head is never one float64 copy."""
    n, k = mat.shape
    rows = gemv_rows(n, k)

    def run():
        v = f64(vec)
        out = np.empty(n, dtype=np.float64)
        for r0 in range(0, n, rows):
            out[r0:r0 + rows] = f64(mat[r0:r0 + rows]) @ v
        return out if bias is None else out + f64(bias)
    return run


class Bracketed(np.ndarray):
    """A reference row block (its values: the float64 reference) that also carries the band `[lo, hi]` an output may sit in
    where the reference is a step function of a value the kernel computes in float32: a narrow-dtype rounding. A float32
    value within a few ulps of a rounding midpoint can round either way, and the two answers are a whole narrow ulp
    apart, so one of them is not an error. `oracle_deviation` judges an output against the band (the distance outside it)
    and measures a value inside it as right."""

    def __new__(cls, centre, lo, hi):
        obj = np.asarray(centre).view(cls)
        obj.lo, obj.hi = np.asarray(lo), np.asarray(hi)
        return obj

    def __array_finalize__(self, obj):
        self.lo, self.hi = getattr(obj, "lo", None), getattr(obj, "hi", None)


def _fp32_ulp_band(z: np.ndarray, feat: int) -> np.ndarray:
    """How far the float32 value a kernel holds for the normalised row `z` can stand from `z`: the reduction's own
    accumulation (half its depth in float32 steps, as the fixed-order tree sums it), plus four steps for the division and
    the approximate reciprocal square root, each step one float32 ulp of the value (`eps * |z|`)."""
    steps = int(np.ceil(np.log2(max(2, feat)))) // 2 + 4
    return steps * np.finfo(np.float32).eps * np.abs(z)


def _rounded_to(z, dtype: Optional[str]):
    """`z` rounded to `dtype` ("fp16" or "bf16") and read back as float64; None rounds nothing. The path the kernels take:
    float32 first, then the narrow dtype (round to nearest even)."""
    if dtype is None:
        return z
    z32 = z.astype(np.float32)
    if dtype == "fp16":
        return z32.astype(np.float16).astype(np.float64)
    if dtype == "bf16":
        return bf16_bits_to_f32(f32_to_bf16_bits(z32)).astype(np.float64)
    raise ValueError(f"no rounding of a normalised row to {dtype!r} (known: fp16, bf16)")


def rownorm_oracle(x, w, b, layer: bool, round_to: Optional[str] = None) -> Callable[[], Any]:
    """The reference of a row layer norm (eps 1e-5) or RMS norm (eps 1e-6) of x [rows, feat] with its weight and
    bias - the wrappers' own default epsilons. `round_to` ("fp16" or "bf16"): the normalised row is rounded to that
    dtype before the weight multiplies it, as the reference RMSNorm does for a weight declared in it."""
    wf = None if w is None else f64(w)
    bf = None if b is None else f64(b)

    def rows(r0, r1):
        z = f64(x[r0:r1, :])
        if layer:
            z = z - z.mean(axis=-1, keepdims=True)
            z = z / np.sqrt((z * z).mean(axis=-1, keepdims=True) + 1e-5)
        else:
            z = z / np.sqrt((z * z).mean(axis=-1, keepdims=True) + 1e-6)
        if wf is None:
            return z if bf is None else z + bf
        dz = _fp32_ulp_band(z, z.shape[-1]) if round_to is not None else None
        y_lo = y_hi = None
        if dz is not None:                    # a float32 value near a rounding midpoint may round either way
            y_lo, y_hi = _rounded_to(z - dz, round_to) * wf, _rounded_to(z + dz, round_to) * wf
        z = _rounded_to(z, round_to) * wf
        if bf is not None:
            z = z + bf
            if dz is not None:
                y_lo, y_hi = y_lo + bf, y_hi + bf
        return z if dz is None else Bracketed(z, np.minimum(y_lo, y_hi), np.maximum(y_lo, y_hi))
    return _by_rows(rows, x.shape[-2], x.shape[-1])


def row_reduce_oracle(x, red: str) -> Callable[[], Any]:
    """The reference of a row reduction ("mean", "sum" or "amax") of x [rows, feat]: whole while the input in float64
    fits `ORACLE_MAX_MACS` bytes, else on three row windows (`row_windows`: the first, the middle and the last rows) of
    the output, which is then measured on those rows only, cut on the device (`RowWindowedOracle`, `row_axis=-1`).

    Whole, a reduction of the MoE combine (rows = tokens x hidden, up to 537 million on a 32 GB V100) cost the
    certifier its whole output across to the host in float64 for EACH of its 24 candidates: 230 s of a 243 s key whose
    kernel runs in 21 ms (r5, 2026-12-21). The windows are the ones every other row-wise reference already takes."""
    m, n = x.shape[-2], x.shape[-1]
    op = {"mean": np.mean, "sum": np.sum, "amax": np.max}[red]
    step = max(1, ORACLE_MAX_MACS // (8 * max(1, n)))          # a slice of ORACLE_MAX_MACS bytes in float64

    def rows(r0: int, r1: int) -> np.ndarray:
        out = np.empty(r1 - r0, dtype=np.float64)
        for s0 in range(r0, r1, step):
            s1 = min(r1, s0 + step)
            out[s0 - r0:s1 - r0] = op(f64(x[s0:s1, :]), axis=-1)
        return out

    wins = row_windows(m, n, 8)
    if wins is None:
        return lambda: rows(0, m)
    return lambda: RowWindowedOracle([((r0, r1), rows(r0, r1)) for (r0, r1) in wins], m, row_axis=-1)


def groupnorm_oracle(x, w, b) -> Callable[[], Any]:
    """The reference of a group norm of x [groups, extent] (one channel per group, eps 1e-5) with its per-group weight
    and bias."""
    wf = None if w is None else f64(w)[:, None]
    bf = None if b is None else f64(b)[:, None]

    def rows(r0, r1):
        z = f64(x[r0:r1, :])
        z = z - z.mean(axis=-1, keepdims=True)
        z = z / np.sqrt((z * z).mean(axis=-1, keepdims=True) + 1e-5)
        if wf is not None:
            z = z * wf[r0:r1]
        if bf is not None:
            z = z + bf[r0:r1]
        return z
    return _by_rows(rows, x.shape[-2], x.shape[-1])


def conv_oracle(x, wt, stride, padding, dilation, groups) -> Callable[[], Any]:
    """The reference of a convolution, whole under the cap, on `conv_windows` above it."""
    n, ci, h, wd = x.shape
    co, ci_g, kh, kw = wt.shape
    oh, ow = conv_out_hw(h, wd, kh, kw, stride, padding, dilation)
    wins = conv_windows(n, oh, ow, ci_g, co, kh, kw)
    if wins is None:
        return lambda: conv2d_oracle(x, wt, stride, padding, dilation, groups)
    return lambda: WindowedOracle([(w, conv2d_oracle(x, wt, stride, padding, dilation, groups, window=w))
                                   for w in wins], oh, ow, n)

def causal_conv1d_oracle(x, weight, bias=None, state=None) -> Tuple[np.ndarray, np.ndarray]:
    """The reference of `causal_conv1d_wrapper` in float64: (y [B, C, L], state_out [B, C, K-1]). x [B, C, L], weight
    [C, K] or [C, 1, K], bias [C] or None, state [B, C, K-1] or None (zeros before the start). The state is joined
    before x and each tap is added as its own shifted product: y[t] = sum_j w[j] * joined[t + j] (+ bias); state_out is
    the joined input's last K-1 columns. Computed whole (B * C * L * K multiply-adds); its channels are independent, so
    a caller over the cap windows it by channels."""
    xf = f64(x)
    wf = f64(weight)
    if wf.ndim == 3:
        wf = wf[:, 0, :]
    B, C, L = xf.shape
    K = wf.shape[1]
    past = np.zeros((B, C, K - 1), dtype=np.float64) if state is None else f64(state)
    joined = np.concatenate([past, xf], axis=2)
    y = np.zeros((B, C, L), dtype=np.float64)
    for j in range(K):
        y += wf[None, :, j, None] * joined[:, :, j:j + L]
    if bias is not None:
        y += f64(bias)[None, :, None]
    return y, joined[:, :, L:L + K - 1].copy()


def head_windows(batch: int, heads: int, per_head: int) -> Optional[List[Tuple[int, int, int]]]:
    """None when a reference over `batch` rows of `heads` independent heads, `per_head` multiply-adds each, fits
    `ORACLE_MAX_MACS`; else its (batch row, h0, h1) windows - the first heads of the first row, the middle heads of the
    middle row, the last heads of the last row - each of at most cap/3 multiply-adds (at least one head: a recurrence's
    head is never cut, its whole length is kept)."""
    if batch * heads * per_head <= ORACLE_MAX_MACS:
        return None
    n = max(1, min(heads, int(ORACLE_MAX_MACS / 3 // max(1, per_head))))
    mid = (heads - n) // 2
    return _distinct([(0, 0, n), ((batch - 1) // 2, mid, mid + n), (batch - 1, heads - n, heads)])


class HeadWindowedOracle:
    """The float64 reference on (batch row, head range) windows of an output whose heads are axis `head_axis` (a
    recurrence's rows depend on every earlier row, so it is windowed over its independent heads and batch rows, never
    over rows); measured on those windows only."""

    def __init__(self, blocks, head_axis: int, batch: int, heads: int):
        self.blocks = blocks                              # [((b, h0, h1), float64 array [1, ..., h1-h0, ...])]
        self.head_axis = head_axis
        self.describe = (f"on {len(blocks)} head window(s) of the output (" +
                         "; ".join(f"batch {b} heads {h0}-{h1}" for (b, h0, h1), _ in blocks) +
                         f") of {batch} x {heads} heads")

    def _cut(self, b, h0, h1):
        idx = [slice(None)] * (self.head_axis + 1)
        idx[0], idx[self.head_axis] = slice(b, b + 1), slice(h0, h1)
        return tuple(idx)

    def slices(self, out):
        for (b, h0, h1), ref in self.blocks:
            yield out[self._cut(b, h0, h1)], ref

    def device_slices(self, t):
        """The same windows, cut on the tensor where it lives."""
        for (b, h0, h1), ref in self.blocks:
            yield materialise(t[self._cut(b, h0, h1)]), ref


def _unit_rows(x: np.ndarray, eps: float) -> np.ndarray:
    return x / np.sqrt((x * x).sum(axis=-1, keepdims=True) + eps)


def _spans(L: int, chunk: int):
    """The chunks of a length: (start, end) of each `chunk` tokens, the last one short."""
    return [(t0, min(t0 + chunk, L)) for t0 in range(0, L, chunk)]


def _key_heads(x: np.ndarray, Hv: int) -> np.ndarray:
    """[..., Hk, d] -> [..., Hv, d]: value head h reads key head h // (Hv / Hk)."""
    Hk = x.shape[-2]
    if Hk == 0 or Hv % Hk:
        raise ValueError(f"delta rule oracle: {Hv} value heads are not a whole multiple of {Hk} key heads")
    return np.repeat(x, Hv // Hk, axis=-2)


def _lower(n: int, strict: bool) -> np.ndarray:
    return np.tril(np.ones((n, n), dtype=bool), -1 if strict else 0)


def _decay(c: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """exp(c_i - c_j) where `mask` holds, 0 elsewhere ([h, n] -> [h, n, n]); the masked exponents are never formed."""
    d = c[:, :, None] - c[:, None, :]
    return np.where(mask, np.exp(np.where(mask, d, 0.0)), 0.0)


def _prepare_rows(kn, v, g, beta, chunk):
    """The prepare stage over one batch row ([L, h, d] arrays, keys already normalised): (W, U, gc)."""
    w, u, gc = np.empty(kn.shape), np.empty(v.shape), np.empty(g.shape)
    for t0, t1 in _spans(kn.shape[0], chunk):
        c = np.cumsum(g[t0:t1], 0).T                          # [h, n]: the gate summed inside the chunk
        b = beta[t0:t1].T                                     # [h, n]
        K = kn[t0:t1].transpose(1, 0, 2)                      # [h, n, dk]
        n = t1 - t0
        A = (K @ K.transpose(0, 2, 1)) * _decay(c, _lower(n, True)) * b[:, :, None]
        T = np.linalg.inv(np.eye(n) + A)                      # (I + A)^-1, A strictly lower
        u[t0:t1] = (T @ (b[:, :, None] * v[t0:t1].transpose(1, 0, 2))).transpose(1, 0, 2)
        w[t0:t1] = (T @ ((b * np.exp(c))[:, :, None] * K)).transpose(1, 0, 2)
        gc[t0:t1] = c.T
    return w, u, gc


def _state_rows(kn, w, u, gc, s, chunk):
    """The state stage over one batch row from state s [h, dk, dv]: (each chunk's starting state [NT, h, dk, dv],
    V' [L, h, dv], the final state)."""
    starts, vp = [], np.empty(u.shape)
    for t0, t1 in _spans(kn.shape[0], chunk):
        starts.append(s.copy())
        V = u[t0:t1].transpose(1, 0, 2) - w[t0:t1].transpose(1, 0, 2) @ s       # V' = U - W s
        vp[t0:t1] = V.transpose(1, 0, 2)
        c = gc[t0:t1].T
        last = c[:, -1]
        s = s * np.exp(last)[:, None, None] + kn[t0:t1].transpose(1, 2, 0) @ (V * np.exp(last[:, None] - c)[:, :, None])
    return np.stack(starts), vp, s


def _output_rows(qs, kn, vp, gc, starts, chunk):
    """The output stage over one batch row (queries normalised and scaled): out [L, h, dv]."""
    out = np.empty(vp.shape)
    for i, (t0, t1) in enumerate(_spans(qs.shape[0], chunk)):
        Q, K, c = qs[t0:t1].transpose(1, 0, 2), kn[t0:t1].transpose(1, 0, 2), gc[t0:t1].T
        inter = (Q * np.exp(c)[:, :, None]) @ starts[i]
        intra = ((Q @ K.transpose(0, 2, 1)) * _decay(c, _lower(t1 - t0, False))) @ vp[t0:t1].transpose(1, 0, 2)
        out[t0:t1] = (inter + intra).transpose(1, 0, 2)
    return out


def _normed(x: np.ndarray, qk_l2norm: bool, eps: float) -> np.ndarray:
    return _unit_rows(x, eps) if qk_l2norm else x


def delta_rule_prepare_oracle(k, v, g, beta, *, qk_l2norm: bool, eps: float, chunk: int):
    """The chunked gated delta rule's first stage (`gated_delta_rule_chunk_prepare_kernel`) in float64, from k
    [B, L, Hk, dk], v [B, L, Hv, dv], g and beta [B, L, Hv]: per chunk of `chunk` tokens, A = strictly-lower(beta_i
    k_i.k_j exp(gc_i - gc_j)) of the normalised keys, U = (I + A)^-1 diag(beta) V and W = (I + A)^-1 diag(beta exp(gc))
    K, gc the gate summed inside the chunk: (W [B, L, Hv, dk], U [B, L, Hv, dv], gc [B, L, Hv])."""
    v, g, beta = f64(v), f64(g), f64(beta)
    kn = _normed(_key_heads(f64(k), v.shape[2]), qk_l2norm, eps)
    parts = [_prepare_rows(kn[b], v[b], g[b], beta[b], chunk) for b in range(v.shape[0])]
    return tuple(np.stack([p[i] for p in parts]) for i in range(3))


def delta_rule_state_oracle(k, w, u, gc, state=None, *, qk_l2norm: bool, eps: float, chunk: int):
    """The second stage (`gated_delta_rule_chunk_state_kernel`) in float64, from k [B, L, Hk, dk] and the first
    stage's W, U, gc, from `state` [B, Hv, dk, dv] (None: zeros): per chunk, its starting state s, V' = U - W s, then
    s exp(gc_last) + K^T (V' exp(gc_last - gc)): (the starting states [B, NT, Hv, dk, dv], V' [B, L, Hv, dv], the final
    state [B, Hv, dk, dv])."""
    w, u, gc = f64(w), f64(u), f64(gc)
    B, _, Hv, dk = w.shape
    kn = _normed(_key_heads(f64(k), Hv), qk_l2norm, eps)
    s0 = np.zeros((B, Hv, dk, u.shape[3])) if state is None else f64(state)
    parts = [_state_rows(kn[b], w[b], u[b], gc[b], s0[b].copy(), chunk) for b in range(B)]
    return tuple(np.stack([p[i] for p in parts]) for i in range(3))


def delta_rule_output_oracle(q, k, vp, gc, starts, *, qk_l2norm: bool, eps: float, scale: float, chunk: int):
    """The third stage (`gated_delta_rule_chunk_output_kernel`) in float64, from q, k [B, L, Hk, dk], V' [B, L, Hv, dv],
    gc [B, L, Hv] and the starting states [B, NT, Hv, dk, dv]: per chunk, (q exp(gc)) s + causal(q.k exp(gc_i - gc_j))
    V', q normalised then scaled: out [B, L, Hv, dv]."""
    vp, gc, starts = f64(vp), f64(gc), f64(starts)
    Hv = vp.shape[2]
    qs = _normed(_key_heads(f64(q), Hv), qk_l2norm, eps) * scale
    kn = _normed(_key_heads(f64(k), Hv), qk_l2norm, eps)
    return np.stack([_output_rows(qs[b], kn[b], vp[b], gc[b], starts[b], chunk) for b in range(vp.shape[0])])


def _delta_rule_window(q, k, v, g, beta, state, b, h0, h1, qk_l2norm, eps, scale, chunk):
    """The three stages chained for batch row `b`, value heads h0..h1, over the whole length, in float64 (arrays
    already float64, q and k un-expanded): (out [1, L, h, dv], state [1, h, dk, dv])."""
    Hv = v.shape[2]
    kn = _normed(_key_heads(k[b], Hv)[:, h0:h1], qk_l2norm, eps)
    qs = _normed(_key_heads(q[b], Hv)[:, h0:h1], qk_l2norm, eps) * scale
    vw, gw, bw = v[b][:, h0:h1], g[b][:, h0:h1], beta[b][:, h0:h1]
    s = np.zeros((h1 - h0, q.shape[3], v.shape[3])) if state is None else state[b, h0:h1].copy()
    w, u, gc = _prepare_rows(kn, vw, gw, bw, chunk)
    starts, vp, s = _state_rows(kn, w, u, gc, s, chunk)
    return _output_rows(qs, kn, vp, gc, starts, chunk)[None], s[None]


class LaunchVariant:
    """Another launch of the SAME key a configuration is served at, proven beside the one timed: the kernel's arguments
    of the launch under test with `kwargs` replaced (a constexpr outside the key: the gated delta rule's HAS_STATE) and
    each argument of `alias` {argument: other argument} given the other's buffer (as the wrapper launches that call),
    judged against `oracle` (a reference, or a `WithOutputs` with its own other outputs) at the same tolerances."""

    def __init__(self, kwargs, oracle, alias=None):
        self.kwargs, self.oracle, self.alias = dict(kwargs), oracle, dict(alias or {})


class WithOutputs:
    """The reference of a kernel that writes MORE THAN ONE output: `main`, the reference of the output its key is filed
    and judged under (the argument the family names); `also`, {argument name: (dtype, reference)} of every other output
    it writes, each judged at ITS dtype's tolerance (`autotune_harness.LaunchUnderTest.sweep`): a configuration is
    accepted only when every output meets its own. A reader that measures one output measures `main`. `variants`,
    {name: `LaunchVariant`}: the other calls of the same key, each launched and judged too; a configuration any of them
    refuses is excluded, naming the variant."""

    def __init__(self, main, also, variants=None):
        self.main, self.also, self.variants = main, dict(also), dict(variants or {})
        self.describe = "; ".join(([main.describe] if hasattr(main, "describe") else []) +
                                  [f"also {name} ({dt})" + (f" {ref.describe}" if hasattr(ref, "describe") else "")
                                   for name, (dt, ref) in self.also.items()] +
                                  [f"variant {name} {v.kwargs}" for name, v in self.variants.items()])


def delta_rule_oracle(q, k, v, g, beta, state=None, *, qk_l2norm: bool, eps: float, scale: float
                      ) -> Callable[[], Tuple[Any, Any]]:
    """The reference of the gated delta rule (`ops.gated_delta_rule`) over q, k [B, L, Hk, dk], v [B, L, Hv, dv], g,
    beta [B, L, Hv] from `state` [B, Hv, dk, dv] (None: zeros): (out [B, L, Hv, dv], state [B, Hv, dk, dv]) in float64,
    each whole under the cap, a `HeadWindowedOracle` above it (a head costs L x dk x dv x 3 multiply-adds). It is the
    three stage references chained (`delta_rule_prepare_oracle`, `delta_rule_state_oracle`, `delta_rule_output_oracle`)
    at the kernels' chunk: the chunked form is the recurrence exactly, and its tests hold it to the token recurrence and
    to the vendor's two functions."""
    B, L, Hk, dk = q.shape
    Hv, dv = v.shape[2], v.shape[3]
    if Hk == 0 or Hv % Hk:
        raise ValueError(f"delta_rule_oracle: {Hv} value heads are not a whole multiple of {Hk} key heads")
    q, k, v, g, beta = (f64(x) for x in (q, k, v, g, beta))
    state = None if state is None else f64(state)
    from nbxtensor._impl.ops.gated_delta_rule_chunked import GATED_DELTA_RULE_CHUNK as chunk   # the kernels' chunk

    def window(b, h0, h1):
        return _delta_rule_window(q, k, v, g, beta, state, b, h0, h1, qk_l2norm, eps, scale, chunk)

    def build():
        wins = head_windows(B, Hv, L * dk * dv * 3)
        if wins is None:
            parts = [window(b, 0, Hv) for b in range(B)]
            return np.concatenate([o for o, _ in parts]), np.concatenate([s for _, s in parts])
        parts = [(w, window(*w)) for w in wins]
        return (HeadWindowedOracle([(w, o) for w, (o, _) in parts], 2, B, Hv),
                HeadWindowedOracle([(w, s) for w, (_, s) in parts], 1, B, Hv))
    return build

def _top_first(v: np.ndarray, n: int) -> np.ndarray:
    """The ids of the n largest values of each row, the largest first, the lower id first on an exact tie."""
    ids = np.broadcast_to(np.arange(v.shape[-1]), v.shape)
    return np.stack([np.lexsort((i, -r))[:n] for i, r in zip(ids, v)])


def _group_scores(c: np.ndarray, n_group: int, group_score: str) -> np.ndarray:
    g = np.sort(c.reshape(c.shape[0], n_group, -1), axis=-1)[..., ::-1]
    return g[..., :2].sum(-1) if group_score == "top2_sum" else g[..., 0]


def moe_route_oracle(hidden, router_weight, choice_bias, *, score_fn: str, top_k: int, n_group: int, topk_group: int,
                     group_score: str, fill: float, renorm_eps: Optional[float], scale: float
                     ) -> Callable[[], Tuple[Any, Any, Any, Any]]:
    """The reference of the routing op (`ops.moe_route`) of hidden [T, H] over router_weight [E, H] with choice_bias
    [E] (or None), in float64: (indices [T, top_k] int64, weights [T, top_k], the choice values the final top-k ranks
    [T, E] (a dropped group's experts at `fill`), the group scores [T, n_group]). The slots come largest first, the
    lower id first on an exact tie (the op's slot order is not its contract: compare sets, pair weights by id)."""
    x, w = f64(hidden), f64(router_weight)
    bias = None if choice_bias is None else f64(choice_bias)
    if score_fn not in ("sigmoid", "softmax") or group_score not in ("top2_sum", "max"):
        raise ValueError(f"moe_route_oracle: score_fn {score_fn!r} / group_score {group_score!r} is not one the op "
                         f"computes")

    def build():
        logits = x @ w.T
        if score_fn == "sigmoid":
            s = 1.0 / (1.0 + np.exp(-logits))
        else:
            p = np.exp(logits - logits.max(-1, keepdims=True))
            s = p / p.sum(-1, keepdims=True)
        c = s if bias is None else s + bias
        gs = _group_scores(c, n_group, group_score)
        kept = np.zeros(gs.shape, dtype=bool)
        np.put_along_axis(kept, _top_first(gs, topk_group), True, axis=-1)
        c = np.where(np.repeat(kept, c.shape[-1] // n_group, axis=-1), c, fill)
        idx = _top_first(c, top_k)
        wt = np.take_along_axis(s, idx, -1)
        if renorm_eps is not None:
            wt = wt / (wt.sum(-1, keepdims=True) + renorm_eps)
        return idx.astype(np.int64), wt * scale, c, gs
    return build


def host_values(t) -> np.ndarray:
    """A kernel's output as NUMBERS, whatever dtype it carries: `Tensor.numpy()` hands bf16 back as 2-byte void
    items (numpy has no bfloat16), decoded here exactly through `bf16_bits_to_f32`."""
    host = t.numpy()
    dt = getattr(host, "dtype", None)
    if dt is not None and dt.kind == "V" and dt.itemsize == 2:
        return bf16_bits_to_f32(np.ascontiguousarray(host).view(np.uint16))
    return host


def materialise(piece):
    """A cut ready to be read as numbers: a tensor's slice is a view whose strides no flat reader follows, so it is made
    contiguous on the device before it crosses; an array is handed back."""
    contiguous = getattr(piece, "contiguous", None)
    return contiguous() if callable(contiguous) else piece


#: Elements compared at once: a comparison holds a few float64 arrays of this length beside the output and the
#: reference, not of their whole length.
_DEVIATION_CHUNK = 1 << 20


def _largest_deviation(slices: Iterable) -> float:
    """The largest deviation over a windowed oracle's (piece, reference) pairs, each pair let go before the next is
    made: the next window's reference may be computed only then (`RowWindowedOracle`)."""
    worst = 0.0
    pairs = iter(slices)
    while (pair := next(pairs, None)) is not None:
        piece, ref = pair
        worst = max(worst, oracle_deviation(host_values(piece) if hasattr(piece, "data_ptr") else piece, ref))
        del pair, piece, ref
    return worst


def deviation_against(out_tensor, oracle) -> float:
    """The deviation of a kernel's output against `oracle`, reading from the device only what the oracle measures (a
    windowed oracle's windows, cut where the output lives). Of a several-output reference (`WithOutputs`), its main
    output's: the others are measured each on its own buffer, by the caller that holds them."""
    if isinstance(oracle, WithOutputs):
        oracle = oracle.main
    if hasattr(oracle, "device_slices"):
        return _largest_deviation(oracle.device_slices(out_tensor))
    return oracle_deviation(host_values(out_tensor), oracle)


def oracle_deviation(out: np.ndarray, oracle) -> float:
    """max |out - oracle| relative to the oracle's own magnitude; inf when one side is not finite where the other is,
    or the shapes differ. A windowed oracle is measured on its windows, the largest deviation among them."""
    if hasattr(oracle, "slices"):
        return _largest_deviation(oracle.slices(np.asarray(out)))
    flat = lambda a: np.asarray(a).reshape(-1)                                                   # noqa: E731
    x, y = flat(out), flat(oracle)
    band = (flat(oracle.lo), flat(oracle.hi)) if isinstance(oracle, Bracketed) else None
    if x.shape != y.shape:
        return float("inf")
    scale, far, measured = 0.0, 0.0, False    # the reference's magnitude, the largest distance to it, any finite value
    for at in range(0, x.size, _DEVIATION_CHUNK):
        cut = slice(at, at + _DEVIATION_CHUNK)
        a, b = x[cut].astype(np.float64), y[cut].astype(np.float64)
        finite = np.isfinite(b)
        if not np.array_equal(np.isfinite(a), finite):
            return float("inf")
        if not finite.any():
            continue
        measured = True
        scale = max(scale, float(np.abs(b[finite]).max()))
        if band is None:
            distance = np.abs(a[finite] - b[finite])
        else:                             # the distance outside the band; inside it the output is right
            lo, hi = (edge[cut].astype(np.float64)[finite] for edge in band)
            distance = np.maximum(np.maximum(lo - a[finite], a[finite] - hi), 0.0)
        far = max(far, float(distance.max()))
    if not measured:
        return 0.0
    if scale == 0.0:                      # a reference of zeros is met exactly or not at all
        return 0.0 if np.array_equal(x, y) else float("inf")
    return far / scale
