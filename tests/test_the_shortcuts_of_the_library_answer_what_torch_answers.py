"""Every speed shortcut merged into nbxtensor compared, in fp16 and fp32, against the answer torch defines, written here
in NumPy.

Each test exercises the shortcut exclusively through nbxtensor's public API, proves via an allocation counter
(`counted_allocations`), kernel profiler (`nbxtensor.profile.kernel_times`), layout/dtype check, or value sensitivity
that the shortcut actually fired, and compares the result to the operation's own formula.

Tolerance rule: no hand-picked threshold. For exact operations (views, moves, comparisons, integer ops), exact equality
is required. For floating-point arithmetic the reference is the formula in fp64, and an answer may leave it by two
things: half a step of the dtype it is stored in, because a store rounds once, and what mathematically equivalent
calculation orders in single precision disagree by, measured inside the test (forward, reversed and split sums; a
function and its equivalent formula). For float32 matrix products we use the Higham & Mary (2019, Theorem 2.4)
probabilistic rounding bound `sqrt(K) * eps * |alpha| * (|A| @ |B|) + 2 * eps * (|beta| * |bias| + |ref|)` evaluated in
fp64 (with `u = eps / 2`, two independent orders differ by `2 * sqrt(K) * u = sqrt(K) * eps`). For
`rsub(x, y, alpha)` (`y - alpha * x`), the bound is the deterministic IEEE-754 two-op one,
`eps * (|alpha * x| + |ref|)`.

Shortcuts covered (PR number, shortcut, trigger condition):
- PR 226: (a) Tensor.view on strided tensors returns a zero-copy view when strides express the shape;
          (b) batched matrix products (matmul, linear, bmm, baddbmm) by one matrix lay/cast that matrix at most once.
- PR 221: (a) unary element-wise ops read a permuted tensor where it lies without a contiguous copy;
          (b) single-axis reductions (std, var, prod, any, all) turn a permuted operand once without a double copy.
- PR 229: batched products (bmm, baddbmm, matmul, linear) stretch the batch axis alone and keep positive inner steps on
          size-1 axes (M=1, K=1, N=1) without copying a stretched batch matrix B times.
- PR 231: 2D matrix products (mm, addmm) keep positive inner steps on size-1 stride-0 axes without copying them, while
          still laying out a repeated row/column of B.
- PR 230: conv2d cuts in width (axis=3) when a single output row exceeds conv2d.band_bytes (and in height when it fits),
          with arbitrary stride, padding not a multiple of stride, dilation, groups, and bias.
- PR 201 & PR 205: op-table handlers (via nbxtensor.tuning.resolve_op) accept the full ATen positional argument list and
          compute the same result as the short list and as the formula.
- PR 191: public products (matmul, mm, bmm, addmm, linear, conv2d, scaled_dot_product_attention) store the width their
          caller passes via `contract_half` (fp16 when True, conservative fp32 when False on hardware without native bf16).
- PR 190: math-route scaled_dot_product_attention (non-power-of-2 head_dim) keeps raw q @ k^T scores of an fp16 attention
          in fp32 on every hardware, native bf16 or not, even when `contract_half=True` is passed: they are held before
          the scale, where they pass fp16's range. The kernels expected are read from the route the library takes on
          this hardware (`flash_route_heads`, `launch_keys`), and the math route is also run by order.
- PR 196: PagedKVCache (decode, decode_rows, chunk_attention) honours a sliding key `window` and bidirectional `spans`,
          and flash/SDPA attention keeps a finite non-zero row when its first key tile is wholly masked.
- PR 207: every share of a fused MoE layer served through ExpertSlotStore runs the same grouped kernel as the whole
          resident layer and matches the formula.
- PR 245: fused_moe supports activation='gelu' and activation='gelu_tanh' across both the 1-token SIMT fast band and
          the multi-token grouped GEMM route.
- PR 244: matrix product row class 64 (rows 57..63 vs 64, CUDA and Metal) and addmm bias broadcasting ([], [1], [1,1],
          [N], [1,N], [M,1] for M<=4) without reading past the bias buffer.
"""
from __future__ import annotations

import ctypes
import dataclasses
import functools
import itertools
import math
from collections import OrderedDict
from contextlib import contextmanager

import numpy as np
import pytest

import nbxtensor
import nbxtensor.nn.functional as NF
from nbxtensor import DType, Tensor
from nbxtensor._impl.kernel_identity import kernel as declared_kernel
from nbxtensor._impl.ops.attention_wrappers import flash_route_heads
from nbxtensor._impl.ops.matmul_m8n8k4 import matmul_m8n8k4_kernel
from nbxtensor.device import gpu_backend
from nbxtensor.dtype import policy as dtype_policy
from nbxtensor.memory.expert_slots import ExpertSlotStore
from nbxtensor.memory.paged_kv import PagedKVCache, chunk_attention
from nbxtensor.ops import launch_keys, tiling_policy, tiling_sizes
from nbxtensor.profile import kernel_times
from nbxtensor.tuning import resolve_op

pytestmark = pytest.mark.usefixtures("needs_device")

NP_DTYPES = [np.float16, np.float32]
NBX_DTYPES = {np.float16: DType.float16, np.float32: DType.float32}


#: the orders a sum is taken in, all in one dtype
ORDERS = ("forward", "reversed", "split")


def _on_nbx(arr: np.ndarray) -> Tensor:
    return Tensor.from_numpy(np.ascontiguousarray(arr)).to_device(0)


def _buffers(sizes):
    """Allocations for tensor values (excluding tiny stride/metadata scratch <= 64 bytes)."""
    return [n for n in sizes if n > 64]


@contextmanager
def _with_native_bf16(flag: bool):
    """Temporarily set dtype_policy.compute().native_bf16 and restore every field on exit."""
    before = dtype_policy.compute()
    dtype_policy.set_compute(native_bf16=flag)
    try:
        yield
    finally:
        dtype_policy.set_compute(**{f.name: getattr(before, f.name) for f in dataclasses.fields(before)})


def _runs(count: int, order: str):
    """The terms 0..count-1 in the order they are summed: one run, or 16 whose partial sums are then added."""
    if order == "split":
        step = max(1, count // 16)
        return [range(s, min(s + step, count)) for s in range(0, count, step)]
    return [range(count) if order == "forward" else range(count - 1, -1, -1)]


def _accumulate(term, count: int, order: str):
    """term(0) + ... + term(count - 1), one rounding an addition, in the dtype of the terms."""
    total = None
    for run in _runs(count, order):
        part = None
        for i in run:
            part = term(i) if part is None else part + term(i)
        total = part if total is None else total + part
    return total


def _sum(x: np.ndarray, order: str = "forward") -> np.ndarray:
    """The sum over the last axis, which is kept."""
    return _accumulate(lambda i: x[..., i:i + 1], x.shape[-1], order)


def _product(a: np.ndarray, b: np.ndarray, dtype=np.float64, order: str = "forward") -> np.ndarray:
    """a @ b, each product and each addition rounded to `dtype`."""
    a, b = a.astype(dtype), b.astype(dtype)
    return _accumulate(lambda k: a[..., k:k + 1] * b[..., k:k + 1, :], a.shape[-1], order)


def _addmm(bias, a, b, beta, alpha, dtype=np.float64, order="forward"):
    return dtype(beta) * bias.astype(dtype) + dtype(alpha) * _product(a, b, dtype, order)


def _softmax(x: np.ndarray, order: str = "forward", through_log: bool = False) -> np.ndarray:
    """Over the last axis, in x's dtype: exp(x) / sum exp(x), or exp(x - log sum exp(x))."""
    top = x.max(axis=-1, keepdims=True)
    e = np.exp(x - top)
    if through_log:
        return np.exp(x - (top + np.log(_sum(e, order))))
    return e / _sum(e, order)


def _attention(q, k, v, scale, mask=None, dtype=np.float64, order="forward", through_log=False, half_weights=False):
    """softmax(scale * q @ k^T) @ v, the keys where `mask` is False left out; unrounded to the stored dtype."""
    scores = _product(q, np.swapaxes(k, -2, -1), dtype, order) * dtype(scale)
    if mask is not None:
        scores = np.where(mask, scores, dtype(-np.inf))
    weights = _softmax(scores, order, through_log)
    if half_weights:
        weights = weights.astype(np.float16)
    return _product(weights, v, dtype, order)


def _half_weights() -> bool:
    """Whether this device rounds the attention weights to V's half before p @ V (`precision.attention_weights`)."""
    return launch_keys.attention_weights_dtype(DType.float32, DType.float16) == DType.float16


def _attention_orders(q, k, v, scale, mask=None):
    orders = [_attention(q, k, v, scale, mask, np.float32, order) for order in ORDERS]
    orders.append(_attention(q, k, v, scale, mask, np.float32, through_log=True))
    if v.dtype == np.float16 and _half_weights():
        orders.append(_attention(q, k, v, scale, mask, np.float32, half_weights=True))
    return orders


def _conv2d(x, w, b, stride=(1, 1), padding=(0, 0), dilation=(1, 1), groups=1, dtype=np.float64, order="forward"):
    """The cross-correlation, each output the product of one window of x, laid flat, by its filter."""
    (n, c, _, _), (out_c, per_group, kh, kw) = x.shape, w.shape
    x = np.pad(x, ((0, 0), (0, 0), (padding[0],) * 2, (padding[1],) * 2))
    starts = [np.arange(0, x.shape[2 + i] - dilation[i] * (size - 1), stride[i]) for i, size in enumerate((kh, kw))]
    rows, cols = (starts[i][:, None] + dilation[i] * np.arange(size) for i, size in enumerate((kh, kw)))
    windows = x[:, :, rows[:, None, :, None], cols[None, :, None, :]]  # n, c, out_h, out_w, kh, kw
    out_h, out_w = windows.shape[2:4]
    windows = windows.reshape(n, groups, c // groups, out_h * out_w, kh * kw).swapaxes(2, 3)
    filters = w.reshape(groups, out_c // groups, per_group * kh * kw).swapaxes(1, 2)
    out = _product(windows.reshape(n, groups, out_h * out_w, -1), filters, dtype, order)
    out = out.swapaxes(2, 3).reshape(n, out_c, out_h, out_w)
    return out if b is None else out + b.astype(dtype)[:, None, None]


def _spread(answers) -> float:
    """The widest disagreement between any two of them, at any element."""
    return max(float(np.max(np.abs(x.astype(np.float64) - y.astype(np.float64))))
               for x, y in itertools.combinations(answers, 2))


def _assert_matches_orders(got_nbx: Tensor, exact: np.ndarray, orders: list[np.ndarray], label: str, np_dtype):
    """`got` is `exact` (fp64) within half a step of `np_dtype`, where it is stored, plus what the equivalent
    single-precision `orders` of the same formula disagree by, with each other and with `exact`."""
    got = got_nbx.contiguous().numpy()
    assert exact.dtype == np.float64 and {o.dtype.type for o in orders} == {np.float32}, f"{label}: a reference's dtype"
    assert got.shape == exact.shape, f"{label}: shape {got.shape} != {exact.shape}"
    assert got.dtype == np_dtype, f"{label}: dtype {got.dtype} != {np_dtype}"
    assert np.isfinite(exact).all() and np.isfinite(got).all(), f"{label}: a value is not finite"
    half_step = 0.5 * np.spacing(np.abs(exact).astype(np_dtype)).astype(np.float64)
    bound = half_step + _spread([exact, *orders])
    off = np.abs(got.astype(np.float64) - exact)
    at = np.unravel_index(int(np.argmax(off - bound)), off.shape)
    assert off[at] <= bound[at], (
        f"{label}: |nbxtensor - exact| = {off[at]:.6e} exceeds half a step and the orders' spread, {bound[at]:.6e} "
        f"(dtype={got.dtype}, shape={got.shape}, at={at})"
    )


def _assert_matmul_matches(got_nbx: Tensor, a: np.ndarray, b: np.ndarray, label: str, *,
                           bias: np.ndarray | None = None, alpha: float = 1.0, beta: float = 1.0,
                           bias_after_store: bool = False):
    """Compare beta * bias + alpha * a @ b, stored in the operands' dtype, to its value in fp64.

    For float16 outputs: half a step and the spread of the single-precision orders (`_assert_matches_orders`).
    `bias_after_store`: the operation is a product stored in that dtype, then an addition (`linear`), one more order.
    For float32 outputs, uses Higham & Mary (2019, Theorem 2.4) probabilistic rounding bound evaluated in fp64:
    two independent IEEE-754 reduction orders of length K with unit roundoff u = eps / 2 differ by at most
    2 * sqrt(K) * u * |alpha| * (|A| @ |B|) = sqrt(K) * eps * |alpha| * (|A| @ |B|), plus 2 * eps for bias/store.
    """
    held = np.zeros((), a.dtype) if bias is None else bias
    exact = _addmm(held, a, b, beta, alpha)
    if a.dtype == np.float16:
        orders = [_addmm(held, a, b, beta, alpha, np.float32, order) for order in ORDERS]
        if bias_after_store:
            orders.append(beta * held.astype(np.float32)
                          + (alpha * _product(a, b, np.float32)).astype(a.dtype).astype(np.float32))
        _assert_matches_orders(got_nbx, exact, orders, label, np.float16)
        return
    got, r0 = got_nbx.contiguous().numpy(), exact.astype(np.float32)
    assert got.shape == r0.shape, f"{label}: shape {got.shape} != {r0.shape}"
    assert got.dtype == r0.dtype, f"{label}: dtype {got.dtype} != {r0.dtype}"
    assert np.isfinite(got).all() and np.isfinite(r0).all(), f"{label}: a value is not finite"
    K = a.shape[-1]
    eps = float(np.finfo(got.dtype).eps)
    cond = abs(alpha) * _product(np.abs(a), np.abs(b))
    bound = math.sqrt(K) * eps * cond + 2.0 * eps * np.abs(r0.astype(np.float64))
    if bias is not None:
        bound = bound + 2.0 * eps * abs(beta) * np.broadcast_to(np.abs(bias.astype(np.float64)), r0.shape)
    diff = np.abs(got.astype(np.float64) - r0.astype(np.float64))
    excess = diff - bound
    worst = int(np.argmax(excess))
    idx = np.unravel_index(worst, r0.shape)
    assert excess[idx] <= 0.0, (
        f"{label}: |nbxtensor - exact| = {diff[idx]:.6e} exceeds Higham & Mary (2019) bound {bound[idx]:.6e} "
        f"(K={K}, dtype={got.dtype}, shape={got.shape}, at={idx})"
    )


def _assert_exact(got_nbx: Tensor, ref: np.ndarray, label: str):
    got = got_nbx.contiguous().numpy()
    assert got.shape == ref.shape, f"{label}: shape {got.shape} != {ref.shape}"
    assert got.dtype == ref.dtype, f"{label}: dtype {got.dtype} != {ref.dtype}"
    assert np.array_equal(got, ref, equal_nan=True), f"{label}: values differ"


def _attention_product_kernels(heads: int, tq: int, tk: int, d: int, np_dtype, forced_math: bool) -> set[str]:
    """The kernels an attention of these sizes multiplies with on this device, read where the library decides them (its
    route, its matrix unit), under the names a kernel-time table gives them."""
    dt, name = NBX_DTYPES[np_dtype], {np.float16: "fp16", np.float32: "fp32"}[np_dtype]
    try:
        flash = not forced_math and flash_route_heads(tq, tk, d, name, name, name) <= heads
    except ValueError:  # no head count takes the flash at these lengths under this device's budget: the math route
        flash = False
    if flash:
        kernel = declared_kernel(launch_keys.UNIT_FLASH if launch_keys.unit_flash_takes(d, dt, dt, dt)
                                 else launch_keys.FLASH)
    elif launch_keys.matrix_unit_takes(dt, dt, tq):
        kernel = matmul_m8n8k4_kernel
    else:
        kernel = declared_kernel(launch_keys.BADDBMM)
    return {getattr(kernel, "fn", kernel).__name__}


def _kernel_launches(table) -> dict[str, int]:
    return {name: int(row[0]) for name, row in table.rows.items()}


# ===================================================================================================
# PR 226: strided Tensor.view (zero-copy) & batched product by one matrix (single layout copy)
# ===================================================================================================

@pytest.mark.parametrize("np_dtype", NP_DTYPES, ids=["fp16", "fp32"])
@pytest.mark.parametrize("case", ["transposed_split", "sliced_fold", "shifted_offset", "expanded_split", "transposed_unit_axis"])
def test_pr226_strided_view_copies_nothing_and_matches_torch(np_dtype, case, counted_allocations):
    """PR 226: Tensor.view on a permuted/shifted/expanded strided tensor returns a zero-copy view of the elements NumPy reads."""
    rng = np.random.default_rng(226)
    if case == "transposed_split":
        a = rng.standard_normal((6, 4, 10)).astype(np_dtype)
        nx, tx = _on_nbx(a).transpose(0, 1), a.copy().swapaxes(0, 1)
        asked = (4, 6, 2, 5)
    elif case == "sliced_fold":
        a = rng.standard_normal((3, 8, 20)).astype(np_dtype)
        nx, tx = _on_nbx(a)[:, :, :10], a.copy()[:, :, :10]
        asked = (24, 10)
    elif case == "shifted_offset":
        a = rng.standard_normal((5, 8, 20)).astype(np_dtype)
        nx, tx = _on_nbx(a)[1:, 2:6, 4:14], a.copy()[1:, 2:6, 4:14]
        asked = (4, 4, 2, 5)
    elif case == "expanded_split":
        a = rng.standard_normal((3, 1, 20)).astype(np_dtype)
        nx, tx = _on_nbx(a).expand(3, 7, 20), np.broadcast_to(a, (3, 7, 20))
        asked = (3, 7, 4, 5)
    else:
        a = rng.standard_normal((6, 10)).astype(np_dtype)
        nx, tx = _on_nbx(a).t(), a.copy().T
        asked = (10, 1, 6)

    assert not nx.is_contiguous()
    sizes = counted_allocations()
    nv = nx.view(*asked)
    assert list(sizes) == [], f"PR 226 view allocated {sizes} instead of zero copies"
    assert nv.data_ptr() == nx.data_ptr()
    tv = tx.reshape(asked)
    assert np.shares_memory(tv, tx)
    _assert_exact(nv, tv, f"pr226_view_{case}_{np_dtype.__name__}")

    if case != "expanded_split":
        nv[0].fill_(3.0)
        tv[0] = 3.0
        _assert_exact(nx, tx, f"pr226_view_write_{case}_{np_dtype.__name__}")


@pytest.mark.parametrize("np_dtype", NP_DTYPES, ids=["fp16", "fp32"])
@pytest.mark.parametrize("op_name", ["matmul_turned", "linear", "bmm_spread", "baddbmm_spread"])
def test_pr226_batched_product_by_one_matrix_lays_once_and_matches_torch(np_dtype, op_name, counted_allocations):
    """PR 226: batched product by one matrix lays/casts that matrix at most once, not B times."""
    B, M, K, N = 8, 32, 64, 48
    itemsize = np.dtype(np_dtype).itemsize
    ch = np_dtype == np.float16
    rng = np.random.default_rng(2260)
    x_np = (rng.standard_normal((B, M, K)) * 0.5).astype(np_dtype)
    w_np = (rng.standard_normal((K, N)) * 0.5).astype(np_dtype)
    bias_np = (rng.standard_normal((B, M, N)) * 0.5).astype(np_dtype)

    nx = _on_nbx(x_np)
    nw_turned = _on_nbx(np.ascontiguousarray(w_np.T)).transpose(-1, -2)
    nw_linear = _on_nbx(np.ascontiguousarray(w_np.T))
    nbias = _on_nbx(bias_np)

    def _run_nbx():
        if op_name == "matmul_turned":
            return nbxtensor.matmul(nx, nw_turned, contract_half=ch)
        if op_name == "linear":
            return NF.linear(nx, nw_linear, contract_half=ch)
        if op_name == "bmm_spread":
            return nbxtensor.bmm(nx, nw_turned.unsqueeze(0).expand(B, K, N), contract_half=ch)
        return nbxtensor.baddbmm(nbias, nx, nw_turned.unsqueeze(0).expand(B, K, N))

    _run_nbx()  # warmup
    sizes = counted_allocations()
    got = _run_nbx()
    bufs = _buffers(sizes)
    full_batch_w_bytes = B * K * N * itemsize
    assert full_batch_w_bytes not in bufs, (
        f"PR 226 {op_name}: allocated full batched copy {full_batch_w_bytes} bytes in {bufs}"
    )

    wide = np.float32 if op_name == "baddbmm_spread" and got.nbx_dtype == DType.float32 else np_dtype
    label = f"pr226_{op_name}_{np_dtype.__name__}"
    if op_name == "baddbmm_spread":
        _assert_matmul_matches(got, x_np.astype(wide), w_np.astype(wide), label, bias=bias_np.astype(wide))
    else:
        _assert_matmul_matches(got, x_np, w_np, label)


# ===================================================================================================
# PR 221: permuted unary element-wise ops (zero copy) & permuted reductions (turn once)
# ===================================================================================================

UNARY_EXACT = {
    "relu": (NF.relu, lambda x: np.maximum(x, 0)),
    "abs": (nbxtensor.abs, np.abs),
    "neg": (nbxtensor.neg, np.negative),
    "floor": (nbxtensor.floor, np.floor),
    "ceil": (nbxtensor.ceil, np.ceil),
    "round": (nbxtensor.round, np.rint),
    "trunc": (nbxtensor.trunc, np.trunc),
    "clamp": (lambda x: nbxtensor.clamp(x, -0.5, 0.25), lambda x: np.clip(x, -0.5, 0.25)),
    "threshold": (lambda x: NF.threshold(x, 0.1, -3.0),
                  lambda x: np.where(x > x.dtype.type(0.1), x, x.dtype.type(-3.0))),
}


def _each(fn):
    """`fn` of Python's floats over an array, rounded once to the array's dtype."""
    return lambda x: np.array([fn(v) for v in x.ravel().tolist()], np.float64).reshape(x.shape).astype(x.dtype)


_erf, _erfc = _each(math.erf), _each(math.erfc)


def _gelu(x):
    return 0.5 * x * (1.0 + _erf(x / math.sqrt(2.0)))


def _gelu_tanh(x):
    return 0.5 * x * (1.0 + np.tanh(math.sqrt(2.0 / math.pi) * (x + 0.044715 * x * x * x)))


def _silu(x):
    return x / (1.0 + np.exp(-x))


# (nbx_fn, formula, equivalent formula): each formula computes in the dtype of its operand
UNARY_FLOAT = {
    "gelu": (NF.gelu, _gelu, lambda x: 0.5 * x * _erfc(-x / math.sqrt(2.0))),
    "gelu_tanh": (lambda x: NF.gelu(x, approximate="tanh"), _gelu_tanh,
                  lambda x: 0.5 * x * (1.0 + (1.0 - 2.0 / (np.exp(2.0 * math.sqrt(2.0 / math.pi) * (x + 0.044715 * x * x * x)) + 1.0)))),
    "silu": (NF.silu, _silu, lambda x: x * (np.exp(x) / (1.0 + np.exp(x)))),
    "exp": (nbxtensor.exp, np.exp, lambda x: np.exp2(x * math.log2(math.e))),
    "exp2": (nbxtensor.exp2, np.exp2, lambda x: np.exp(x * math.log(2.0))),
    "sqrt": (nbxtensor.sqrt, np.sqrt, lambda x: x * (1.0 / np.sqrt(x))),
    "rsqrt": (nbxtensor.rsqrt, lambda x: 1.0 / np.sqrt(x), lambda x: np.sqrt(1.0 / x)),
    "log": (nbxtensor.log, np.log, lambda x: np.log2(x) * math.log(2.0)),
    "reciprocal": (nbxtensor.reciprocal, lambda x: 1.0 / x, lambda x: np.sign(x) * np.exp(-np.log(np.abs(x)))),
    "erf": (nbxtensor.erf, _erf, lambda x: 1.0 - _erfc(x)),
    "tan": (nbxtensor.tan, np.tan, lambda x: np.sin(x) / np.cos(x)),
    "softplus": (lambda x: NF.softplus(x, beta=2.0), lambda x: np.log1p(np.exp(2.0 * x)) / 2.0,
                 lambda x: np.logaddexp(x.dtype.type(0.0), 2.0 * x) / 2.0),
    "leaky_relu": (lambda x: NF.leaky_relu(x, negative_slope=0.2), lambda x: np.where(x > 0, x, x * 0.2),
                   lambda x: np.maximum(x, 0.0) + 0.2 * np.minimum(x, 0.0)),
    "elu": (lambda x: NF.elu(x, alpha=0.7), lambda x: np.where(x > 0, x, 0.7 * np.expm1(x)),
            lambda x: np.where(x > 0, x, 0.7 * (np.exp2(x * math.log2(math.e)) - 1.0))),
    "celu": (lambda x: NF.celu(x, alpha=0.7), lambda x: np.where(x > 0, x, 0.7 * np.expm1(x / 0.7)),
             lambda x: np.maximum(x, 0.0) + np.minimum(0.7 * (np.exp(x / 0.7) - 1.0), 0.0)),
}


@pytest.mark.parametrize("np_dtype", NP_DTYPES, ids=["fp16", "fp32"])
@pytest.mark.parametrize("name", sorted(UNARY_EXACT))
def test_pr221_permuted_unary_exact_copies_nothing_and_matches_torch(np_dtype, name, counted_allocations):
    """PR 221: exact unary op reads permuted input where it lies (1 alloc = output, same strides)."""
    nbx_fn, formula = UNARY_EXACT[name]
    rng = np.random.default_rng(221)
    host = rng.standard_normal((3, 17, 5, 31)).astype(np_dtype)
    nx = _on_nbx(host).permute(0, 2, 3, 1)
    assert not nx.is_contiguous()
    nbx_fn(nx)  # warmup
    sizes = counted_allocations()
    out = nbx_fn(nx)
    assert len(sizes) == 1, f"PR 221 {name}: expected 1 allocation (output only), got {sizes}"
    assert tuple(out.stride()) == tuple(nx.stride())
    _assert_exact(out, formula(host.transpose(0, 2, 3, 1)), f"pr221_{name}_{np_dtype.__name__}")


@pytest.mark.parametrize("np_dtype", NP_DTYPES, ids=["fp16", "fp32"])
@pytest.mark.parametrize("name", sorted(UNARY_FLOAT))
def test_pr221_permuted_unary_float_copies_nothing_and_matches_torch(np_dtype, name, counted_allocations, request):
    """PR 221: floating unary op reads permuted input where it lies and matches its formula within the equivalent orders' spread."""
    nbx_fn, formula, equivalent = UNARY_FLOAT[name]
    rng = np.random.default_rng(2211)
    if name in ("sqrt", "rsqrt", "log"):
        host = (np.abs(rng.standard_normal((3, 17, 5, 31))) + 0.25).astype(np_dtype)
    elif name == "reciprocal":
        raw = rng.standard_normal((3, 17, 5, 31))
        host = np.where(np.abs(raw) < 0.25, 0.5, raw).astype(np_dtype)
    elif name == "tan":
        host = rng.uniform(-1.2, 1.2, (3, 17, 5, 31)).astype(np_dtype)
    else:
        host = rng.standard_normal((3, 17, 5, 31)).astype(np_dtype)

    nx = _on_nbx(host).permute(0, 2, 3, 1)
    assert not nx.is_contiguous()
    nbx_fn(nx)  # warmup
    sizes = counted_allocations()
    out = nbx_fn(nx)
    assert len(sizes) == 1, f"PR 221 {name}: expected 1 allocation (output only), got {sizes}"
    assert tuple(out.stride()) == tuple(nx.stride())

    if name == "gelu" and np_dtype is np.float32 and gpu_backend() == "metal":
        # the Metal code generator writes `tl.math.erf`, which gelu calls, as Abramowitz-Stegun 7.1.26, 1.5e-7 ABSOLUTE:
        # far from the last bit of a small fp32 value. Strict, so its cure turns this cell red. `nbxtensor.erf` has its
        # own fp32 polynomial (`ops/erf.py`) and owes the bound here too.
        request.node.add_marker(pytest.mark.xfail(strict=True, raises=AssertionError,
                                                  reason="Metal's erf helper is 1.5e-7 absolute in fp32"))
    x = host.transpose(0, 2, 3, 1)
    exact, single = formula(x.astype(np.float64)), x.astype(np.float32)
    orders = [formula(single), equivalent(single)]
    if name == "gelu_tanh":
        # gelu_tanh(x) = 0.5 * x * (1 + tanh(z)), |d(tanh)/dz| = sech^2(z) <= 1.
        # Comparing the fp64 tanh to an exp2-based tanh (Triton) over 4 elementary ops gives
        # element-wise IEEE-754 error <= max(spread of the orders, 4 * eps * |ref|) (no constant floor).
        got_np = out.contiguous().numpy()
        refs = [ref.astype(np_dtype) for ref in (exact, *orders)]
        r0_np, spread = refs[0], _spread(refs)
        assert got_np.shape == r0_np.shape and got_np.dtype == r0_np.dtype
        eps = float(np.finfo(got_np.dtype).eps)
        bound = np.maximum(spread, 4.0 * eps * np.abs(r0_np.astype(np.float64)))
        diff = np.abs(got_np.astype(np.float64) - r0_np.astype(np.float64))
        assert np.all(diff <= bound), f"pr221_gelu_tanh_{np_dtype.__name__}: max diff {diff.max():.6e} > bound"
    elif name == "softplus" and np_dtype is np.float32:
        # the two orders share one log1p and agree with each other on its error: their spread says nothing of another
        # exp. The bound is the published accuracy of the steps, the loosest backend's (Metal Shading Language
        # Specification, tables 8.1 and 8.2), z = beta x: exp 3 + floor(2 |z|) ulp, reaching the result
        # times sigmoid(z) / log1p(exp(z)) <= 1; log1p 4 ulp; the division by beta 2.5 ulp.
        beta = 2.0  # UNARY_FLOAT's
        z = beta * x.astype(np.float64)
        got_np = out.contiguous().numpy()
        assert got_np.shape == exact.shape and got_np.dtype == np_dtype
        ulps = np.abs(got_np.astype(np.float64) - exact) / (float(np.finfo(np_dtype).eps) * exact)
        bound = (3.0 + np.floor(2.0 * np.abs(z))) / (1.0 + np.exp(-z)) / (beta * exact) + 4.0 + 2.5
        assert np.all(ulps <= bound), f"pr221_softplus_float32: {(ulps / bound).max():.2f} of the bound"
    else:
        _assert_matches_orders(out, exact, orders, f"pr221_{name}_{np_dtype.__name__}", np_dtype)


@pytest.mark.parametrize("np_dtype", NP_DTYPES, ids=["fp16", "fp32"])
@pytest.mark.parametrize("name", ["std", "var", "prod", "any", "all"])
def test_pr221_permuted_reduction_turns_once_and_matches_torch(np_dtype, name, counted_allocations):
    """PR 221: std/var/prod/any/all over an inner axis of a permuted tensor turn the operand once (not twice)."""
    rng = np.random.default_rng(2212)
    if name in ("any", "all"):
        host = (rng.random((4, 16, 12)) > (0.9 if name == "any" else 0.1)).astype(np.bool_)
        nx = _on_nbx(host).permute(0, 2, 1)
        fn_n = getattr(nbxtensor, name)
        fn_n(nx, dim=1)
        sizes = counted_allocations()
        out = fn_n(nx, dim=1)
        input_copies = [s for s in _buffers(sizes) if s >= host.nbytes]
        assert len(input_copies) <= 1, f"PR 221 {name}: copied input more than once: {sizes}"
        _assert_exact(out, getattr(np, name)(host, axis=2), f"pr221_{name}")
        return

    if name == "prod":
        host = rng.uniform(0.85, 1.15, (4, 16, 12)).astype(np_dtype)
    else:
        host = rng.standard_normal((4, 16, 12)).astype(np_dtype)
    nx = _on_nbx(host).permute(0, 2, 1)
    fn_n = getattr(nbxtensor, name)
    fn_n(nx, dim=1)
    sizes = counted_allocations()
    out = fn_n(nx, dim=1)
    input_copies = [s for s in _buffers(sizes) if s >= host.nbytes]
    assert len(input_copies) <= 1, f"PR 221 {name}: copied input more than once: {sizes}"
    wide, single, n = host.astype(np.float64), host.astype(np.float32), host.shape[2]
    if name == "prod":
        exact = np.prod(wide, axis=2)
        orders = [functools.reduce(np.multiply, np.moveaxis(x, 2, 0)) for x in (single, single[..., ::-1])]
    else:
        # Equivalent two-pass (either way round), one-pass, and Bessel-scaled variance formulas in single precision
        exact = wide.var(axis=2, ddof=1)
        off_mean = single - _sum(single) / n
        orders = [_sum(off_mean ** 2) / (n - 1), _sum(off_mean ** 2, "reversed") / (n - 1),
                  (_sum(single ** 2) - _sum(single) ** 2 / n) / (n - 1), _sum(off_mean ** 2) / n * (n / (n - 1))]
        orders = [np.maximum(order[..., 0], 0.0) for order in orders]
        if name == "std":
            exact, orders = np.sqrt(exact), [np.sqrt(order) for order in orders]
    if name == "std":
        # std = sqrt(var) over L elements: Higham & Mary (2019) gives |d(var)| <= sqrt(L) * eps * var,
        # and |d(sqrt(v))/dv| = 1 / (2 * sqrt(v)), so |d(std)| <= (sqrt(L) / 2 + 1) * eps * |std| (no constant floor).
        got_np = out.contiguous().numpy()
        refs = [ref.astype(np_dtype) for ref in (exact, *orders)]
        r0_np, spread = refs[0], _spread(refs)
        assert got_np.shape == r0_np.shape and got_np.dtype == r0_np.dtype
        eps = float(np.finfo(got_np.dtype).eps)
        bound = np.maximum(spread, (math.sqrt(n) / 2.0 + 1.0) * eps * np.abs(r0_np.astype(np.float64)))
        diff = np.abs(got_np.astype(np.float64) - r0_np.astype(np.float64))
        assert np.all(diff <= bound), f"pr221_std_{np_dtype.__name__}: max diff {diff.max():.6e} > bound"
    elif np_dtype == np.float32:
        # Against the exact value, not the orders' spread: a product in flipped order may round to the same bits, and that
        # spread then says nothing. A product of n rounds n - 1 times and a variance n + 3 (two passes, a division): at
        # most half an eps each. Measured on an M4 Pro over 24 draws, in ulps: product 3.73 at most, variance 3.59. The
        # single-precision order written above is held to the same bound.
        bound = (n - 1 if name == "prod" else n + 3) * 0.5 * float(np.finfo(np.float32).eps) * np.abs(exact)
        for who, got_np in (("nbxtensor", out.contiguous().numpy()), ("the plain order", orders[0])):
            assert got_np.shape == exact.shape and got_np.dtype == np.float32, (who, got_np.shape, got_np.dtype)
            off = np.abs(got_np.astype(np.float64) - exact)
            assert np.all(off <= bound), f"pr221_{name}: {who} is {np.max(off / bound):.2f} times the bound"
    else:
        _assert_matches_orders(out, exact, orders, f"pr221_{name}_{np_dtype.__name__}", np_dtype)


# ===================================================================================================
# PR 229 & PR 231: stretched batch matrix & size-1 stride-0 axes in batched and 2D products
# ===================================================================================================

@pytest.mark.parametrize("np_dtype", NP_DTYPES, ids=["fp16", "fp32"])
@pytest.mark.parametrize("dims", [(1, 64, 32), (16, 1, 32), (16, 64, 1), (16, 64, 32)], ids=["M1", "K1", "N1", "repeat_row_b"])
def test_pr229_batched_product_stretched_with_size1_axes_matches_torch(np_dtype, dims, counted_allocations):
    """PR 229: bmm with batch-stretched operand, size-1 stride-0 axes, and repeated row of B matches torch."""
    B = 6
    M, K, N = dims
    repeat_row = dims == (16, 64, 32)
    ch = np_dtype == np.float16
    rng = np.random.default_rng(229)
    a_np = (rng.standard_normal((B, M, K)) * 0.5).astype(np_dtype)
    b_np = (rng.standard_normal((1, 1 if repeat_row else K, N)) * 0.5).astype(np_dtype)

    na = _on_nbx(a_np).expand(B, M, K)
    nb = _on_nbx(b_np).expand(B, K, N)
    assert nb.stride(0) == 0

    nbxtensor.bmm(na, nb, contract_half=ch)  # warmup
    sizes = counted_allocations()
    got = nbxtensor.bmm(na, nb, contract_half=ch)
    itemsize = np.dtype(np_dtype).itemsize
    full_b_bytes = B * K * N * itemsize
    if full_b_bytes != B * M * N * itemsize:
        assert full_b_bytes not in _buffers(sizes), f"PR 229: copied stretched B ({full_b_bytes}B) in {sizes}"

    wide = np.float32 if got.nbx_dtype == DType.float32 else np_dtype
    a, b = a_np.astype(wide), np.broadcast_to(b_np, (B, K, N)).astype(wide)
    label = f"pr229_bmm_{dims}_{np_dtype.__name__}"
    if K > 1:
        _assert_matmul_matches(got, a, b, label)
    else:
        _assert_exact(got, _product(a, b).astype(wide), label)  # one product a value: rounded once


@pytest.mark.parametrize("np_dtype", NP_DTYPES, ids=["fp16", "fp32"])
@pytest.mark.parametrize("dims", [(1, 64, 32), (16, 1, 32), (64, 64, 1)], ids=["M1", "K1", "N1"])
def test_pr231_mm_and_addmm_with_size1_stride0_axes_match_torch(np_dtype, dims, counted_allocations):
    """PR 231: mm and addmm with size-1 stride-0 axes (via expand) do not copy the size-1 operand."""
    M, K, N = dims
    ch = np_dtype == np.float16
    rng = np.random.default_rng(231)
    a_np = (rng.standard_normal((M, K)) * 0.5).astype(np_dtype)
    b_np = (rng.standard_normal((K, N)) * 0.5).astype(np_dtype)
    bias_np = (rng.standard_normal((N,)) * 0.5).astype(np_dtype)

    na = _on_nbx(a_np).expand(M, K)
    nb = _on_nbx(b_np).expand(K, N)
    nbias = _on_nbx(bias_np)

    nbxtensor.mm(na, nb, contract_half=ch)  # warmup
    sizes = counted_allocations()
    got_mm = nbxtensor.mm(na, nb, contract_half=ch)
    if M > 4:
        # Prefill mm allocates only the output buffer (no copy of the size-1 stride-0 operand)
        assert len(_buffers(sizes)) == 1, f"PR 231 mm {dims}: expected 1 output buffer, got {sizes}"
    else:
        # Decode M=1: size-1 operand `a` is not copied (output is M*N*4 = 128B)
        assert a_np.nbytes not in _buffers(sizes) or a_np.nbytes == M * N * 4
    got_addmm = nbxtensor.addmm(nbias, na, nb, beta=0.5, alpha=1.5, contract_half=ch)

    wide = np.float32 if got_mm.nbx_dtype == DType.float32 else np_dtype
    a, b, bias = a_np.astype(wide), b_np.astype(wide), bias_np.astype(wide)
    label = f"{dims}_{np_dtype.__name__}"
    if K > 1:
        _assert_matmul_matches(got_mm, a, b, f"pr231_mm_{label}")
        _assert_matmul_matches(got_addmm, a, b, f"pr231_addmm_{label}", bias=bias, alpha=1.5, beta=0.5)
    else:
        _assert_exact(got_mm, _product(a, b).astype(wide), f"pr231_mm_{label}")  # one product a value: rounded once
        single = [x.astype(np.float32) for x in (a, b, bias)]
        orders = [_addmm(bias, a, b, 0.5, 1.5, np.float32), 0.5 * single[2] + (1.5 * single[0]) * single[1]]
        _assert_matches_orders(got_addmm, _addmm(bias, a, b, 0.5, 1.5), orders, f"pr231_addmm_{label}", wide)


# ===================================================================================================
# PR 230: convolution cut in width (axis=3) when one row exceeds conv2d.band_bytes
# ===================================================================================================

@pytest.mark.parametrize("np_dtype", NP_DTYPES, ids=["fp16", "fp32"])
@pytest.mark.parametrize("cut_kind", ["width_one_row", "width_multi_row", "height"])
def test_pr230_cut_convolution_matches_torch(np_dtype, cut_kind):
    """PR 230: conv2d cut in width (and height) with stride=2, pad=1, dilation=2, groups=2, bias matches its windows' products."""
    ch = np_dtype == np.float16
    itemsize = np.dtype(np_dtype).itemsize
    rng = np.random.default_rng(230)
    N_b, in_c, out_c, groups = 2, 16, 12, 2
    stride, padding, dilation = (2, 2), (1, 1), (2, 2)
    if cut_kind == "width_one_row":
        in_h, in_w, kh, kw = 1, 61, 1, 3
        stride, padding, dilation = (1, 2), (0, 1), (1, 2)
    elif cut_kind == "width_multi_row":
        in_h, in_w, kh, kw = 9, 61, 3, 3
    else:
        in_h, in_w, kh, kw = 61, 9, 3, 3

    x_np = (rng.standard_normal((N_b, in_c, in_h, in_w)) * 0.5).astype(np_dtype)
    w_np = (rng.standard_normal((out_c, in_c // groups, kh, kw)) * 0.5).astype(np_dtype)
    b_np = (rng.standard_normal((out_c,)) * 0.5).astype(np_dtype)

    out_h = (in_h + 2 * padding[0] - dilation[0] * (kh - 1) - 1) // stride[0] + 1
    out_w = (in_w + 2 * padding[1] - dilation[1] * (kw - 1) - 1) // stride[1] + 1
    row_bytes = N_b * out_c * out_w * itemsize
    band_bytes = max(1, int(row_bytes * 0.4)) if cut_kind.startswith("width") else int(row_bytes * 4)

    base_table = tiling_policy.tiling_table()
    base_table["conv2d"]["band_bytes"] = band_bytes
    tiling_policy.set_tiling(base_table)
    try:
        axis, tiles = tiling_sizes.conv2d_tiles(
            N_b, out_c, (in_h, in_w), (out_h, out_w), (kh, kw), stride, padding, dilation, itemsize, band_bytes
        )
        expected_axis = 3 if cut_kind.startswith("width") else 2
        assert axis == expected_axis and len(tiles) >= 3, f"PR 230 {cut_kind}: got axis={axis}, tiles={len(tiles)}"

        nx, nw, nb = _on_nbx(x_np), _on_nbx(w_np), _on_nbx(b_np)
        nbxtensor.conv2d(nx, nw, nb, stride=stride, padding=padding, dilation=dilation, groups=groups, contract_half=ch)
        with kernel_times() as prof:
            got = nbxtensor.conv2d(
                nx, nw, nb, stride=stride, padding=padding, dilation=dilation, groups=groups, contract_half=ch
            )
        launches = _kernel_launches(prof)
        conv_launches = sum(c for k, c in launches.items() if "conv2d" in k.lower())
        assert conv_launches == len(tiles), (
            f"PR 230 {cut_kind}: expected {len(tiles)} tiled conv2d launches, got {conv_launches} ({launches})"
        )
    finally:
        tiling_policy.set_tiling(None)

    exact, *orders = (_conv2d(x_np, w_np, b_np, stride, padding, dilation, groups, dtype, order)
                      for dtype, order in ((np.float64, "forward"), *((np.float32, order) for order in ORDERS)))
    _assert_matches_orders(got, exact, orders, f"pr230_{cut_kind}_{np_dtype.__name__}", np_dtype)


# ===================================================================================================
# PR 201 & PR 205: full ATen argument list vs short list via nbxtensor.tuning.resolve_op
# ===================================================================================================

@pytest.mark.parametrize("np_dtype", NP_DTYPES, ids=["fp16", "fp32"])
def test_pr201_pr205_full_argument_list_vs_short_list_matches_torch(np_dtype):
    """PR 201 & 205: op-table handlers accept full ATen positional argument lists and match short list and formula."""
    rng = np.random.default_rng(201205)
    ch = np_dtype == np.float16

    # 1. conv2d: 7th positional arg is groups=2 (PR 201: previously misread as transposed)
    x_c = (rng.standard_normal((2, 8, 12, 12)) * 0.5).astype(np_dtype)
    w_c = (rng.standard_normal((6, 4, 3, 3)) * 0.5).astype(np_dtype)
    b_c = (rng.standard_normal((6,)) * 0.5).astype(np_dtype)
    nx_c, nw_c, nb_c = _on_nbx(x_c), _on_nbx(w_c), _on_nbx(b_c)
    conv_op = resolve_op("conv2d")
    full_conv = conv_op(nx_c, nw_c, nb_c, [1, 1], [1, 1], [1, 1], 2, contract_half=ch)
    short_conv = nbxtensor.conv2d(nx_c, nw_c, nb_c, stride=1, padding=1, dilation=1, groups=2, contract_half=ch)
    assert full_conv.numpy().tobytes() == short_conv.numpy().tobytes()
    exact, *orders = (_conv2d(x_c, w_c, b_c, padding=(1, 1), groups=2, dtype=dtype, order=order)
                      for dtype, order in ((np.float64, "forward"), *((np.float32, order) for order in ORDERS)))
    _assert_matches_orders(full_conv, exact, orders, f"pr201_conv2d_{np_dtype.__name__}", np_dtype)

    # 2. softmax with full ATen args (x, dim, dtype) -> dtype=float32 (PR 201)
    x_s = (rng.standard_normal((4, 32)) * 0.5).astype(np_dtype)
    nx_s = _on_nbx(x_s)
    full_sm = resolve_op("softmax")(nx_s, -1, DType.float32)
    short_sm = NF.softmax(nx_s, dim=-1, dtype=DType.float32)
    assert full_sm.nbx_dtype == DType.float32
    assert full_sm.numpy().tobytes() == short_sm.numpy().tobytes()
    single = x_s.astype(np.float32)
    orders = [*(_softmax(single, order) for order in ORDERS), _softmax(single, through_log=True)]
    _assert_matches_orders(full_sm, _softmax(x_s.astype(np.float64)), orders, f"pr201_softmax_{np_dtype.__name__}",
                           np.float32)

    # 3. rsub with alpha=2.5 (PR 201)
    y_s = (rng.standard_normal((4, 32)) * 0.5).astype(np_dtype)
    ny_s = _on_nbx(y_s)
    full_rsub = resolve_op("rsub")(nx_s, ny_s, 2.5)
    rsub_default = resolve_op("rsub")(nx_s, ny_s, 1.0)
    assert not np.array_equal(full_rsub.numpy(), rsub_default.numpy()), "PR 201 rsub dropped alpha"
    # Deterministic IEEE-754 bound for y - alpha * x: one rounding (the fp64 value, stored) vs mul + sub (2 roundings in
    # nbxtensor) satisfies |fl(y - fl(alpha*x)) - fl(y - alpha*x)| <= eps * (|alpha * x| + |y - alpha * x|).
    got_rsub_np = full_rsub.contiguous().numpy()
    ref_rsub_np = (y_s.astype(np.float64) - 2.5 * x_s.astype(np.float64)).astype(np_dtype)
    assert got_rsub_np.shape == ref_rsub_np.shape and got_rsub_np.dtype == ref_rsub_np.dtype
    eps_r = float(np.finfo(got_rsub_np.dtype).eps)
    bound_r = eps_r * (np.abs(2.5 * x_s.astype(np.float64)) + np.abs(ref_rsub_np.astype(np.float64)))
    assert np.all(np.abs(got_rsub_np.astype(np.float64) - ref_rsub_np.astype(np.float64)) <= bound_r), (
        f"pr201_rsub_{np_dtype.__name__}: exceeds IEEE-754 two-op bound"
    )

    # 4. pad with full args (x, pad, mode='constant', value=None) (PR 201)
    full_pad = resolve_op("pad")(nx_s, [1, 2, 0, 1], "constant", None)
    short_pad = NF.pad(nx_s, [1, 2, 0, 1])
    assert full_pad.numpy().tobytes() == short_pad.numpy().tobytes()
    _assert_exact(full_pad, np.pad(x_s, ((0, 1), (1, 2))), f"pr201_pad_{np_dtype.__name__}")

    # 5. rms_norm in ATen positional order (x, normalized_shape, weight, eps) (PR 205)
    w_rn = (rng.standard_normal((32,)) * 0.5 + 1.0).astype(np_dtype)
    nw_rn = _on_nbx(w_rn)
    full_rn = resolve_op("rms_norm")(nx_s, [32], nw_rn, 1e-5)
    short_rn = NF.rms_norm(nx_s, [32], weight=nw_rn, eps=1e-5)
    assert full_rn.numpy().tobytes() == short_rn.numpy().tobytes()
    def _rms_norm(dtype, order="forward", half_scale=False):
        x = x_s.astype(dtype)
        scale = 1.0 / np.sqrt(_sum(x ** 2, order) / x.shape[-1] + dtype(1e-5))
        if half_scale:
            scale = scale.astype(np.float16).astype(dtype)
        return x * scale * w_rn.astype(dtype)

    orders = [_rms_norm(np.float32, order) for order in ORDERS]
    if np_dtype == np.float16:
        orders.append(_rms_norm(np.float32, half_scale=True))
    _assert_matches_orders(full_rn, _rms_norm(np.float64), orders, f"pr205_rms_norm_{np_dtype.__name__}", np_dtype)

    # 6. repeat_interleave with tensor of repeats (PR 205: previously returned input unrepeated)
    rep_np = np.array([2, 1, 3, 1], dtype=np.int64)
    nrep = _on_nbx(rep_np)
    got_rep = resolve_op("repeat_interleave")(nx_s, nrep, 0)
    assert got_rep.shape[0] == int(rep_np.sum())
    _assert_exact(got_rep, np.repeat(x_s, rep_np, axis=0), f"pr205_repeat_interleave_{np_dtype.__name__}")

    # 7. cross_entropy with class weights, ignore_index, label_smoothing (PR 205)
    logits_np = (rng.standard_normal((8, 10)) * 0.5).astype(np_dtype)
    target_np = np.array([0, 3, -100, 7, 2, 9, 1, 4], dtype=np.int64)
    cls_w_np = rng.uniform(0.5, 1.5, (10,)).astype(np_dtype)
    nlog, ntgt, ncw = _on_nbx(logits_np), _on_nbx(target_np), _on_nbx(cls_w_np)
    full_ce = resolve_op("cross_entropy_loss")(nlog, ntgt, ncw, 1, -100, 0.1)
    ce_no_smooth = resolve_op("cross_entropy_loss")(nlog, ntgt, ncw, 1, -100, 0.0)
    assert not np.array_equal(full_ce.numpy(), ce_no_smooth.numpy()), "PR 205 cross_entropy dropped label_smoothing"

    def _cross_entropy(dtype, order="forward", through_log=False):
        """Over the targets that are not ignored: the weighted mean of -log p[target], a tenth of it spread over the
        classes."""
        rows, weight = target_np != -100, cls_w_np.astype(dtype)
        x, at = logits_np[rows].astype(dtype), target_np[rows]
        log_p = np.log(_softmax(x, order)) if through_log else x - np.log(_sum(np.exp(x), order))
        named = -weight[at] * log_p[np.arange(len(at)), at]
        every = _sum(-weight * log_p, order)[:, 0]
        named, every, total = (_sum(part, order)[0] for part in (named, every, weight[at]))
        return np.asarray(dtype(0.9) * (named / total) + dtype(0.1 / x.shape[-1]) * (every / total))

    orders = [*(_cross_entropy(np.float32, order) for order in ORDERS), _cross_entropy(np.float32, through_log=True)]
    _assert_matches_orders(full_ce, _cross_entropy(np.float64), orders, f"pr205_cross_entropy_{np_dtype.__name__}",
                           np_dtype)


# ===================================================================================================
# PR 191: requested output store width (`contract_half=True` vs `contract_half=False`)
# ===================================================================================================

@pytest.mark.parametrize("op_name", ["matmul", "mm", "bmm", "addmm", "linear", "conv2d", "sdpa"])
@pytest.mark.parametrize("contract_half", [True, False], ids=["half_store", "conservative_store"])
def test_pr191_product_stores_requested_width_and_matches_torch(op_name, contract_half):
    """PR 191: under native_bf16=False (pre-Ampere), contract_half=True stores fp16 and False stores fp32."""
    rng = np.random.default_rng(191)
    M, K, N = 64, 64, 48  # prefill rows (> 4)
    expect_fp32 = not contract_half
    expect_dtype = DType.float32 if expect_fp32 else DType.float16

    with _with_native_bf16(False):
        if op_name in ("matmul", "mm", "addmm", "linear"):
            a_np = (rng.standard_normal((M, K)) * 0.5).astype(np.float16)
            b_np = (rng.standard_normal((K, N)) * 0.5).astype(np.float16)
            bias_np = (rng.standard_normal((N,)) * 0.5).astype(np.float16)
            na, nb, nbias = _on_nbx(a_np), _on_nbx(b_np), _on_nbx(bias_np)
            if op_name == "matmul":
                got = nbxtensor.matmul(na, nb, contract_half=contract_half)
            elif op_name == "mm":
                got = nbxtensor.mm(na, nb, contract_half=contract_half)
            elif op_name == "addmm":
                got = nbxtensor.addmm(nbias, na, nb, contract_half=contract_half)
            else:
                got = NF.linear(na, _on_nbx(np.ascontiguousarray(b_np.T)), nbias, contract_half=contract_half)
            assert got.nbx_dtype == expect_dtype, f"PR 191 {op_name}: got {got.nbx_dtype}, expected {expect_dtype}"

            wide = np.float32 if expect_fp32 else np.float16
            bias = bias_np.astype(wide) if op_name in ("addmm", "linear") else None
            _assert_matmul_matches(got, a_np.astype(wide), b_np.astype(wide), f"pr191_{op_name}_ch{contract_half}",
                                   bias=bias, bias_after_store=op_name == "linear")

        elif op_name == "bmm":
            B = 4
            a_np = (rng.standard_normal((B, M, K)) * 0.5).astype(np.float16)
            b_np = (rng.standard_normal((B, K, N)) * 0.5).astype(np.float16)
            got = nbxtensor.bmm(_on_nbx(a_np), _on_nbx(b_np), contract_half=contract_half)
            assert got.nbx_dtype == expect_dtype, f"PR 191 bmm: got {got.nbx_dtype}, expected {expect_dtype}"
            wide = np.float32 if expect_fp32 else np.float16
            _assert_matmul_matches(got, a_np.astype(wide), b_np.astype(wide), f"pr191_bmm_ch{contract_half}")

        elif op_name == "conv2d":
            x_np = (rng.standard_normal((2, 16, 16, 16)) * 0.5).astype(np.float16)
            w_np = (rng.standard_normal((16, 16, 3, 3)) * 0.5).astype(np.float16)
            got = nbxtensor.conv2d(_on_nbx(x_np), _on_nbx(w_np), padding=1, contract_half=contract_half)
            exact, *orders = (_conv2d(x_np, w_np, None, padding=(1, 1), dtype=dtype, order=order)
                              for dtype, order in ((np.float64, "forward"), *((np.float32, order) for order in ORDERS)))
            _assert_matches_orders(got, exact, orders, f"pr191_conv2d_ch{contract_half}",
                                   np.float32 if got.nbx_dtype == DType.float32 else np.float16)

        else:
            q_np = (rng.standard_normal((1, 4, 64, 72)) * 0.5).astype(np.float16)
            k_np = (rng.standard_normal((1, 4, 64, 72)) * 0.5).astype(np.float16)
            v_np = (rng.standard_normal((1, 4, 64, 72)) * 0.5).astype(np.float16)
            got = NF.scaled_dot_product_attention(_on_nbx(q_np), _on_nbx(k_np), _on_nbx(v_np), contract_half=contract_half)
            # _math_attention casts its final output back to q.nbx_dtype (float16) while honouring contract_half on its inner bmm
            assert got.nbx_dtype == DType.float16, f"PR 191 sdpa: got {got.nbx_dtype}, expected float16"
            operands = (q_np, k_np, v_np, 72 ** -0.5)
            _assert_matches_orders(got, _attention(*operands), _attention_orders(*operands),
                                   f"pr191_sdpa_ch{contract_half}", np.float16)


# ===================================================================================================
# PR 190: math attention raw scores stay conservative (fp32) even under contract_half=True
# ===================================================================================================

@pytest.mark.parametrize("route", ["own", "math"])
@pytest.mark.parametrize(
    "np_dtype, native_bf16",
    [
        pytest.param(np.float16, False, id="fp16-no_native_bf16"),
        pytest.param(np.float32, False, id="fp32-no_native_bf16"),
        pytest.param(np.float16, True, id="fp16-native_bf16"),
        pytest.param(np.float32, True, id="fp32-native_bf16"),
    ],
)
def test_pr190_math_attention_raw_scores_never_overflow_fp16_and_match_torch(np_dtype, native_bf16, route,
                                                                             monkeypatch):
    """PR 190: _math_attention (head_dim=72) holds the raw q @ k^T scores of an fp16 attention in fp32, native bf16 or
    not. On the route the device takes by itself, and on the math route by order, so that a device which would answer
    with its flash still shows the scores of the math route."""
    if route == "math":
        monkeypatch.setenv("NBX_FORCE_MATH_ATTENTION", "1")
    else:
        monkeypatch.delenv("NBX_FORCE_MATH_ATTENTION", raising=False)
    rng = np.random.default_rng(190)
    B, H, T, D = 1, 4, 32, 72
    q_np = (32.0 + rng.standard_normal((B, H, T, D)) * 0.5).astype(np_dtype)
    k_np = (32.0 + rng.standard_normal((B, H, T, D)) * 0.5).astype(np_dtype)
    v_np = (rng.standard_normal((B, H, T, D)) * 0.5).astype(np_dtype)
    scale = 1.0 / 64.0
    ch = np_dtype == np.float16

    with _with_native_bf16(native_bf16):
        nq, nk, nv = _on_nbx(q_np), _on_nbx(k_np), _on_nbx(v_np)
        NF.scaled_dot_product_attention(nq, nk, nv, scale=scale, contract_half=ch)  # warmup
        with kernel_times() as prof:
            got = NF.scaled_dot_product_attention(nq, nk, nv, scale=scale, contract_half=ch)
    launches = _kernel_launches(prof)
    expected = _attention_product_kernels(H, T, T, D, np_dtype, forced_math=route == "math")
    assert expected <= set(launches), f"PR 190: expected {expected} on the {route} route, got {launches}"
    assert got.nbx_dtype == NBX_DTYPES[np_dtype]
    assert np.isfinite(got.numpy()).all(), "PR 190: raw scores overflowed fp16 and produced NaN/Inf"

    operands = (q_np, k_np, v_np, scale)
    _assert_matches_orders(got, _attention(*operands), _attention_orders(*operands),
                           f"pr190_{route}_attn_{np_dtype.__name__}", np_dtype)


# ===================================================================================================
# PR 196: PagedKVCache sliding window, two-way spans, and masked first key tile
# ===================================================================================================

@pytest.mark.parametrize("window", [1, 65, 150])
def test_pr196_paged_kv_decode_window_matches_torch(window):
    """PR 196: PagedKVCache.decode and decode_rows honour the sliding key window."""
    HK, H, D, PT = 2, 8, 64, 64
    scale = D ** -0.5
    rng = np.random.default_rng(196 + window)
    t, extra = 200, 3
    k_np = (rng.standard_normal((1, HK, t + extra, D)) * 0.5).astype(np.float16)
    v_np = (rng.standard_normal((1, HK, t + extra, D)) * 0.5).astype(np.float16)
    q_np = (rng.standard_normal((1, H, extra, D)) * 0.5).astype(np.float16)

    cache_w = PagedKVCache(1, HK, D, D, max_cache_len=8 * PT, dtype=DType.float16, page_tokens=PT, async_release=False)
    cache_full = PagedKVCache(1, HK, D, D, max_cache_len=8 * PT, dtype=DType.float16, page_tokens=PT, async_release=False)
    cache_w.prefill(0, _on_nbx(k_np[:, :, :t]), _on_nbx(v_np[:, :, :t]))
    cache_full.prefill(0, _on_nbx(k_np[:, :, :t]), _on_nbx(v_np[:, :, :t]))

    with kernel_times() as prof:
        got_rows = cache_w.decode_rows(
            0, _on_nbx(q_np), _on_nbx(k_np[:, :, t:]), _on_nbx(v_np[:, :, t:]), scale, window=window
        )
    got_unwindowed = cache_full.decode_rows(
        0, _on_nbx(q_np), _on_nbx(k_np[:, :, t:]), _on_nbx(v_np[:, :, t:]), scale, window=None
    )
    launches = _kernel_launches(prof)
    assert any("paged" in k.lower() for k in launches), f"PR 196: expected paged decode kernel, got {launches}"
    assert float(np.max(np.abs(got_rows.numpy().astype(np.float32) - got_unwindowed.numpy().astype(np.float32)))) > 1e-2

    q_pos, k_pos = np.arange(t, t + extra)[:, None], np.arange(t + extra)[None, :]
    mask = (k_pos <= q_pos) & (k_pos > q_pos - window)
    operands = (q_np, k_np.repeat(H // HK, axis=1), v_np.repeat(H // HK, axis=1), scale, mask)
    _assert_matches_orders(got_rows, _attention(*operands), _attention_orders(*operands),
                           f"pr196_paged_window_{window}", np.float16)


def test_pr196_paged_kv_chunk_attention_window_and_spans_match_torch():
    """PR 196: chunk_attention honours both a sliding window and two-way spans."""
    HK, H, D, PT = 2, 8, 64, 64
    scale = D ** -0.5
    window = 16
    spans = ((10, 20),)
    T_total = 48
    rng = np.random.default_rng(1961)
    q_np = (rng.standard_normal((1, H, T_total, D)) * 0.5).astype(np.float16)
    k_np = (rng.standard_normal((1, HK, T_total, D)) * 0.5).astype(np.float16)
    v_np = (rng.standard_normal((1, HK, T_total, D)) * 0.5).astype(np.float16)

    cache = PagedKVCache(1, HK, D, D, max_cache_len=4 * PT, dtype=DType.float16, page_tokens=PT, async_release=False)
    cache.prefill(0, _on_nbx(k_np), _on_nbx(v_np))
    got = chunk_attention(cache, 0, _on_nbx(q_np), 0, H, scale, 0.0, {}, contract_half=True,
                          window=window, spans=spans)

    q_pos, k_pos = np.arange(T_total)[:, None], np.arange(T_total)[None, :]
    ok = ((k_pos <= q_pos) & (k_pos > q_pos - window)) | ((q_pos >= 10) & (q_pos < 20) & (k_pos >= 10) & (k_pos < 20))
    operands = (q_np, k_np.repeat(H // HK, axis=1), v_np.repeat(H // HK, axis=1), scale, ok)
    _assert_matches_orders(got, _attention(*operands), _attention_orders(*operands), "pr196_chunk_window_and_spans",
                           np.float16)


@pytest.mark.parametrize("np_dtype", NP_DTYPES, ids=["fp16", "fp32"])
def test_pr196_masked_first_key_tile_keeps_finite_row_and_matches_torch(np_dtype):
    """PR 196: SDPA with its first 64 keys wholly masked returns the finite values of the formula (not zeros/NaN)."""
    rng = np.random.default_rng(1960)
    B, H, Tq, Tk, D = 1, 4, 16, 128, 64
    q_np = (rng.standard_normal((B, H, Tq, D)) * 0.5).astype(np_dtype)
    k_np = (rng.standard_normal((B, H, Tk, D)) * 0.5).astype(np_dtype)
    v_np = (rng.standard_normal((B, H, Tk, D)) * 0.5).astype(np_dtype)
    mask_np = np.zeros((1, 1, Tq, Tk), dtype=np.bool_)
    mask_np[:, :, :, 64:] = True

    ch = np_dtype == np.float16
    got = NF.scaled_dot_product_attention(_on_nbx(q_np), _on_nbx(k_np), _on_nbx(v_np), attn_mask=_on_nbx(mask_np), contract_half=ch)
    assert np.isfinite(got.numpy()).all() and np.abs(got.numpy()).max() > 1e-3

    operands = (q_np, k_np, v_np, D ** -0.5, mask_np)
    exact = _attention(*operands)
    if np_dtype is np.float32:
        _assert_matches_orders(got, exact, _attention_orders(*operands), "pr196_masked_first_tile_float32", np.float32)
        return
    # The equivalent orders all sum in single precision and agree far below an fp16 step, and their spread is one number
    # for every element. The bound is the arithmetic's: half an fp16 step of the exact value for the store, plus the
    # single-precision error of the sums (D products a score, Tk products a value), each carried by |v|.
    carried = _attention(q_np, k_np, np.abs(v_np), D ** -0.5, mask_np)
    sums = (D + Tk) * float(np.finfo(np.float32).eps) * carried
    if _half_weights():
        # the device rounds the weights to V's half before p.V (`precision.attention_weights: operand`): half an fp16
        # step of each weight, carried by |v|.
        sums = sums + 0.5 * float(np.finfo(np.float16).eps) * carried
    half_step = 0.5 * np.spacing(np.abs(exact).astype(np.float16)).astype(np.float64)
    off = np.abs(got.contiguous().numpy().astype(np.float64) - exact)
    worst = (off / (half_step + sums)).max()
    assert np.all(off <= half_step + sums), f"pr196_masked_first_tile_float16: {worst:.3f} of the bound"


# ===================================================================================================
# PR 207 & PR 245: shared MoE layer (ExpertSlotStore) & gelu / gelu_tanh in fused_moe
# ===================================================================================================

class _LRUResidency:
    """Minimal LRU residency protocol required by ExpertSlotStore."""

    def __init__(self, n_slots: int):
        self.n_slots = n_slots
        self._map: OrderedDict = OrderedDict()
        self._free = list(range(n_slots - 1, -1, -1))

    def clear(self):
        self._map.clear()
        self._free = list(range(self.n_slots - 1, -1, -1))

    def reset(self):
        self.clear()

    def _place(self, layer, experts, keep):
        slots, missed = {}, []
        for e in (e for e in experts if (layer, e) in self._map):
            self._map.move_to_end((layer, e))
            slots[e] = self._map[(layer, e)]
        for e in (e for e in experts if e not in slots):
            slot = self._free.pop() if self._free else self._map.pop(next(k for k in self._map if k not in keep))
            self._map[(layer, e)] = slots[e] = slot
            missed.append(e)
        return slots, missed

    def assign(self, layer, routed):
        experts = sorted({int(e) for e in routed})
        return self._place(layer, experts, {(layer, e) for e in experts})

    def reserve(self, layer, experts, protect):
        experts = sorted({int(e) for e in experts})
        slots, missed = self._place(layer, experts, set(protect) | {(layer, e) for e in experts})
        return {e: slots[e] for e in missed}

    def resident(self):
        return list(self._map.items())

    def summary(self):
        return "lru"


def _pinned_host(arr: np.ndarray) -> Tensor:
    t = Tensor.empty_host(arr.shape, NBX_DTYPES[arr.dtype.type], pinned=True)
    ctypes.memmove(t.data_ptr(), arr.ctypes.data, arr.nbytes)
    return t


def _moe(hidden, scores, gates, ups, downs, top_k, activation, dtype=np.float64, order="forward",
         every_stage=False):
    """The routed gated experts, sum over the top_k scores of w * down(act(gate x) * up x). In single precision each
    layer stores its answer in the operands' own fp16, as layers run one by one do; with `every_stage` the activation,
    the scores and each expert's weighted share are stored too, as the grouped route does. In fp64 nothing is rounded.
    """
    stored = hidden.dtype if dtype is np.float32 else dtype
    act = {"silu": _silu, "gelu": _gelu, "gelu_tanh": _gelu_tanh}[activation]

    def layer(x, w):
        return _product(x, w.T, dtype, order).astype(stored).astype(dtype)

    def stage(x):
        return x.astype(stored).astype(dtype) if every_stage else x

    out = np.zeros(hidden.shape, dtype)
    for t, chosen in enumerate(np.argsort(-scores, axis=-1, kind="stable")[:, :top_k]):
        x = hidden[t:t + 1]
        for e in chosen:
            mid = (stage(act(layer(x, gates[e]))) * layer(x, ups[e])).astype(stored)
            out[t:t + 1] += stage(stage(scores[t, e]) * layer(mid, downs[e]))
    return out


def _assert_moe_matches(got, operands, label):
    orders = [*(_moe(*operands, np.float32, order) for order in ORDERS), _moe(*operands, np.float32, every_stage=True)]
    _assert_matches_orders(got, _moe(*operands), orders, label, np.float16)


def test_pr207_shared_moe_store_runs_same_kernel_and_matches_torch():
    """PR 207: ExpertSlotStore (3 slots < 8 experts) runs the same grouped MoE kernel as whole layer and matches the formula."""
    E, TOP_K, H, F_dim, T = 8, 2, 64, 32, 24
    rng = np.random.default_rng(207)
    hidden_np = (rng.standard_normal((T, H)) * 0.5).astype(np.float16)
    scores_np = rng.standard_normal((T, E)).astype(np.float32)
    gates_np = [(rng.standard_normal((F_dim, H)) * 0.1).astype(np.float16) for _ in range(E)]
    ups_np = [(rng.standard_normal((F_dim, H)) * 0.1).astype(np.float16) for _ in range(E)]
    downs_np = [(rng.standard_normal((H, F_dim)) * 0.1).astype(np.float16) for _ in range(E)]

    nh = _on_nbx(hidden_np)
    ns = _on_nbx(scores_np)
    res_g = [_on_nbx(w) for w in gates_np]
    res_u = [_on_nbx(w) for w in ups_np]
    res_d = [_on_nbx(w) for w in downs_np]

    NF.fused_moe(ns, nh, res_g, res_u, res_d, TOP_K, E, norm_topk_prob=False)  # warmup
    with kernel_times() as prof_whole:
        whole = NF.fused_moe(ns, nh, res_g, res_u, res_d, TOP_K, E, norm_topk_prob=False)

    host_g = [_pinned_host(w) for w in gates_np]
    host_u = [_pinned_host(w) for w in ups_np]
    host_d = [_pinned_host(w) for w in downs_np]
    store = ExpertSlotStore(_LRUResidency(3), 0, (host_g[0], host_u[0], host_d[0]))
    try:
        with kernel_times() as prof_store:
            shared = NF.fused_moe(ns, nh, host_g, host_u, host_d, TOP_K, E, norm_topk_prob=False, store=store, layer="L0")
    finally:
        store.release()

    whole_moe_kernels = {k for k in _kernel_launches(prof_whole) if "moe" in k.lower()}
    store_moe_kernels = {k for k in _kernel_launches(prof_store) if "moe" in k.lower()}
    assert whole_moe_kernels and whole_moe_kernels == store_moe_kernels, (
        f"PR 207: store launched {store_moe_kernels} != whole {whole_moe_kernels}"
    )
    assert whole.numpy().tobytes() == shared.numpy().tobytes(), "PR 207: stored MoE bytes differ from whole layer"

    _assert_moe_matches(shared, (hidden_np, scores_np, gates_np, ups_np, downs_np, TOP_K, "silu"), "pr207_shared_moe_fp16")


@pytest.mark.parametrize("activation", ["gelu", "gelu_tanh"])
@pytest.mark.parametrize("T", [1, 16], ids=["decode_1tok_simt", "prefill_16tok_grouped"])
def test_pr245_fused_moe_gelu_and_gelu_tanh_match_torch(activation, T):
    """PR 245: fused_moe with gelu and gelu_tanh on both 1-token SIMT fast band and multi-token grouped GEMM."""
    E, TOP_K, H, F_dim = 8, 2, 128, 64
    rng = np.random.default_rng(245 + T)
    hidden_np = (rng.standard_normal((T, H)) * 0.5).astype(np.float16)
    scores_np = rng.standard_normal((T, E)).astype(np.float32)
    gates_np = [(rng.standard_normal((F_dim, H)) * 0.1).astype(np.float16) for _ in range(E)]
    ups_np = [(rng.standard_normal((F_dim, H)) * 0.1).astype(np.float16) for _ in range(E)]
    downs_np = [(rng.standard_normal((H, F_dim)) * 0.1).astype(np.float16) for _ in range(E)]

    nh = _on_nbx(hidden_np)
    ns = _on_nbx(scores_np)
    ng = [_on_nbx(w) for w in gates_np]
    nu = [_on_nbx(w) for w in ups_np]
    nd = [_on_nbx(w) for w in downs_np]

    NF.fused_moe(ns, nh, ng, nu, nd, TOP_K, E, norm_topk_prob=False, activation=activation)  # warmup
    with kernel_times() as prof:
        got = NF.fused_moe(ns, nh, ng, nu, nd, TOP_K, E, norm_topk_prob=False, activation=activation)
    got_silu = NF.fused_moe(ns, nh, ng, nu, nd, TOP_K, E, norm_topk_prob=False, activation="silu")
    launches = _kernel_launches(prof)
    if T == 1:
        assert any("vec" in k.lower() for k in launches), f"PR 245 T=1: expected SIMT vec kernel, got {launches}"
    else:
        assert any("moe" in k.lower() for k in launches), f"PR 245 T=16: expected grouped MoE kernel, got {launches}"
    assert not np.array_equal(got.numpy(), got_silu.numpy()), f"PR 245: {activation} gave silu's bytes"

    _assert_moe_matches(got, (hidden_np, scores_np, gates_np, ups_np, downs_np, TOP_K, activation),
                        f"pr245_moe_{activation}_T{T}")


# ===================================================================================================
# PR 244: row class 64 boundary (57..63 vs 64, CUDA & Metal) + addmm bias broadcasting
# ===================================================================================================

@pytest.mark.parametrize("np_dtype", NP_DTYPES, ids=["fp16", "fp32"])
@pytest.mark.parametrize("M", [57, 63, 64])
def test_pr244_row_class_boundary_mm_and_addmm_match_torch(np_dtype, M):
    """PR 244: row class 64 (rows 57, 63 vs 64) computes the product's value on CUDA and Metal."""
    K, N = 64, 48
    ch = np_dtype == np.float16
    rng = np.random.default_rng(244 + M)
    a_np = (rng.standard_normal((M, K)) * 0.5).astype(np_dtype)
    b_np = (rng.standard_normal((K, N)) * 0.5).astype(np_dtype)
    bias_np = (rng.standard_normal((N,)) * 0.5).astype(np_dtype)

    na, nb, nbias = _on_nbx(a_np), _on_nbx(b_np), _on_nbx(bias_np)
    nbxtensor.mm(na, nb, contract_half=ch)
    nbxtensor.addmm(nbias, na, nb, beta=0.5, alpha=1.5, contract_half=ch)

    with kernel_times() as prof_mm:
        got_mm = nbxtensor.mm(na, nb, contract_half=ch)
    with kernel_times() as prof_addmm:
        got_addmm = nbxtensor.addmm(nbias, na, nb, beta=0.5, alpha=1.5, contract_half=ch)

    assert _kernel_launches(prof_mm), "PR 244: mm launched no kernel"
    assert _kernel_launches(prof_addmm), "PR 244: addmm launched no kernel"

    _assert_matmul_matches(got_mm, a_np, b_np, f"pr244_mm_M{M}_{np_dtype.__name__}")
    _assert_matmul_matches(got_addmm, a_np, b_np, f"pr244_addmm_M{M}_{np_dtype.__name__}", bias=bias_np, alpha=1.5,
                           beta=0.5)


@pytest.mark.parametrize("np_dtype", NP_DTYPES, ids=["fp16", "fp32"])
@pytest.mark.parametrize("M, bias_shape", [
    (3, ()), (3, (1,)), (3, (1, 1)), (3, (3, 1)), (3, (1, 48)),
    (63, ()), (63, (1,)), (63, (1, 1)), (63, (48,)), (63, (1, 48)),
    (64, ()), (64, (1,)), (64, (48,)),
])
def test_pr244_addmm_broadcast_bias_never_reads_past_end_and_matches_torch(np_dtype, M, bias_shape):
    """PR 244: addmm broadcasts scalar/1-col bias cut from a buffer holding 1e4 past its end."""
    K, N = 64, 48
    ch = np_dtype == np.float16
    rng = np.random.default_rng(2440 + M)
    a_np = (rng.standard_normal((M, K)) * 0.5).astype(np_dtype)
    b_np = (rng.standard_normal((K, N)) * 0.5).astype(np_dtype)

    want_bias = (rng.standard_normal(bias_shape) * 0.5).astype(np_dtype)
    if len(bias_shape) < 2:
        held = np.full((4 * N,), 1.0e4, dtype=np_dtype)
        held[:want_bias.size] = want_bias.ravel()
        cut = _on_nbx(held).narrow(0, 0, want_bias.size)
        nbias = cut if bias_shape else cut.select(0, 0)
    else:
        held = np.full((bias_shape[0], 4 * N), 1.0e4, dtype=np_dtype)
        held[:, :bias_shape[1]] = want_bias
        nbias = _on_nbx(held).narrow(1, 0, bias_shape[1])

    got = nbxtensor.addmm(nbias, _on_nbx(a_np), _on_nbx(b_np), beta=0.5, alpha=1.5, contract_half=ch)
    wide = np.float32 if got.nbx_dtype == DType.float32 else np_dtype
    _assert_matmul_matches(got, a_np.astype(wide), b_np.astype(wide), f"pr244_bias_M{M}_{bias_shape}_{np_dtype.__name__}",
                           bias=want_bias.astype(wide), alpha=1.5, beta=0.5)
