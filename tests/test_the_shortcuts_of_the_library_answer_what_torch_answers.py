"""Every speed shortcut merged into nbxtensor compared against torch on the same GPU, in fp16 and fp32.

Each test exercises the shortcut exclusively through nbxtensor's public API, proves via an allocation counter
(`counted_allocations`), kernel profiler (`nbxtensor.profile.kernel_times`), layout/dtype check, or value sensitivity
that the shortcut actually fired, and compares the result to torch on the same accelerator.

Tolerance rule: no hand-picked threshold. For exact operations (views, moves, comparisons, integer ops), exact equality
is required. For floating-point arithmetic, the tolerance is measured inside the test as torch's own spread between
mathematically equivalent calculation orders on the same GPU and dtype (e.g., whole vs split-K and reversed-K GEMM;
direct transcendental vs its mathematically equivalent torch formula). For float32 matrix products where torch's few
cuBLAS orders underestimate associative rounding across reduction orders, we use the Higham & Mary (2019, Theorem 2.4)
probabilistic rounding bound `sqrt(K) * eps * |alpha| * (|A| @ |B|) + 2 * eps * (|beta| * |bias| + |ref|)` evaluated in
fp64 (with `u = eps / 2`, two independent orders differ by `2 * sqrt(K) * u = sqrt(K) * eps`); float16 matrix products
use torch's multi-order spread directly. For `rsub(x, y, alpha)` (`y - alpha * x`), the deterministic IEEE-754 two-op
bound `eps * (|alpha * x| + |ref|)` bounds FMA (torch) vs separate mul+sub (nbxtensor). An fp64 reference is computed on
the CPU, the one device of every machine that holds fp64 (Metal has none).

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
          compute the same result as the short list and as torch.
- PR 191: public products (matmul, mm, bmm, addmm, linear, conv2d, scaled_dot_product_attention) store the width their
          caller passes via `contract_half` (fp16 when True, conservative fp32 when False on hardware without native bf16).
- PR 190: math-route scaled_dot_product_attention (non-power-of-2 head_dim) keeps raw q @ k^T scores of an fp16 attention
          in fp32 on every hardware, native bf16 or not, even when `contract_half=True` is passed: they are held before
          the scale, where they pass fp16's range. The kernels expected are read from the route the library takes on
          this hardware (`flash_route_heads`, `launch_keys`), and the math route is also run by order.
- PR 196: PagedKVCache (decode, decode_rows, chunk_attention) honours a sliding key `window` and bidirectional `spans`,
          and flash/SDPA attention keeps a finite non-zero row when its first key tile is wholly masked.
- PR 207: every share of a fused MoE layer served through ExpertSlotStore runs the same grouped kernel as the whole
          resident layer and matches torch.
- PR 245: fused_moe supports activation='gelu' and activation='gelu_tanh' across both the 1-token SIMT fast band and
          the multi-token grouped GEMM route.
- PR 244: matrix product row class 64 (rows 57..63 vs 64, CUDA and Metal) and addmm bias broadcasting ([], [1], [1,1],
          [N], [1,N], [M,1] for M<=4) without reading past the bias buffer.
"""
from __future__ import annotations

import ctypes
import dataclasses
import math
from collections import OrderedDict
from contextlib import contextmanager

import numpy as np
import pytest

torch = pytest.importorskip("torch", reason="requires torch alongside nbxtensor (available in nbx_t214)")

import nbxtensor
import nbxtensor.nn.functional as NF
from nbxtensor import DType, Tensor
from nbxtensor._impl.kernel_identity import kernel as declared_kernel
from nbxtensor._impl.ops.attention_wrappers import flash_route_heads
from nbxtensor._impl.ops.matmul_m8n8k4 import matmul_m8n8k4_kernel
from nbxtensor.dtype import policy as dtype_policy
from nbxtensor.memory.expert_slots import ExpertSlotStore
from nbxtensor.memory.paged_kv import PagedKVCache, chunk_attention
from nbxtensor.ops import launch_keys, tiling_policy, tiling_sizes
from nbxtensor.profile import kernel_times
from nbxtensor.tuning import resolve_op

pytestmark = pytest.mark.usefixtures("needs_device")

NP_DTYPES = [np.float16, np.float32]
NBX_DTYPES = {np.float16: DType.float16, np.float32: DType.float32}


def _torch_device() -> str:
    if torch.cuda.is_available():
        return "cuda:0"
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return "mps"
    pytest.skip("torch sees no GPU accelerator on this host")


def _on_nbx(arr: np.ndarray) -> Tensor:
    return Tensor.from_numpy(np.ascontiguousarray(arr)).to_device(0)


def _on_torch(arr: np.ndarray) -> torch.Tensor:
    return torch.from_numpy(np.ascontiguousarray(arr)).to(_torch_device())


def _fp64(t: torch.Tensor) -> torch.Tensor:
    """`t` in fp64 on the CPU, where every reference in fp64 is computed: Metal has no fp64, and the reference is then
    the same one whatever the card."""
    return t.detach().cpu().double()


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


def _torch_split_k_matmul(a: torch.Tensor, b: torch.Tensor, chunks: int = 16) -> torch.Tensor:
    """Alternative torch calculation order for matmul/bmm/mm: split inner dimension K into chunks and sum."""
    K = a.shape[-1]
    step = max(1, K // chunks)
    acc = None
    for s in range(0, K, step):
        part = torch.matmul(a[..., s:s + step], b[..., s:s + step, :])
        acc = part if acc is None else (acc + part)
    return acc


def _torch_elem_matmul(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Element-wise multiply and sum along K in torch on the same GPU and dtype."""
    return (a.unsqueeze(-1) * b.unsqueeze(-3)).sum(dim=-2)


def _assert_matches_torch_orders(
    got_nbx: Tensor,
    refs: list[torch.Tensor],
    label: str,
    *,
    check_dtype: bool = True,
):
    """Compare nbxtensor output to torch refs[0] within torch's own max pairwise spread across equivalent orders."""
    got = got_nbx.contiguous().numpy()
    arrs = [r.detach().cpu().numpy() for r in refs]
    r0 = arrs[0]
    assert got.shape == r0.shape, f"{label}: shape {got.shape} != torch {r0.shape}"
    if check_dtype:
        assert got.dtype == r0.dtype, f"{label}: dtype {got.dtype} != torch {r0.dtype}"
    assert np.isfinite(got).all() == np.isfinite(r0).all(), (
        f"{label}: finiteness mismatch (nbx finite={np.isfinite(got).all()}, torch finite={np.isfinite(r0).all()})"
    )
    finite = np.isfinite(r0)
    if not finite.any():
        assert np.array_equal(got, r0, equal_nan=True), f"{label}: non-finite values differ"
        return
    spread = 0.0
    for i in range(len(arrs)):
        ai = arrs[i][finite].astype(np.float64)
        for j in range(i + 1, len(arrs)):
            aj = arrs[j][finite].astype(np.float64)
            spread = max(spread, float(np.max(np.abs(ai - aj))))
    diff = float(np.max(np.abs(got[finite].astype(np.float64) - r0[finite].astype(np.float64))))
    assert diff <= spread, (
        f"{label}: max |nbxtensor - torch| = {diff:.6e} exceeds torch multi-order spread {spread:.6e} "
        f"(dtype={got.dtype}, shape={got.shape})"
    )


def _assert_matmul_matches_torch(
    got_nbx: Tensor,
    ref_torch: torch.Tensor,
    a_torch: torch.Tensor,
    b_torch: torch.Tensor,
    label: str,
    *,
    bias: torch.Tensor | None = None,
    alpha: float = 1.0,
    beta: float = 1.0,
):
    """Compare a matrix product to torch.

    For float16 outputs, uses torch's own multi-order spread (whole vs reversed-K vs split-K).
    For float32 outputs, uses Higham & Mary (2019, Theorem 2.4) probabilistic rounding bound evaluated in fp64:
    two independent IEEE-754 reduction orders of length K with unit roundoff u = eps / 2 differ by at most
    2 * sqrt(K) * u * |alpha| * (|A| @ |B|) = sqrt(K) * eps * |alpha| * (|A| @ |B|), plus 2 * eps for bias/store.
    """
    got = got_nbx.contiguous().numpy()
    r0 = ref_torch.detach().cpu().numpy()
    assert got.shape == r0.shape, f"{label}: shape {got.shape} != torch {r0.shape}"
    assert got.dtype == r0.dtype, f"{label}: dtype {got.dtype} != torch {r0.dtype}"
    assert np.isfinite(got).all() == np.isfinite(r0).all(), (
        f"{label}: finiteness mismatch (nbx finite={np.isfinite(got).all()}, torch finite={np.isfinite(r0).all()})"
    )
    if got.dtype == np.float16:
        K = a_torch.shape[-1]
        rev = torch.arange(K - 1, -1, -1, device=a_torch.device)
        rev_prod = torch.matmul(a_torch[..., rev], b_torch[..., rev, :])
        split_prod = _torch_split_k_matmul(a_torch, b_torch)
        if bias is not None:
            ref_rev = beta * bias + alpha * rev_prod
            ref_split = beta * bias + alpha * split_prod
        else:
            ref_rev = alpha * rev_prod
            ref_split = alpha * split_prod
        _assert_matches_torch_orders(got_nbx, [ref_torch, ref_rev, ref_split], label)
        return
    a64 = np.abs(a_torch.detach().cpu().numpy().astype(np.float64))
    b64 = np.abs(b_torch.detach().cpu().numpy().astype(np.float64))
    K = a64.shape[-1]
    eps = float(np.finfo(got.dtype).eps)
    cond = abs(alpha) * np.matmul(a64, b64)
    bound = math.sqrt(K) * eps * cond + 2.0 * eps * np.abs(r0.astype(np.float64))
    if bias is not None:
        bias64 = np.abs(bias.detach().cpu().numpy().astype(np.float64))
        bound = bound + 2.0 * eps * abs(beta) * np.broadcast_to(bias64, r0.shape)
    diff = np.abs(got.astype(np.float64) - r0.astype(np.float64))
    excess = diff - bound
    worst = int(np.argmax(excess))
    idx = np.unravel_index(worst, r0.shape)
    assert excess[idx] <= 0.0, (
        f"{label}: |nbxtensor - torch| = {diff[idx]:.6e} exceeds Higham & Mary (2019) bound {bound[idx]:.6e} "
        f"(K={K}, dtype={got.dtype}, shape={got.shape}, at={idx})"
    )


def _assert_exact(got_nbx: Tensor, ref: torch.Tensor, label: str):
    got = got_nbx.contiguous().numpy()
    r1 = ref.detach().cpu().numpy()
    assert got.shape == r1.shape, f"{label}: shape {got.shape} != torch {r1.shape}"
    assert got.dtype == r1.dtype, f"{label}: dtype {got.dtype} != torch {r1.dtype}"
    assert np.array_equal(got, r1, equal_nan=True), f"{label}: values differ from torch"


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
    """PR 226: Tensor.view on a permuted/shifted/expanded strided tensor returns a zero-copy view matching torch."""
    rng = np.random.default_rng(226)
    if case == "transposed_split":
        a = rng.standard_normal((6, 4, 10)).astype(np_dtype)
        nx, tx = _on_nbx(a).transpose(0, 1), _on_torch(a).transpose(0, 1)
        asked = (4, 6, 2, 5)
    elif case == "sliced_fold":
        a = rng.standard_normal((3, 8, 20)).astype(np_dtype)
        nx, tx = _on_nbx(a)[:, :, :10], _on_torch(a)[:, :, :10]
        asked = (24, 10)
    elif case == "shifted_offset":
        a = rng.standard_normal((5, 8, 20)).astype(np_dtype)
        nx, tx = _on_nbx(a)[1:, 2:6, 4:14], _on_torch(a)[1:, 2:6, 4:14]
        asked = (4, 4, 2, 5)
    elif case == "expanded_split":
        a = rng.standard_normal((3, 1, 20)).astype(np_dtype)
        nx, tx = _on_nbx(a).expand(3, 7, 20), _on_torch(a).expand(3, 7, 20)
        asked = (3, 7, 4, 5)
    else:
        a = rng.standard_normal((6, 10)).astype(np_dtype)
        nx, tx = _on_nbx(a).t(), _on_torch(a).t()
        asked = (10, 1, 6)

    assert not nx.is_contiguous()
    sizes = counted_allocations()
    nv = nx.view(*asked)
    assert list(sizes) == [], f"PR 226 view allocated {sizes} instead of zero copies"
    assert nv.data_ptr() == nx.data_ptr()
    tv = tx.view(*asked)
    _assert_exact(nv, tv, f"pr226_view_{case}_{np_dtype.__name__}")

    if case != "expanded_split":
        nv[0].fill_(3.0)
        tv[0].fill_(3.0)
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

    tx = _on_torch(x_np)
    tw = _on_torch(w_np)
    tbias = _on_torch(bias_np)
    rev = torch.arange(K - 1, -1, -1, device=tx.device)

    if op_name in ("matmul_turned", "linear"):
        _assert_matmul_matches_torch(got, torch.matmul(tx, tw), tx, tw, f"pr226_{op_name}_{np_dtype.__name__}")
    elif op_name == "bmm_spread":
        tw_b = tw.unsqueeze(0).expand(B, K, N)
        _assert_matmul_matches_torch(got, torch.bmm(tx, tw_b), tx, tw_b, f"pr226_{op_name}_{np_dtype.__name__}")
    else:
        tw_b = tw.unsqueeze(0).expand(B, K, N)
        if got.nbx_dtype == DType.float32 and np_dtype == np.float16:
            tb_r, tx_r, tw_r = tbias.float(), tx.float(), tw_b.float()
        else:
            tb_r, tx_r, tw_r = tbias, tx, tw_b
        _assert_matmul_matches_torch(
            got, torch.baddbmm(tb_r, tx_r, tw_r), tx_r, tw_r, f"pr226_{op_name}_{np_dtype.__name__}", bias=tb_r
        )


# ===================================================================================================
# PR 221: permuted unary element-wise ops (zero copy) & permuted reductions (turn once)
# ===================================================================================================

UNARY_EXACT = {
    "relu": (NF.relu, torch.nn.functional.relu),
    "abs": (nbxtensor.abs, torch.abs),
    "neg": (nbxtensor.neg, torch.neg),
    "floor": (nbxtensor.floor, torch.floor),
    "ceil": (nbxtensor.ceil, torch.ceil),
    "round": (nbxtensor.round, torch.round),
    "trunc": (nbxtensor.trunc, torch.trunc),
    "clamp": (lambda x: nbxtensor.clamp(x, -0.5, 0.25), lambda x: torch.clamp(x, -0.5, 0.25)),
    "threshold": (lambda x: NF.threshold(x, 0.1, -3.0), lambda x: torch.nn.functional.threshold(x, 0.1, -3.0)),
}

# (nbx_fn, torch_order1, torch_order2_equivalent_formula)
UNARY_FLOAT = {
    "gelu": (NF.gelu, torch.nn.functional.gelu,
             lambda x: 0.5 * x * (1.0 + torch.erf(x / math.sqrt(2.0)))),
    "gelu_tanh": (lambda x: NF.gelu(x, approximate="tanh"),
                  lambda x: torch.nn.functional.gelu(x, approximate="tanh"),
                  lambda x: 0.5 * x * (1.0 + (1.0 - 2.0 / (torch.exp(2.0 * math.sqrt(2.0 / math.pi) * (x + 0.044715 * x * x * x)) + 1.0)))),
    "silu": (NF.silu, torch.nn.functional.silu, lambda x: x * torch.sigmoid(x)),
    "exp": (nbxtensor.exp, torch.exp, lambda x: torch.exp2(x * math.log2(math.e))),
    "exp2": (nbxtensor.exp2, torch.exp2, lambda x: torch.exp(x * math.log(2.0))),
    "sqrt": (nbxtensor.sqrt, torch.sqrt, lambda x: x * torch.rsqrt(x)),
    "rsqrt": (nbxtensor.rsqrt, torch.rsqrt, lambda x: 1.0 / torch.sqrt(x)),
    "log": (nbxtensor.log, torch.log, lambda x: torch.log2(x) * math.log(2.0)),
    "reciprocal": (nbxtensor.reciprocal, torch.reciprocal, lambda x: torch.sign(x) * torch.exp(-torch.log(torch.abs(x)))),
    "erf": (nbxtensor.erf, torch.erf, lambda x: 1.0 - torch.erfc(x)),
    "tan": (nbxtensor.tan, torch.tan, lambda x: torch.sin(x) / torch.cos(x)),
    "softplus": (lambda x: NF.softplus(x, beta=2.0),
                 lambda x: torch.nn.functional.softplus(x, beta=2.0),
                 lambda x: torch.log1p(torch.exp(2.0 * x)) / 2.0),
    "leaky_relu": (lambda x: NF.leaky_relu(x, negative_slope=0.2),
                   lambda x: torch.nn.functional.leaky_relu(x, negative_slope=0.2),
                   lambda x: torch.where(x > 0, x, x * 0.2)),
    "elu": (lambda x: NF.elu(x, alpha=0.7),
            lambda x: torch.nn.functional.elu(x, alpha=0.7),
            lambda x: torch.where(x > 0, x, 0.7 * (torch.exp2(x * math.log2(math.e)) - 1.0))),
    "celu": (lambda x: NF.celu(x, alpha=0.7),
             lambda x: torch.nn.functional.celu(x, alpha=0.7),
             lambda x: torch.clamp(x, min=0.0) + torch.clamp(0.7 * (torch.exp(x / 0.7) - 1.0), max=0.0)),
}


@pytest.mark.parametrize("np_dtype", NP_DTYPES, ids=["fp16", "fp32"])
@pytest.mark.parametrize("name", sorted(UNARY_EXACT))
def test_pr221_permuted_unary_exact_copies_nothing_and_matches_torch(np_dtype, name, counted_allocations):
    """PR 221: exact unary op reads permuted input where it lies (1 alloc = output, same strides)."""
    nbx_fn, torch_fn = UNARY_EXACT[name]
    rng = np.random.default_rng(221)
    host = rng.standard_normal((3, 17, 5, 31)).astype(np_dtype)
    nx = _on_nbx(host).permute(0, 2, 3, 1)
    assert not nx.is_contiguous()
    nbx_fn(nx)  # warmup
    sizes = counted_allocations()
    out = nbx_fn(nx)
    assert len(sizes) == 1, f"PR 221 {name}: expected 1 allocation (output only), got {sizes}"
    assert tuple(out.stride()) == tuple(nx.stride())
    tx = _on_torch(host).permute(0, 2, 3, 1)
    _assert_exact(out, torch_fn(tx), f"pr221_{name}_{np_dtype.__name__}")


@pytest.mark.parametrize("np_dtype", NP_DTYPES, ids=["fp16", "fp32"])
@pytest.mark.parametrize("name", sorted(UNARY_FLOAT))
def test_pr221_permuted_unary_float_copies_nothing_and_matches_torch(np_dtype, name, counted_allocations, request):
    """PR 221: floating unary op reads permuted input where it lies and matches torch within torch's equivalent-order spread."""
    nbx_fn, torch_fn1, torch_fn2 = UNARY_FLOAT[name]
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

    if name in ("erf", "gelu") and np_dtype is np.float32 and _torch_device() == "mps":
        # the Metal code generator writes `tl.math.erf` as Abramowitz-Stegun 7.1.26, 1.5e-7 ABSOLUTE: far from the last
        # bit of a small fp32 value. The cure is in the compiler; strict, so its arrival turns this cell red.
        request.node.add_marker(pytest.mark.xfail(strict=True, raises=AssertionError,
                                                  reason="Metal's erf helper is 1.5e-7 absolute in fp32"))
    tx = _on_torch(host).permute(0, 2, 3, 1)
    refs = [torch_fn1(tx), torch_fn2(tx), torch_fn1(_fp64(tx)).to(tx.dtype)]
    if name == "gelu_tanh":
        # gelu_tanh(x) = 0.5 * x * (1 + tanh(z)), |d(tanh)/dz| = sech^2(z) <= 1.
        # Comparing CUDA tanhf (torch) vs exp2-based tanh (Triton) over 4 elementary ops gives
        # element-wise IEEE-754 error <= max(torch_spread, 4 * eps * |ref|) (no constant floor).
        got_np = out.contiguous().numpy()
        r0_np = refs[0].detach().cpu().numpy()
        assert got_np.shape == r0_np.shape and got_np.dtype == r0_np.dtype
        spread = max(
            float(np.max(np.abs(refs[i].detach().cpu().numpy().astype(np.float64)
                                - refs[j].detach().cpu().numpy().astype(np.float64))))
            for i in range(len(refs)) for j in range(i + 1, len(refs))
        )
        eps = float(np.finfo(got_np.dtype).eps)
        bound = np.maximum(spread, 4.0 * eps * np.abs(r0_np.astype(np.float64)))
        diff = np.abs(got_np.astype(np.float64) - r0_np.astype(np.float64))
        assert np.all(diff <= bound), f"pr221_gelu_tanh_{np_dtype.__name__}: max diff {diff.max():.6e} > bound"
    elif name == "softplus" and np_dtype is np.float32:
        # torch's orders share one log1p and agree with each other on its error: their spread says nothing of another
        # exp. The bound is the published accuracy of the steps, the loosest backend's (Metal Shading Language
        # Specification, tables 8.1 and 8.2), z = beta x: exp 3 + floor(2 |z|) ulp, reaching the result
        # times sigmoid(z) / log1p(exp(z)) <= 1; log1p 4 ulp; the division by beta 2.5 ulp.
        beta = 2.0  # UNARY_FLOAT's
        z = beta * _fp64(tx).numpy()
        got_np, exact = out.contiguous().numpy(), np.log1p(np.exp(z)) / beta
        assert got_np.shape == exact.shape and got_np.dtype == np_dtype
        ulps = np.abs(got_np.astype(np.float64) - exact) / (float(np.finfo(np_dtype).eps) * exact)
        bound = (3.0 + np.floor(2.0 * np.abs(z))) / (1.0 + np.exp(-z)) / (beta * exact) + 4.0 + 2.5
        assert np.all(ulps <= bound), f"pr221_softplus_float32: {(ulps / bound).max():.2f} of the bound"
    else:
        _assert_matches_torch_orders(out, refs, f"pr221_{name}_{np_dtype.__name__}")


@pytest.mark.parametrize("np_dtype", NP_DTYPES, ids=["fp16", "fp32"])
@pytest.mark.parametrize("name", ["std", "var", "prod", "any", "all"])
def test_pr221_permuted_reduction_turns_once_and_matches_torch(np_dtype, name, counted_allocations):
    """PR 221: std/var/prod/any/all over an inner axis of a permuted tensor turn the operand once (not twice)."""
    rng = np.random.default_rng(2212)
    if name in ("any", "all"):
        host = (rng.random((4, 16, 12)) > (0.9 if name == "any" else 0.1)).astype(np.bool_)
        nx = _on_nbx(host).permute(0, 2, 1)
        tx = _on_torch(host).permute(0, 2, 1)
        fn_n, fn_t = getattr(nbxtensor, name), getattr(torch, name)
        fn_n(nx, dim=1)
        sizes = counted_allocations()
        out = fn_n(nx, dim=1)
        input_copies = [s for s in _buffers(sizes) if s >= host.nbytes]
        assert len(input_copies) <= 1, f"PR 221 {name}: copied input more than once: {sizes}"
        _assert_exact(out, fn_t(tx, dim=1), f"pr221_{name}")
        return

    if name == "prod":
        host = rng.uniform(0.85, 1.15, (4, 16, 12)).astype(np_dtype)
    else:
        host = rng.standard_normal((4, 16, 12)).astype(np_dtype)
    nx = _on_nbx(host).permute(0, 2, 1)
    tx = _on_torch(host).permute(0, 2, 1)
    fn_n, fn_t = getattr(nbxtensor, name), getattr(torch, name)
    fn_n(nx, dim=1)
    sizes = counted_allocations()
    out = fn_n(nx, dim=1)
    input_copies = [s for s in _buffers(sizes) if s >= host.nbytes]
    assert len(input_copies) <= 1, f"PR 221 {name}: copied input more than once: {sizes}"
    refs = [fn_t(tx, dim=1), fn_t(torch.flip(tx, dims=[1]), dim=1)]
    if name in ("std", "var"):
        # Equivalent two-pass, one-pass, and Bessel-scaled variance formulas in torch on same GPU and dtype
        mean = tx.mean(dim=1, keepdim=True)
        var_alt = ((tx - mean) ** 2).sum(dim=1) / (tx.shape[1] - 1)
        var_onepass = ((tx ** 2).sum(dim=1) - (tx.sum(dim=1) ** 2) / tx.shape[1]) / (tx.shape[1] - 1)
        var_bessel = ((tx - mean) ** 2).mean(dim=1) * (tx.shape[1] / (tx.shape[1] - 1))
        refs.append(torch.sqrt(var_alt) if name == "std" else var_alt)
        refs.append(torch.sqrt(var_onepass.clamp(min=0.0)) if name == "std" else var_onepass)
        refs.append(torch.sqrt(var_bessel) if name == "std" else var_bessel)
    if name == "std":
        # std = sqrt(var) over L elements: Higham & Mary (2019) gives |d(var)| <= sqrt(L) * eps * var,
        # and |d(sqrt(v))/dv| = 1 / (2 * sqrt(v)), so |d(std)| <= (sqrt(L) / 2 + 1) * eps * |std| (no constant floor).
        got_np = out.contiguous().numpy()
        r0_np = refs[0].detach().cpu().numpy()
        assert got_np.shape == r0_np.shape and got_np.dtype == r0_np.dtype
        spread = max(
            float(np.max(np.abs(refs[i].detach().cpu().numpy().astype(np.float64)
                                - refs[j].detach().cpu().numpy().astype(np.float64))))
            for i in range(len(refs)) for j in range(i + 1, len(refs))
        )
        eps = float(np.finfo(got_np.dtype).eps)
        bound = np.maximum(spread, (math.sqrt(tx.shape[1]) / 2.0 + 1.0) * eps * np.abs(r0_np.astype(np.float64)))
        diff = np.abs(got_np.astype(np.float64) - r0_np.astype(np.float64))
        assert np.all(diff <= bound), f"pr221_std_{np_dtype.__name__}: max diff {diff.max():.6e} > bound"
    elif np_dtype == np.float32:
        # Against the exact value, not torch's own spread: torch multiplies its flipped order to the same bits, so that
        # spread says nothing. A product of n rounds n - 1 times and a variance n + 3 (two passes, a division): at most
        # half an eps each. Measured on an M4 Pro over 24 draws, in ulps: product 3.73 at most here and 3.79 in torch,
        # variance 3.59 here and 3.06 in torch. Torch's own answer is held to the same bound.
        n = host.shape[2]
        wide = host.astype(np.float64)
        exact = np.prod(wide, axis=2) if name == "prod" else wide.var(axis=2, ddof=1)
        bound = (n - 1 if name == "prod" else n + 3) * 0.5 * float(np.finfo(np.float32).eps) * np.abs(exact)
        for who, got_np in (("nbxtensor", out.contiguous().numpy()), ("torch", refs[0].detach().cpu().numpy())):
            assert got_np.shape == exact.shape and got_np.dtype == np.float32, (who, got_np.shape, got_np.dtype)
            off = np.abs(got_np.astype(np.float64) - exact)
            assert np.all(off <= bound), f"pr221_{name}: {who} is {np.max(off / bound):.2f} times the bound"
    else:
        _assert_matches_torch_orders(out, refs, f"pr221_{name}_{np_dtype.__name__}")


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

    ta = _on_torch(a_np).expand(B, M, K)
    tb = _on_torch(b_np).expand(B, K, N)
    if got.nbx_dtype == DType.float32 and np_dtype == np.float16:
        ta, tb = ta.float(), tb.float()
    if K > 1:
        _assert_matmul_matches_torch(got, torch.bmm(ta, tb), ta, tb, f"pr229_bmm_{dims}_{np_dtype.__name__}")
    else:
        _assert_exact(got, torch.bmm(ta, tb), f"pr229_bmm_{dims}_{np_dtype.__name__}")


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

    ta = _on_torch(a_np).expand(M, K)
    tb = _on_torch(b_np).expand(K, N)
    tbias = _on_torch(bias_np)

    if got_mm.nbx_dtype == DType.float32 and np_dtype == np.float16:
        ta_r, tb_r, tbias_r = ta.float(), tb.float(), tbias.float()
    else:
        ta_r, tb_r, tbias_r = ta, tb, tbias

    if K > 1:
        _assert_matmul_matches_torch(got_mm, torch.mm(ta_r, tb_r), ta_r, tb_r, f"pr231_mm_{dims}_{np_dtype.__name__}")
        _assert_matmul_matches_torch(
            got_addmm, torch.addmm(tbias_r, ta_r, tb_r, beta=0.5, alpha=1.5), ta_r, tb_r,
            f"pr231_addmm_{dims}_{np_dtype.__name__}", bias=tbias_r, alpha=1.5, beta=0.5,
        )
    else:
        _assert_exact(got_mm, torch.mm(ta_r, tb_r), f"pr231_mm_{dims}_{np_dtype.__name__}")
        refs_addmm = [
            torch.addmm(tbias_r, ta_r, tb_r, beta=0.5, alpha=1.5),
            torch.addmm(_fp64(tbias_r), _fp64(ta_r), _fp64(tb_r), beta=0.5, alpha=1.5).to(tbias_r.dtype),
            0.5 * tbias_r + 1.5 * torch.mm(ta_r, tb_r),
        ]
        _assert_matches_torch_orders(got_addmm, refs_addmm, f"pr231_addmm_{dims}_{np_dtype.__name__}")


# ===================================================================================================
# PR 230: convolution cut in width (axis=3) when one row exceeds conv2d.band_bytes
# ===================================================================================================

@pytest.mark.parametrize("np_dtype", NP_DTYPES, ids=["fp16", "fp32"])
@pytest.mark.parametrize("cut_kind", ["width_one_row", "width_multi_row", "height"])
def test_pr230_cut_convolution_matches_torch(np_dtype, cut_kind):
    """PR 230: conv2d cut in width (and height) with stride=2, pad=1, dilation=2, groups=2, bias matches torch."""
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
        # Exclude the single conv2d_bias_inplace_kernel epilogue when counting tiled conv2d forward launches
        conv_launches = sum(c for k, c in launches.items() if "conv2d" in k.lower() and "bias" not in k.lower())
        assert conv_launches == len(tiles), (
            f"PR 230 {cut_kind}: expected {len(tiles)} tiled conv2d launches, got {conv_launches} ({launches})"
        )
    finally:
        tiling_policy.set_tiling(None)

    tx, tw, tb = _on_torch(x_np), _on_torch(w_np), _on_torch(b_np)
    ref1 = torch.nn.functional.conv2d(tx, tw, tb, stride=stride, padding=padding, dilation=dilation, groups=groups)
    c_per_g = in_c // groups
    perm_x = torch.cat([torch.arange((g + 1) * c_per_g - 1, g * c_per_g - 1, -1, device=tx.device) for g in range(groups)])
    perm_w = torch.arange(c_per_g - 1, -1, -1, device=tw.device)
    ref2 = torch.nn.functional.conv2d(
        tx[:, perm_x], tw[:, perm_w], tb, stride=stride, padding=padding, dilation=dilation, groups=groups
    )
    # Split input channels in half per group as a third torch calculation order
    half = c_per_g // 2
    x_a = torch.cat([tx[:, g * c_per_g:g * c_per_g + half] for g in range(groups)], dim=1)
    x_b = torch.cat([tx[:, g * c_per_g + half:(g + 1) * c_per_g] for g in range(groups)], dim=1)
    ref3 = (
        torch.nn.functional.conv2d(x_a, tw[:, :half], None, stride=stride, padding=padding, dilation=dilation, groups=groups)
        + torch.nn.functional.conv2d(x_b, tw[:, half:], tb, stride=stride, padding=padding, dilation=dilation, groups=groups)
    )
    _assert_matches_torch_orders(got, [ref1, ref2, ref3], f"pr230_{cut_kind}_{np_dtype.__name__}")


# ===================================================================================================
# PR 201 & PR 205: full ATen argument list vs short list via nbxtensor.tuning.resolve_op
# ===================================================================================================

@pytest.mark.parametrize("np_dtype", NP_DTYPES, ids=["fp16", "fp32"])
def test_pr201_pr205_full_argument_list_vs_short_list_matches_torch(np_dtype):
    """PR 201 & 205: op-table handlers accept full ATen positional argument lists and match short list and torch."""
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
    tx_c, tw_c, tb_c = _on_torch(x_c), _on_torch(w_c), _on_torch(b_c)
    ref1 = torch.nn.functional.conv2d(tx_c, tw_c, tb_c, stride=1, padding=1, dilation=1, groups=2)
    perm_x = torch.tensor([3, 2, 1, 0, 7, 6, 5, 4], device=tx_c.device)
    perm_w = torch.tensor([3, 2, 1, 0], device=tw_c.device)
    ref2 = torch.nn.functional.conv2d(tx_c[:, perm_x], tw_c[:, perm_w], tb_c, stride=1, padding=1, dilation=1, groups=2)
    x_a = torch.cat([tx_c[:, 0:2], tx_c[:, 4:6]], dim=1)
    x_b = torch.cat([tx_c[:, 2:4], tx_c[:, 6:8]], dim=1)
    ref3 = (
        torch.nn.functional.conv2d(x_a, tw_c[:, :2], None, stride=1, padding=1, dilation=1, groups=2)
        + torch.nn.functional.conv2d(x_b, tw_c[:, 2:], tb_c, stride=1, padding=1, dilation=1, groups=2)
    )
    _assert_matches_torch_orders(full_conv, [ref1, ref2, ref3], f"pr201_conv2d_{np_dtype.__name__}")

    # 2. softmax with full ATen args (x, dim, dtype) -> dtype=float32 (PR 201)
    x_s = (rng.standard_normal((4, 32)) * 0.5).astype(np_dtype)
    nx_s, tx_s = _on_nbx(x_s), _on_torch(x_s)
    full_sm = resolve_op("softmax")(nx_s, -1, DType.float32)
    short_sm = NF.softmax(nx_s, dim=-1, dtype=DType.float32)
    assert full_sm.nbx_dtype == DType.float32
    assert full_sm.numpy().tobytes() == short_sm.numpy().tobytes()
    ref1_sm = torch.nn.functional.softmax(tx_s, dim=-1, dtype=torch.float32)
    ref2_sm = torch.flip(torch.nn.functional.softmax(torch.flip(tx_s, dims=[-1]), dim=-1, dtype=torch.float32), dims=[-1])
    xf = tx_s.float()
    ex = torch.exp(xf - xf.max(dim=-1, keepdim=True).values)
    ref3_sm = ex / ex.sum(dim=-1, keepdim=True)
    ref4_sm = torch.exp(xf - torch.logsumexp(xf, dim=-1, keepdim=True))
    _assert_matches_torch_orders(full_sm, [ref1_sm, ref2_sm, ref3_sm, ref4_sm], f"pr201_softmax_{np_dtype.__name__}")

    # 3. rsub with alpha=2.5 (PR 201)
    y_s = (rng.standard_normal((4, 32)) * 0.5).astype(np_dtype)
    ny_s, ty_s = _on_nbx(y_s), _on_torch(y_s)
    full_rsub = resolve_op("rsub")(nx_s, ny_s, 2.5)
    rsub_default = resolve_op("rsub")(nx_s, ny_s, 1.0)
    assert not np.array_equal(full_rsub.numpy(), rsub_default.numpy()), "PR 201 rsub dropped alpha"
    ref_rsub = torch.rsub(tx_s, ty_s, alpha=2.5)
    # Deterministic IEEE-754 bound for y - alpha * x: FMA (1 rounding in torch) vs mul + sub (2 roundings in nbxtensor)
    # satisfies |fl(y - fl(alpha*x)) - fl_fma(y - alpha*x)| <= eps * (|alpha * x| + |y - alpha * x|).
    got_rsub_np = full_rsub.contiguous().numpy()
    ref_rsub_np = ref_rsub.detach().cpu().numpy()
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
    _assert_exact(full_pad, torch.nn.functional.pad(tx_s, [1, 2, 0, 1], mode="constant", value=None), f"pr201_pad_{np_dtype.__name__}")

    # 5. rms_norm in ATen positional order (x, normalized_shape, weight, eps) (PR 205)
    w_rn = (rng.standard_normal((32,)) * 0.5 + 1.0).astype(np_dtype)
    nw_rn, tw_rn = _on_nbx(w_rn), _on_torch(w_rn)
    full_rn = resolve_op("rms_norm")(nx_s, [32], nw_rn, 1e-5)
    short_rn = NF.rms_norm(nx_s, [32], weight=nw_rn, eps=1e-5)
    assert full_rn.numpy().tobytes() == short_rn.numpy().tobytes()
    ref1_rn = torch.nn.functional.rms_norm(tx_s, [32], weight=tw_rn, eps=1e-5)
    ref2_rn = torch.flip(
        torch.nn.functional.rms_norm(torch.flip(tx_s, dims=[-1]), [32], weight=torch.flip(tw_rn, dims=[-1]), eps=1e-5),
        dims=[-1],
    )
    ref3_rn = (tx_s.float() * torch.rsqrt((tx_s.float() ** 2).mean(dim=-1, keepdim=True) + 1e-5) * tw_rn.float()).to(tx_s.dtype)
    ref4_rn = (tx_s * torch.rsqrt((tx_s.float() ** 2).mean(dim=-1, keepdim=True) + 1e-5).to(tx_s.dtype)) * tw_rn
    _assert_matches_torch_orders(full_rn, [ref1_rn, ref2_rn, ref3_rn, ref4_rn], f"pr205_rms_norm_{np_dtype.__name__}")

    # 6. repeat_interleave with tensor of repeats (PR 205: previously returned input unrepeated)
    rep_np = np.array([2, 1, 3, 1], dtype=np.int64)
    nrep, trep = _on_nbx(rep_np), _on_torch(rep_np)
    got_rep = resolve_op("repeat_interleave")(nx_s, nrep, 0)
    assert got_rep.shape[0] == int(rep_np.sum())
    _assert_exact(got_rep, torch.repeat_interleave(tx_s, trep, dim=0), f"pr205_repeat_interleave_{np_dtype.__name__}")

    # 7. cross_entropy with class weights, ignore_index, label_smoothing (PR 205)
    logits_np = (rng.standard_normal((8, 10)) * 0.5).astype(np_dtype)
    target_np = np.array([0, 3, -100, 7, 2, 9, 1, 4], dtype=np.int64)
    cls_w_np = rng.uniform(0.5, 1.5, (10,)).astype(np_dtype)
    nlog, ntgt, ncw = _on_nbx(logits_np), _on_nbx(target_np), _on_nbx(cls_w_np)
    tlog, ttgt, tcw = _on_torch(logits_np), _on_torch(target_np), _on_torch(cls_w_np)
    full_ce = resolve_op("cross_entropy_loss")(nlog, ntgt, ncw, 1, -100, 0.1)
    ce_no_smooth = resolve_op("cross_entropy_loss")(nlog, ntgt, ncw, 1, -100, 0.0)
    assert not np.array_equal(full_ce.numpy(), ce_no_smooth.numpy()), "PR 205 cross_entropy dropped label_smoothing"
    ref1_ce = torch.nn.functional.cross_entropy(tlog, ttgt, weight=tcw, ignore_index=-100, label_smoothing=0.1)
    ref2_ce = torch.nn.functional.cross_entropy(
        _fp64(tlog), ttgt.cpu(), weight=_fp64(tcw), ignore_index=-100, label_smoothing=0.1
    ).to(tlog.dtype)
    _assert_matches_torch_orders(full_ce, [ref1_ce, ref2_ce], f"pr205_cross_entropy_{np_dtype.__name__}")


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

            ta, tb, tbias = _on_torch(a_np), _on_torch(b_np), _on_torch(bias_np)
            if expect_fp32:
                ta, tb, tbias = ta.float(), tb.float(), tbias.float()
            rev = torch.arange(K - 1, -1, -1, device=ta.device)
            if op_name in ("matmul", "mm"):
                _assert_matmul_matches_torch(got, torch.mm(ta, tb), ta, tb, f"pr191_{op_name}_ch{contract_half}")
            elif op_name == "addmm":
                _assert_matmul_matches_torch(
                    got, torch.addmm(tbias, ta, tb), ta, tb, f"pr191_{op_name}_ch{contract_half}", bias=tbias
                )
            else:
                _assert_matmul_matches_torch(
                    got, torch.nn.functional.linear(ta, tb.t().contiguous(), tbias), ta, tb,
                    f"pr191_{op_name}_ch{contract_half}", bias=tbias,
                )

        elif op_name == "bmm":
            B = 4
            a_np = (rng.standard_normal((B, M, K)) * 0.5).astype(np.float16)
            b_np = (rng.standard_normal((B, K, N)) * 0.5).astype(np.float16)
            got = nbxtensor.bmm(_on_nbx(a_np), _on_nbx(b_np), contract_half=contract_half)
            assert got.nbx_dtype == expect_dtype, f"PR 191 bmm: got {got.nbx_dtype}, expected {expect_dtype}"
            ta, tb = _on_torch(a_np), _on_torch(b_np)
            if expect_fp32:
                ta, tb = ta.float(), tb.float()
            _assert_matmul_matches_torch(got, torch.bmm(ta, tb), ta, tb, f"pr191_bmm_ch{contract_half}")

        elif op_name == "conv2d":
            x_np = (rng.standard_normal((2, 16, 16, 16)) * 0.5).astype(np.float16)
            w_np = (rng.standard_normal((16, 16, 3, 3)) * 0.5).astype(np.float16)
            got = nbxtensor.conv2d(_on_nbx(x_np), _on_nbx(w_np), padding=1, contract_half=contract_half)
            tx, tw = _on_torch(x_np), _on_torch(w_np)
            if got.nbx_dtype == DType.float32:
                tx, tw = tx.float(), tw.float()
            rev = torch.arange(15, -1, -1, device=tx.device)
            refs = [
                torch.nn.functional.conv2d(tx, tw, padding=1),
                torch.nn.functional.conv2d(tx[:, rev], tw[:, rev], padding=1),
                torch.nn.functional.conv2d(tx[:, :8], tw[:, :8], padding=1)
                + torch.nn.functional.conv2d(tx[:, 8:], tw[:, 8:], padding=1),
            ]
            _assert_matches_torch_orders(got, refs, f"pr191_conv2d_ch{contract_half}")

        else:
            q_np = (rng.standard_normal((1, 4, 64, 72)) * 0.5).astype(np.float16)
            k_np = (rng.standard_normal((1, 4, 64, 72)) * 0.5).astype(np.float16)
            v_np = (rng.standard_normal((1, 4, 64, 72)) * 0.5).astype(np.float16)
            got = NF.scaled_dot_product_attention(_on_nbx(q_np), _on_nbx(k_np), _on_nbx(v_np), contract_half=contract_half)
            # _math_attention casts its final output back to q.nbx_dtype (float16) while honouring contract_half on its inner bmm
            assert got.nbx_dtype == DType.float16, f"PR 191 sdpa: got {got.nbx_dtype}, expected float16"
            tq, tk, tv = _on_torch(q_np), _on_torch(k_np), _on_torch(v_np)
            rev = torch.arange(71, -1, -1, device=tq.device)
            refs = [
                torch.nn.functional.scaled_dot_product_attention(tq, tk, tv),
                torch.nn.functional.scaled_dot_product_attention(tq[..., rev], tk[..., rev], tv),
            ]
            _assert_matches_torch_orders(got, refs, f"pr191_sdpa_ch{contract_half}")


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

    tq, tk, tv = _on_torch(q_np), _on_torch(k_np), _on_torch(v_np)

    def _torch_math_attn(q, k, v, split=False):
        s = (_torch_split_k_matmul(q.float(), k.float().transpose(-2, -1)) if split
             else torch.matmul(q.float(), k.float().transpose(-2, -1))) * scale
        p = torch.softmax(s, dim=-1)
        return torch.matmul(p, v.float()).to(q.dtype)

    rev = torch.arange(D - 1, -1, -1, device=tq.device)
    refs = [_torch_math_attn(tq, tk, tv), _torch_math_attn(tq[..., rev], tk[..., rev], tv),
            _torch_math_attn(tq, tk, tv, split=True)]
    _assert_matches_torch_orders(got, refs, f"pr190_{route}_attn_{np_dtype.__name__}")


# ===================================================================================================
# PR 196: PagedKVCache sliding window, two-way spans, and masked first key tile
# ===================================================================================================

@pytest.mark.parametrize("window", [1, 65, 150])
def test_pr196_paged_kv_decode_window_matches_torch(window):
    """PR 196: PagedKVCache.decode and decode_rows honour sliding key window and match torch."""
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

    tq = _on_torch(q_np)
    tk = _on_torch(k_np).repeat_interleave(H // HK, dim=1)
    tv = _on_torch(v_np).repeat_interleave(H // HK, dim=1)
    q_pos = torch.arange(t, t + extra, device=tq.device)[:, None]
    k_pos = torch.arange(0, t + extra, device=tq.device)[None, :]
    mask = (k_pos <= q_pos) & (k_pos > q_pos - window)

    def _torch_win_attn(q, k, v):
        s = torch.matmul(q.float(), k.float().transpose(-2, -1)) * scale
        s = s.masked_fill(~mask[None, None], float("-inf"))
        p = torch.softmax(s, dim=-1)
        return torch.matmul(p, v.float()).to(q.dtype)

    rev = torch.arange(D - 1, -1, -1, device=tq.device)
    refs = [_torch_win_attn(tq, tk, tv), _torch_win_attn(tq[..., rev], tk[..., rev], tv),
            torch.nn.functional.scaled_dot_product_attention(tq, tk, tv, attn_mask=mask[None, None], scale=scale)]
    _assert_matches_torch_orders(got_rows, refs, f"pr196_paged_window_{window}")


def test_pr196_paged_kv_chunk_attention_window_and_spans_match_torch():
    """PR 196: chunk_attention honours both a sliding window and two-way spans, matching torch."""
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

    tq = _on_torch(q_np)
    tk = _on_torch(k_np).repeat_interleave(H // HK, dim=1)
    tv = _on_torch(v_np).repeat_interleave(H // HK, dim=1)
    q_pos = torch.arange(T_total, device=tq.device)[:, None]
    k_pos = torch.arange(T_total, device=tq.device)[None, :]
    ok = ((k_pos <= q_pos) & (k_pos > q_pos - window)) | ((q_pos >= 10) & (q_pos < 20) & (k_pos >= 10) & (k_pos < 20))

    def _torch_span_attn(q, k, v):
        s = torch.matmul(q.float(), k.float().transpose(-2, -1)) * scale
        s = s.masked_fill(~ok[None, None], float("-inf"))
        p = torch.softmax(s, dim=-1)
        return torch.matmul(p, v.float()).to(q.dtype)

    rev = torch.arange(D - 1, -1, -1, device=tq.device)
    refs = [_torch_span_attn(tq, tk, tv), _torch_span_attn(tq[..., rev], tk[..., rev], tv),
            torch.nn.functional.scaled_dot_product_attention(tq, tk, tv, attn_mask=ok[None, None], scale=scale)]
    _assert_matches_torch_orders(got, refs, "pr196_chunk_window_and_spans")


@pytest.mark.parametrize("np_dtype", NP_DTYPES, ids=["fp16", "fp32"])
def test_pr196_masked_first_key_tile_keeps_finite_row_and_matches_torch(np_dtype):
    """PR 196: SDPA with its first 64 keys wholly masked returns finite values matching torch (not zeros/NaN)."""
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

    tq, tk, tv, tm = _on_torch(q_np), _on_torch(k_np), _on_torch(v_np), _on_torch(mask_np)
    rev = torch.arange(D - 1, -1, -1, device=tq.device)
    s = (torch.matmul(tq.float(), tk.float().transpose(-2, -1)) * (D ** -0.5)).masked_fill(~tm, float("-inf"))
    ref_math = torch.matmul(torch.softmax(s, dim=-1), tv.float()).to(tq.dtype)
    s_split = (_torch_split_k_matmul(tq.float(), tk.float().transpose(-2, -1)) * (D ** -0.5)).masked_fill(~tm, float("-inf"))
    ref_split = _torch_split_k_matmul(torch.softmax(s_split, dim=-1), tv.float()).to(tq.dtype)
    p_lse = torch.exp(s - torch.logsumexp(s, dim=-1, keepdim=True))
    ref_lse = torch.matmul(p_lse, tv.float()).to(tq.dtype)
    refs = [
        torch.nn.functional.scaled_dot_product_attention(tq, tk, tv, attn_mask=tm),
        torch.nn.functional.scaled_dot_product_attention(tq[..., rev], tk[..., rev], tv, attn_mask=tm),
        ref_math,
        ref_split,
        ref_lse,
    ]
    if np_dtype is np.float32:
        _assert_matches_torch_orders(got, refs, "pr196_masked_first_tile_float32")
        return
    # torch's five orders all round one single-precision sum to fp16 and agree on nearly every element, so a value that
    # falls on a rounding tie has no room in their spread. The bound is the arithmetic's: half an fp16 step of the exact
    # value for the store, plus the single-precision error of the sums (D products a score, Tk products a value).
    exact_s = (_fp64(tq) @ _fp64(tk).transpose(-2, -1) * D ** -0.5).masked_fill(~tm.cpu(), float("-inf"))
    p = torch.softmax(exact_s, dim=-1)
    exact = (p @ _fp64(tv)).numpy()
    sums = (D + Tk) * float(np.finfo(np.float32).eps) * (p @ _fp64(tv).abs()).numpy()
    if launch_keys.attention_weights_dtype(DType.float32, DType.float16) == DType.float16:
        # the device rounds the weights to V's half before p.V (`precision.attention_weights: operand`): half an fp16
        # step of each weight, carried by |v|.
        sums = sums + 0.5 * float(np.finfo(np.float16).eps) * (p @ _fp64(tv).abs()).numpy()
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


def _torch_moe_ref(hidden: torch.Tensor, scores: torch.Tensor, gates: list[torch.Tensor], ups: list[torch.Tensor],
                   downs: list[torch.Tensor], top_k: int, activation: str, mode: str = "direct") -> torch.Tensor:
    """Reference routed gated MoE in torch on the same GPU (`direct`, `rev`, or `split`)."""
    topk_w, topk_i = torch.topk(scores.float(), top_k, dim=-1)
    out = torch.zeros_like(hidden, dtype=torch.float32)
    K = hidden.shape[-1]
    F_dim = gates[0].shape[0]
    rk = torch.arange(K - 1, -1, -1, device=hidden.device)
    rf = torch.arange(F_dim - 1, -1, -1, device=hidden.device)
    for t in range(hidden.shape[0]):
        x_t = hidden[t:t + 1]
        for k_idx in range(top_k):
            e = int(topk_i[t, k_idx].item())
            w_e = topk_w[t, k_idx]
            if mode == "rev":
                g = torch.matmul(x_t[:, rk], gates[e][:, rk].t()).float()
                u = torch.matmul(x_t[:, rk], ups[e][:, rk].t()).float()
            elif mode == "split":
                g = _torch_split_k_matmul(x_t, gates[e].t()).float()
                u = _torch_split_k_matmul(x_t, ups[e].t()).float()
            else:
                g = torch.matmul(x_t, gates[e].t()).float()
                u = torch.matmul(x_t, ups[e].t()).float()
            if activation == "silu":
                act = torch.nn.functional.silu(g)
            elif activation == "gelu":
                act = torch.nn.functional.gelu(g, approximate="none")
            else:
                act = torch.nn.functional.gelu(g, approximate="tanh")
            mid = (act * u).to(hidden.dtype)
            if mode == "rev":
                d = torch.matmul(mid[:, rf], downs[e][:, rf].t()).float()
            elif mode == "split":
                d = _torch_split_k_matmul(mid, downs[e].t()).float()
            else:
                d = torch.matmul(mid, downs[e].t()).float()
            out[t:t + 1] += w_e * d
    return out.to(hidden.dtype)


def test_pr207_shared_moe_store_runs_same_kernel_and_matches_torch():
    """PR 207: ExpertSlotStore (3 slots < 8 experts) runs the same grouped MoE kernel as whole layer and matches torch."""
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

    th = _on_torch(hidden_np)
    ts = _on_torch(scores_np)
    tg = [_on_torch(w) for w in gates_np]
    tu = [_on_torch(w) for w in ups_np]
    td = [_on_torch(w) for w in downs_np]
    refs = [_torch_moe_ref(th, ts, tg, tu, td, TOP_K, "silu", m) for m in ("direct", "rev", "split")]
    _assert_matches_torch_orders(shared, refs, "pr207_shared_moe_fp16")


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

    th = _on_torch(hidden_np)
    ts = _on_torch(scores_np)
    tg = [_on_torch(w) for w in gates_np]
    tu = [_on_torch(w) for w in ups_np]
    td = [_on_torch(w) for w in downs_np]
    refs = [_torch_moe_ref(th, ts, tg, tu, td, TOP_K, activation, m) for m in ("direct", "rev", "split")]
    _assert_matches_torch_orders(got, refs, f"pr245_moe_{activation}_T{T}")


# ===================================================================================================
# PR 244: row class 64 boundary (57..63 vs 64, CUDA & Metal) + addmm bias broadcasting
# ===================================================================================================

@pytest.mark.parametrize("np_dtype", NP_DTYPES, ids=["fp16", "fp32"])
@pytest.mark.parametrize("M", [57, 63, 64])
def test_pr244_row_class_boundary_mm_and_addmm_match_torch(np_dtype, M):
    """PR 244: row class 64 (rows 57, 63 vs 64) computes torch's answer on CUDA and Metal."""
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

    ta, tb, tbias = _on_torch(a_np), _on_torch(b_np), _on_torch(bias_np)
    _assert_matmul_matches_torch(got_mm, torch.mm(ta, tb), ta, tb, f"pr244_mm_M{M}_{np_dtype.__name__}")
    _assert_matmul_matches_torch(
        got_addmm, torch.addmm(tbias, ta, tb, beta=0.5, alpha=1.5), ta, tb,
        f"pr244_addmm_M{M}_{np_dtype.__name__}", bias=tbias, alpha=1.5, beta=0.5,
    )


@pytest.mark.parametrize("np_dtype", NP_DTYPES, ids=["fp16", "fp32"])
@pytest.mark.parametrize("M, bias_shape", [
    (3, ()), (3, (1,)), (3, (1, 1)), (3, (3, 1)), (3, (1, 48)),
    (63, ()), (63, (1,)), (63, (1, 1)), (63, (48,)), (63, (1, 48)),
    (64, ()), (64, (1,)), (64, (48,)),
])
def test_pr244_addmm_broadcast_bias_never_reads_past_end_and_matches_torch(np_dtype, M, bias_shape):
    """PR 244: addmm broadcasts scalar/1-col bias cut from a buffer holding 1e4 past its end, matching torch."""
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
    ta, tb, tbias = _on_torch(a_np), _on_torch(b_np), _on_torch(want_bias)
    if got.nbx_dtype == DType.float32 and np_dtype == np.float16:
        ta, tb, tbias = ta.float(), tb.float(), tbias.float()
    _assert_matmul_matches_torch(
        got, torch.addmm(tbias, ta, tb, beta=0.5, alpha=1.5), ta, tb,
        f"pr244_bias_M{M}_{bias_shape}_{np_dtype.__name__}", bias=tbias, alpha=1.5, beta=0.5,
    )
