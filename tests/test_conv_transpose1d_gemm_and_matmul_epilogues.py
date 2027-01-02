"""Tests for Tensor-Core conv_transpose1d (dilation/output_padding) and matmul epilogue completeness."""

import inspect
import math
import numpy as np
import pytest

import nbxtensor as nt
import nbxtensor.functional as F
from nbxtensor.dtype.nbx_dtype import DType
from nbxtensor.ops import launch_keys as LK


def _has_card() -> bool:
    try:
        from nbxtensor.memory.allocator import DeviceAllocator
        return DeviceAllocator.device_count() > 0
    except Exception:
        return False


def _conv_transpose1d_oracle_fp64(x, weight, bias, stride, padding, output_padding, groups, dilation):
    N, C_in, L_in = x.shape
    _, C_out_per_g, K = weight.shape
    C_out = C_out_per_g * groups
    C_in_per_g = C_in // groups
    L_out = (L_in - 1) * stride - 2 * padding + dilation * (K - 1) + output_padding + 1
    out = np.zeros((N, C_out, L_out), dtype=np.float64)
    for n in range(N):
        for grp in range(groups):
            ci0 = grp * C_in_per_g
            co0 = grp * C_out_per_g
            for ci in range(C_in_per_g):
                for li in range(L_in):
                    xv = x[n, ci0 + ci, li]
                    for k in range(K):
                        o = li * stride - padding + k * dilation
                        if 0 <= o < L_out:
                            out[n, co0:co0 + C_out_per_g, o] += xv * weight[ci0 + ci, :, k]
    if bias is not None:
        out += bias[None, :, None]
    return out


def _col2im1d_gemm_emulation_fp64(x, weight, bias, stride, padding, output_padding, dilation):
    N, C_in, L_in = x.shape
    _, C_out, K = weight.shape
    L_out = (L_in - 1) * stride - 2 * padding + dilation * (K - 1) + output_padding + 1
    out = np.zeros((N, C_out, L_out), dtype=np.float64)

    g = math.gcd(stride, dilation)
    s_prime = stride // g
    d_prime = dilation // g
    inv_d = 0 if s_prime == 1 else pow(d_prime, -1, s_prime)
    taps = -(-K // s_prime)

    w_2d = weight.reshape(C_in, C_out * K)
    for n in range(N):
        y = x[n].T @ w_2d
        for c in range(C_out):
            for o in range(L_out):
                op = o + padding
                if op % g != 0:
                    continue
                r = ((op // g) * inv_d) % s_prime
                acc = 0.0
                for j in range(taps):
                    k = r + j * s_prime
                    num = op - k * dilation
                    i = num // stride
                    if k < K and num >= 0 and i < L_in:
                        acc += y[i, c * K + k]
                out[n, c, o] = acc
    if bias is not None:
        out += bias[None, :, None]
    return out


@pytest.mark.parametrize(
    "N,C_in,L_in,C_out,K,stride,padding,output_padding,dilation,use_bias",
    [
        (2, 4, 7, 3, 5, 1, 0, 0, 1, False),
        (2, 4, 7, 3, 5, 2, 1, 1, 1, True),
        (2, 6, 8, 4, 5, 2, 1, 0, 3, True),    # gcd(2, 3) == 1
        (2, 6, 8, 4, 6, 3, 2, 1, 2, False),   # gcd(3, 2) == 1
        (2, 6, 8, 4, 5, 2, 1, 1, 2, True),    # gcd(2, 2) == 2 > 1
        (1, 4, 6, 3, 4, 6, 2, 3, 4, False),   # gcd(6, 4) == 2 > 1
    ],
)
def test_conv_transpose1d_gemm_math_matches_float64_oracle(
    N, C_in, L_in, C_out, K, stride, padding, output_padding, dilation, use_bias
):
    rng = np.random.default_rng(42)
    x = rng.normal(size=(N, C_in, L_in))
    w = rng.normal(size=(C_in, C_out, K))
    b = rng.normal(size=(C_out,)) if use_bias else None

    expected = _conv_transpose1d_oracle_fp64(x, w, b, stride, padding, output_padding, 1, dilation)
    got = _col2im1d_gemm_emulation_fp64(x, w, b, stride, padding, output_padding, dilation)
    assert got.shape == expected.shape
    np.testing.assert_allclose(got, expected, atol=1e-12, rtol=1e-12)


def test_conv_transpose1d_launch_keys_groups1_gemm_and_grouped_scatter():
    keys = LK.conv_launches(
        (2, 12, 64), (12, 4, 7),
        2, 1, 3, True, 1,
        DType.float16, DType.float16, None, 1 << 30,
        native_bf16=True, output_padding=1,
    )
    # the products are stored single: the overlap-add and the bias round once
    expected = LK.mm_launches(64, 12, 4 * 7, DType.float16, DType.float16, True, store_fp32=True)
    assert keys == expected
    assert len(keys) > 0

    grouped_keys = LK.conv_launches(
        (2, 12, 64), (12, 4, 7),
        2, 1, 3, True, 3,
        DType.float16, DType.float16, None, 1 << 30,
        native_bf16=True, output_padding=1,
    )
    assert grouped_keys == []


def test_matmul_epilogue_public_exports_and_dispatch():
    for name in ("mm_epilogue", "addmm_epilogue", "bmm_epilogue"):
        assert name in nt.__all__
        assert name in F.__all__
        assert callable(getattr(nt, name))
        assert callable(getattr(F, name))

    from nbxtensor.functional._door import _op
    assert callable(_op("mm_epilogue"))
    assert callable(_op("addmm_epilogue"))
    assert callable(_op("bmm_epilogue"))


def test_matmul_epilogue_codes_and_validation(monkeypatch):
    from nbxtensor._impl.ops.linalg_wrappers import (
        _MATMUL_EPILOGUE_CODES,
        _apply_matmul_epilogue,
        _ew,
        _resolve_epilogue,
    )
    from nbxtensor._impl.ops.baddbmm_op import baddbmm_kernel

    assert _MATMUL_EPILOGUE_CODES[("silu", "none")] == 1
    assert _MATMUL_EPILOGUE_CODES[("gelu", "none")] == 2
    assert _MATMUL_EPILOGUE_CODES[("gelu", "tanh")] == 3
    assert _MATMUL_EPILOGUE_CODES[("relu", "none")] == 4
    assert _MATMUL_EPILOGUE_CODES[("tanh", "none")] == 5
    assert _MATMUL_EPILOGUE_CODES[("sigmoid", "none")] == 6
    assert "EPILOGUE" in inspect.signature(baddbmm_kernel.fn.fn).parameters

    assert _resolve_epilogue("relu", "none", None) == (4, None)
    assert _resolve_epilogue("tanh", "none", None) == (5, None)
    assert _resolve_epilogue("sigmoid", "none", None) == (6, None)
    assert _resolve_epilogue("add", "none", object()) == (0, "add")
    assert _resolve_epilogue("mul", "none", object()) == (0, "mul")

    for name in ("relu", "tanh", "sigmoid"):
        with pytest.raises(ValueError, match="Unsupported"):
            _resolve_epilogue(name, "tanh", None)
    with pytest.raises(ValueError, match="requires"):
        _resolve_epilogue("add", "none", None)
    with pytest.raises(ValueError, match="does not accept"):
        _resolve_epilogue("silu", "none", object())
    with pytest.raises(ValueError, match="Unsupported"):
        _resolve_epilogue("unknown_op", "none", None)

    called = []
    monkeypatch.setattr(_ew, "relu", lambda c: called.append(("relu", c)) or c)
    monkeypatch.setattr(_ew, "tanh_wrapper", lambda c: called.append(("tanh", c)) or c)
    monkeypatch.setattr(_ew, "sigmoid_wrapper", lambda c: called.append(("sigmoid", c)) or c)
    _apply_matmul_epilogue("x", 4)
    _apply_matmul_epilogue("y", 5)
    _apply_matmul_epilogue("z", 6)
    assert called == [("relu", "x"), ("tanh", "y"), ("sigmoid", "z")]

    with pytest.raises(NotImplementedError):
        nt.mm_epilogue(None, None, out=object())
    with pytest.raises(NotImplementedError):
        nt.addmm_epilogue(None, None, None, out=object())
    with pytest.raises(NotImplementedError):
        nt.bmm_epilogue(None, None, out=object())


@pytest.mark.skipif(not _has_card(), reason="needs a card")
@pytest.mark.parametrize(
    "stride,padding,output_padding,groups,dilation,use_bias",
    [
        (2, 1, 1, 1, 1, True),
        (2, 1, 0, 1, 3, True),
        (2, 1, 1, 1, 2, False),
        (3, 1, 2, 2, 2, True),
    ],
)
def test_conv_transpose1d_wrapper_matches_float64_oracle_on_device(
    stride, padding, output_padding, groups, dilation, use_bias
):
    rng = np.random.default_rng(7)
    N, C_in, L_in, C_out_per_g, K = 2, 4, 8, 3, 5
    x_np = rng.normal(size=(N, C_in, L_in)).astype(np.float32)
    w_np = rng.normal(size=(C_in, C_out_per_g, K)).astype(np.float32)
    b_np = rng.normal(size=(C_out_per_g * groups,)).astype(np.float32) if use_bias else None

    expected = _conv_transpose1d_oracle_fp64(
        x_np.astype(np.float64), w_np.astype(np.float64),
        b_np.astype(np.float64) if b_np is not None else None,
        stride, padding, output_padding, groups, dilation,
    )
    out = nt.conv_transpose1d(
        nt.tensor(x_np), nt.tensor(w_np),
        nt.tensor(b_np) if b_np is not None else None,
        stride=stride, padding=padding, output_padding=output_padding,
        groups=groups, dilation=dilation,
    ).numpy()
    np.testing.assert_allclose(out, expected.astype(np.float32), atol=1e-4, rtol=1e-4)


@pytest.mark.skipif(not _has_card(), reason="needs a card")
@pytest.mark.parametrize("M", [2, 16])  # M <= 4 exercises decode fallback + _apply_matmul_epilogue
def test_matmul_epilogues_match_unfused_on_device(M):
    from nbxtensor._impl.ops import elementwise_wrappers as ew

    rng = np.random.default_rng(11)
    K, N = 32, 24
    a_np = rng.normal(size=(M, K)).astype(np.float16)
    b_np = rng.normal(size=(K, N)).astype(np.float16)
    bias_np = rng.normal(size=(N,)).astype(np.float16)
    res_np = rng.normal(size=(M, N)).astype(np.float16)

    a, b, bias, res = nt.tensor(a_np), nt.tensor(b_np), nt.tensor(bias_np), nt.tensor(res_np)

    for epi, fn in (("relu", ew.relu), ("tanh", ew.tanh_wrapper), ("sigmoid", ew.sigmoid_wrapper)):
        fused_mm = nt.mm_epilogue(a, b, epilogue=epi).numpy()
        unfused_mm = fn(nt.mm(a, b)).numpy()
        np.testing.assert_array_equal(fused_mm, unfused_mm)

        fused_addmm = nt.addmm_epilogue(bias, a, b, epilogue=epi).numpy()
        unfused_addmm = fn(nt.addmm(bias, a, b)).numpy()
        np.testing.assert_array_equal(fused_addmm, unfused_addmm)

    for epi, fn in (("add", ew.add), ("mul", ew.mul)):
        np.testing.assert_array_equal(nt.mm_epilogue(a, b, epilogue=epi, other=res).numpy(),
                                      fn(nt.mm(a, b), res).numpy())
        np.testing.assert_array_equal(nt.addmm_epilogue(bias, a, b, epilogue=epi, other=res).numpy(),
                                      fn(nt.addmm(bias, a, b), res).numpy())

    ba = nt.tensor(rng.normal(size=(2, M, K)).astype(np.float16))
    bb = nt.tensor(rng.normal(size=(2, K, N)).astype(np.float16))
    bres = nt.tensor(rng.normal(size=(2, M, N)).astype(np.float16))
    for epi, fn in (("relu", ew.relu), ("tanh", ew.tanh_wrapper), ("sigmoid", ew.sigmoid_wrapper)):
        np.testing.assert_array_equal(nt.bmm_epilogue(ba, bb, epilogue=epi).numpy(),
                                      fn(nt.bmm(ba, bb)).numpy())
    for epi, fn in (("add", ew.add), ("mul", ew.mul)):
        np.testing.assert_array_equal(nt.bmm_epilogue(ba, bb, epilogue=epi, other=bres).numpy(),
                                      fn(nt.bmm(ba, bb), bres).numpy())


@pytest.mark.skipif(not _has_card(), reason="needs a card")
@pytest.mark.parametrize("M", [2, 16])
@pytest.mark.parametrize("dtype", ["float16", "bfloat16", "float32"])
def test_a_fused_activation_gives_the_bits_of_the_activation_alone(dtype, M):
    """Every activation a product fuses, on every product kernel, against the product then the activation, bit for bit:
    small and large arguments, both zeros, subnormals, infinities and a NaN."""
    from nbxtensor._impl.ops import elementwise_wrappers as ew

    edge = [0.0, -0.0, 1e-7, -1e-7, 6e-39, -6e-39, 3e-4, -3e-4, 0.624, 0.626, -0.624, -0.626, 9.9, 10.1, -9.9, -10.1,
            90.0, -90.0, 120.0, -120.0, np.inf, -np.inf, np.nan]
    values = np.concatenate([edge, np.linspace(-12.0, 12.0, 489)]).astype(np.float32)
    kind = getattr(nt.DType, dtype)
    a = nt.tensor(np.ones((M, 1), np.float32)).to(kind)           # each row of the product is `values`, exactly
    b = nt.tensor(values[None]).to(kind)
    bias = nt.tensor(np.zeros(values.size, np.float32)).to(kind)
    ba, bb = nt.tensor(np.ones((2, M, 1), np.float32)).to(kind), nt.tensor(np.stack([values[None]] * 2)).to(kind)
    products = (("mm", (a, b)), ("addmm", (bias, a, b)), ("bmm", (ba, bb)))
    activations = (("silu", {}, ew.silu), ("gelu", {"approximate": "none"}, lambda c: ew.gelu(c, approximate="none")),
                   ("gelu", {"approximate": "tanh"}, lambda c: ew.gelu(c, approximate="tanh")),
                   ("relu", {}, ew.relu), ("tanh", {}, ew.tanh_wrapper), ("sigmoid", {}, ew.sigmoid_wrapper))
    for name, operands in products:
        for epilogue, options, alone in activations:
            fused = getattr(nt, f"{name}_epilogue")(*operands, epilogue=epilogue, **options)
            apart = alone(getattr(nt, name)(*operands))
            assert fused.nbx_dtype == apart.nbx_dtype
            fused, apart = fused.to(nt.DType.float32).numpy(), apart.to(nt.DType.float32).numpy()
            number = ~np.isnan(apart)
            np.testing.assert_array_equal(number, ~np.isnan(fused), err_msg=f"{name} {epilogue} {options}")
            np.testing.assert_array_equal(fused[number].view(np.int32), apart[number].view(np.int32),
                                          err_msg=f"{name} {epilogue} {options}")


@pytest.mark.skipif(not _has_card(), reason="needs a card")
@pytest.mark.parametrize("dtype", ["float16", "float32"])
@pytest.mark.parametrize("epilogue, options", [("silu", {}), ("gelu", {"approximate": "none"}),
                                               ("gelu", {"approximate": "tanh"}), ("relu", {}), ("tanh", {}),
                                               ("sigmoid", {})])
def test_a_wide_product_runs_every_activation(dtype, epilogue, options):
    """64 terms and 256 rows: on a V100 the product's own matrix unit, whose Gluon kernel compiles the activation too."""
    import nbxtensor as nt
    import nbxtensor._impl.ops.elementwise_wrappers as ew
    alone = {"silu": ew.silu, "gelu": ew.gelu, "relu": ew.relu, "tanh": ew.tanh_wrapper, "sigmoid": ew.sigmoid_wrapper}
    kind = getattr(nt.DType, dtype)
    table = np.linspace(-12.0, 12.0, 256 * 64, dtype=np.float32).reshape(256, 64)
    table[0, :4] = [np.nan, 0.0, -0.0, 90.0]
    a, eye = nt.tensor(table).to(kind), nt.tensor(np.eye(64, dtype=np.float32)).to(kind)
    bias = nt.tensor(np.zeros_like(table)).to(kind)
    for name, operands in (("mm", (a, eye)), ("addmm", (bias, a, eye))):
        fused = getattr(nt, f"{name}_epilogue")(*operands, epilogue=epilogue, **options)
        apart = alone[epilogue](getattr(nt, name)(*operands), **options)
        fused, apart = fused.to(nt.DType.float32).numpy(), apart.to(nt.DType.float32).numpy()
        number = ~np.isnan(apart)
        assert number.sum() >= 255 * 64
        np.testing.assert_array_equal(number, ~np.isnan(fused), err_msg=name)
        np.testing.assert_array_equal(fused[number].view(np.int32), apart[number].view(np.int32), err_msg=name)


@pytest.mark.parametrize("dtype", ["*fp16", "*fp32"])
@pytest.mark.parametrize("code", [1, 2, 3, 4, 5, 6])
def test_a_gluon_kernel_compiles_every_activation(code, dtype):
    """Without a card: Triton forms the Gluon code of each activation, as the V100's product kernel asks for it."""
    from triton._C.libtriton import ir
    from triton.backends.compiler import GPUTarget
    from triton.compiler.compiler import make_backend
    from triton.experimental import gluon
    from triton.experimental.gluon import language as gl
    from triton.experimental.gluon._runtime import GluonASTSource
    from nbxtensor._impl.ops.matmul_epilogue import matmul_epilogue

    @gluon.jit
    def activate(X, CODE: gl.constexpr):
        layout: gl.constexpr = gl.BlockedLayout([1], [32], [4], [0])
        at = gl.arange(0, 128, layout=layout)
        gl.store(X + at, matmul_epilogue(gl.load(X + at), CODE))

    target = GPUTarget("cuda", 70, 32)
    backend, context = make_backend(target), ir.context()
    ir.load_dialects(context)
    backend.load_dialects(context)
    options = backend.parse_options({"num_warps": 4})
    source = GluonASTSource(activate, {"X": dtype, "CODE": "constexpr"}, {"CODE": code}, {})
    module = str(source.make_ir(target, options, backend.get_codegen_implementation(options),
                                backend.get_module_map(), context))
    assert "ttg.blocked" in module and "tt.store" in module


def test_screen_oracle_apply_epilogue_f64_covers_codes_0_to_6_and_refuses_unknown():
    from nbxtensor._impl.ops.screen_oracle import _apply_epilogue_f64

    x = np.array([-2.0, 0.0, 1.5], dtype=np.float64)
    np.testing.assert_allclose(_apply_epilogue_f64(x, 0), x)
    np.testing.assert_allclose(_apply_epilogue_f64(x, 1), x / (1.0 + np.exp(-x)))
    erf_v = np.vectorize(math.erf, otypes=[np.float64])
    np.testing.assert_allclose(_apply_epilogue_f64(x, 2), 0.5 * x * (1.0 + erf_v(0.707106781 * x)))
    np.testing.assert_allclose(
        _apply_epilogue_f64(x, 3),
        0.5 * x * (1.0 + np.tanh(0.7978845608 * x * (1.0 + 0.044715 * x * x))),
    )
    np.testing.assert_allclose(_apply_epilogue_f64(x, 4), np.maximum(x, 0.0))
    np.testing.assert_allclose(_apply_epilogue_f64(x, 5), np.tanh(x))
    np.testing.assert_allclose(_apply_epilogue_f64(x, 6), 1.0 / (1.0 + np.exp(-x)))

    with pytest.raises(ValueError, match="ZERO FALLBACK"):
        _apply_epilogue_f64(x, 7)


def test_col2im1d_recipe_supplies_every_non_constexpr_kernel_param(monkeypatch):
    from nbxtensor._impl.ops import conv_transpose2d as ct2
    from nbxtensor._impl.ops.conv_transpose2d import _col2im1d_recipe, col2im1d_kernel
    monkeypatch.setattr(ct2, "holds", lambda _a, _v: True)

    non_constexpr = {
        p.name for p in inspect.signature(col2im1d_kernel.fn).parameters.values()
        if p.annotation is inspect.Parameter.empty or "constexpr" not in str(p.annotation)
    }

    class _DummySpec:
        n = 16
        def attr(self, name):
            if name == "TAPS":
                return ("constexpr", 2)
            if name == "HAS_BIAS":
                return ("constexpr", True)
            return ("i32", "")
        def int(self, _name, near):
            return int(near)
        def carry(self, _name, val):
            return val
        def buf(self, _name, size):
            return size

    args, _grid = _col2im1d_recipe(_DummySpec())
    assert non_constexpr.issubset(set(args.keys()))
