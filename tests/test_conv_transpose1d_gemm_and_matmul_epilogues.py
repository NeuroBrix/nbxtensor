"""Tests for Tensor-Core conv_transpose1d (dilation/output_padding/groups) and matmul epilogue completeness."""

import inspect
import math
import numpy as np
import pytest

import nbxtensor as nt
import nbxtensor.functional as F
from nbxtensor.dtype.nbx_dtype import DType
from nbxtensor.ops import launch_keys as LK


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


def _col2im1d_gemm_emulation_fp64(x, weight, bias, stride, padding, output_padding, groups, dilation):
    N, C_in, L_in = x.shape
    _, C_out_per_g, K = weight.shape
    C_out = C_out_per_g * groups
    C_in_per_g = C_in // groups
    L_out = (L_in - 1) * stride - 2 * padding + dilation * (K - 1) + output_padding + 1
    out = np.zeros((N, C_out, L_out), dtype=np.float64)

    g = math.gcd(stride, dilation)
    s_prime = stride // g
    d_prime = dilation // g
    inv_d = 0 if s_prime == 1 else pow(d_prime, -1, s_prime)
    taps = -(-K // s_prime)

    for grp in range(groups):
        ci0 = grp * C_in_per_g
        co0 = grp * C_out_per_g
        w_g = weight[ci0:ci0 + C_in_per_g].reshape(C_in_per_g, C_out_per_g * K)
        for n in range(N):
            y = x[n, ci0:ci0 + C_in_per_g].T @ w_g  # [L_in, C_out_per_g * K]
            for c in range(C_out_per_g):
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
                    out[n, co0 + c, o] = acc
    if bias is not None:
        out += bias[None, :, None]
    return out


@pytest.mark.parametrize(
    "N,C_in,L_in,C_out_per_g,K,stride,padding,output_padding,groups,dilation,use_bias",
    [
        (2, 4, 7, 3, 5, 1, 0, 0, 1, 1, False),
        (2, 4, 7, 3, 5, 2, 1, 1, 1, 1, True),
        (2, 6, 8, 4, 5, 2, 1, 0, 1, 3, True),    # gcd(2, 3) == 1
        (2, 6, 8, 4, 6, 3, 2, 1, 1, 2, False),   # gcd(3, 2) == 1
        (2, 6, 8, 4, 5, 2, 1, 1, 1, 2, True),    # gcd(2, 2) == 2 > 1
        (1, 4, 6, 3, 4, 6, 2, 3, 1, 4, False),   # gcd(6, 4) == 2 > 1
        (2, 6, 9, 2, 5, 3, 1, 2, 3, 2, True),    # groups=3, dilation=2, output_padding=2
        (2, 8, 5, 3, 4, 4, 0, 1, 4, 2, True),    # groups=4, gcd(4, 2) == 2
    ],
)
def test_conv_transpose1d_gemm_matches_float64_oracle(
    N, C_in, L_in, C_out_per_g, K, stride, padding, output_padding, groups, dilation, use_bias
):
    rng = np.random.default_rng(42)
    x = rng.normal(size=(N, C_in, L_in))
    w = rng.normal(size=(C_in, C_out_per_g, K))
    b = rng.normal(size=(C_out_per_g * groups,)) if use_bias else None

    expected = _conv_transpose1d_oracle_fp64(x, w, b, stride, padding, output_padding, groups, dilation)
    got = _col2im1d_gemm_emulation_fp64(x, w, b, stride, padding, output_padding, groups, dilation)
    assert got.shape == expected.shape
    np.testing.assert_allclose(got, expected, atol=1e-12, rtol=1e-12)


def test_conv_transpose1d_launch_keys_cover_groups_dilation_output_padding():
    keys = LK.conv_launches(
        (2, 12, 64), (12, 4, 7),
        2, 1, 3, True, 3,
        DType.float16, DType.float16, None, 1 << 30,
        native_bf16=True, output_padding=1,
    )
    expected = LK.mm_launches(64, 4, 4 * 7, DType.float16, DType.float16, True)
    assert keys == expected
    assert len(keys) > 0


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


def test_matmul_epilogue_codes_and_validation():
    from nbxtensor._impl.ops.linalg_wrappers import _MATMUL_EPILOGUE_CODES, _resolve_epilogue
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

    with pytest.raises(ValueError, match="requires"):
        _resolve_epilogue("add", "none", None)
    with pytest.raises(ValueError, match="does not accept"):
        _resolve_epilogue("silu", "none", object())
    with pytest.raises(ValueError, match="Unsupported"):
        _resolve_epilogue("unknown_op", "none", None)

    with pytest.raises(NotImplementedError):
        nt.mm_epilogue(None, None, out=object())
    with pytest.raises(NotImplementedError):
        nt.addmm_epilogue(None, None, None, out=object())
    with pytest.raises(NotImplementedError):
        nt.bmm_epilogue(None, None, out=object())
