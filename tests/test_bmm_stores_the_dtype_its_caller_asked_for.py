"""`bmm` decides the dtype it stores from the operands its CALLER gave, never from the copies it widened for its own
launch.

On hardware without native bf16 `bmm_dtypes` widens an fp16 activation to fp32 in memory (bmm has no PROMOTE_A). The
store was then decided from that widened copy, so under the fp16 precision contract a batched product the compiled
branch stores fp16 came out fp32 on the Triton branch. The widening is how the kernel computes; what it stores is the
caller's product: fp16 under the contract above the decode rows, as `mm` and `addmm` (which widen inside the kernel)
already do. The census key (`bmm_launches`) and the wrapper ask the same function, `bmm_out`.

What it would do if the claim were wrong: under no native bf16 and the contract, a (B, 5, K) fp16 product is stored
fp32 - red, both on the rule and on the wrapper's real output."""
import dataclasses

import numpy as np
import pytest

from nbxtensor.dtype import policy as P
from nbxtensor.ops import launch_keys as LK
from nbxtensor.ops.launch_keys import F16, F32

BF16 = LK.DType.bfloat16


@pytest.mark.parametrize("M, native, contract, a, b, want", [
    (64, False, True, F16, F16, F16),    # the bug: widened for the launch, stored as the caller's half
    (5, False, True, F16, F16, F16),
    (4, False, True, F16, F16, F32),     # a decode row keeps its fp32 store
    (64, False, False, F16, F16, F32),   # no contract on this hardware: fp32
    (64, True, True, F16, F16, F16),     # native bf16: never widened, unchanged
    (64, False, True, F32, F16, F32),    # an fp32 activation over an fp16 weight: the caller's product is fp32
    (64, True, False, BF16, BF16, BF16),
])
def test_the_rule_reads_the_caller_dtypes(M, native, contract, a, b, want):
    if LK.matrix_unit_takes(a, b, M):
        pytest.skip("the matrix unit takes this product here: its own branch, never widened")
    assert LK.bmm_out(M, a, b, native, contract_half=contract) == want


def test_the_census_key_stores_what_the_wrapper_stores():
    M, K, N = 5, 32, 48
    if LK.matrix_unit_takes(F16, F16, M):
        pytest.skip("the matrix unit takes this product here")
    (launch,) = LK.bmm_launches(M, K, N, F16, F16, False, contract_half=True)
    assert launch[1][8] == LK.key_dtype_name(LK.bmm_out(M, F16, F16, False, contract_half=True)) == LK.key_dtype_name(F16)


@pytest.fixture
def no_native_bf16_under_the_contract():
    before = P.compute()
    P.set_compute(native_bf16=False)
    yield
    P.set_compute(**{f.name: getattr(before, f.name) for f in dataclasses.fields(before)})


def test_the_wrapper_stores_the_caller_half(no_native_bf16_under_the_contract):
    from nbxtensor._impl.ops import linalg_wrappers as W
    from nbxtensor.tensor import Tensor
    B, M, K, N = 2, 5, 32, 48
    if LK.matrix_unit_takes(F16, F16, M):
        pytest.skip("the matrix unit takes this product here")
    rng = np.random.default_rng(1963)
    a_np = rng.standard_normal((B, M, K)).astype(np.float16)
    b_np = rng.standard_normal((B, K, N)).astype(np.float16)
    a, b = (Tensor.from_numpy(x).to(device="cuda:0") for x in (a_np, b_np))
    c = W.bmm(a, b, contract_half=True)
    assert c.nbx_dtype == F16, c.nbx_dtype
    ref = np.matmul(a_np.astype(np.float64), b_np.astype(np.float64))
    np.testing.assert_allclose(c.numpy().astype(np.float64), ref, rtol=2e-3, atol=2e-2)


def test_the_matrix_unit_stores_the_caller_product_as_the_batched_kernel_does(no_native_bf16_under_the_contract,
                                                                             monkeypatch):
    """On the matrix unit the store is the same `bmm_out` as off it: an fp16 activation over an fp32 operand stores
    the widest, fp32, never the first operand's half (the unit took the product; the batched kernel would store fp32)."""
    from nbxtensor._impl.ops import linalg_wrappers as W
    from nbxtensor.tensor import Tensor
    stored = []
    monkeypatch.setattr(W, "_gemm_unit_tile", lambda a, b, m, n: (64, 64, 32))
    monkeypatch.setattr(W, "_gemm_m8n8k4", lambda a, b, bias, c, *rest: stored.append(c.nbx_dtype))
    a = Tensor.from_numpy(np.zeros((2, 64, 32), np.float16))
    b = Tensor.from_numpy(np.zeros((2, 32, 48), np.float32))
    W.bmm(a, b, contract_half=True)
    assert stored == [LK.bmm_out(64, F16, F32, False, contract_half=True)] == [F32]
