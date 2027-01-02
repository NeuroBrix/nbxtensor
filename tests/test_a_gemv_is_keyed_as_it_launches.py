"""The small-M GEMM runs its certified configuration (workstream 1): the key the SIMT GEMV (`mv_wrapper`, which
`mm` and `matmul` reach at M <= 4 and on a vector) and `addmv_wrapper` (which `addmm` reaches at M <= 4) form at the
launch (`triton/autotune_cache.key_of`, the launcher's own) IS the key `launch_keys` computes from shapes and dtypes -
the functions the derived census calls. On the device: every route, shape and dtype pair below.

Injection (seen red, then restored green, 2026-10-22): `mm_launches` keyed on the activation where the GEMV reads the
weight as its matrix -> red."""
from __future__ import annotations

import numpy as np
import pytest


pytestmark = pytest.mark.usefixtures("needs_device")

from nbxtensor.ops import launch_keys as LK
import nbxtensor as _nbx
from nbxtensor.tensor import Tensor
from nbxtensor.dtype.nbx_dtype import DType
from nbxtensor.ops.autotune_cache import key_of
from nbxtensor.dtype import policy as P
from nbxtensor._impl.ops._autotune_policy import NBX_FORCE_FP32_ACCUM

F32, F16, BF16 = DType.float32, DType.float16, DType.bfloat16


class _Launched(Exception):
    """The launch reached: its key is read, the sweep never runs (the key is what is judged here)."""


def _capture(monkeypatch, tuner):
    """Read the key `tuner`'s launch forms. Two or more rows ask `certified_config` for the GEMV's tile first and launch
    the rows kernel when the directory holds it, so the GEMV's own launch (the one judged here) is never reached for a
    key a card certified. The question is answered "none" so the launch reached is the GEMV's, whatever the machine holds."""
    from nbxtensor._impl.ops import linalg_wrappers
    monkeypatch.setattr(linalg_wrappers, "certified_config", lambda *args, **kwargs: None)
    seen = []

    def run(*args, **kwargs):
        seen.append(key_of(tuner, args, kwargs))
        raise _Launched
    monkeypatch.setattr(tuner, "run", run)
    return seen


def _t(shape, dt):
    x = Tensor.from_numpy(np.random.default_rng(0).standard_normal(shape).astype(np.float32), device=0)
    return x if dt == F32 else x.to(dt)


def _flags():
    return P.compute().native_bf16, NBX_FORCE_FP32_ACCUM


@pytest.mark.parametrize("M,K,N", [(1, 2048, 32000), (3, 4096, 512), (4, 130, 100), (1, 896, 151936)])
@pytest.mark.parametrize("a_dt,b_dt", [(F32, F16), (F16, F16), (F32, F32), (BF16, BF16)])
def test_the_small_m_mm_launch_is_its_key(monkeypatch, M, K, N, a_dt, b_dt):
    from nbxtensor._impl.ops.gemv_vec import gemv_vec_kernel as K_
    seen = _capture(monkeypatch, K_)
    a, b = _t((M, K), a_dt), _t((K, N), b_dt)
    with pytest.raises(_Launched):
        _nbx.mm(a, b)
    nb, fa = _flags()
    want = LK.mm_launches(M, K, N, a_dt, b_dt, nb, fa)
    assert seen == [want[0][1]] and want[0][0] == LK.GEMV_VEC, (seen, want)


@pytest.mark.parametrize("N,K", [(32000, 2048), (100, 130)])
@pytest.mark.parametrize("m_dt,v_dt", [(F16, F32), (F32, F32), (BF16, BF16)])
def test_the_vector_matmul_launch_is_its_key(monkeypatch, N, K, m_dt, v_dt):
    from nbxtensor._impl.ops.gemv_vec import gemv_vec_kernel as K_
    seen = _capture(monkeypatch, K_)
    mat, vec = _t((N, K), m_dt), _t((K,), v_dt)
    with pytest.raises(_Launched):
        _nbx.matmul(mat, vec)
    nb, fa = _flags()
    want = LK.matmul_launches((N, K), (K,), m_dt, v_dt, nb, fa)
    assert seen == [want[0][1]], (seen, want)


@pytest.mark.parametrize("M,K,N", [(1, 2048, 2560), (2, 1024, 100)])
@pytest.mark.parametrize("a_dt,b_dt,bias_dt", [(F32, F16, F16), (F16, F16, F16), (F32, F32, F32), (BF16, BF16, BF16)])
def test_the_small_m_addmm_launch_is_its_key(monkeypatch, M, K, N, a_dt, b_dt, bias_dt):
    from nbxtensor._impl.ops.addmv_op import addmv_kernel as K_
    seen = _capture(monkeypatch, K_)
    a, b, bias = _t((M, K), a_dt), _t((K, N), b_dt), _t((N,), bias_dt)
    with pytest.raises(_Launched):
        _nbx.addmm(bias, a, b)
    nb, fa = _flags()
    want = LK.addmm_launches(M, K, N, a_dt, b_dt, bias_dt, nb, fa)
    assert seen == [want[0][1]] and want[0][0] == LK.ADDMV, (seen, want)


@pytest.mark.parametrize("M,K,N", [(3, 4096, 512), (1, 2048, 32000)])
def test_under_the_fp16_contract_the_small_m_launch_and_its_key_store_fp16(monkeypatch, M, K, N):
    """The derived census's key function takes the caller's store width (`contract_half`), as the launch does
    through the same argument: with it an fp16 GEMM stores fp16 on hardware without native bf16 (the aligned Triton
    branch, 2026-10-26). Seen red on e5aa3894: the census keyed fp32 stores while the runtime launched fp16 ones -
    17 gate cells refused their keys (KeyNotCertified)."""
    from nbxtensor._impl.ops.gemv_vec import gemv_vec_kernel as K_
    seen = _capture(monkeypatch, K_)
    a, b = _t((M, K), F16), _t((K, N), F16)
    with pytest.raises(_Launched):
        _nbx.mm(a, b, contract_half=True)
    nb, fa = _flags()
    want = LK.mm_launches(M, K, N, F16, F16, nb, fa, contract_half=True)
    assert seen == [want[0][1]] and want[0][0] == LK.GEMV_VEC, (seen, want)
    if not nb:
        # a decode row (M <= 4) keeps the fp32 store under the contract (decode-loop drift, gate tha3, 2026-10-26)
        assert want[0][1][-1] == LK.tag(F32), want
        assert LK.matmul_out_dtype(F16, 64, False, nb, False, True) == F16      # a prefill row stores fp16 under it


@pytest.mark.parametrize("K,N", [(2048, 320), (130, 100)])
@pytest.mark.parametrize("v_dt,m_dt", [(F32, F16), (F32, F32), (BF16, BF16)])
def test_a_matmul_by_a_vector_on_the_left_is_keyed_as_one_row(monkeypatch, K, N, v_dt, m_dt):
    from nbxtensor._impl.ops.gemv_vec import gemv_vec_kernel as K_
    seen = _capture(monkeypatch, K_)
    vec, mat = _t((K,), v_dt), _t((K, N), m_dt)
    with pytest.raises(_Launched):
        _nbx.matmul(vec, mat)
    want = LK.matmul_launches((K,), (K, N), v_dt, m_dt, *_flags())
    assert seen == [want[0][1]] and want[0][0] == LK.GEMV_VEC, (seen, want)


@pytest.mark.parametrize("a_shape,b_shape", [((3, 70, 130), (130,)), ((130,), (3, 130, 70)), ((2, 3, 40, 64), (64,)),
                                             ((64,), (2, 3, 64, 40))])
@pytest.mark.parametrize("dt", [F32, F16])
def test_a_matmul_of_a_vector_and_a_stack_is_keyed_as_the_matrix_it_stands_for(monkeypatch, a_shape, b_shape, dt):
    from nbxtensor._impl.ops.baddbmm_op import baddbmm_kernel as K_
    seen = _capture(monkeypatch, K_)
    a, b = _t(a_shape, dt), _t(b_shape, dt)
    want = LK.matmul_launches(a_shape, b_shape, dt, dt, *_flags())
    if LK.matrix_unit_takes(dt, dt, a_shape[-2] if len(a_shape) > 1 else 1):
        # a card's matrix unit takes the stack (70 rows on a V100): no key, and no launch of the keyed kernel
        got = _nbx.matmul(a, b).numpy().astype(np.float64)
        exact = np.matmul(a.numpy().astype(np.float64), b.numpy().astype(np.float64))
        assert want == [] and seen == [] and got.shape == exact.shape
        assert np.abs(got - exact).max() <= 1e-3 * np.abs(exact).max()
        return
    with pytest.raises(_Launched):
        _nbx.matmul(a, b)
    assert seen == [want[0][1]], (seen, want)


def test_the_matmul_of_two_vectors_asks_no_certified_tile(monkeypatch):
    from nbxtensor._impl.ops import baddbmm_op, gemv_vec
    seen = [_capture(monkeypatch, k) for k in (gemv_vec.gemv_vec_kernel, baddbmm_op.baddbmm_kernel)]
    a, b = _t((5000,), F32), _t((5000,), F32)
    got = float(_nbx.matmul(a, b).numpy())
    want = float(np.dot(a.numpy().astype(np.float64), b.numpy().astype(np.float64)))
    assert abs(got - want) <= 1e-3 and seen == [[], []]
    assert LK.matmul_launches((5000,), (5000,), F32, F32, *_flags()) == []
