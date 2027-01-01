"""A product with no output row, no output column or no term to sum launches no kernel: its wrapper returns the empty
output, the zeros or the weighted bias by itself (a kernel would be handed an operand that holds nothing, at no address),
and the key formers (`launch_keys.*_launches`, the census's own functions) form no key for it (review 1249, verdict
transfer/verdicts/1249_qa.txt: `bmm_launches(0, 512, 1, fp32, fp16, False)` formed an M-bucket-0 baddbmm key and
`linalg_wrappers.bmm` reached the autotuner with it, a run-time sweep).

Red without the rule: the formers return a key for an extent of 0; the wrappers call the kernel."""
import numpy as np
import pytest

from nbxtensor.dtype.nbx_dtype import DType
from nbxtensor.ops import launch_keys as LK

F32, F16 = DType.float32, DType.float16


@pytest.mark.parametrize("M,K,N", [(0, 512, 1), (0, 512, 512), (7, 512, 0), (0, 512, 0), (1, 0, 5), (3, 0, 5), (33, 0, 5),
                                    (0, 0, 0)])
def test_no_former_keys_an_empty_product(M, K, N):
    assert LK.bmm_launches(M, K, N, F32, F16, False) == []
    assert LK.baddbmm_launches(M, K, N, F32, F32, F32) == []
    assert LK.mm_launches(M, K, N, F32, F32, False) == []
    assert LK.addmm_launches(M, K, N, F32, F32, F32, False) == []


@pytest.mark.parametrize("N,K", [(0, 5), (5, 0), (0, 0)])
def test_no_former_keys_an_empty_product_by_a_vector(N, K):
    assert LK.mv_launches(N, K, F32, F32, False) == [] != LK.mv_launches(5, 5, F32, F32, False)
    assert LK.addmv_launches(N, K, F32, F32, F32, False) == [] != LK.addmv_launches(5, 5, F32, F32, F32, False)


def test_the_key_qa_found_is_formed_by_no_call_and_a_real_row_keeps_its_key():
    assert LK.bmm_launches(0, 512, 1, F32, F16, False) == []
    assert LK.bmm_launches(1, 512, 1, F32, F16, False) != []          # a real row: its key, as before


def _no_launch(monkeypatch):
    from nbxtensor._impl.ops import linalg_wrappers as W

    class _Refuse:
        def __getitem__(self, grid):
            raise AssertionError("an empty product reached the kernel")

        def __getattr__(self, name):                       # its tile is asked before its launch
            raise AssertionError("an empty product reached the kernel")
    for kernel in ("baddbmm_kernel", "matmul_kernel", "addmm_kernel", "addmv_kernel", "dot_kernel_small",
                   "dot_kernel_partial", "dot_kernel_reduce"):
        monkeypatch.setattr(W, kernel, _Refuse())
    for kernel in ("gemv_vec_kernel", "gemv_rows_kernel"):
        monkeypatch.setattr(W._gemv_vec, kernel, _Refuse())
    monkeypatch.setattr(W, "_gemm_m8n8k4", lambda *_a, **_k: _Refuse()[0])
    return W


def test_an_empty_bmm_and_baddbmm_return_their_empty_output_without_a_launch(monkeypatch):
    from nbxtensor.tensor import Tensor
    W = _no_launch(monkeypatch)
    a = Tensor.from_numpy(np.zeros((2, 0, 512), dtype=np.float32))
    b = Tensor.from_numpy(np.ones((2, 512, 1), dtype=np.float32))
    c = W.bmm(a, b)
    assert tuple(c.shape) == (2, 0, 1)
    bias = Tensor.from_numpy(np.ones((2, 0, 1), dtype=np.float32))
    assert tuple(W.baddbmm_wrapper(bias, a, b).shape) == (2, 0, 1)
    b0 = Tensor.from_numpy(np.ones((2, 512, 0), dtype=np.float32))
    a1 = Tensor.from_numpy(np.ones((2, 6, 512), dtype=np.float32))
    assert tuple(W.bmm(a1, b0).shape) == (2, 6, 0)


@pytest.mark.usefixtures("needs_device")
@pytest.mark.parametrize("rows", [1, 3, 8, 33])
@pytest.mark.parametrize("held", [np.float16, np.float32])
def test_on_a_device_a_product_of_no_term_launches_no_product_kernel(monkeypatch, held, rows):
    from nbxtensor.tensor import Tensor
    W = _no_launch(monkeypatch)
    left, right, column, lay, bias, over = (Tensor.from_numpy(np.ones(shape, held)).to_device(0) for shape in (
        (2, rows, 0), (2, 0, 5), (0,), (5, 0), (rows, 5), (rows,)))
    with pytest.raises(AssertionError, match="reached the kernel"):      # the refusal is live
        W.mm(bias, bias.t())
    for zero in (W.mm(left[0], right[0]), W.mm(left[0], lay.t()), W.bmm(left, right), W.mv_wrapper(left[0], column),
                 W.dot_wrapper(column, column)):
        assert not zero.numpy().any()
    out = Tensor.from_numpy(np.ones((rows, 5), np.float32)).to_device(0)
    if 1 < rows <= 8:                                      # the rows one launch of this wrapper carries
        W.gemv_rows_wrapper(lay.to(DType.float32), left[0].to(DType.float32), out)
        assert not out.numpy().any()
    for kept in (W.addmm(bias, left[0], right[0]), W.baddbmm_wrapper(bias, left, right),
                 W.addmv_wrapper(over, left[0], column)):
        assert (kept.numpy() == 1).all()
