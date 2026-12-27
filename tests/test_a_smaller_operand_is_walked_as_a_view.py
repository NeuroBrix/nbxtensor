"""What an element-wise launch and a sliced attention decide before any card: which operands are views, which rows a
slice takes."""
import numpy as np
import pytest

from nbxtensor import Tensor
from nbxtensor._impl.ops import attention_wrappers as A
from nbxtensor._impl.ops import wrappers as W
from nbxtensor.dtype import DType


def _host(shape, dtype=np.int64):
    return Tensor.from_numpy(np.arange(int(np.prod(shape))).reshape(shape).astype(dtype), device="cpu")


@pytest.fixture
def uploads(monkeypatch):
    monkeypatch.setattr(W, "set_device", lambda *a, **k: None)
    monkeypatch.setattr(W, "_nbx_upload_int64", lambda values, card: tuple(int(v) for v in values))
    monkeypatch.setattr(Tensor, "contiguous", lambda self: (_ for _ in ()).throw(AssertionError("copied")))


def test_operands_of_the_answer_s_shape_take_the_flat_kernel():
    a, b = _host((3, 4)), _host((3, 4))
    operands, walk = W._walk((a, b), (3, 4))
    assert walk is None and operands[0] is a and operands[1] is b


@pytest.mark.parametrize("shapes,strides", [(((1, 5), (4, 1)), [(0, 1), (1, 0)]),
                                            (((4, 5), (5,)), [(5, 1), (0, 1)]),
                                            (((4, 1), (4, 5)), [(1, 0), (5, 1)])])
def test_a_smaller_operand_is_a_view_at_its_strides(uploads, shapes, strides):
    operands, (shape, read, ndim) = W._walk([_host(s) for s in shapes], (4, 5))
    assert shape == (4, 5) and ndim == 2 and read == strides
    assert all(tuple(t.shape) == (4, 5) for t in operands)


def test_a_transposed_operand_of_the_answer_s_shape_is_walked_too(uploads):
    operands, (_, read, _) = W._walk((_host((5, 4)).transpose(0, 1), _host((4, 5))), (4, 5))
    assert read == [(1, 4), (5, 1)]


def _mask(shape, over=None):
    m = Tensor.from_numpy(np.ones(shape, dtype=bool), device="cpu")
    return m.expand(*over) if over else m


def _bound(monkeypatch, nbytes):
    monkeypatch.setattr(A, "_sdpa_math_scores_budget_bytes_for", lambda idx: nbytes)
    monkeypatch.setattr(A._ts, "sdpa_scores_bound", lambda budget, wide: budget)


def test_a_mask_is_cut_where_its_bias_passes_the_bound(monkeypatch):
    m = _mask((1, 1, 1000, 512), (2, 4, 1000, 512))         # its own entries, not the heads that share them
    _bound(monkeypatch, 1000 * 512 * 2)
    assert A._flash_bias_rows(m, DType.float16, 0) == 0
    assert A._flash_bias_rows(m, DType.float32, 0) == 128    # 250 rows are half the bound: one tile of 128
    _bound(monkeypatch, 1000 * 512 * 2 - 1)
    assert A._flash_bias_rows(m, DType.float16, 0) == 384    # 499 rows: three tiles
    _bound(monkeypatch, 1)
    assert A._flash_bias_rows(m, DType.float16, 0) == 128


def test_a_mask_without_a_row_per_query_is_converted_whole(monkeypatch):
    _bound(monkeypatch, 1)
    assert A._flash_bias_rows(_mask((1, 1, 1, 512), (2, 4, 1000, 512)), DType.float16, 0) == 0
    assert A._flash_bias_rows(_mask((2, 1, 1, 512)), DType.float16, 0) == 0
    assert not A._mask_has_rows(_mask((512,)))


def test_the_slices_cover_every_query_once_and_convert_their_rows_alone(monkeypatch):
    q = _host((1, 2, 300, 4), np.float16)
    marks = np.arange(4200).reshape(1, 2, 300, 7) % 11 == 0
    bias, out = Tensor.from_numpy(marks, device="cpu"), _host((1, 2, 300, 4), np.float16)
    converted = []
    monkeypatch.setattr(A, "_prepare_attn_mask", lambda part, dt: (converted.append((tuple(part.shape), dt)), part)[1])
    got = list(A._flash_slices(128, q, bias, out))
    assert [s[0] for s in got] == [128, 128, 44]
    assert converted == [((1, 2, n, 7), DType.float16) for n in (128, 128, 44)]
    for i, (n, q_n, bias_n, out_n) in enumerate(got):
        assert np.array_equal(bias_n.numpy(), marks[:, :, 128 * i:128 * i + n])
        assert np.array_equal(q_n.numpy(), q.numpy()[:, :, 128 * i:128 * i + n])
        assert np.array_equal(out_n.numpy(), out.numpy()[:, :, 128 * i:128 * i + n])
    (whole,) = A._flash_slices(0, q, bias, out)
    assert whole[0] == 300 and whole[1] is q and whole[2] is bias and whole[3] is out
