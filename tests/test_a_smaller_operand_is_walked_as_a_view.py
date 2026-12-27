"""What an element-wise launch and a sliced attention decide before any card: which operands are views, which rows a
slice takes."""
import inspect
import re

import numpy as np
import pytest

from nbxtensor import Tensor
from nbxtensor._impl.ops import attention_wrappers as A
from nbxtensor._impl.ops import binary_strided as B_ND
from nbxtensor._impl.ops import elementwise_wrappers as E
from nbxtensor._impl.ops import wrappers as W
from nbxtensor._impl.ops._cost import Spec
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


def test_a_rank_the_walk_does_not_take_is_copied(monkeypatch):
    shape = (2,) * (W._NBX_MAX_NDIM + 1)
    small = _host((2,) + (1,) * W._NBX_MAX_NDIM)
    operands, walk = W._walk((small, _host(shape)), shape)
    assert walk is None and all(tuple(t.shape) == shape and t.is_contiguous() for t in operands)
    assert np.array_equal(operands[0].numpy(), np.broadcast_to(small.numpy(), shape))


INTEGER = {"pow": E.pow_wrapper, "a number to a power": lambda a, b: E.pow_wrapper(3, b),
           "floor": E.floor_divide_wrapper, "trunc": lambda a, b: E.div(a, b, rounding_mode="trunc"),
           "left": E.bitwise_left_shift_wrapper, "right": E.bitwise_right_shift_wrapper}


@pytest.mark.parametrize("name", INTEGER)
@pytest.mark.parametrize("shapes", [((4, 5), (4, 5)), ((1, 5), (4, 1))], ids=["flat", "walked"])
def test_an_integer_call_launches_a_kernel_that_takes_its_arguments(monkeypatch, name, shapes):
    launched = []

    class Kernel:
        def __init__(self, real):
            self.takes = inspect.signature(real.fn)

        def __getitem__(self, grid):
            return lambda *a, **k: launched.append(self.takes.bind(*a, **k).arguments)

    for module in (W, E):
        monkeypatch.setattr(module, "set_device", lambda *a, **k: None)
    monkeypatch.setattr(W, "_nbx_upload_int64", lambda values, card: tuple(values))
    monkeypatch.setattr(E, "_1d_grid", lambda n: (1,))
    monkeypatch.setattr(E, "_ew_meta", lambda n: {"BLOCK_SIZE": 1024})
    for kernel in ("pow_whole_kernel", "int_div_kernel", "bitwise_left_shift_kernel", "bitwise_right_shift_kernel",
                   "elements_strided_nd_kernel"):
        monkeypatch.setattr(E, kernel, Kernel(getattr(E, kernel)))
    INTEGER[name](*(_host(s) for s in shapes))
    (call,) = launched
    if shapes[0] != shapes[1]:
        assert f'OP == "{call["OP"]}":' in inspect.getsource(B_ND.elements_strided_nd_kernel.fn)


def test_every_operation_a_launch_names_is_one_the_strided_kernel_has():
    named = set(re.findall(r'_launch_elements\(\w+, "(\w+)"', inspect.getsource(E)))
    has = set(re.findall(r'OP == "(\w+)"', inspect.getsource(B_ND.elements_strided_nd_kernel.fn)))
    assert len(named) > 10 and named <= has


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
    assert not A._mask_has_rows(_mask((1, 1, 1, 512), (2, 4, 1000, 512)))
    assert A._mask_has_rows(_mask((1000, 512)))


def test_a_slice_constant_over_the_keys_is_made_dense(monkeypatch):
    monkeypatch.setattr(A, "_prepare_attn_mask", lambda part, dt: part)
    marks = _mask((1, 2, 300, 1), (1, 2, 300, 7))
    got = [bias for _, _, bias in A._flash_slices(128, _host((1, 2, 300, 4), np.float16), marks)]
    assert [tuple(b.shape) for b in got] == [(1, 2, n, 7) for n in (128, 128, 44)]
    assert all(b.stride(-1) == 1 for b in got)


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


B, H, TQ, TK, D = 2, 4, 700, 900, 64
OUT, LSE, BIAS = B * H * TQ * D * 2, B * H * 768 * 4, TQ * TK * 2     # fp16; 700 rows are six tiles of 128


@pytest.fixture
def priced(monkeypatch):
    """`price(mask, bound=..., unit=..., detour=...)`: the peak `flash_attention_cost` declares for one attention."""
    from nbxtensor import tuning
    from nbxtensor.ops import launch_keys as LK

    monkeypatch.setattr(A._ts, "sdpa_scores_bound", lambda budget, wide: budget)

    def price(mask=None, bound=BIAS, unit=False, detour=0, route=("flash", 0), k=None, v=None, rows=TQ, **facts):
        monkeypatch.setattr(LK, "unit_flash", lambda *a: ("native", {}) if unit else None)
        monkeypatch.setattr(LK, "flash_headdim_detour", lambda d: d + detour if d == D else d)
        monkeypatch.setattr(LK, "sdpa_route", lambda *a, **kw: route)
        q = Spec.contiguous((B, H, rows, D), "float16")
        keys = Spec.contiguous((B, H, TK, D), "float16")
        return tuning.flash_attention_cost(q, k or keys, v or keys, bound, mask=mask, **facts)
    return price


def _shared(dtype):
    return Spec((B, H, TQ, TK), (0, 0, TK, 1), dtype)


def test_a_flash_attention_costs_its_output_and_its_log_sum_exp(priced):
    assert priced(unit=True).peak_bytes == OUT + LSE
    assert priced().peak_bytes == OUT + 2 * LSE                 # the scratch the matrix unit does without
    assert [b.nbytes for b in priced().outputs] == [OUT]
    assert priced(_shared("float16")).peak_bytes == OUT + 2 * LSE
    strided = Spec((B, H, TK, D), (H * 1000 * D, 1000 * D, D, 1), "float16")
    copy = B * H * TK * D * 2
    assert priced(k=strided).peak_bytes == OUT + 2 * LSE + copy
    assert priced(k=strided, v=strided).peak_bytes == OUT + 2 * LSE + 2 * copy


def test_a_boolean_mask_costs_the_bias_its_call_makes(priced):
    base = OUT + 2 * LSE
    assert priced(_shared("bool")).peak_bytes == base + BIAS    # its own entries, not the heads that share them
    assert priced(_shared("bool"), bound=BIAS - 1).peak_bytes == base + 2 * 256 * TK * 2
    assert priced(_shared("bool"), bound=1).peak_bytes == base + 2 * 128 * TK * 2
    whole = Spec.contiguous((B, H, TQ, TK), "bool")
    assert priced(whole, bound=1).peak_bytes == base + 2 * B * H * 128 * TK * 2
    padding = Spec((B, H, TQ, TK), (TK, 0, 0, 1), "bool")
    assert priced(padding, bound=1).peak_bytes == base + B * TK * 2


def test_the_last_slice_costs_its_own_rows(priced):
    mask = Spec((B, H, 200, TK), (0, 0, TK, 1), "bool")         # 128 rows, then 72
    of_200 = B * H * 200 * D * 2 + 2 * B * H * 256 * 4
    assert priced(mask, bound=1, rows=200).peak_bytes == of_200 + 200 * TK * 2


@pytest.mark.parametrize("shape,strides", [((TQ, TK), (TK, 1)), ((1, TQ, TK), (TQ * TK, TK, 1)),
                                           ((1, 1, TQ, TK), (TQ * TK, TQ * TK, TK, 1))])
def test_a_mask_is_priced_at_the_shape_it_was_given(priced, shape, strides):
    assert priced(Spec(shape, strides, "bool"), bound=1).peak_bytes == priced(_shared("bool"), bound=1).peak_bytes


def test_a_three_axis_mask_holds_an_entry_per_batch_not_per_head(priced):
    of_batches = Spec.contiguous((B, TQ, TK), "bool")
    assert priced(of_batches, bound=1).peak_bytes == OUT + 2 * LSE + 2 * B * 128 * TK * 2


def test_a_mask_constant_over_the_keys_is_made_dense(priced):
    base, dense = OUT + 2 * LSE, B * H * TK * 2
    by_query = lambda dt: Spec((B, H, TQ, TK), (0, 0, 1, 0), dt)
    assert priced(by_query("float16")).peak_bytes == base + TQ * dense
    assert priced(by_query("bool")).peak_bytes == base + TQ * 2 + TQ * dense
    assert priced(by_query("bool"), bound=TQ * 2 - 1).peak_bytes == base + 256 * 2 + 2 * 256 * dense


def test_a_padded_head_dim_pays_its_operands_and_its_route(priced):
    grown = lambda rows: B * H * rows * (D + 1) * 2
    pads = grown(TQ) + 2 * grown(TK)
    assert priced(detour=1).peak_bytes == pads + grown(TQ) + 2 * LSE
    assert [b.nbytes for b in priced(detour=1).outputs] == [OUT]
    q, k = (Spec.contiguous((B, H, t, D + 1), "float16") for t in (TQ, TK))
    facts = dict(native_bf16=False, force_accum=False)
    assert (priced(detour=1, route=("math", 0), **facts).peak_bytes
            == pads + A.math_attention_cost(q, k, k, **facts).peak_bytes)
    assert (priced(detour=1, route=("chunked", 128), **facts).peak_bytes
            == pads + A.chunked_math_attention_cost(q, k, k, 128, **facts).peak_bytes)


@pytest.mark.parametrize("dtype", ["int8", "int64", "uint8"])
def test_an_integer_mask_has_no_price(priced, dtype):
    with pytest.raises(ValueError, match="bool or floating-point"):
        priced(_shared(dtype))
