"""An operation given a boolean answers in the dtype ATen gives, with ATen's values: a mask stays a mask.

Before: a result allocated with its operand's `dtype`, the Triton type a kernel stores through, was born uint8 when the
operand was a boolean (its byte is a uint8), and an attention refused the mask such a chain carried. A cast to a boolean
stored the number into the byte: 0.5 and 256 became false."""
import numpy as np
import pytest

pytest.importorskip("triton")

import nbxtensor as nt  # noqa: E402
from nbxtensor import DType  # noqa: E402
from nbxtensor._impl.ops import elementwise_wrappers as EW, index_wrappers as IX  # noqa: E402
from nbxtensor._impl.ops import norm_wrappers as NO, reduction_wrappers as RE, shape_wrappers as SH  # noqa: E402
from nbxtensor.nn import functional as NF  # noqa: E402

card = pytest.mark.usefixtures("needs_device")
OPERANDS = ("bool", "uint8", "int32", "int64", "float16", "float32")


def _values(dtype, shape, seed=4034):
    rng = np.random.default_rng(seed)
    if dtype == "bool":
        return rng.integers(0, 2, shape).astype(bool)
    return rng.integers(0, 7, shape).astype(dtype)


#: each operation as our library and as torch write it: `F(module, x, i)`, `x` [4, 6] and `i` whole numbers of its shape in [0, 4)
def _ops():
    import torch
    import torch.nn.functional as F
    row = [2, 0, 3, 3]

    def ours_i(v):
        return nt.tensor(np.array(v, dtype=np.int64))

    def pic(x):
        return x.reshape(1, 4, 2, 3)

    return {
        "copy": (lambda x, i: x.clone(), lambda x, i: x.clone()),
        "transposed copy": (lambda x, i: x.transpose(0, 1).contiguous(), lambda x, i: x.t().contiguous()),
        "expand": (lambda x, i: x.unsqueeze(1).expand((4, 3, 6)).contiguous(), lambda x, i: x[:, None].expand(4, 3, 6).contiguous()),
        "index_select": (lambda x, i: nt.index_select(x, 0, ours_i(row)), lambda x, i: x.index_select(0, torch.tensor(row))),
        "index_select 1": (lambda x, i: nt.index_select(x, 1, ours_i(row)), lambda x, i: x.index_select(1, torch.tensor(row))),
        "gather": (lambda x, i: nt.gather(x, 1, i), lambda x, i: x.gather(1, i)),
        "scatter": (lambda x, i: IX.scatter_wrapper(x, 0, i, nt.ones_like(x)), lambda x, i: x.scatter(0, i, torch.ones_like(x))),
        "scatter number": (lambda x, i: IX.scatter_wrapper(x, 0, i, 1), lambda x, i: x.scatter(0, i, 1)),
        "scatter_add": (lambda x, i: IX.scatter_add_wrapper(x, 0, i, x), lambda x, i: x.scatter_add(0, i, x)),
        "index_add": (lambda x, i: IX.index_add_wrapper(x, 0, ours_i(row), x), lambda x, i: x.index_add(0, torch.tensor(row), x)),
        "index_put accumulate": (lambda x, i: IX.index_put_wrapper(x, [ours_i([1, 1])], x[:2], True),
                                 lambda x, i: x.index_put((torch.tensor([1, 1]),), x[:2], accumulate=True)),
        "sum scatter": (lambda x, i: RE.scatter_reduce_wrapper(x, 0, i, x, "sum"), lambda x, i: x.scatter_reduce(0, i, x, "sum")),
        "amin scatter alone": (lambda x, i: RE.scatter_reduce_wrapper(x, 0, i, x, "amin", False),
                               lambda x, i: x.scatter_reduce(0, i, x, "amin", include_self=False)),
        "add": (lambda x, i: nt.add(x, x), lambda x, i: x + x),
        "add without": (lambda x, i: nt.add(nt.zeros_like(x), x, alpha=0), lambda x, i: torch.zeros_like(x).add(x, alpha=0)),
        "sort": (lambda x, i: EW.sort_wrapper(x, 1)[0], lambda x, i: x.sort(1)[0]),
        "index_put": (lambda x, i: IX.index_put_wrapper(x, [ours_i([1, 3])], x[:2]), lambda x, i: x.index_put((torch.tensor([1, 3]),), x[:2])),
        "masked_fill": (lambda x, i: IX.masked_fill(x, nt.gt(i, 1), 1), lambda x, i: x.masked_fill(i > 1, 1)),
        "masked_scatter": (lambda x, i: IX.masked_scatter_wrapper(x, nt.gt(i, 1), x), lambda x, i: x.masked_scatter(i > 1, x)),
        "where": (lambda x, i: nt.where(nt.gt(i, 1), x, nt.zeros_like(x)), lambda x, i: torch.where(i > 1, x, torch.zeros_like(x))),
        "cat": (lambda x, i: nt.cat([x, x], 1), lambda x, i: torch.cat([x, x], 1)),
        "stack": (lambda x, i: nt.stack([x, x], 0), lambda x, i: torch.stack([x, x], 0)),
        "triu": (lambda x, i: nt.triu(x, 1), lambda x, i: x.triu(1)),
        "tril": (lambda x, i: nt.tril(x), lambda x, i: x.tril()),
        "roll": (lambda x, i: SH.roll_wrapper(x, 2, 1), lambda x, i: x.roll(2, 1)),
        "flip": (lambda x, i: SH.flip_wrapper(x, [1]), lambda x, i: x.flip([1])),
        "pad": (lambda x, i: nt.pad(x, (1, 2), value=1), lambda x, i: F.pad(x, (1, 2), value=1)),
        "repeat_interleave": (lambda x, i: SH.repeat_interleave_wrapper(x, 3, 1), lambda x, i: x.repeat_interleave(3, 1)),
        "repeat_interleave tensor": (lambda x, i: SH.repeat_interleave_wrapper(x, ours_i([1, 0, 2, 3]), 0),
                                     lambda x, i: x.repeat_interleave(torch.tensor([1, 0, 2, 3]), 0)),
        "pixel_shuffle": (lambda x, i: SH.pixel_shuffle_wrapper(pic(x), 2), lambda x, i: F.pixel_shuffle(pic(x), 2)),
        "sum": (lambda x, i: nt.sum(x, 1), lambda x, i: x.sum(1)),
        "sum all": (lambda x, i: nt.sum(x), lambda x, i: x.sum()),
        "prod": (lambda x, i: nt.prod(x, 1), lambda x, i: x.prod(1)),
        "cumsum": (lambda x, i: nt.cumsum(x, 1), lambda x, i: x.cumsum(1)),
        "amax": (lambda x, i: RE.amax_wrapper(x, 1), lambda x, i: x.amax(1)),
        "max all": (lambda x, i: EW.max_wrapper(x), lambda x, i: x.max()),
        "max": (lambda x, i: EW.max_wrapper(x, 1)[0], lambda x, i: x.max(1)[0]),
        "min all": (lambda x, i: EW.min_wrapper(x), lambda x, i: x.min()),
        "min": (lambda x, i: EW.min_wrapper(x, 1)[0], lambda x, i: x.min(1)[0]),
        "argmax": (lambda x, i: RE.argmax_wrapper(x, 1) * 0, lambda x, i: x.to(torch.uint8).argmax(1) * 0),
        "all": (lambda x, i: RE.all_wrapper(x, 1), lambda x, i: x.all(1)),
        "any": (lambda x, i: RE.any_wrapper(x, 1), lambda x, i: x.any(1)),
        "topk": (lambda x, i: nt.topk(x, 3, 1)[0], lambda x, i: x.topk(3, 1)[0]),
        "trace": (lambda x, i: nt.trace(x), lambda x, i: x.trace()),
        "amax scatter": (lambda x, i: RE.scatter_reduce_wrapper(x, 0, i, x, "amax"), lambda x, i: x.scatter_reduce(0, i, x, "amax")),
        "addr": (lambda x, i: EW.addr_wrapper(x, x[:, 0], x[0]), lambda x, i: x.addr(x[:, 0], x[0])),
        "to bool": (lambda x, i: x.to(DType.bool_), lambda x, i: x.bool()),
    }


NAMES = ("copy", "transposed copy", "expand", "index_select", "index_select 1", "gather", "scatter", "scatter number",
         "scatter_add", "index_add", "index_put",
         "index_put accumulate", "sum scatter", "amin scatter alone", "add", "add without", "sort",
         "masked_fill", "masked_scatter", "where", "cat", "stack", "triu", "tril",
         "roll", "flip", "pad", "repeat_interleave", "repeat_interleave tensor", "pixel_shuffle", "sum", "sum all", "prod",
         "cumsum", "amax", "max all", "max", "min all", "min", "argmax", "all", "any", "topk", "trace", "amax scatter", "addr",
         "to bool")


@card
@pytest.mark.parametrize("dtype", OPERANDS)
@pytest.mark.parametrize("name", NAMES)
def test_an_operation_answers_in_aten_s_dtype(name, dtype):
    torch = pytest.importorskip("torch")
    if dtype == "float16" and name in ("amax scatter", "amin scatter alone"):
        pytest.skip("a card has no atomic maximum on a float16: the compiler refuses the launch by name")
    ours, theirs = _ops()[name]
    x, i = _values(dtype, (4, 6)), np.random.default_rng(1).integers(0, 4, (4, 6))
    try:
        want = theirs(torch.from_numpy(x.copy()), torch.from_numpy(i))
    except (RuntimeError, NotImplementedError) as refused:
        pytest.skip(f"ATen gives no answer: {str(refused)[:80]}")
    got = ours(nt.tensor(x), nt.tensor(i))
    assert (got.nbx_dtype.name.rstrip("_"), tuple(got.shape)) == (str(want.dtype)[6:], tuple(want.shape))
    raw = got.contiguous()
    if raw.nbx_dtype == DType.bool_:            # a boolean's byte is 0 or 1
        raw = raw.to(DType.uint8)
        want = want.to(torch.uint8)
    assert np.array_equal(raw.numpy(), want.numpy())


@card
@pytest.mark.parametrize("op", ["mean", "std", "var", "vector_norm"])
def test_a_fraction_of_booleans_is_refused_by_name(op):
    x = nt.tensor(_values("bool", (4, 6)))
    with pytest.raises(TypeError, match=f"{op}: the tensor holds bool"):
        getattr(NO if op == "vector_norm" else RE, f"{op}_wrapper")(x, dim=1)
    assert RE.mean_wrapper(x.to(DType.float32), 1).nbx_dtype == DType.float32


@card
@pytest.mark.parametrize("dtype, values", [("int32", [0, 256, 5, -1]), ("uint8", [0, 5, 1, 0]),
                                           ("float32", [0.0, 0.5, float("nan"), -0.0]), ("float16", [0.0, 0.25, 2.0, -1.0])])
@pytest.mark.parametrize("write", ["to", "to strided", "copy_", "copy_ strided", "setitem"])
def test_a_number_that_becomes_a_boolean_says_whether_it_is_not_zero(write, dtype, values):
    x = np.array([values, values[::-1]], dtype=dtype)
    t = nt.tensor(x)
    if write == "to":
        got = t.to(DType.bool_)
    elif write == "to strided":
        got, x = t.transpose(0, 1).to(DType.bool_), x.T
    elif write == "setitem":
        got = nt.zeros((2, 4), dtype=DType.bool_, device=t.device)
        got[:, 0:4] = t
    elif write == "copy_":
        got = nt.zeros((2, 4), dtype=DType.bool_, device=t.device).copy_(t)
    else:
        whole = nt.zeros((4, 2), dtype=DType.bool_, device=t.device)
        whole.transpose(0, 1).copy_(t)
        got, x = whole, x.T
    assert got.nbx_dtype == DType.bool_
    assert np.array_equal(got.contiguous().to(DType.uint8).numpy(), (x != 0).astype(np.uint8))


@card
def test_a_padding_mask_stays_a_boolean_up_to_the_attention_it_hides():
    """Copied, selected, joined by a logical and, expanded, read by an attention: the chain of an image model's text mask."""
    torch = pytest.importorskip("torch")
    rng = np.random.default_rng(4034)
    keep = np.ones((3, 8), dtype=bool)
    keep[0, 5:] = keep[2, 3:] = False
    causal, order = np.tril(np.ones((8, 8), dtype=bool)), np.array([2, 0], dtype=np.int64)
    q, k, v = (rng.standard_normal((2, 2, 8, 16)).astype(np.float32) for _ in range(3))
    mask = nt.index_select(nt.tensor(keep).clone(), 0, nt.tensor(order))
    mask = nt.logical_and(mask.unsqueeze(1).unsqueeze(1), nt.tensor(causal)).expand((2, 2, 8, 8))
    assert mask.nbx_dtype == mask.contiguous().nbx_dtype == DType.bool_
    got = NF.scaled_dot_product_attention(nt.tensor(q), nt.tensor(k), nt.tensor(v), attn_mask=mask).numpy()
    seen = torch.from_numpy((keep[order][:, None, None, :] & causal[None, None]).copy()).expand(2, 2, 8, 8)
    want = torch.nn.functional.scaled_dot_product_attention(*map(torch.from_numpy, (q, k, v)), attn_mask=seen).numpy()
    assert np.abs(got - want).max() < 2e-5


@card
def test_whole_numbers_past_a_float_s_precision_are_still_told_apart():
    big = 2 ** 53
    got = EW.isin_wrapper(nt.tensor(np.array([big, big + 1, 3], dtype=np.int64)), nt.tensor(np.array([big + 1, 3], dtype=np.int64)))
    assert got.nbx_dtype == DType.bool_ and got.to(DType.uint8).numpy().tolist() == [0, 1, 1]


@pytest.mark.cardless
def test_a_boolean_set_aside_or_shared_is_told_from_a_uint8():
    from nbxtensor.errors import TiedWeightsRefused
    from nbxtensor.memory import bind_tied
    from nbxtensor.memory.parked import ParkedTensor
    mask, byte = (nt.tensor(np.ones(4, dtype=d), device="cpu") for d in (bool, np.uint8))
    assert ParkedTensor(mask).nbx_dtype == DType.bool_
    with pytest.raises(TiedWeightsRefused, match="dtype"):
        bind_tied({"a": byte}, "a", {"b": mask}, "b")
    assert bind_tied({}, "a", {"b": mask}, "b", dtype="bool") is mask


@pytest.mark.cardless
def test_a_dtype_without_a_triton_type_is_refused_by_name():
    from nbxtensor.tensor import _get_tl_dtype
    tl = pytest.importorskip("triton.language")
    assert {d for d in DType if _get_tl_dtype(d) is None} == set()
    assert _get_tl_dtype(DType.complex64) is tl.float32 and _get_tl_dtype(DType.complex128) is tl.float64
    with pytest.raises(TypeError, match="quaternion"):
        _get_tl_dtype("quaternion")
