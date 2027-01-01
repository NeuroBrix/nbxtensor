"""An operation given a boolean answers in the dtype ATen gives, with exact mathematical values: a mask stays a mask.

Before: a result allocated with its operand's `dtype`, the Triton type a kernel stores through, was born uint8 when the
operand was a boolean (its byte is a uint8), and an attention refused the mask such a chain carried. A cast to a boolean
stored the number into the byte: 0.5 and 256 became false."""
import math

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


def _np_scatter(x, dim, index, src):
    out = x.copy()
    if dim == 0:
        cols = np.broadcast_to(np.arange(x.shape[1]), index.shape)
        for r in range(index.shape[0]):
            for c in range(index.shape[1]):
                out[index[r, c], c] = src[r, c] if isinstance(src, np.ndarray) else src
    return out


def _np_scatter_add(x, index, src):
    out = x.copy()
    cols = np.broadcast_to(np.arange(x.shape[1]), index.shape)
    if x.dtype == np.bool_:
        np.logical_or.at(out, (index, cols), src)
    else:
        np.add.at(out, (index, cols), src)
    return out


def _np_index_add(x, rows, src):
    out = x.copy()
    if x.dtype == np.bool_:
        np.logical_or.at(out, rows, src)
    else:
        np.add.at(out, rows, src)
    return out


def _np_index_put(x, rows, src, accumulate=False):
    out = x.copy()
    if accumulate:
        if x.dtype == np.bool_:
            np.logical_or.at(out, rows, src)
        else:
            np.add.at(out, rows, src)
    else:
        out[rows] = src
    return out


def _np_scatter_reduce(x, index, src, mode, include_self=True):
    out = x.copy()
    if mode == "sum":
        cols = np.broadcast_to(np.arange(x.shape[1]), index.shape)
        if not include_self:
            out[index, cols] = False if x.dtype == np.bool_ else 0
        if x.dtype == np.bool_:
            np.logical_or.at(out, (index, cols), src)
        else:
            np.add.at(out, (index, cols), src)
        return out
    for r in range(x.shape[0]):
        for c in range(x.shape[1]):
            vals = src[index[:, c] == r, c].tolist()
            if include_self:
                vals.append(x[r, c].item())
            if vals:
                out[r, c] = max(vals) if mode == "amax" else min(vals)
    return out


def _np_masked_scatter(x, mask, src):
    out = x.copy()
    flat_src = src.ravel()
    count = int(mask.sum())
    out[mask] = flat_src[:count]
    return out


def _np_pixel_shuffle(x, r):
    n, c, h, w = x.shape
    c_out = c // (r * r)
    return x.reshape(n, c_out, r, r, h, w).transpose(0, 1, 4, 2, 5, 3).reshape(n, c_out, h * r, w * r)


def _np_sum_dtype(x):
    return np.int64 if x.dtype.kind in ("b", "i", "u") else x.dtype


def _np_addr(x, v1, v2):
    if x.dtype == np.bool_:
        return x | np.outer(v1, v2)
    return (x + np.outer(v1, v2)).astype(x.dtype)


def _np_add(x, y):
    if x.dtype == np.bool_:
        return x | y
    return (x + y).astype(x.dtype)


def _np_topk(x, k):
    if x.dtype == np.bool_:
        raise RuntimeError("topk does not support bool dtypes")
    return np.sort(x, axis=1)[:, ::-1][:, :k].copy()


def _np_trace(x):
    if x.dtype == np.bool_:
        raise NotImplementedError("trace not implemented for bool")
    return np.array(np.trace(x, dtype=_np_sum_dtype(x)), dtype=_np_sum_dtype(x))


#: each operation as our library and as a pure NumPy reference: `x` [4, 6] and `i` int64 [4, 6] in [0, 4)
def _ops():
    row = [2, 0, 3, 3]
    row_np = np.array(row, dtype=np.int64)

    def ours_i(v):
        return nt.tensor(np.array(v, dtype=np.int64))

    def pic(x):
        return x.reshape(1, 4, 2, 3)

    return {
        "copy": (lambda x, i: x.clone(), lambda x, i: x.copy()),
        "transposed copy": (lambda x, i: x.transpose(0, 1).contiguous(), lambda x, i: np.ascontiguousarray(x.T)),
        "expand": (lambda x, i: x.unsqueeze(1).expand((4, 3, 6)).contiguous(),
                   lambda x, i: np.ascontiguousarray(np.broadcast_to(x[:, None, :], (4, 3, 6)))),
        "index_select": (lambda x, i: nt.index_select(x, 0, ours_i(row)), lambda x, i: np.take(x, row_np, axis=0)),
        "index_select 1": (lambda x, i: nt.index_select(x, 1, ours_i(row)), lambda x, i: np.take(x, row_np, axis=1)),
        "gather": (lambda x, i: nt.gather(x, 1, i), lambda x, i: np.take_along_axis(x, i, axis=1)),
        "scatter": (lambda x, i: IX.scatter_wrapper(x, 0, i, nt.ones_like(x)),
                    lambda x, i: _np_scatter(x, 0, i, np.ones_like(x))),
        "scatter number": (lambda x, i: IX.scatter_wrapper(x, 0, i, 1),
                           lambda x, i: _np_scatter(x, 0, i, True if x.dtype == np.bool_ else x.dtype.type(1))),
        "scatter_add": (lambda x, i: IX.scatter_add_wrapper(x, 0, i, x), lambda x, i: _np_scatter_add(x, i, x)),
        "index_add": (lambda x, i: IX.index_add_wrapper(x, 0, ours_i(row), x), lambda x, i: _np_index_add(x, row_np, x)),
        "index_put accumulate": (lambda x, i: IX.index_put_wrapper(x, [ours_i([1, 1])], x[:2], True),
                                 lambda x, i: _np_index_put(x, np.array([1, 1]), x[:2], accumulate=True)),
        "sum scatter": (lambda x, i: RE.scatter_reduce_wrapper(x, 0, i, x, "sum"),
                        lambda x, i: _np_scatter_reduce(x, i, x, "sum", include_self=True)),
        "amin scatter alone": (lambda x, i: RE.scatter_reduce_wrapper(x, 0, i, x, "amin", False),
                               lambda x, i: _np_scatter_reduce(x, i, x, "amin", include_self=False)),
        "add": (lambda x, i: nt.add(x, x), lambda x, i: _np_add(x, x)),
        "add without": (lambda x, i: nt.add(nt.zeros_like(x), x, alpha=0), lambda x, i: np.zeros_like(x)),
        "sort": (lambda x, i: EW.sort_wrapper(x, 1)[0], lambda x, i: np.sort(x, axis=1)),
        "index_put": (lambda x, i: IX.index_put_wrapper(x, [ours_i([1, 3])], x[:2]),
                      lambda x, i: _np_index_put(x, np.array([1, 3]), x[:2], accumulate=False)),
        "masked_fill": (lambda x, i: IX.masked_fill(x, nt.gt(i, 1), 1),
                        lambda x, i: np.where(i > 1, True if x.dtype == np.bool_ else x.dtype.type(1), x)),
        "masked_scatter": (lambda x, i: IX.masked_scatter_wrapper(x, nt.gt(i, 1), x),
                           lambda x, i: _np_masked_scatter(x, i > 1, x)),
        "where": (lambda x, i: nt.where(nt.gt(i, 1), x, nt.zeros_like(x)),
                  lambda x, i: np.where(i > 1, x, np.zeros_like(x))),
        "cat": (lambda x, i: nt.cat([x, x], 1), lambda x, i: np.concatenate([x, x], axis=1)),
        "stack": (lambda x, i: nt.stack([x, x], 0), lambda x, i: np.stack([x, x], axis=0)),
        "triu": (lambda x, i: nt.triu(x, 1), lambda x, i: np.triu(x, 1)),
        "tril": (lambda x, i: nt.tril(x), lambda x, i: np.tril(x)),
        "roll": (lambda x, i: SH.roll_wrapper(x, 2, 1), lambda x, i: np.roll(x, 2, axis=1)),
        "flip": (lambda x, i: SH.flip_wrapper(x, [1]), lambda x, i: np.flip(x, axis=1).copy()),
        "pad": (lambda x, i: nt.pad(x, (1, 2), value=1),
                lambda x, i: np.pad(x, ((0, 0), (1, 2)), constant_values=True if x.dtype == np.bool_ else 1)),
        "repeat_interleave": (lambda x, i: SH.repeat_interleave_wrapper(x, 3, 1), lambda x, i: np.repeat(x, 3, axis=1)),
        "repeat_interleave tensor": (lambda x, i: SH.repeat_interleave_wrapper(x, ours_i([1, 0, 2, 3]), 0),
                                     lambda x, i: np.repeat(x, [1, 0, 2, 3], axis=0)),
        "pixel_shuffle": (lambda x, i: SH.pixel_shuffle_wrapper(pic(x), 2), lambda x, i: _np_pixel_shuffle(pic(x), 2)),
        "sum": (lambda x, i: nt.sum(x, 1), lambda x, i: np.sum(x, axis=1, dtype=_np_sum_dtype(x))),
        "sum all": (lambda x, i: nt.sum(x), lambda x, i: np.array(np.sum(x, dtype=_np_sum_dtype(x)), dtype=_np_sum_dtype(x))),
        "prod": (lambda x, i: nt.prod(x, 1), lambda x, i: np.prod(x, axis=1, dtype=_np_sum_dtype(x))),
        "cumsum": (lambda x, i: nt.cumsum(x, 1), lambda x, i: np.cumsum(x, axis=1, dtype=_np_sum_dtype(x))),
        "amax": (lambda x, i: RE.amax_wrapper(x, 1), lambda x, i: np.max(x, axis=1)),
        "max all": (lambda x, i: EW.max_wrapper(x), lambda x, i: np.array(np.max(x), dtype=x.dtype)),
        "max": (lambda x, i: EW.max_wrapper(x, 1)[0], lambda x, i: np.max(x, axis=1)),
        "min all": (lambda x, i: EW.min_wrapper(x), lambda x, i: np.array(np.min(x), dtype=x.dtype)),
        "min": (lambda x, i: EW.min_wrapper(x, 1)[0], lambda x, i: np.min(x, axis=1)),
        "argmax": (lambda x, i: RE.argmax_wrapper(x, 1) * 0, lambda x, i: np.zeros((x.shape[0],), dtype=np.int64)),
        "all": (lambda x, i: RE.all_wrapper(x, 1),
                lambda x, i: np.all(x, axis=1).astype(np.uint8 if x.dtype == np.uint8 else np.bool_)),
        "any": (lambda x, i: RE.any_wrapper(x, 1),
                lambda x, i: np.any(x, axis=1).astype(np.uint8 if x.dtype == np.uint8 else np.bool_)),
        "topk": (lambda x, i: nt.topk(x, 3, 1)[0], lambda x, i: _np_topk(x, 3)),
        "trace": (lambda x, i: nt.trace(x), lambda x, i: _np_trace(x)),
        "amax scatter": (lambda x, i: RE.scatter_reduce_wrapper(x, 0, i, x, "amax"),
                         lambda x, i: _np_scatter_reduce(x, i, x, "amax", include_self=True)),
        "addr": (lambda x, i: EW.addr_wrapper(x, x[:, 0], x[0]), lambda x, i: _np_addr(x, x[:, 0], x[0])),
        "to bool": (lambda x, i: x.to(DType.bool_), lambda x, i: x.astype(np.bool_)),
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
    if dtype == "float16" and name in ("amax scatter", "amin scatter alone"):
        pytest.skip("a card has no atomic maximum on a float16: the compiler refuses the launch by name")
    ours, ref_fn = _ops()[name]
    x, i = _values(dtype, (4, 6)), np.random.default_rng(1).integers(0, 4, (4, 6))
    try:
        want = ref_fn(x.copy(), i)
    except (RuntimeError, NotImplementedError) as refused:
        pytest.skip(f"ATen gives no answer: {str(refused)[:80]}")
    got = ours(nt.tensor(x), nt.tensor(i))
    assert (got.nbx_dtype.name.rstrip("_"), tuple(got.shape)) == (str(want.dtype), tuple(want.shape))
    raw = got.contiguous()
    if raw.nbx_dtype == DType.bool_:            # a boolean's byte is 0 or 1
        raw = raw.to(DType.uint8)
        want = want.astype(np.uint8)
    assert np.array_equal(raw.numpy(), want)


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


def _sdpa_fp64(q, k, v, mask):
    qf, kf, vf = q.astype(np.float64), k.astype(np.float64), v.astype(np.float64)
    scale = 1.0 / math.sqrt(q.shape[-1])
    scores = np.einsum("bhqd,bhkd->bhqk", qf, kf) * scale + np.where(mask, 0.0, -np.inf)
    m = scores.max(-1, keepdims=True)
    m_safe = np.where(np.isneginf(m), 0.0, m)
    with np.errstate(invalid="ignore", divide="ignore"):
        p = np.exp(scores - m_safe)
        denom = p.sum(-1, keepdims=True)
        w = np.where(denom == 0.0, 0.0, p / np.where(denom == 0.0, 1.0, denom))
    return np.einsum("bhqk,bhkd->bhqd", w, vf).astype(np.float32)


@card
def test_a_padding_mask_stays_a_boolean_up_to_the_attention_it_hides():
    """Copied, selected, joined by a logical and, expanded, read by an attention: the chain of an image model's text mask."""
    rng = np.random.default_rng(4034)
    keep = np.ones((3, 8), dtype=bool)
    keep[0, 5:] = keep[2, 3:] = False
    causal, order = np.tril(np.ones((8, 8), dtype=bool)), np.array([2, 0], dtype=np.int64)
    q, k, v = (rng.standard_normal((2, 2, 8, 16)).astype(np.float32) for _ in range(3))
    mask = nt.index_select(nt.tensor(keep).clone(), 0, nt.tensor(order))
    mask = nt.logical_and(mask.unsqueeze(1).unsqueeze(1), nt.tensor(causal)).expand((2, 2, 8, 8))
    assert mask.nbx_dtype == mask.contiguous().nbx_dtype == DType.bool_
    got = NF.scaled_dot_product_attention(nt.tensor(q), nt.tensor(k), nt.tensor(v), attn_mask=mask).numpy()
    seen = np.broadcast_to((keep[order][:, None, None, :] & causal[None, None]), (2, 2, 8, 8))
    want = _sdpa_fp64(q, k, v, seen)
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
