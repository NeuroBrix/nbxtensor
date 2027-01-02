"""The doors of linear algebra, convolution and signal (`_door_core.py` says how a record is written)."""
from __future__ import annotations

import math

import numpy as np

from nbxtensor.errors import ExtentImpossible

from _door_core import AsDtype, DoorInfo, DoorSample, values

_FLOATS = ("float16", "bfloat16", "float32")
_ROUNDOFF = {"float16": 2.0 ** -11, "bfloat16": 2.0 ** -8, "float32": 2.0 ** -24}


# ---- operands, references and their widths -------------------------------------------------------------------------

def _operand(shape, dtype, start=0):
    """Values the dtype holds exactly, so that the reference reads what the door reads."""
    x = values(shape, dtype, start=start)
    if dtype != "bfloat16":
        return x
    return AsDtype((x.view(np.uint32) & np.uint32(0xFFFF0000)).view(np.float32), dtype)


def _nan(shape, dtype):
    x = np.full(shape, np.nan, "float32" if dtype == "bfloat16" else dtype)
    return AsDtype(x, dtype) if dtype == "bfloat16" else x


def _wide(v):
    v = v.values if isinstance(v, AsDtype) else v
    if not isinstance(v, np.ndarray):
        return v
    return v.astype(np.complex128 if v.dtype.kind == "c" else np.float64)


def _reference(fn, kind=np.float64):
    """`fn` at double width over the sample's own arguments; `kind` names a result stored at another type than the
    sample's."""
    def reference(*args, contract_half=False, **kwargs):
        return np.asarray(fn(*map(_wide, args), **{k: _wide(v) for k, v in kwargs.items()})).astype(kind)
    return reference


def _sample(fn, dtype, args, kwargs=None, *, terms=1, scale=1.0, stored=None, partial=0.0):
    """A sum of `terms` products of values under 3, accumulated at float32 and stored at `stored`. Its absolute error is
    one float32 rounding per term, each of a partial sum of at most 16; `partial` adds the partial sums that are
    themselves stored at `stored`, as the sum of their sizes."""
    stored = stored or dtype
    kind = np.float32 if stored != dtype else np.float64
    return DoorSample(tuple(args), kwargs or {}, _reference(fn, kind), rtol=4 * _ROUNDOFF[stored],
                      atol=16 * scale * (terms + 4) * _ROUNDOFF["float32"] + partial * _ROUNDOFF[stored])


def _refusal(args, kwargs, kind, text):
    return DoorSample(tuple(args), kwargs, expected_error=(kind, text))


# ---- norms ---------------------------------------------------------------------------------------------------------

def _norm(x, ord=2.0, dim=None, keepdim=False):
    x = np.abs(x.astype(np.float64))
    if ord is None or ord == "fro":
        ord = 2.0
    if ord == np.inf:
        return x.max(axis=dim, keepdims=keepdim)
    if ord == 0:
        return np.asarray(np.count_nonzero(x, axis=dim, keepdims=keepdim), np.float64)
    return np.asarray((x ** ord).sum(axis=dim, keepdims=keepdim) ** (1.0 / ord))


def _vector_norm(regime, dtype, extra=()):
    cases = {"petit": [((), {}), ((7,), {}), ((7,), {"ord": 1}), ((7,), {"ord": np.inf}), ((7,), {"ord": 0}),
                       ((7,), {"ord": 3}), ((3, 5), {"dim": 1, "keepdim": True}), ((3, 4, 5), {"dim": (0, 2)}), *extra],
             "moyen": [((1_025,), {}), ((5, 7, 101), {"dim": -1, "ord": 1}), ((5, 7, 101), {"dim": 1, "ord": np.inf})],
             "grand": [((1_048_579,), {}), ((1_048_579,), {"ord": np.inf}), ((1_027, 1_031), {"dim": 1})],
             "vide": [((0,), {}), ((2, 0, 4), {"dim": 1, "keepdim": True}), ((2, 0, 4), {"dim": 2, "ord": np.inf})],
             }[regime]
    rtol = {"float16": 2e-3, "float32": 1e-5}[dtype]
    samples = [DoorSample((values(s, dtype),), k, _norm, rtol=rtol) for s, k in cases]
    if regime == "vide":        # a maximum over nothing has no value
        samples.append(DoorSample((values((2, 0, 4), dtype),), {"ord": np.inf, "dim": 1},
                                expected_error=(RuntimeError, "no value over dimension")))
    return samples


def _linalg_norm(regime, dtype):
    return _vector_norm(regime, dtype, extra=[((3, 5), {"ord": None}), ((3, 5), {"ord": "fro"}),
                                              ((3, 5), {"ord": "fro", "dim": (0, 1), "keepdim": True})])


# ---- matrix products -----------------------------------------------------------------------------------------------
# A half-precision product of at most 4 rows, and any product by a vector, is stored at float32; `contract_half` asks
# for the input's own type on a taller one.

_HALF = {"contract_half": True}
_MM = {"petit": [((3, 5), (5, 4), {}), ((1, 1), (1, 1), {}), ((8, 5), (5, 3), _HALF)],
       "moyen": [((4, 65), (65, 37), {}), ((33, 41), (41, 37), _HALF)],
       "grand": [((4, 1_031), (1_031, 1_031), {}), ((1_027, 257), (257, 4_099), _HALF)],
       "vide": [((0, 5), (5, 4), {}), ((3, 0), (0, 4), {}), ((3, 5), (5, 0), {})]}
_BMM = {"petit": [((2, 3, 5), (2, 5, 4), {}), ((1, 8, 5), (1, 5, 3), _HALF)],
        "moyen": [((7, 4, 33), (7, 33, 19), {}), ((3, 33, 41), (3, 41, 37), _HALF)],
        "grand": [((17, 4, 257), (17, 257, 257), {}), ((5, 131, 129), (5, 129, 2_049), _HALF)],
        "vide": [((0, 3, 5), (0, 5, 4), {}), ((2, 0, 5), (2, 5, 4), {}), ((2, 3, 0), (2, 0, 4), {}),
                 ((2, 3, 5), (2, 5, 0), {})]}
_MATMUL = {"petit": [*_MM["petit"], *_BMM["petit"], ((3, 5), (5,), {}), ((5,), (5, 4), {}), ((2, 3, 5), (5,), {}),
                     ((5,), (2, 5, 4), {}), ((2, 3, 5), (5, 4), {}), ((3, 5), (2, 5, 4), {}),
                     ((2, 1, 3, 2), (1, 3, 2, 4), {})],
           "moyen": [*_MM["moyen"], *_BMM["moyen"], ((37, 65), (65,), {})],
           "grand": [*_MM["grand"], ((1_031, 1_031), (1_031,), {})],
           "vide": [*_MM["vide"], *_BMM["vide"], ((3, 0), (0,), {}), ((0,), (0, 4), {}), ((2, 3, 0), (0,), {})]}


def _product_width(dtype, kwargs):
    return dtype if kwargs.get("contract_half") or dtype == "float32" else "float32"


def _silu(z):
    return z * _sigmoid(z)


def _sigmoid(z):
    return np.where(z >= 0, 1 / (1 + np.exp(-np.abs(z))), np.exp(-np.abs(z)) / (1 + np.exp(-np.abs(z))))


def _gelu(z):
    return 0.5 * z * np.vectorize(math.erfc, otypes=[float])(-z / math.sqrt(2.0))


def _gelu_tanh(z):
    return 0.5 * z * (1 + np.tanh(math.sqrt(2 / math.pi) * (z + 0.044715 * z ** 3)))


def _epilogue(z, epilogue="silu", approximate="none", other=None):
    if other is not None:
        return z + other if epilogue == "add" else z * other
    if epilogue == "gelu":
        return (_gelu_tanh if approximate == "tanh" else _gelu)(z)
    return {"silu": _silu, "relu": lambda v: np.maximum(v, 0.0), "tanh": np.tanh, "sigmoid": _sigmoid}[epilogue](z)


def _mm_ref(a, b, **epilogue):
    return _epilogue(a @ b, **epilogue) if epilogue else a @ b


def _addmm_ref(bias, a, b, *, beta=1, alpha=1, **epilogue):
    z = alpha * (a @ b)
    z = z if beta == 0 else beta * bias + z
    return _epilogue(z, **epilogue) if epilogue else z


def _products(cases):
    def build(regime, dtype):
        return [_sample(_mm_ref, dtype, (_operand(a, dtype), _operand(b, dtype, 77)), k, terms=a[-1],
                        stored=_product_width(dtype, k)) for a, b, k in cases[regime]]
    return build


_EPILOGUES = [{"epilogue": "silu"}, {"epilogue": "gelu"}, {"epilogue": "gelu", "approximate": "tanh"},
              {"epilogue": "relu"}, {"epilogue": "tanh"}, {"epilogue": "sigmoid"}, {"epilogue": "add"},
              {"epilogue": "mul"}]


def _with_other(words, a, b, dtype):
    if words["epilogue"] not in ("add", "mul"):
        return words
    return {**words, "other": _operand((*a[:-1], b[-1]), dtype, 991)}


def _epilogue_products(cases, biased):
    def build(regime, dtype):
        samples, scalars = [], ({"beta": 0.5, "alpha": -2.0} if biased else {})
        for i, (a, b, k) in enumerate(cases[regime]):
            operands = (_operand(a, dtype), _operand(b, dtype, 77))
            bias = [_operand((*a[:-1], b[-1]), dtype, 55)] if biased else []
            for words in _EPILOGUES if i == 0 else _EPILOGUES[:1]:
                words = {**_with_other(words, a, b, dtype), **scalars, **k}
                samples.append(_sample(_addmm_ref if biased else _mm_ref, dtype, (*bias, *operands), words,
                                       terms=a[-1], scale=8.0, stored=_product_width(dtype, k)))
        if regime == "petit":
            a, b, _ = cases[regime][0]
            operands = (*([_operand((*a[:-1], b[-1]), dtype)] if biased else []), _operand(a, dtype), _operand(b, dtype))
            samples += [_refusal(operands, {"epilogue": "add"}, ValueError, "requires a non-None 'other'"),
                        _refusal(operands, {"epilogue": "relu", "other": operands[0]}, ValueError,
                                 "does not accept an 'other'"),
                        _refusal(operands, {"epilogue": "softsign"}, ValueError, "Unsupported matmul epilogue")]
            if biased:
                samples.append(_sample(_addmm_ref, dtype, (_nan((*a[:-1], b[-1]), dtype), *operands[1:]),
                                       {"beta": 0, "epilogue": "silu"}, terms=a[-1], scale=8.0,
                                       stored=_product_width(dtype, {})))
        return samples
    return build


def _addmm(regime, dtype):
    samples = []
    for a, b, k in _MM[regime]:
        for i, bias in enumerate([(a[0], b[1]), (b[1],), (1,)]):
            words = {**k, **({} if i else {"beta": 0.5, "alpha": -2.0})}
            samples.append(_sample(_spread(_addmm_ref), dtype, (_operand(bias, dtype, 55), _operand(a, dtype),
                                                                _operand(b, dtype, 77)), words, terms=a[1], scale=2.0,
                                   stored=_product_width(dtype, k)))
        samples.append(_sample(_spread(_addmm_ref), dtype, (_nan((a[0], b[1]), dtype), _operand(a, dtype),
                                                            _operand(b, dtype, 77)), {**k, "beta": 0}, terms=a[1],
                               stored=_product_width(dtype, k)))
    return samples


def _spread(fn):
    """`fn`, its bias spread over the product even where that product is the sum of no term."""
    return lambda bias, a, b, **k: fn(np.broadcast_to(bias, (a @ b).shape), a, b, **k)


_BIASED = ({"beta": 0.5, "alpha": -2.0}, {}, {"beta": 0})


def _biased(cases, biases, stored_wide=False):
    """`beta * bias + alpha * product`; with `beta` 0 the bias holds NaN, and none of it reaches the result."""
    def build(regime, dtype):
        samples = []
        for a, b, _ in cases[regime]:
            for bias in biases(a, b):
                for words in _BIASED:
                    held = _nan(bias, dtype) if words.get("beta") == 0 else _operand(bias, dtype, 55)
                    samples.append(_sample(_spread(_addmm_ref), dtype, (held, _operand(a, dtype), _operand(b, dtype, 77)),
                                           words, terms=a[-1], scale=2.0,
                                           stored="float32" if stored_wide else dtype))
        return samples
    return build


_MV = {"petit": [((3, 5), (5,), {}), ((1, 1), (1,), {})], "moyen": [((37, 65), (65,), {})],
       "grand": [((1_031, 1_031), (1_031,), {})], "vide": [((0, 5), (5,), {}), ((3, 0), (0,), {})]}


def _mv(regime, dtype):
    return [_sample(_mm_ref, dtype, (_operand(a, dtype), _operand(b, dtype, 77)), terms=a[1], stored="float32")
            for a, b, _ in _MV[regime]]


def _dot(regime, dtype):
    sizes = {"petit": (1, 7, 64), "moyen": (1_025, 65_536), "grand": (1_048_583,), "vide": (0,)}[regime]
    samples = [_sample(_mm_ref, dtype, (_operand((n,), dtype), _operand((n,), dtype, 77)), terms=2 * n ** 0.5)
               for n in sizes]
    if regime == "petit":
        samples.append(_refusal((_operand((3,), dtype), _operand((4,), dtype)), {}, ValueError, "one length"))
    return samples


def _addr_ref(bias, u, v, *, beta=1, alpha=1):
    z = alpha * np.outer(u, v)
    return z if beta == 0 else beta * bias + z


def _addr(regime, dtype):
    sizes = {"petit": ((3, 5), (1, 1)), "moyen": ((37, 65),), "grand": ((1_031, 1_033),),
             "vide": ((0, 5), (3, 0))}[regime]
    return [_sample(_addr_ref, dtype, (_nan((n, m), dtype) if words.get("beta") == 0 else _operand((n, m), dtype, 55),
                                       _operand((n,), dtype), _operand((m,), dtype, 77)), words, scale=9.0)
            for n, m in sizes for words in _BIASED]


# ---- convolutions --------------------------------------------------------------------------------------------------

def _each(v, rank):
    return (v,) * rank if isinstance(v, int) else tuple(v)


def _conv_ref(x, weight, bias=None, stride=1, padding=0, dilation=1, groups=1):
    """The sum over the window's taps, each a strided slice of the padded input."""
    rank = x.ndim - 2
    stride, padding, dilation = (_each(v, rank) for v in (stride, padding, dilation))
    x = np.pad(x, ((0, 0), (0, 0), *((p, p) for p in padding)))
    sizes = [(n - d * (k - 1) - 1) // s + 1 for n, k, s, d in zip(x.shape[2:], weight.shape[2:], stride, dilation)]
    each = weight.shape[0] // groups
    out = np.zeros((x.shape[0], groups, each, *sizes))
    by_group = x.reshape(x.shape[0], groups, weight.shape[1], *x.shape[2:])
    taps = weight.reshape(groups, each, *weight.shape[1:])
    for tap in np.ndindex(*weight.shape[2:]):
        seen = tuple(slice(t * d, t * d + (n - 1) * s + 1, s) for t, d, n, s in zip(tap, dilation, sizes, stride))
        out += np.einsum("ngi...,goi->ngo...", by_group[(..., *seen)], taps[(..., *tap)])
    out = out.reshape(x.shape[0], weight.shape[0], *sizes)
    return out if bias is None else out + bias.reshape(-1, *(1,) * rank)


def _transposed_ref(x, weight, bias=None, stride=1, padding=0, output_padding=0, groups=1, dilation=1):
    """Each input value times the window, added at its strided place; `padding` is cut from both ends."""
    rank = x.ndim - 2
    stride, padding, more, dilation = (_each(v, rank) for v in (stride, padding, output_padding, dilation))
    full = [(n - 1) * s + d * (k - 1) + 1 + m
            for n, k, s, d, m in zip(x.shape[2:], weight.shape[2:], stride, dilation, more)]
    each = weight.shape[0] // groups
    out = np.zeros((x.shape[0], groups, weight.shape[1], *full))
    by_group = x.reshape(x.shape[0], groups, each, *x.shape[2:])
    taps = weight.reshape(groups, each, *weight.shape[1:])
    for tap in np.ndindex(*weight.shape[2:]):
        fed = tuple(slice(t * d, t * d + (n - 1) * s + 1, s) for t, d, n, s in zip(tap, dilation, x.shape[2:], stride))
        out[(..., *fed)] += np.einsum("ngi...,gio->ngo...", by_group, taps[(..., *tap)])
    out = out[(..., *(slice(p, f - p) for p, f in zip(padding, full)))]
    out = out.reshape(x.shape[0], groups * weight.shape[1], *out.shape[3:])
    return out if bias is None else out + bias.reshape(-1, *(1,) * rank)


# (input, weight, bias or not, the door's words)
_CONV = {
    1: {"petit": [((1, 2, 9), (3, 2, 3), True, {}), ((2, 2, 9), (3, 2, 1), False, {}),
                  ((1, 2, 11), (4, 2, 3), True, {"stride": 2, "padding": 1, "dilation": 2}),
                  ((1, 4, 9), (6, 2, 3), True, {"groups": 2, "padding": 2}),
                  ((2, 4, 7), (4, 1, 3), False, {"groups": 4, "padding": 1})],
        "moyen": [((3, 8, 257), (12, 8, 5), True, {"stride": 3, "padding": 4}),
                  ((3, 8, 257), (8, 1, 7), True, {"groups": 8, "padding": 3}),
                  ((3, 8, 257), (12, 4, 5), False, {"groups": 2, "dilation": 3})],
        "grand": [((2, 8, 65_539), (4, 8, 3), True, {"padding": 1}),
                  ((2, 8, 65_539), (8, 1, 5), False, {"groups": 8, "stride": 2})],
        "vide": [((0, 2, 9), (3, 2, 3), True, {}), ((2, 0, 9), (3, 0, 3), True, {}), ((2, 0, 9), (3, 0, 3), False, {}),
                 ((1, 2, 9), (0, 2, 3), False, {}), ((1, 2, 0), (3, 2, 3), True, {"padding": 2})]},
    2: {"petit": [((1, 2, 5, 6), (3, 2, 3, 3), True, {}), ((2, 2, 4, 4), (3, 2, 1, 1), False, {}),
                  ((1, 2, 5, 6), (3, 2, 3, 2), True, {"stride": (2, 1), "padding": (1, 2), "dilation": (2, 1)}),
                  ((1, 4, 4, 4), (6, 2, 2, 2), True, {"groups": 2, "padding": 1}),
                  ((1, 4, 4, 4), (4, 1, 3, 3), False, {"groups": 4, "padding": 1})],
        "moyen": [((2, 8, 17, 19), (16, 8, 3, 3), True, {"padding": 1}),
                  ((2, 8, 17, 19), (8, 1, 5, 3), True, {"groups": 8, "stride": 2, "padding": 2}),
                  ((2, 8, 17, 19), (12, 4, 3, 3), False, {"groups": 2, "dilation": 2})],
        "grand": [((1, 16, 257, 259), (8, 16, 3, 3), True, {"padding": 1}),
                  ((1, 16, 257, 259), (16, 1, 3, 3), False, {"groups": 16, "stride": 2})],
        "vide": [((0, 2, 5, 6), (3, 2, 3, 3), True, {}), ((2, 0, 5, 6), (3, 0, 3, 3), True, {}),
                 ((2, 0, 5, 6), (3, 0, 3, 3), False, {}), ((1, 2, 5, 6), (0, 2, 3, 3), False, {}),
                 ((1, 2, 0, 6), (3, 2, 3, 3), True, {"padding": 2})]},
    3: {"petit": [((1, 2, 3, 3, 3), (3, 2, 2, 2, 2), True, {}), ((1, 2, 3, 3, 3), (3, 2, 1, 1, 1), False, {}),
                  ((1, 2, 3, 3, 3), (2, 2, 2, 3, 2), True, {"stride": (2, 1, 2), "padding": 1, "dilation": (2, 1, 1)}),
                  ((1, 4, 2, 2, 3), (4, 2, 2, 2, 2), True, {"groups": 2, "padding": 1}),
                  ((1, 4, 2, 2, 3), (4, 1, 2, 3, 2), True, {"groups": 4, "padding": 1})],
        "moyen": [((2, 4, 5, 9, 11), (6, 4, 3, 3, 3), True, {"padding": 1}),
                  ((2, 4, 5, 9, 11), (4, 1, 3, 3, 3), False, {"groups": 4, "padding": 1}),
                  ((2, 4, 5, 9, 11), (6, 2, 3, 3, 1), True, {"groups": 2, "stride": (2, 1, 1)})],
        "grand": [((1, 4, 9, 171, 173), (4, 4, 3, 3, 3), True, {"padding": 1}),
                  ((1, 4, 9, 171, 173), (4, 1, 3, 3, 3), False, {"groups": 4, "stride": (1, 2, 2)})],
        "vide": [((0, 2, 3, 3, 3), (3, 2, 2, 2, 2), True, {}), ((2, 0, 3, 3, 3), (3, 0, 2, 2, 2), True, {}),
                 ((1, 2, 3, 3, 3), (0, 2, 2, 2, 2), False, {}), ((1, 2, 0, 3, 3), (3, 2, 2, 2, 2), True, {"padding": 1})]}}
_TRANSPOSED = {
    1: {"petit": [((1, 2, 7), (2, 3, 3), True, {}), ((2, 2, 5), (2, 3, 1), False, {}),
                  ((1, 2, 7), (2, 3, 4), True, {"stride": 3, "padding": 1, "output_padding": 2, "dilation": 2}),
                  ((1, 4, 7), (4, 3, 3), True, {"groups": 2, "stride": 2, "padding": 1, "output_padding": 1}),
                  ((1, 4, 7), (4, 1, 4), False, {"groups": 4, "stride": 2})],
        "moyen": [((3, 8, 129), (8, 6, 4), True, {"stride": 2, "padding": 1}),
                  ((3, 8, 129), (8, 3, 5), False, {"groups": 2, "stride": 3, "dilation": 2})],
        "grand": [((2, 8, 65_539), (8, 2, 4), True, {"stride": 2, "padding": 1})],
        "vide": [((0, 2, 7), (2, 3, 3), True, {}), ((2, 0, 7), (0, 3, 3), False, {}), ((1, 2, 7), (2, 0, 3), False, {})]},
    2: {"petit": [((1, 2, 3, 4), (2, 3, 3, 3), True, {}), ((2, 2, 3, 4), (2, 3, 1, 1), False, {}),
                  ((1, 2, 3, 4), (2, 3, 2, 3), True, {"stride": (3, 2), "padding": (0, 1), "output_padding": (2, 1),
                                                     "dilation": (1, 2)}),
                  ((1, 4, 3, 4), (4, 2, 3, 2), True, {"groups": 2, "stride": 2, "padding": 1, "output_padding": 1}),
                  ((1, 4, 3, 4), (4, 1, 3, 3), False, {"groups": 4, "stride": 2})],
        "moyen": [((2, 8, 13, 11), (8, 6, 4, 4), True, {"stride": 2, "padding": 1}),
                  ((2, 8, 13, 11), (8, 3, 3, 3), False, {"groups": 2, "stride": 2, "dilation": 2})],
        "grand": [((1, 16, 257, 259), (16, 2, 4, 4), True, {"stride": 2, "padding": 1})],
        "vide": [((0, 2, 3, 4), (2, 3, 3, 3), True, {}), ((2, 0, 3, 4), (0, 3, 3, 3), False, {}),
                 ((1, 2, 3, 4), (2, 0, 3, 3), False, {})]}}


def _convolutions(rank, transposed=False):
    cases, ref = (_TRANSPOSED, _transposed_ref) if transposed else (_CONV, _conv_ref)

    def build(regime, dtype):
        samples = []
        for shape, weight, biased, words in cases[rank][regime]:
            groups = words.get("groups", 1)
            out_channels = weight[1] * groups if transposed else weight[0]
            per_output = (weight[0] // groups if transposed else weight[1]) * math.prod(weight[2:])
            bias = (_operand((out_channels,), dtype, 55),) if biased else ()
            # a three-dimensional window is summed frame by frame, each sum and the bias stored at the result's type
            stores = weight[2] + biased if rank == 3 and dtype != "float32" else 0
            samples.append(_sample(ref, dtype, (_operand(shape, dtype), _operand(weight, dtype, 77), *bias), words,
                                   terms=per_output, partial=stores * 5 * per_output ** 0.5))
        if regime == "petit":
            tail, window = (4,) * rank if rank < 3 else (2,) * rank, (2,) * rank
            x = _operand((1, 2, *tail), dtype)
            right = _operand((2, 3, *window) if transposed else (3, 2, *window), dtype)
            bad_group_w = _operand((3, 2, *window) if transposed else (3, 1, *window), dtype)
            bad_group_x = _operand((1, 3, *tail), dtype) if transposed else x
            samples += [
                _refusal((x, _operand((1, 3, *window), dtype)), {}, ValueError, "does not fit a weight"),
                _refusal((bad_group_x, bad_group_w), {"groups": 2}, ValueError, "does not fit a weight"),
                _refusal((x, right, _operand((2,), dtype)), {}, ValueError, "for 3 output channels"),
                _refusal((x, right), {"padding": 4} if transposed else {"dilation": 5}, ExtentImpossible,
                         "produces no output")]
            if rank == 3 and not transposed:
                samples += [
                    _refusal((x, right), {"dilation": (1, 5, 1)}, ExtentImpossible, "produces no output"),
                    _refusal((x, right), {"dilation": (1, 1, 5)}, ExtentImpossible, "produces no output"),
                ]
        return samples
    return build


# ---- short-time transforms -----------------------------------------------------------------------------------------

def _frame(window, win_length, n_fft):
    window = np.ones(win_length) if window is None else window
    left = (n_fft - win_length) // 2
    return np.pad(window, (left, n_fft - win_length - left))


def _stft_ref(x, n_fft, hop_length=None, win_length=None, window=None, center=True, pad_mode="reflect",
              normalized=False, onesided=None, return_complex=None):
    hop = hop_length or n_fft // 4
    if center:
        x = np.pad(x, [(0, 0)] * (x.ndim - 1) + [(n_fft // 2, n_fft // 2)],
                   mode={"replicate": "edge"}.get(pad_mode, pad_mode))
    count = (x.shape[-1] - n_fft) // hop + 1
    frames = x[..., np.arange(count)[:, None] * hop + np.arange(n_fft)] * _frame(window, win_length or n_fft, n_fft)
    spectrum = (np.fft.fft if onesided is False else np.fft.rfft)(frames, axis=-1)
    return np.swapaxes(spectrum, -1, -2) * (n_fft ** -0.5 if normalized else 1.0)


def _istft_ref(spectrum, n_fft, hop_length=None, win_length=None, window=None, center=True, normalized=False,
               onesided=None, length=None, return_complex=False):
    hop, window = hop_length or n_fft // 4, _frame(window, win_length or n_fft, n_fft)
    frames = np.fft.irfft(np.swapaxes(spectrum, -1, -2), n_fft, axis=-1) * window
    frames = frames * (n_fft ** 0.5 if normalized else 1.0)
    count = frames.shape[-2]
    signal = np.zeros((*frames.shape[:-2], (count - 1) * hop + n_fft))
    weight = np.zeros(signal.shape[-1])
    for i in range(count):
        signal[..., i * hop:i * hop + n_fft] += frames[..., i, :]
        weight[i * hop:i * hop + n_fft] += window ** 2
    signal = signal / np.where(weight > 1e-11, weight, 1.0)
    start = n_fft // 2 if center else 0
    signal = signal[..., start:signal.shape[-1] - start if length is None else start + length]
    short = 0 if length is None else length - signal.shape[-1]
    return np.pad(signal, [(0, 0)] * (signal.ndim - 1) + [(0, short)])


def _hann(n, dtype="float32"):
    window = (0.5 - 0.5 * np.cos(2 * np.pi * np.arange(n) / n)).astype(np.float32)
    if dtype == "bfloat16":
        return AsDtype((window.view(np.uint32) & np.uint32(0xFFFF0000)).view(np.float32), dtype)
    return window.astype(dtype)


def _stft(regime, dtype):
    hann = {"window": _hann(16, dtype)}
    cases = {"petit": [((40,), 16, {}), ((40,), 16, {"hop_length": 5, **hann}), ((2, 32), 16, {"center": False, **hann}),
                       ((40,), 12, {"hop_length": 3, "normalized": True}), ((40,), 16, {"onesided": False}),
                       ((40,), 16, {"win_length": 9, "window": _hann(9, dtype)}), ((40,), 16, {"win_length": 10}),
                       ((2, 32), 8, {"pad_mode": "constant"}), ((2, 32), 8, {"pad_mode": "replicate"}),
                       ((40,), 15, {"hop_length": 4})],
             "moyen": [((3, 4_099), 256, {"hop_length": 64, "window": _hann(256, dtype)}), ((9_001,), 400, {"hop_length": 160})],
             "grand": [((2, 524_309), 1_024, {"hop_length": 256, "window": _hann(1_024, dtype)})],
             "vide": [((0, 40), 16, hann), ((0, 40), 12, {}), ((0, 40), 16, {"center": False})]}[regime]
    samples = [DoorSample((_operand(shape, dtype), n_fft), {"return_complex": True, **words},
                          _reference(_stft_ref, np.complex64), rtol=1e-6, atol=2e-7 * n_fft)
               for shape, n_fft, words in cases]
    if regime == "petit":
        samples.append(_refusal((_operand((40,), dtype), 16), {}, NotImplementedError, "return_complex"))
    return samples


def _istft(regime, dtype):
    hann = {"window": _hann(16)}
    cases = {"petit": [((9, 6), 16, hann), ((9, 6), 16, {"hop_length": 5}), ((2, 9, 3), 16, {"length": 7, **hann}),
                       ((9, 6), 16, {"length": 26, **hann}), ((9, 6), 16, {"length": 40}),
                       ((9, 6), 16, {"center": False}), ((7, 8), 12, {"normalized": True, "hop_length": 3}),
                       ((9, 6), 16, {"win_length": 9, "window": _hann(9), "hop_length": 3}), ((8, 6), 15, {"hop_length": 4})],
             "moyen": [((3, 129, 41), 256, {"hop_length": 64, "window": _hann(256)}), ((201, 57), 400, {"hop_length": 160})],
             "grand": [((513, 2_051), 1_024, {"hop_length": 256, "window": _hann(1_024)})],
             "vide": [((0, 9, 6), 16, hann), ((0, 7, 6), 12, {"length": 9})]}[regime]
    samples = [DoorSample(((values(s, "float32") + 1j * values(s, "float32", start=77)).astype(np.complex64), n_fft),
                          words, _reference(_istft_ref, np.float32), rtol=1e-5, atol=1e-5) for s, n_fft, words in cases]
    if regime == "petit":
        spectrum = samples[0].args_np[0]
        samples += [_refusal((spectrum, 16), {"return_complex": True}, ValueError, "return_complex"),
                    _refusal((spectrum, 16), {"onesided": False}, ValueError, "onesided")]
    return samples


def _door(name, builder, dtypes=_FLOATS, also=()):
    """`nbxtensor.<name>`, which `nbxtensor.functional` and the namespaces `also` give under the same name."""
    return DoorInfo.tensor("nbxtensor", name, dtypes=dtypes, sample_builder=builder,
                           aliases=[(space, name) for space in ("nbxtensor.functional", *also)])


_NN = ("nbxtensor.nn.functional",)
TABLE = (
    DoorInfo.tensor("nbxtensor.linalg", "vector_norm", dtypes=("float16", "float32"), sample_builder=_vector_norm),
    DoorInfo.tensor("nbxtensor.linalg", "norm", dtypes=("float16", "float32"), sample_builder=_linalg_norm),
    _door("matmul", _products(_MATMUL)),
    _door("mm", _products(_MM)),
    _door("bmm", _products(_BMM)),
    _door("matmul_batched", _products(_BMM)),
    _door("mm_epilogue", _epilogue_products(_MM, biased=False)),
    _door("bmm_epilogue", _epilogue_products(_BMM, biased=False)),
    _door("addmm", _addmm),
    _door("matmul_add", _addmm),
    _door("addmm_epilogue", _epilogue_products(_MM, biased=True)),
    _door("baddbmm", _biased(_BMM, lambda a, b: [(a[0], a[1], b[2]), (1, a[1], b[2]), (b[2],)])),
    _door("addmv", _biased(_MV, lambda a, b: [(a[0],), (1,)], stored_wide=True)),
    _door("mv", _mv),
    _door("dot", _dot),
    _door("addr", _addr),
    _door("conv1d", _convolutions(1), also=_NN),
    _door("conv2d", _convolutions(2), also=_NN),
    _door("conv3d", _convolutions(3), also=_NN),
    DoorInfo.tensor("nbxtensor.nn.functional", "conv3d_chunked", dtypes=_FLOATS, sample_builder=_convolutions(3)),
    _door("conv_transpose1d", _convolutions(1, transposed=True), also=_NN),
    _door("conv_transpose2d", _convolutions(2, transposed=True), also=_NN),
    _door("stft", _stft),
    _door("istft", _istft, dtypes=("complex64",)),
)
