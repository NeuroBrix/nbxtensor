"""The doors of `nbxtensor.nn.functional` (`_door_core.py` says how a record is written)."""
from __future__ import annotations

import math
from fractions import Fraction

import numpy as np
import pytest

import nbxtensor as nt
import nbxtensor.nn.functional as F
from nbxtensor.backend.capabilities import backend_loads_pointers_from_memory
from nbxtensor.dtype.nbx_dtype import DType

from _door_core import AsDtype, DoorInfo, DoorSample, values
from _doors_linalg_conv_signal import (_FLOATS, _ROUNDOFF, _conv_ref, _each, _gelu, _gelu_tanh, _operand, _reference,
                                       _refusal, _sample, _sigmoid, _silu, _wide)

_ALPHA, _SCALE = 1.6732632423543772, 1.0507009873554805


def _selu_reference(x):
    x = (x.values if isinstance(x, AsDtype) else x).astype(np.float64)
    return np.asarray(_SCALE * np.where(x > 0, x, _ALPHA * np.expm1(x)))


def _selu(regime, dtype):
    shapes = {"petit": [(), (1,), (7,), (3, 21)], "moyen": [(1_025,), (5, 7, 101)], "grand": [(1_048_579,)],
              "vide": [(0,), (2, 0, 4)]}[regime]
    rtol, atol = {"bfloat16": (1e-2, 1e-2), "float16": (2e-3, 2e-3), "float32": (2e-5, 2e-6)}[dtype]
    samples = []
    for shape in shapes:
        x = values(shape, dtype, -6, 6)
        if dtype == "bfloat16":                 # its own values: the low half of each float32 cleared
            x = AsDtype(np.asarray(x.view(np.uint32) & 0xFFFF0000, np.uint32).view(np.float32), dtype)
        samples.append(DoorSample((x,), reference_fn_or_value=_selu_reference, rtol=rtol, atol=atol))
    return samples


def _squared_difference(x, y, reduction="mean"):
    d = np.square(x.astype(np.float64) - y.astype(np.float64))
    if reduction == "none":
        return d
    return np.asarray(d.sum() / (1.0 if reduction == "sum" else np.float64(d.size)))


def _mse_loss(regime, dtype):
    cases = {"petit": [((1,), "mean"), ((7,), "sum"), ((3, 21), "mean"), ((3, 21), "none")],
             "moyen": [((1_025,), "mean"), ((5, 7, 101), "sum"), ((5, 7, 101), "none")],
             "grand": [((1_048_579,), "mean"), ((1_027, 1_031), "none")],
             "vide": [((0,), "none"), ((2, 0, 4), "none"), ((2, 0, 4), "sum"), ((0,), "mean")]}[regime]
    rtol, atol = {"float16": (4e-3, 1e-6), "float32": (2e-5, 1e-6)}[dtype]
    samples = [DoorSample((values(s, dtype), values(s, dtype, start=77)), {"reduction": r}, _squared_difference,
                        rtol=rtol, atol=atol) for s, r in cases]
    if regime == "petit":       # a weighted mean is refused by the argument's name, never computed without it
        x = values((7,), dtype)
        samples.append(DoorSample((x, x), {"weight": x}, expected_error=(NotImplementedError, "weight")))
    return samples


def _half(dtype):
    return dtype != "float32"


def _close(dtype, *, rtol=1e-6, atol=5e-7):
    """Four roundings of a half type, or what the float32 kernels' elementary functions lose."""
    return {"rtol": max(rtol, 4 * _ROUNDOFF[dtype]), "atol": atol}


# ---- one value at a time -------------------------------------------------------------------------------------------

_SHAPES = {"petit": [(), (1,), (7,), (3, 21)], "moyen": [(1_025,), (5, 7, 101)], "grand": [(1_048_579,)],
           "vide": [(0,), (2, 0, 4)]}
_EDGES = np.array([np.nan, np.inf, -np.inf, 0.0, -0.0, 2.0 ** -24, -(2.0 ** -24), 65_504.0, -65_504.0], np.float32)


def _spread(shape, dtype, low, high):
    x = values(shape, dtype, low, high)
    return AsDtype((x.view(np.uint32) & np.uint32(0xFFFF0000)).view(np.float32), dtype) if dtype == "bfloat16" else x


def _pointwise(fn, calls=((),), *, span=8.0, edges=True, refused=True):
    """The samples of a door that answers one value per value, called with each of `calls`; an integer tensor is refused
    when `refused`, and read at float32 otherwise."""
    def build(regime, dtype):
        if dtype not in _FLOATS:
            exact = _reference(fn, np.float32)
            return [DoorSample((values(s, dtype),), {}, exact, rtol=1e-6, atol=5e-7) for s in _SHAPES[regime]]
        samples = [DoorSample((_spread(s, dtype, -span, span), *more), {}, _reference(fn), **_close(dtype))
                   for more in calls for s in _SHAPES[regime]]
        if regime == "petit":
            if edges:
                x = AsDtype(_EDGES, dtype) if dtype == "bfloat16" else _EDGES.astype(dtype)
                if dtype == "bfloat16":     # 65 504 is not one of its values
                    x = AsDtype(np.where(np.abs(_EDGES) == 65_504.0, np.copysign(np.float32(65_536.0), _EDGES), _EDGES),
                                dtype)
                samples += [DoorSample((x, *more), {}, _reference(fn), **_close(dtype)) for more in calls]
            if refused:
                samples.append(_refusal((values((7,), "int32"), *calls[0]), {}, TypeError, "floating"))
        return samples
    return build


def _softplus_ref(x, beta=1.0, threshold=20.0):
    return np.where(x * beta > threshold, x, np.logaddexp(0.0, x * beta) / beta)


def _mish_ref(x):
    return x * np.tanh(np.logaddexp(0.0, x))


def _elu_ref(x, alpha=1.0):
    return np.where(x > 0, x, alpha * np.expm1(np.where(x > 0, 0.0, x))) + 0.0 * np.where(np.isnan(x), x, 0.0)


def _celu_ref(x, alpha=1.0):
    return np.maximum(x, 0.0) + np.minimum(0.0, alpha * np.expm1(np.minimum(x, 0.0) / alpha))


def _gelu_ref(x, approximate="none"):
    return (_gelu_tanh if approximate == "tanh" else _gelu)(x)


def _prelu_ref(x, weight):
    slope = weight.reshape(-1, *(1,) * (x.ndim - 2)) if weight.size > 1 and x.ndim > 1 else weight.reshape(-1)[:1]
    return np.where(x > 0, x, slope * x).reshape(x.shape)


def _prelu(regime, dtype):
    shapes = {"petit": [((7,), 1), ((2, 3, 5), 3), ((2, 3, 5), 1), ((4, 5), 5)],
              "moyen": [((5, 7, 101), 7), ((1_025,), 1)], "grand": [((2, 3, 419, 419), 3)],
              "vide": [((0,), 1), ((2, 3, 0), 3), ((0, 3, 2), 3)]}[regime]
    samples = [DoorSample((_operand(s, dtype), _operand((n,), dtype, start=5)), {}, _reference(_prelu_ref),
                          **_close(dtype)) for s, n in shapes]
    if regime == "petit":
        x = _operand((2, 3, 5), dtype)
        samples += [_refusal((x, _operand((2,), dtype)), {}, ValueError, "prelu"),
                    _refusal((x, _operand((3, 1), dtype)), {}, ValueError, "prelu")]
    return samples


def _glu_ref(x, dim=-1):
    kept, gate = np.split(x, 2, axis=dim)
    return kept * _sigmoid(gate)


def _glu(regime, dtype):
    cases = {"petit": [((8,), -1), ((3, 4, 5), 1), ((6, 5), 0), ((2, 3, 4), -1)],
             "moyen": [((6, 7, 102), -1), ((6, 8, 101), 1)], "grand": [((1_048_580,), 0), ((2, 1_030, 517), 1)],
             "vide": [((0,), -1), ((2, 0, 4), -1), ((2, 0, 4), 1)]}[regime]
    samples = [DoorSample((_operand(s, dtype),), {"dim": d}, _reference(_glu_ref), **_close(dtype)) for s, d in cases]
    if regime == "petit":
        samples += [_refusal((_operand((3, 5), dtype),), {"dim": 1}, ValueError, "even"),
                    _refusal((_operand((3, 4), dtype),), {"dim": 2}, IndexError, "dim"),
                    _refusal((values((4,), "int32"),), {}, TypeError, "floating")]
    return samples


def _dropout_contract(device):
    """Half the entries gone and the others doubled, at every size: a draw has no value to compare, its law does."""
    for shape in ((), (7,), (5, 7, 101), (1_048_579,), (0,), (2, 0, 4)):
        for dtype in ("float16", "float32"):
            x = values(shape, dtype, 1, 3)
            card = nt.Tensor.from_numpy(x, device=device)
            for p, training in ((0.5, False), (0.0, True)):
                assert np.array_equal(F.dropout(card, p, training=training).numpy(), x)
            gone = F.dropout(card, 1.0).numpy()
            assert gone.shape == shape and gone.dtype == x.dtype and not gone.any()
            for p in (0.5, 0.25):
                got = F.dropout(card, p).numpy()
                kept = got != 0
                assert got.shape == shape and got.dtype == x.dtype
                np.testing.assert_allclose(got[kept], x[kept].astype(np.float64) / (1 - p), rtol=2e-3)
                if x.size > 1_000:      # six standard deviations of the count of a fair draw
                    assert abs(kept.mean() - (1 - p)) < 6 * math.sqrt(p * (1 - p) / x.size)
    x = nt.Tensor.from_numpy(values((1_025,), "float32", 1, 3), device=device)
    assert not np.array_equal(F.dropout(x).numpy(), F.dropout(x).numpy())
    for p in (-0.1, 1.5):
        with pytest.raises(ValueError, match="probability"):
            F.dropout(x, p)
    with pytest.raises(NotImplementedError, match="inplace"):
        F.dropout(x, inplace=True)


# ---- along one axis ------------------------------------------------------------------------------------------------

def _softmax_ref(x, dim, dtype=None):
    with np.errstate(invalid="ignore"):
        e = np.exp(x - x.max(axis=dim, keepdims=True)) if x.size else x
        return e / e.sum(axis=dim, keepdims=True) if x.size else x


def _log_softmax_ref(x, dim, dtype=None):
    if not x.size:
        return x
    x = x - x.max(axis=dim, keepdims=True)
    return x - np.log(np.exp(x).sum(axis=dim, keepdims=True))


def _safe_softmax_ref(x, dim, dtype=None):
    return np.nan_to_num(_softmax_ref(x, dim), nan=0.0)


def _along(fn, *, hidden=False):
    def build(regime, dtype):
        cases = {"petit": [((), 0), ((7,), 0), ((3, 5), 1), ((3, 5), 0), ((2, 3, 4), -2)],
                 "moyen": [((5, 7, 101), -1), ((5, 7, 101), 1), ((1_025,), 0)],
                 "grand": [((1_027, 1_031), 1), ((1_027, 1_031), 0), ((1_048_579,), 0)],
                 "vide": [((0,), 0), ((2, 0, 4), 1), ((2, 0, 4), -1)]}[regime]
        near = {"rtol": max(1e-5, 4 * _ROUNDOFF[dtype]), "atol": 2e-6}
        samples = [DoorSample((_operand(s, dtype),), {"dim": d}, _reference(fn), **near) for s, d in cases]
        if regime == "moyen":           # the second call of a shape takes the recorded launch
            samples.append(DoorSample((_operand((5, 7, 101), dtype, start=9),), {"dim": -1}, _reference(fn), **near))
        if regime == "petit":
            x = _operand((3, 5), dtype)
            samples += [_refusal((x,), {}, TypeError, "name the dim"), _refusal((x,), {"dim": 2}, IndexError, "dim")]
            if dtype != "bfloat16":
                row = values((3, 5), dtype)
                row[1, 2:] = -np.inf
                if hidden:              # a row with every entry hidden attends to nothing
                    row[2] = -np.inf
                samples.append(DoorSample((row,), {"dim": 1}, _reference(fn), **near))
        return samples
    return build


def _normalize_ref(x, p=2.0, dim=1, eps=1e-12):
    x = np.abs(x) * np.sign(x)
    size = np.abs(x).max(axis=dim, keepdims=True) if p == np.inf and x.size else \
        (np.abs(x) ** p).sum(axis=dim, keepdims=True) ** (1 / p)
    return x / np.maximum(size, eps)


def _normalize(regime, dtype):
    cases = {"petit": [((3, 5), {}), ((3, 5), {"dim": 0}), ((7,), {"dim": 0}), ((3, 5), {"p": 1.0}),
                       ((2, 3, 4), {"dim": -1, "p": 3.0}), ((3, 5), {"eps": 100.0}), ((3, 5), {"p": math.inf})],
             "moyen": [((5, 7, 101), {}), ((5, 7, 101), {"dim": -1})], "grand": [((1_027, 1_031), {})],
             "vide": [((2, 0, 4), {}), ((0, 3), {}), ((3, 0), {})]}[regime]
    near = {"rtol": max(1e-5, 4 * _ROUNDOFF[dtype]), "atol": 1e-6}
    samples = [DoorSample((_operand(s, dtype),), k, _reference(_normalize_ref), **near) for s, k in cases]
    if regime == "petit":
        zero = np.zeros((2, 3), "float32" if dtype == "bfloat16" else dtype)
        samples += [DoorSample((AsDtype(zero, dtype) if dtype == "bfloat16" else zero,), {}, _reference(_normalize_ref)),
                    _refusal((_operand((3, 5), dtype),), {"out": zero}, NotImplementedError, "out")]
    return samples


# ---- normalisations ------------------------------------------------------------------------------------------------

def _standard(x, axes, eps):
    if not x.size:
        return x
    return (x - x.mean(axis=axes, keepdims=True)) / np.sqrt(x.var(axis=axes, keepdims=True) + eps)


def _by_channel(v, ndim):
    return v.reshape(1, -1, *(1,) * (ndim - 2))


def _affine(y, weight, bias):
    y = y if weight is None else y * weight
    return y if bias is None else y + bias


def _layer_norm_ref(x, normalized_shape, weight=None, bias=None, eps=1e-5):
    rank = 1 if isinstance(normalized_shape, int) else len(normalized_shape)
    return _affine(_standard(x, tuple(range(x.ndim - rank, x.ndim)), eps), weight, bias)


def _near_norm(dtype):
    return {"rtol": max(2e-5, 4 * _ROUNDOFF[dtype]), "atol": max(5e-6, 6 * _ROUNDOFF[dtype])}


def _layer_norm(regime, dtype):
    cases = {"petit": [((3, 5), (5,), "wb"), ((3, 5), (5,), ""), ((2, 3, 4), (3, 4), "wb"), ((7,), 7, "w"),
                       ((2, 3, 4), (4,), "b"), ((3, 1), (1,), "wb")],
             "moyen": [((5, 7, 101), (101,), "wb"), ((5, 7, 101), (7, 101), "")],
             "grand": [((1_027, 1_031), (1_031,), "wb"), ((4, 262_147), (262_147,), "")],
             "vide": [((0, 5), (5,), "wb"), ((2, 0, 4), (4,), ""), ((3, 0), (0,), "")]}[regime]
    samples = []
    for shape, normalized, which in cases:
        of = (normalized,) if isinstance(normalized, int) else normalized
        samples.append(DoorSample((_operand(shape, dtype), normalized, _operand(of, dtype, 3) if "w" in which else None,
                                   _operand(of, dtype, 11) if "b" in which else None), {}, _reference(_layer_norm_ref),
                                  **_near_norm(dtype)))
    return samples


def _rms_norm_ref(x, normalized_shape, weight=None, eps=None):
    if not x.size:
        return x
    y = x / np.sqrt((x * x).mean(axis=-1, keepdims=True) + eps)
    return y if weight is None else y * weight


def _rms_norm(regime, dtype):
    cases = {"petit": [((3, 5), True), ((3, 5), False), ((7,), True), ((2, 3, 4), True)],
             "moyen": [((5, 7, 101), True), ((5, 7, 101), True), ((5, 7, 101), False)],
             "grand": [((1_027, 1_031), True), ((4, 262_147), False)],
             "vide": [((0, 5), True), ((2, 0, 4), False), ((0, 5), True), ((3, 0), False)]}[regime]
    samples = [DoorSample((_operand(s, dtype, start=i), (s[-1],)),
                          {"weight": _operand(s[-1:], dtype, 3) if w else None, "eps": 1e-6}, _reference(_rms_norm_ref),
                          **_near_norm(dtype)) for i, (s, w) in enumerate(cases)]
    if regime == "petit":
        samples.append(_refusal((_operand((2, 3, 4), dtype), (3, 4)), {}, NotImplementedError, "last axis only"))
        default = {"float16": 2.0 ** -10, "bfloat16": 2.0 ** -7, "float32": 2.0 ** -23}[dtype]
        x = _operand((3, 5), dtype)
        samples.append(DoorSample((x, 5), {}, _reference(lambda v, n: _rms_norm_ref(v, n, eps=default))(x, 5),
                                  **_near_norm(dtype)))
    return samples


def _group_norm_ref(x, groups, weight=None, bias=None, eps=1e-5):
    y = _standard(x.reshape(x.shape[0], groups, -1), (2,), eps).reshape(x.shape) if x.size else x
    return _affine(y, *(v if v is None else _by_channel(v, x.ndim) for v in (weight, bias)))


_GROUPED = {"petit": [((2, 4, 5), 2), ((1, 6, 3, 2), 3), ((2, 4, 3), 1), ((1, 4, 2, 2, 2), 4), ((3, 4), 2)],
            "moyen": [((3, 8, 17, 19), 4), ((2, 32, 101), 32)], "grand": [((2, 32, 131, 129), 8)],
            "vide": [((0, 4, 5), 2), ((2, 4, 0), 2)]}


def _group_norm(regime, dtype):
    samples = []
    for shape, groups in _GROUPED[regime]:
        w, b = _operand(shape[1:2], dtype, 3), _operand(shape[1:2], dtype, 11)
        samples += [DoorSample((_operand(shape, dtype), groups, *more), {}, _reference(_group_norm_ref),
                               **_near_norm(dtype)) for more in ((w, b), ())]
    if regime == "petit":
        samples.append(_refusal((_operand((2, 4, 5), dtype), 3), {}, ValueError, "4 channels"))
    return samples


def _statistics_ref(x, groups, eps=1e-5):
    flat = x.reshape(x.shape[0], groups, x.shape[1] // groups * math.prod(x.shape[2:]))
    return [flat.mean(axis=2).astype(np.float32), (1 / np.sqrt(flat.var(axis=2) + eps)).astype(np.float32)]


def _wide_call(fn):
    return lambda *args, **kwargs: fn(*map(_wide, args), **{k: _wide(v) for k, v in kwargs.items()})


def _group_statistics(regime, dtype):
    shapes = _GROUPED[regime] if regime != "vide" else [((0, 4, 5), 2)]
    samples = [DoorSample((_operand(s, dtype), g, 1e-5), {}, _wide_call(_statistics_ref), rtol=2e-5, atol=5e-6)
               for s, g in shapes]
    if regime == "vide":        # no element, no mean
        samples.append(_refusal((_operand((2, 4, 0), dtype), 2, 1e-5), {}, ValueError, "no element"))
    if regime == "petit":
        samples.append(_refusal((_operand((2, 4, 5), dtype), 3, 1e-5), {}, ValueError, "4 channels"))
    return samples


def _partial_sums_ref(x, groups):
    count = x.shape[1] // groups * math.prod(x.shape[2:])
    flat = x.reshape(x.shape[0], groups, count)
    return [flat.sum(axis=2).astype(np.float32), (flat * flat).sum(axis=2).astype(np.float32), count]


def _group_partial_sums(regime, dtype):
    samples = [DoorSample((_operand(s, dtype), g), {}, _wide_call(_partial_sums_ref), rtol=1e-5,
                          atol=1e-5 + 1e-7 * math.prod(s[1:]) / g) for s, g in _GROUPED[regime]]
    if regime == "petit":
        samples.append(_refusal((_operand((2, 4, 5), dtype), 3), {}, ValueError, "group"))
    return samples


def _from_sums_ref(total, squares, count, eps):
    total, squares = (sum(v.astype(np.float64) for v in (t if isinstance(t, list) else [t])) for t in (total, squares))
    mean = total / count
    return [mean.astype(np.float32), (1 / np.sqrt(squares / count - mean ** 2 + eps)).astype(np.float32)]


def _group_from_sums(regime, dtype):
    shapes = {"petit": [(2, 4), (1, 1)], "moyen": [(37, 32)], "grand": [(32_771, 32)], "vide": [(0, 4)]}[regime]
    samples = []
    for shape in shapes:
        total = [values(shape, dtype, -40, 40, start=9 * i) for i in range(3)]
        squares = [t * t / 20 + 30 for t in total]
        samples += [DoorSample((total, squares, 60, 1e-5), {}, _from_sums_ref, rtol=1e-5, atol=1e-6),
                    DoorSample((total[0], squares[0], 20, 1e-5), {}, _from_sums_ref, rtol=1e-5, atol=1e-6)]
    if regime == "petit":
        x = values((2, 4), dtype)
        half = x.astype(np.float16)
        samples += [_refusal((x, x, 0, 1e-5), {}, ValueError, "count"),
                    _refusal(([x, x], [x], 4, 1e-5), {}, ValueError, "sum"),
                    _refusal((half, half, 4, 1e-5), {}, TypeError, "float32")]
    return samples


def _group_apply_ref(x, weight, bias, groups, mean, rstd):
    each = x.shape[1] // groups
    m, r = (_by_channel(np.zeros(0), x.ndim) if not x.size else
            np.repeat(v, each, axis=1).reshape(*x.shape[:2], *(1,) * (x.ndim - 2)) for v in (mean, rstd))
    y = (x - m) * r if x.size else x
    y = _affine(y, *(v if v is None else _by_channel(v, x.ndim) for v in (weight, bias)))
    return [y, mean.astype(np.float32), rstd.astype(np.float32)]


def _group_apply(regime, dtype):
    samples = []
    for shape, groups in _GROUPED[regime]:
        mean, rstd = (values((shape[0], groups), "float32", 0.5, 2, start=s) for s in (1, 7))
        w, b = _operand(shape[1:2], dtype, 3), _operand(shape[1:2], dtype, 11)
        samples += [DoorSample((_operand(shape, dtype), *more, groups, mean, rstd), {}, _wide_call(_group_apply_ref),
                               **_near_norm(dtype)) for more in ((w, b), (None, None))]
    if regime == "petit":
        m = values((2, 3), "float32")
        samples.append(_refusal((_operand((2, 4, 5), dtype), None, None, 3, m, m), {}, ValueError, "4 channels"))
    return samples


def _batch_norm_ref(x, mean, var, weight=None, bias=None, training=False, momentum=0.1, eps=1e-5):
    if not x.size:
        return x
    axes = (0, *range(2, x.ndim))
    if training:
        y = _standard(x, axes, eps)
    else:
        y = (x - _by_channel(mean, x.ndim)) / np.sqrt(_by_channel(var, x.ndim) + eps)
    return _affine(y, *(v if v is None else _by_channel(v, x.ndim) for v in (weight, bias)))


def _batch_norm(regime, dtype):
    shapes = {"petit": [(4, 3), (2, 3, 5), (2, 3, 2, 4), (1, 2, 2, 3, 2)], "moyen": [(3, 7, 11, 13), (2, 5, 1_001)],
              "grand": [(2, 8, 257, 263)], "vide": [(0, 3, 4), (2, 3, 0)]}[regime]
    samples = []
    for shape in shapes:
        c = shape[1:2]
        x, w, b = _operand(shape, dtype), _operand(c, dtype, 3), _operand(c, dtype, 11)
        mean, var = values(c, "float32", -1, 1, 5), values(c, "float32", 0.5, 2, 7)
        calls = [((x, mean, var, w, b), {}), ((x, mean, var), {})]
        if regime != "vide":
            calls += [((x, mean, var, w, b), {"training": True}), ((x, None, None), {"training": True})]
        samples += [DoorSample(a, k, _reference(_batch_norm_ref), **_near_norm(dtype)) for a, k in calls]
    if regime == "petit":
        samples.append(_refusal((_operand((2, 3, 5), dtype), None, None), {}, ValueError, "running_mean"))
    if regime == "vide":        # a batch of nothing has no statistics
        samples.append(_refusal((_operand((0, 3, 4), dtype), None, None), {"training": True}, ValueError, "no element"))
    return samples


# ---- linear maps and lookups ---------------------------------------------------------------------------------------

def _linear_ref(x, weight, bias=None):
    y = x @ weight.T
    return y if bias is None else y + bias


def _linear(regime, dtype):
    cases = {"petit": [((8, 5), (3, 5), True), ((8, 5), (3, 5), False), ((2, 6, 4), (3, 4), True)],
             "moyen": [((33, 65), (37, 65), True), ((5, 7, 101), (19, 101), False)],
             "grand": [((1_027, 1_031), (17, 1_031), True)],
             "vide": [((0, 5), (3, 5), True), ((3, 0), (4, 0), True), ((2, 0, 5), (3, 5), False)]}[regime]
    samples = [_sample(_linear_ref, dtype, [_operand(x, dtype), _operand(w, dtype, 7),
                                            _operand(w[:1], dtype, 3) if b else None],
                       {} if regime == "vide" else {"contract_half": True}, terms=w[1], partial=4.0,
                       stored="float32" if regime == "vide" else dtype) for x, w, b in cases]    # at most 4 rows: wide
    if regime == "petit":
        samples.append(_refusal((_operand((8, 5), dtype), _operand((3, 4), dtype)), {}, (ValueError, RuntimeError), ""))
    return samples


def _embedding(regime, dtype):
    cases = {"petit": [((7,), (5, 3)), ((2, 3), (4, 8)), ((), (4, 3))], "moyen": [((5, 101), (257, 33))],
             "grand": [((1_027, 9), (1_031, 1_025))], "vide": [((0,), (5, 0)), ((2, 0), (0, 4))]}[regime]
    samples = []
    for at, table in cases:
        index = (np.arange(math.prod(at), dtype=np.int64) * 7 % max(table[0], 1)).reshape(at)
        for kind, pad in ((np.int64, None), (np.int32, -1)):
            samples.append(DoorSample((index.astype(kind), _operand(table, dtype)), {"padding_idx": pad},
                                      _reference(lambda i, w, padding_idx: w[i.astype(np.int64)])))
    if regime == "petit":
        i, w = np.zeros((3,), np.int64), _operand((5, 3), dtype)
        samples += [_refusal((i, w), {k: v}, NotImplementedError, k)
                    for k, v in (("max_norm", 1.0), ("sparse", True), ("scale_grad_by_freq", True))]
    if regime == "vide":        # no index read, over a table that holds rows
        samples.append(DoorSample((np.zeros((0,), np.int64), _operand((5, 3), dtype)[:0] if dtype != "bfloat16"
                                   else _operand((0, 3), dtype)), {}, np.zeros((0, 3))))
    return samples


def _nll_ref(x, target, weight=None, ignore_index=-100, reduction="mean"):
    x = x if x.ndim > 1 else x[None]
    target = target.astype(np.int64).reshape(x.shape[:1] + x.shape[2:])
    kept = target != ignore_index
    safe = np.where(kept, target, 0)
    each = (np.ones(x.shape[1]) if weight is None else weight)[safe] * kept
    loss = -np.take_along_axis(x, safe[:, None], axis=1)[:, 0] * each
    if reduction == "none":
        return loss
    return np.asarray(loss.sum() if reduction == "sum" else loss.sum() / each.sum())


def _nll_loss(regime, dtype):
    shapes = {"petit": [(1, 3), (7, 5), (2, 4, 3), (2, 3, 2, 4)], "moyen": [(257, 33), (3, 7, 11, 13)],
              "grand": [(1_027, 1_031), (2, 9, 257, 263)], "vide": [(0, 5), (0, 5, 3), (2, 5, 0)]}[regime]
    near = {"rtol": max(2e-5, 4 * _ROUNDOFF[dtype]), "atol": 1e-6}
    samples = []
    for shape in shapes:
        at = shape[:1] + shape[2:]
        target = (np.arange(math.prod(at), dtype=np.int64) * 7 % shape[1]).reshape(at)
        x, w = _operand(shape, dtype, 3), _spread(shape[1:2], dtype, 0.5, 2)
        for reduction in ("none", "sum", "mean"):
            for more in ({}, {"weight": w, "ignore_index": 1}):
                samples.append(DoorSample((x, target), {**more, "reduction": reduction}, _reference(_nll_ref), **near))
    if regime == "petit":
        x, t = _operand((2, 3), dtype), np.zeros((2,), np.int64)
        samples += [DoorSample((x, t), {"ignore_index": 0}, np.asarray(np.nan)),
                    _refusal((x, t), {"reduction": "max"}, ValueError, "reduction"),
                    _refusal((x, t), {"size_average": True}, NotImplementedError, "size_average"),
                    _refusal((x, np.zeros((3,), np.int64)), {}, ValueError, "target")]
    return samples


# ---- windows -------------------------------------------------------------------------------------------------------

def _windows(x, kernel, stride, padding, dilation, ceil):
    """Each tap of the window as the slice of the input it reads over every output place, NaN where it falls outside,
    with the tap's own coordinates. A last window that would start beyond the left padding and the input is dropped."""
    rank = len(kernel)
    sizes = []
    for n, k, s, p, d in zip(x.shape[-rank:], kernel, stride, padding, dilation):
        out = (n + 2 * p - d * (k - 1) - 1 + (s - 1 if ceil else 0)) // s + 1
        sizes.append(out - 1 if ceil and (out - 1) * s >= n + p else out)
    far = [max((o - 1) * s + d * (k - 1) + 1 - n - p, 0)
           for o, n, k, s, p, d in zip(sizes, x.shape[-rank:], kernel, stride, padding, dilation)]
    wide = np.pad(x, ((0, 0),) * (x.ndim - rank) + tuple(zip(padding, far)), constant_values=np.nan)
    for tap in np.ndindex(*kernel):
        at = [np.arange(o) * s + t * d for o, s, t, d in zip(sizes, stride, tap, dilation)]
        yield at, wide[(..., *np.ix_(*at))]


def _pool_words(rank, kernel, stride, padding, dilation=1):
    kernel = _each(kernel, rank)
    return kernel, kernel if stride is None else _each(stride, rank), _each(padding, rank), _each(dilation, rank)


def _avg_pool_ref(rank):
    def reference(x, kernel, stride=None, padding=0, ceil_mode=False, count_include_pad=True, divisor_override=None):
        kernel, stride, padding, dilation = _pool_words(rank, kernel, stride, padding)
        total = seen = 0.0
        for at, tap in _windows(x, kernel, stride, padding, dilation, ceil_mode):
            total, here = total + np.nan_to_num(tap), np.ones((1,) * rank, bool)
            for axis, (a, n, p) in enumerate(zip(at, x.shape[-rank:], padding)):
                inside = a < n + 2 * p if count_include_pad else (a >= p) & (a < n + p)
                here = here & inside.reshape([-1 if i == axis else 1 for i in range(rank)])
            seen = seen + here
        return total / (seen if divisor_override is None else divisor_override)
    return reference


def _max_pool_ref(rank):
    def reference(x, kernel, stride=None, padding=0, dilation=1, ceil_mode=False, return_indices=False):
        kernel, stride, padding, dilation = _pool_words(rank, kernel, stride, padding, dilation)
        best = where = None
        for at, tap in _windows(x, kernel, stride, padding, dilation, ceil_mode):
            flat = np.zeros((1,) * rank, np.int64)
            for axis, (a, n, p) in enumerate(zip(at, x.shape[-rank:], padding)):
                flat = flat * n + (a - p).reshape([-1 if i == axis else 1 for i in range(rank)])
            tap = np.where(np.isnan(tap), -np.inf, tap)
            if best is None:
                best, where = np.full(tap.shape, -np.inf), np.zeros(tap.shape, np.int64)
            more = tap > best
            best, where = np.where(more, tap, best), np.where(more, flat, where)
        return [best, where] if return_indices else best
    return reference


_AVG2 = {"petit": [((1, 2, 4, 6), (2,), {}), ((2, 1, 5, 5), (3,), {"stride": 2, "padding": 1}),
                   ((2, 1, 5, 5), (3,), {"stride": 2, "padding": 1, "count_include_pad": False}),
                   ((1, 2, 5, 6), ((2, 3),), {"stride": (2, 1), "ceil_mode": True}),
                   ((1, 1, 5, 5), (2,), {"stride": 3, "padding": 1, "ceil_mode": True}),
                   ((1, 1, 4, 4), (2,), {"stride": 3, "padding": 1, "ceil_mode": True, "count_include_pad": False}),
                   ((1, 2, 4, 6), (2,), {"divisor_override": 3})],
         "moyen": [((3, 5, 37, 41), (3,), {"stride": 2, "padding": 1}), ((2, 7, 33, 31), (5,), {"ceil_mode": True})],
         "grand": [((2, 8, 257, 263), (3,), {"stride": 2, "padding": 1})],
         "vide": [((0, 2, 4, 6), (2,), {}), ((2, 0, 4, 6), (2,), {})]}
_AVG1 = {"petit": [((1, 2, 9), (3,), {}), ((2, 11), (2,), {}), ((2, 2, 9), (3,), {"stride": 2, "padding": 1}),
                   ((1, 2, 8), (3,), {"stride": 2, "ceil_mode": True}),
                   ((1, 2, 5), (2,), {"stride": 3, "padding": 1, "ceil_mode": True}),
                   ((2, 2, 9), (3,), {"stride": 2, "padding": 1, "count_include_pad": False})],
         "moyen": [((3, 8, 257), (5,), {"stride": 3, "padding": 2})], "grand": [((2, 8, 65_539), (4,), {"stride": 2})],
         "vide": [((0, 2, 9), (3,), {}), ((2, 0, 9), (3,), {})]}
_MAX2 = {"petit": [((1, 2, 4, 6), (2,), {}), ((2, 1, 5, 5), (3,), {"stride": 2, "padding": 1}),
                   ((1, 2, 5, 6), ((2, 3),), {"stride": (2, 1), "ceil_mode": True}),
                   ((1, 1, 7, 7), (2,), {"stride": 2, "dilation": 3}),
                   ((1, 1, 5, 5), (2,), {"stride": 3, "padding": 1, "ceil_mode": True})],
         "moyen": [((3, 5, 37, 41), (3,), {"stride": 2, "padding": 1}), ((2, 7, 33, 31), (5,), {"ceil_mode": True})],
         "grand": [((2, 8, 257, 263), (3,), {"stride": 2, "padding": 1})],
         "vide": [((0, 2, 4, 6), (2,), {}), ((2, 0, 4, 6), (2,), {})]}
_MAX3 = {"petit": [((1, 2, 2, 4, 4), (2,), {}), ((1, 1, 3, 4, 5), (3,), {"stride": 2, "padding": 1}),
                   ((1, 1, 3, 3, 5), (2,), {"stride": (2, 2, 3), "ceil_mode": True}),
                   ((1, 1, 2, 5, 5), ((1, 2, 2),), {"stride": 3, "padding": (0, 1, 1), "ceil_mode": True})],
         "moyen": [((2, 3, 9, 17, 19), (3,), {"stride": 2, "padding": 1})],
         "grand": [((1, 4, 33, 89, 91), (3,), {"stride": 2, "padding": 1})],
         "vide": [((0, 2, 2, 4, 4), (2,), {}), ((2, 0, 2, 4, 4), (2,), {})]}


def _pool(cases, reference, rank, *, indices=False):
    def build(regime, dtype):
        near = {"rtol": 0.0, "atol": 0.0} if indices else _close(dtype, atol=2e-6)
        samples = [DoorSample((_operand(s, dtype), *a), k, _wide_call(reference(rank)), **near)
                   for s, a, k in cases[regime]]
        if indices:
            samples += [DoorSample((_operand(s, dtype), *a), {**k, "return_indices": True}, _wide_call(reference(rank)))
                        for s, a, k in cases[regime]]
        small = (1, 2, *(3,) * rank)
        if regime == "petit":
            samples += [_refusal((_operand(small, dtype), 4), {}, ValueError, "no window"),
                        _refusal((_operand((3,), dtype), 2), {}, ValueError, "axes")]
        if regime == "vide":        # a window over an empty extent holds no element
            samples.append(_refusal((_operand((1, 2, *(3,) * (rank - 1), 0), dtype), 2), {}, ValueError, "no window"))
        return samples
    return build


def _adaptive_ref(x, output_size):
    sizes = [n if o is None else o for o, n in zip(_each(output_size, 2), x.shape[-2:])]
    for axis, out in zip((-2, -1), sizes):
        n = x.shape[axis]
        x = np.concatenate([x.take(np.arange(i * n // out, -(-(i + 1) * n // out)), axis=axis).mean(axis, keepdims=True)
                            for i in range(out)], axis=axis)
    return x


def _adaptive(regime, dtype):
    cases = {"petit": [((1, 2, 4, 6), 2), ((1, 2, 5, 6), (3, 4)), ((2, 1, 5, 5), 1), ((1, 1, 3, 4), (5, 7)),
                       ((1, 2, 4, 6), (None, 3))],
             "moyen": [((3, 5, 37, 41), (7, 9))], "grand": [((2, 8, 257, 263), (5, 1)), ((2, 8, 257, 263), 1)],
             "vide": [((0, 2, 4, 6), 2), ((2, 0, 4, 6), 1)]}[regime]
    return [DoorSample((_operand(s, dtype), o), {}, _reference(_adaptive_ref), **_close(dtype, rtol=1e-5, atol=5e-6))
            for s, o in cases]


def _unfold_ref(x, kernel, dilation=1, padding=0, stride=1):
    kernel, stride, padding, dilation = _pool_words(2, kernel, stride, padding, dilation)
    taps = [np.nan_to_num(t) for _, t in _windows(x, kernel, stride, padding, dilation, False)]
    out = np.stack(taps, axis=2)
    return out.reshape(x.shape[0], x.shape[1] * len(taps), math.prod(out.shape[3:]))


def _fold_ref(x, output_size, kernel, dilation=1, padding=0, stride=1):
    size = _each(output_size, 2)
    kernel, stride, padding, dilation = _pool_words(2, kernel, stride, padding, dilation)
    places = [(n + 2 * p - d * (k - 1) - 1) // s + 1 for n, k, s, p, d in zip(size, kernel, stride, padding, dilation)]
    out = np.zeros((x.shape[0], x.shape[1] // math.prod(kernel), *(n + 2 * p for n, p in zip(size, padding))))
    blocks = x.reshape(*out.shape[:2], *kernel, *places)
    for tap in np.ndindex(*kernel):
        out[(..., *(slice(t * d, t * d + (o - 1) * s + 1, s) for t, d, o, s in zip(tap, dilation, places, stride)))] += \
            blocks[(slice(None), slice(None), *tap)]
    return out[(..., *(slice(p, p + n) for p, n in zip(padding, size)))]


def _unfold(regime, dtype):
    cases = {"petit": [((1, 2, 4, 5), 2, {}), ((2, 1, 5, 6), (2, 3), {"dilation": 2, "padding": 1, "stride": 2})],
             "moyen": [((2, 3, 33, 31), 3, {"padding": 1, "stride": 2})],
             "grand": [((1, 4, 513, 515), 4, {"stride": 4})], "vide": [((0, 2, 4, 5), 2, {}), ((1, 0, 4, 5), 2, {})]}[regime]
    samples = [DoorSample((_operand(s, dtype), n), k, _reference(_unfold_ref)) for s, n, k in cases]
    if regime == "petit":
        samples.append(_refusal((_operand((1, 2, 3, 3), dtype), 4), {}, ValueError, "no window"))
    return samples


def _fold(regime, dtype):
    cases = {"petit": [((1, 4, 9), (4, 4), 2, {}), ((1, 8, 4), (4, 4), 2, {"stride": 2}),
                       ((1, 4, 12), (5, 4), 2, {"dilation": 2, "padding": 1, "stride": (2, 1)})],
             "moyen": [((2, 27, 272), (33, 31), 3, {"padding": 1, "stride": 2})],
             "grand": [((1, 64, 16_512), (512, 516), 4, {"stride": 4}), ((2, 9, 66_049), (257, 257), 3, {"padding": 1})],
             "vide": [((0, 4, 9), (4, 4), 2, {}), ((1, 0, 9), (4, 4), 2, {})]}[regime]
    samples = [DoorSample((_operand(s, dtype), o, n), k, _reference(_fold_ref), **_close(dtype, atol=3e-6))
               for s, o, n, k in cases]
    if regime == "petit":
        samples.append(_refusal((_operand((1, 4, 8), dtype), (4, 4), 2), {}, ValueError, ""))
    return samples


# ---- resampling ----------------------------------------------------------------------------------------------------

def _resampled(x, size=None, scale_factor=None, mode="nearest", align_corners=None):
    """One axis after the other, over exact fractions of the input's step."""
    rank = x.ndim - 2
    factors = [None] * rank if scale_factor is None else [Fraction(scale_factor)] * rank
    outs = [math.floor(n * f) for n, f in zip(x.shape[2:], factors)] if size is None else _each(size, rank)
    for axis, (n, out, factor) in enumerate(zip(x.shape[2:], outs, factors), start=2):
        step = Fraction(n, out) if factor is None else 1 / factor
        if mode in ("nearest", "nearest-exact"):
            half = Fraction(1, 2) if mode == "nearest-exact" else 0
            x = x.take([min(math.floor((i + half) * step), n - 1) for i in range(out)], axis=axis)
            continue
        if align_corners:
            at = [Fraction(i * (n - 1), max(out - 1, 1)) for i in range(out)]
        else:
            at = [max((i + Fraction(1, 2)) * step - Fraction(1, 2), Fraction(0)) for i in range(out)]
        low = [min(math.floor(a), n - 1) for a in at]
        part = np.array([float(a - b) for a, b in zip(at, low)]).reshape([-1 if i == axis else 1 for i in range(x.ndim)])
        x = x.take(low, axis=axis) * (1 - part) + x.take([min(b + 1, n - 1) for b in low], axis=axis) * part
    return x


def _interpolate(regime, dtype):
    shapes = {"petit": ((1, 2, 7), (1, 2, 4, 6), (1, 1, 2, 4, 4)), "moyen": ((3, 8, 257), (3, 5, 37, 41), (1, 3, 8, 16, 18)),
              "grand": ((1, 2, 524_291), (1, 4, 513, 515), (1, 2, 64, 90, 92)), "vide": ((0, 2, 7), (2, 0, 4, 6),
                                                                                       (0, 1, 2, 4, 4))}[regime]
    words = [{"scale_factor": 2}, {"scale_factor": 0.5}, {"scale_factor": 1.5}]
    samples = []
    for shape in shapes:
        smooth = {3: "linear", 4: "bilinear"}.get(len(shape))
        calls = [{**w, "mode": m} for w in words for m in ("nearest", "nearest-exact")]
        if regime != "grand":
            calls += [{"size": tuple(n + 3 for n in shape[2:]), "mode": m} for m in ("nearest", "nearest-exact")]
        if smooth:
            calls += [{**w, "mode": smooth, "align_corners": a} for w in words
                      for a in (False, True)]
            if regime != "grand":
                calls += [{"size": tuple(n + 3 for n in shape[2:]), "mode": smooth, "align_corners": a}
                          for a in (False, True)]
        for call in calls:
            near = {} if "nearest" in call["mode"] else _close(dtype, rtol=1e-5, atol=1e-5)
            samples.append(DoorSample((_operand(shape, dtype),), call, _reference(_resampled), **near))
    if regime == "petit":
        x = _operand((1, 2, 4, 6), dtype)
        samples += [_refusal((x,), {"scale_factor": 2, "antialias": True}, NotImplementedError, "antialias"),
                    _refusal((x,), {"scale_factor": 2, "recompute_scale_factor": True}, NotImplementedError,
                             "recompute_scale_factor"),
                    _refusal((x,), {"scale_factor": 2, "mode": "cubist"}, RuntimeError, "cubist")]
    return samples


# ---- attention, recurrences ----------------------------------------------------------------------------------------

def _attention_ref(q, k, v, attn_mask=None, is_causal=False, scale=None, enable_gqa=False, k_pre_transposed=None):
    k = np.swapaxes(k, -1, -2) if k_pre_transposed else k
    if enable_gqa:
        k, v = (np.repeat(t, q.shape[-3] // t.shape[-3], axis=-3) for t in (k, v))
    scores = q @ np.swapaxes(k, -1, -2) * (1 / math.sqrt(q.shape[-1]) if scale is None else scale)
    if is_causal:
        scores = np.where(np.tri(*scores.shape[-2:], dtype=bool), scores, -np.inf)
    if attn_mask is not None:
        scores = scores + attn_mask
    if not scores.size:
        return np.zeros((*scores.shape[:-1], v.shape[-1]))
    return _softmax_ref(scores, -1) @ v


def _attention_sample(dtype, q, k, v, mask=None, **more):
    """A boolean mask (True attends) is read as 0 where it attends and minus infinity where it hides. The roundoff of a
    score grows with the scale: past 1 / sqrt(head size) the tolerance grows by the same ratio."""
    steeper = max(1.0, (more.get("scale") or 0.0) * math.sqrt(getattr(q, "shape", q)[-1]))
    def reference(q, k, v, attn_mask=None, **kwargs):
        if attn_mask is not None:
            attn_mask = np.where(attn_mask, 0.0, -np.inf) if attn_mask.dtype == bool else _wide(attn_mask)
        return _attention_ref(_wide(q), _wide(k), _wide(v), attn_mask, **kwargs)
    if mask is not None:
        more["attn_mask"] = mask
    return DoorSample((_operand(q, dtype), _operand(k, dtype, 7), _operand(v, dtype, 19)), more, reference,
                      rtol=max(2e-5, 4 * _ROUNDOFF[dtype]), atol=steeper * max(1e-5, 8 * _ROUNDOFF[dtype]))


def _attention(regime, dtype):
    q, k = {"petit": ((1, 2, 3, 4), (1, 2, 5, 4)), "moyen": ((2, 4, 33, 32), (2, 4, 41, 32)),
            "grand": ((1, 8, 2_051, 64), (1, 8, 2_049, 64)), "vide": ((0, 2, 3, 8), (0, 2, 4, 8))}[regime]
    same = (*q[:2], q[2], q[3])
    size = (q[0], 1, q[2], k[2])
    hide = np.arange(math.prod(size)).reshape(size) % 3 != 1
    bias = AsDtype(np.zeros(size, np.float32) - hide, dtype) if dtype == "bfloat16" else (values(size, dtype))
    samples = [_attention_sample(dtype, q, k, k), _attention_sample(dtype, q, k, k),     # recorded, then replayed
               _attention_sample(dtype, q, same, same, is_causal=True), _attention_sample(dtype, q, k, k, scale=0.25),
               _attention_sample(dtype, q, k, k, hide), _attention_sample(dtype, q, k, k, bias),
               _attention_sample(dtype, q, (k[0], 1, *k[2:]), (k[0], 1, *k[2:]), enable_gqa=True),
               _attention_sample(dtype, q, (*k[:2], k[3], k[2]), k, k_pre_transposed=True)]
    if regime == "vide":
        samples += [_attention_sample(dtype, (1, 2, 0, 8), (1, 2, 0, 8), (1, 2, 0, 8)),
                    _attention_sample(dtype, (1, 2, 0, 8), (1, 2, 0, 8), (1, 2, 0, 8))]
    if regime == "petit":
        one = [_operand(q, dtype)] * 3
        square = [_operand((1, 2, 4, 4), dtype)] * 3
        shared = (_operand(q, dtype), *[_operand((1, 1, 3, 4), dtype)] * 2)
        samples += [_refusal(shared, {}, ValueError, "enable_gqa=True"),
                    _refusal((_operand((1, 3, 3, 4), dtype), one[1], one[2]), {"enable_gqa": True}, ValueError, "whole"),
                    _refusal(square, {}, RuntimeError, "k_pre_transposed"),
                    _refusal(one, {"attn_mask": np.ones((3, 3), np.int32)}, ValueError, "bool or floating-point"),
                    _attention_sample(dtype, *((1, 2, 4, 4),) * 3, k_pre_transposed=False)]
    return samples


def _lstm_ref(x, hx, params, has_biases=True, num_layers=1, bidirectional=False, batch_first=False):
    x, h0, c0 = _wide(x), _wide(hx[0]), _wide(hx[1])
    params = [_wide(p) for p in params]
    x = x[None] if x.ndim == 2 else x if batch_first else x.swapaxes(0, 1)
    ways, each = (2 if bidirectional else 1), (4 if has_biases else 2)
    last_h, last_c = [], []
    for layer in range(num_layers):
        outs = []
        for way in range(ways):
            at = layer * ways + way
            w_in, w_state, *biases = params[at * each:(at + 1) * each]
            h, c, out = h0[at], c0[at], np.zeros((*x.shape[:2], h0.shape[-1]))
            for t in (range(x.shape[1])[::-1] if way else range(x.shape[1])):
                gates = x[:, t] @ w_in.T + h @ w_state.T + sum(biases)
                i, f, g, o = np.split(gates, 4, axis=1)
                c = _sigmoid(f) * c + _sigmoid(i) * np.tanh(g)
                h = out[:, t] = _sigmoid(o) * np.tanh(c)
            outs.append(out)
            last_h.append(h)
            last_c.append(c)
        x = np.concatenate(outs, axis=-1)
    return [x, np.stack(last_h), np.stack(last_c)]


def _lstm_case(dtype, batch, steps, width, hidden, layers=1, **more):
    ways = 2 if more.get("bidirectional") else 1
    params = []
    for at in range(layers * ways):
        shapes = [(4 * hidden, width if at < ways else hidden * ways), (4 * hidden, hidden), (4 * hidden,), (4 * hidden,)]
        params += [_spread(s, dtype, -0.5, 0.5) for s in shapes[:4 if more.get("has_biases", True) else 2]]
    shape = (batch, steps, width) if more.get("batch_first") else (steps, batch, width)
    if batch is None:
        shape, batch = (steps, width), 1
    hx = [_spread((layers * ways, batch, hidden), dtype, -1, 1) for _ in range(2)]
    if layers > 1:
        more["num_layers"] = layers
    return (_operand(shape, dtype), hx, params), more


def _lstm(regime, dtype):
    cases = {"petit": [((1, 3, 2, 2), {}), ((2, 3, 3, 2), {"batch_first": True}), ((2, 3, 2, 2), {"has_biases": False}),
                       ((None, 4, 3, 2), {}), ((1, 3, 2, 2), {"bidirectional": True})],
             "moyen": [((3, 11, 33, 17), {"layers": 2, "bidirectional": True}), ((2, 9, 65, 31), {"batch_first": True})],
             "grand": [((16, 65, 1_025, 24), {"batch_first": True})], "vide": [((0, 3, 2, 2), {})]}[regime]
    near = {"rtol": {"float16": 2e-2, "float32": 2e-4}[dtype], "atol": {"float16": 1e-2, "float32": 1e-5}[dtype]}
    samples = [DoorSample(*_lstm_case(dtype, *a, **k), _lstm_ref, **near) for a, k in cases]
    if regime == "vide":        # a sequence of no step has no last output
        args, more = _lstm_case(dtype, 2, 0, 3, 2)
        samples.append(DoorSample(args, more, expected_error=(ValueError, "length 0"), elements=0))
        samples = [DoorSample(s.args_np, s.kwargs_np, s.reference_fn_or_value, s.expected_error, s.rtol, s.atol, 0)
                   for s in samples]
    if regime == "petit":
        args, more = _lstm_case(dtype, 1, 3, 2, 2, layers=2)
        samples.append(_refusal(args, {**more, "train": True, "dropout": 0.5}, ValueError, "dropout"))
    return samples


def _delta_rule_ref(q, k, v, g, beta, state=None, *, qk_l2norm, eps, scale, compute_dtype):
    """One token after the other: normalise, decay, correct by the error of the read, then read what was written."""
    q, k, v, g, beta = map(_wide, (q, k, v, g, beta))
    shared = v.shape[3 - 1] // q.shape[2]
    s = np.zeros((v.shape[0], v.shape[2], q.shape[3], v.shape[3])) if state is None else _wide(state)
    out = np.zeros(v.shape)
    for t in range(v.shape[1]):
        qt, kt = q[:, t], k[:, t]
        if qk_l2norm:
            qt, kt = (a / np.sqrt((a * a).sum(-1, keepdims=True) + eps) for a in (qt, kt))
        qt, kt = (np.repeat(a, shared, axis=1) for a in (qt * scale, kt))
        s = s * np.exp(g[:, t])[..., None, None]
        error = beta[:, t][..., None] * (v[:, t] - np.einsum("bhij,bhi->bhj", s, kt))
        s = s + kt[..., None] * error[..., None, :]
        out[:, t] = np.einsum("bhij,bhi->bhj", s, qt)
    return [out, s.astype(np.float32)]


def _delta_args(dtype, batch, steps, key_heads, value_heads, dk, dv):
    return (_operand((batch, steps, key_heads, dk), dtype), _operand((batch, steps, key_heads, dk), dtype, 7),
            _operand((batch, steps, value_heads, dv), dtype, 19),
            values((batch, steps, value_heads), "float32", -1, 0, 3),
            values((batch, steps, value_heads), "float32", 0.1, 0.9, 5))


def _delta_rule(cases):
    def build(regime, dtype):
        words = {"qk_l2norm": True, "eps": 1e-6, "compute_dtype": DType.float32}
        near = {"rtol": max(5e-5, 4 * _ROUNDOFF[dtype]), "atol": 2e-5}
        samples = []
        for case in cases[regime]:
            args = _delta_args(dtype, *case)
            b, _, _, hv, dk, dv = case
            state = values((b, hv, dk, dv), "float32", -1, 1, 11)
            samples += [DoorSample(args, {**words, "scale": dk ** -0.5}, _delta_rule_ref, **near),
                        DoorSample((*args, state), {**words, "scale": 1.0}, _delta_rule_ref, **near)]
        words["scale"] = 1.0
        if regime == "petit":
            args = _delta_args(dtype, 1, 1, 2, 2, 4, 4)
            samples += [DoorSample(args, {**words, "qk_l2norm": False, "scale": 0.5}, _delta_rule_ref, **near),
                        _refusal(args, {**words, "compute_dtype": DType.float16}, ValueError, "float32"),
                        _refusal(_delta_args(dtype, 1, 1, 2, 3, 4, 4), words, ValueError, "whole multiple")]
        if regime == "vide":
            samples.append(_refusal(_delta_args(dtype, 1, 0, 1, 2, 4, 4), words, ValueError, "length 0"))
        return samples
    return build


_DELTA = {"petit": [(1, 1, 1, 2, 2, 4)], "moyen": [(4, 1, 2, 4, 32, 64), (16, 1, 2, 2, 32, 32)],
          "grand": [(1, 173, 16, 48, 128, 128)], "vide": [(0, 1, 1, 2, 2, 4)]}
_DELTA_SCAN = {"petit": [(1, 3, 1, 2, 2, 4), (2, 1, 1, 2, 2, 4)], "moyen": [(2, 7, 2, 4, 16, 32), (1, 33, 4, 4, 8, 16)],
               "grand": [(1, 173, 16, 48, 128, 128)], "vide": [(0, 3, 1, 2, 2, 4)]}


def _delta_bare(batch, steps, key_heads, value_heads, dk, dv, device):
    return [nt.Tensor.from_numpy(a, device=device) for a in _delta_args("float32", batch, steps, key_heads, value_heads,
                                                                       dk, dv)]


def _delta_shapes(device):
    for case in ((1, 1, 1, 2, 2, 4), (2, 7, 2, 4, 16, 32), (1, 173, 16, 48, 128, 128)):
        args = _delta_bare(*case, device)
        state = nt.zeros((case[0], case[3], case[4], case[5]), device=device)
        assert tuple(F.gated_delta_rule_shapes(*args)) == case == tuple(F.gated_delta_rule_shapes(*args, state))
        with pytest.raises(ValueError, match="has shape"):
            F.gated_delta_rule_shapes(*args, state[:, :1])
        with pytest.raises(ValueError, match="dimensions"):
            F.gated_delta_rule_shapes(args[0][0], *args[1:])
    with pytest.raises(ValueError, match="whole multiple"):
        F.gated_delta_rule_shapes(*_delta_bare(1, 1, 2, 3, 2, 4, device))
    with pytest.raises(ValueError, match="length 0"):
        F.gated_delta_rule_shapes(*_delta_bare(1, 0, 1, 2, 2, 4, device))


def _delta_dtypes(device):
    f32 = DType.float32
    for kind in (DType.float16, DType.bfloat16, f32):
        assert F.gated_delta_rule_dtypes(kind, kind, kind, f32, f32, f32, f32) == f32
    for given, text in (((DType.int32, f32, f32, f32, f32, f32, f32), "must be one of"),
                        ((f32, f32, f32, DType.float16, f32, f32, f32), "float32"),
                        ((f32, f32, f32, f32, f32, DType.float16, f32), "float32"),
                        ((f32, f32, f32, f32, f32, f32, DType.float16), "is refused")):
        with pytest.raises(ValueError, match=text):
            F.gated_delta_rule_dtypes(*given)


# ---- tiled convolutions and chains ---------------------------------------------------------------------------------

def _tiled_ref(x, weight, bias, sh, sw, ph, pw, dh, dw, groups, tile_factor):
    return _conv_ref(x, weight, bias, (sh, sw), (ph, pw), (dh, dw), groups)


_TILED = {"petit": [((1, 2, 5, 6), (3, 2, 3, 3), True, 1, 1, 1, 2), ((1, 2, 6, 5), (2, 1, 1, 3), False, 1, 0, 2, 3)],
          "moyen": [((2, 8, 37, 33), (12, 8, 3, 3), True, 1, 1, 1, 4), ((1, 8, 61, 33), (8, 1, 5, 5), True, 1, 2, 8, 3),
                    ((1, 8, 61, 33), (12, 8, 3, 3), False, 2, 1, 1, 4)],
          "grand": [((1, 8, 513, 257), (4, 8, 3, 3), True, 1, 1, 1, 4)], "vide": [((0, 2, 5, 6), (3, 2, 3, 3), True, 1, 1, 1, 2)]}


def _conv_args(dtype, x, w, biased):
    return _operand(x, dtype), _operand(w, dtype, 7), _operand(w[:1], dtype, 3) if biased else None


def _tiled_conv2d(regime, dtype):
    return [_sample(_tiled_ref, dtype, (*_conv_args(dtype, x, w, b), s, s, p, p, 1, 1, g, tiles), terms=math.prod(w[1:]),
                    partial=4.0) for x, w, b, s, p, g, tiles in _TILED[regime]]


def _tiled_upsample(regime, dtype):
    """A tensor handed in place of the upsample's proxy is convolved as it is; the proxy's own record upsamples."""
    def reference(x, weight, bias, stride, padding, dilation, transposed, output_padding, groups, tile_factor):
        return _conv_ref(x, weight, bias, stride, padding, dilation, groups)
    samples = [_sample(reference, dtype, (*_conv_args(dtype, x, w, b), s, p, 1, False, 0, g, tiles),
                       {"contract_half": True}, terms=math.prod(w[1:]), partial=4.0)
               for x, w, b, s, p, g, tiles in _TILED[regime]]
    if regime == "petit":
        args = _conv_args(dtype, (1, 2, 5, 6), (3, 2, 3, 3), True)
        samples.append(_refusal((*args, 1, 1, 1, True, 0, 1, 2), {}, ValueError, "transposed"))
    return samples


def _proxy_contract(device):
    proxy = F.make_upsample_proxy_interceptor()
    for shape in ((1, 2, 5, 6), (1, 8, 31, 33), (1, 4, 257, 259)):
        x, w, b = values(shape, "float32"), values((3, shape[1], 3, 3), "float32", start=7), values((3,), "float32")
        card = [nt.Tensor.from_numpy(a, device=device) for a in (x, w, b)]
        for words in ({"scales_h": 2.0, "scales_w": 2.0}, {"output_size": (2 * shape[2], 2 * shape[3])}):
            held = proxy(card[0], **words)
            assert held.shape == held.output_shape == (*shape[:2], 2 * shape[2], 2 * shape[3])
            assert held.ndim == 4 and held.nbytes() == 0 and held.pre_input is card[0]
            want = _conv_ref(x.astype(np.float64).repeat(2, 2).repeat(2, 3), w.astype(np.float64), b, 1, 1)
            for tiles in (1, 3):
                got = F.tiled_upsample_conv2d(held, *card[1:], 1, 1, 1, False, 0, 1, tiles).numpy()
                np.testing.assert_allclose(got, want, rtol=1e-6, atol=1e-4)


def _chain_ref(x, w1, b1, w2, b2, norm, bias, eps):
    y = np.moveaxis(_conv_ref(_silu(_conv_ref(x, w1, b1, 1, 1)), w2, b2, 1, 1), 1, -1)
    return x + np.moveaxis(_rms_norm_ref(y, None, norm, eps) + bias, -1, 1)


def _chain_contract(device):
    """The chain by bands equals the chain whole, for bands taller and shorter than the overlap they ask for."""
    for shape, tiles, halo in (((1, 2, 8, 5), 4, 2), ((1, 2, 8, 5), 4, 3), ((1, 2, 9, 5), 1, 2), ((1, 8, 64, 33), 4, 2),
                               ((1, 8, 512, 257), 8, 2)):
        c = shape[1]
        parts = [values((c, c, 3, 3), "float32", -1, 1), values((c,), "float32", start=3),
                 values((c, c, 3, 3), "float32", -1, 1, 7), values((c,), "float32", start=5), values((c,), "float32", 1, 2),
                 values((c,), "float32", start=9)]
        x = values(shape, "float32")
        want = _chain_ref(*(a.astype(np.float64) for a in (x, *parts)), 1e-6)
        card = [nt.Tensor.from_numpy(a, device=device) for a in (x, *parts)]
        pad = {f"conv{i}_{k}": v for i in (1, 2) for k, v in (("padding", [1, 1]), ("stride", [1, 1]),
                                                             ("dilation", [1, 1]), ("groups", 1))}
        chain = {**pad, **dict(zip(("conv1_weight", "conv1_bias", "conv2_weight", "conv2_bias", "norm_weight",
                                    "post_norm_bias"), card[1:])), "norm_eps": 1e-6, "permute_forward": [0, 2, 3, 1],
                 "permute_backward": [0, 3, 1, 2]}
        got = F.band_streamed_chain(card[0], chain, tiles, halo)
        assert got is card[0]
        np.testing.assert_allclose(got.numpy(), want, rtol=2e-5, atol=2e-5)


def _chain_weights(device):
    given = {n: values((2,), "float32", start=i) for i, n in enumerate(("a.w", "a.b", "b.w", "n.w", "p.b"))}

    def conv(weight, *more):
        words = [{}, {}, {}, *({"type": "list", "value": v} for v in ([2, 1], [0, 1], [1, 2])), {}, {},
                 {"type": "scalar", "value": 4}]
        return {"op_type": "aten::convolution", "input_tensor_ids": ["x", f"param::{weight}", *more],
                "attributes": {"args": words}}
    ops = {"0": conv("a.w", "param::a.b"), "1": conv("b.w"),
           "2": {"op_type": "custom::rms_norm", "input_tensor_ids": ["y", "param::n.w"],
                 "attributes": {"args": [{"type": "scalar", "value": 1e-5}]}},
           "3": {"op_type": "aten::add", "input_tensor_ids": ["z", "param::p.b"]}}
    spec = {"chain_uids": list(ops)}
    got = F.resolve_chain_weights(spec, {"ops": ops}, given)
    for name, key in (("conv1_weight", "a.w"), ("conv1_bias", "a.b"), ("conv2_weight", "b.w"), ("norm_weight", "n.w"),
                      ("post_norm_bias", "p.b")):
        assert got[name] is given[key]
    assert got["conv2_bias"] is None and got["norm_eps"] == 1e-5
    for i in (1, 2):
        assert [got[f"conv{i}_{k}"] for k in ("stride", "padding", "dilation", "groups")] == [[2, 1], [0, 1], [1, 2], 4]
    for missing in ("a.w", "b.w", "n.w"):
        assert F.resolve_chain_weights(spec, {"ops": ops}, {k: v for k, v in given.items() if k != missing}) == {}


# ---- small contracts -----------------------------------------------------------------------------------------------

def _pair(device):
    assert F.pair(3) == (3, 3) and tuple(F.pair((2, 5))) == (2, 5) and tuple(F.pair([0, 1])) == (0, 1)


def _tile_starts(device):
    for extent, tile, stride in ((8, 8, 4), (5, 8, 4), (16, 8, 4), (17, 8, 4), (65_537, 512, 384), (9, 3, 3)):
        want = [0] if tile >= extent else sorted({*range(0, extent - tile + 1, stride), extent - tile})
        assert list(F.tile_starts(extent, tile, stride)) == want


def _tile_window(device):
    for shape, starts, sizes in (((1, 2, 5, 6), (1, 2), (3, 3)), ((1, 2, 5, 6), (3, 4), (4, 5)),
                                 ((1, 4, 7, 33, 31), (2, 30, 20), (3, 8, 16)), ((1, 4, 513, 515), (256, 300), (512, 512))):
        x = values(shape, "float32")
        want = x[(..., *(slice(a, a + n) for a, n in zip(starts, sizes)))]
        far = [n - m for n, m in zip(sizes[-2:], want.shape[-2:])]
        want = np.pad(want, ((0, 0),) * (x.ndim - 2) + tuple((0, n) for n in far), mode="edge")
        got = F.tile_window(nt.Tensor.from_numpy(x, device=device), starts, sizes)
        assert np.array_equal(got.numpy(), want)


def _add_inplace(device):
    for shape in ((), (7,), (5, 7, 101), (1_048_579,), (0,), (2, 0, 4)):
        for dtype in ("float16", "float32"):
            x, y = values(shape, dtype), values(shape, dtype, start=7)
            into = nt.Tensor.from_numpy(x, device=device)
            F.add_inplace(into, nt.Tensor.from_numpy(y, device=device))
            np.testing.assert_allclose(into.numpy(), x.astype(np.float64) + y, rtol=4 * _ROUNDOFF[dtype], atol=1e-6)


def _l2_normalize(device):
    for shape in ((1, 1), (3, 5), (37, 101), (1_027, 1_031), (0, 4)):
        x = values(shape, "float32")
        want = x / np.sqrt((x.astype(np.float64) ** 2).sum(1, keepdims=True))
        np.testing.assert_allclose(F.l2_normalize(x), want, rtol=1e-5, atol=1e-7)
    with pytest.raises(ValueError, match="zero vector"):
        F.l2_normalize(np.zeros((2, 3), np.float32))


def _pool_hidden(device):
    for b, t, h in ((1, 1, 1), (2, 3, 5), (3, 37, 101), (4, 513, 515)):
        x = values((b, t, h), "float32")
        for left in (False, True):      # either padding side
            kept = np.minimum(np.arange(b) + 1, t)
            mask = np.arange(t)[None] >= (t - kept)[:, None] if left else np.arange(t)[None] < kept[:, None]
            mask = mask.astype(np.int64)
            last = np.full(b, t - 1) if left else kept - 1
            want = {"mean": (x.astype(np.float64) * mask[..., None]).sum(1) / kept[:, None], "cls": x[:, 0],
                    "last": x[np.arange(b), last]}
            for kind, value in want.items():
                got = F.pool_hidden(x, mask, kind)
                assert got.dtype == np.float32
                np.testing.assert_allclose(got, value, rtol=1e-5, atol=1e-6)
    x, mask = values((2, 3, 5), "float32"), np.ones((2, 3), np.int64)
    for args, text in (((x, mask, "max"), "is not one of"), ((x, mask[:, :2], "mean"), r"are not \[B, T, H\]"),
                       ((x, mask * 0, "last"), "keep no position")):
        with pytest.raises(ValueError, match=text):
            F.pool_hidden(*args)


def _moe_ref(scores, hidden, gate, up, down, top_k, activation):
    act = {"silu": _silu, "gelu": _gelu, "gelu_tanh": _gelu_tanh}[activation]
    out = np.zeros(hidden.shape)
    for t, row in enumerate(scores):
        chosen = np.argsort(-row)[:top_k]
        for e in chosen:
            out[t] += row[e] / row[chosen].sum() * ((act(hidden[t] @ gate[e].T) * (hidden[t] @ up[e].T)) @ down[e].T)
    return out


def _fused_moe(device):
    """The routed sum against its definition; a backend that reads no pointer out of a tensor refuses by name."""
    def on(a, dtype):
        return nt.Tensor.from_numpy(a.astype(dtype), device=device)
    for tokens, width, inner in ((1, 8, 4), (5, 8, 4), (33, 64, 32), (4_099, 256, 32)):
        scores = values((tokens, 4), "float32", 0.05, 1)
        hidden = values((tokens, width), "float32", -1, 1)
        experts = [[values(s, "float32", -0.5, 0.5, start=13 * e + i) for e in range(4)]
                   for i, s in enumerate(((inner, width), (inner, width), (width, inner)))]
        for dtype, rtol in (("float16", 2e-2), ("float32", 1e-4)):
            args = (on(scores, "float32"), on(hidden, dtype), *([on(w, dtype) for w in part] for part in experts), 2, 4)
            if not backend_loads_pointers_from_memory():
                with pytest.raises(RuntimeError, match="pointer loaded"):
                    F.fused_moe(*args)
                return
            for activation in ("silu", "gelu", "gelu_tanh") if tokens < 4_000 else ("silu",):
                want = _moe_ref(scores.astype(np.float64), hidden.astype(dtype).astype(np.float64),
                                *([w.astype(dtype).astype(np.float64) for w in part] for part in experts), 2, activation)
                got = F.fused_moe(*args, activation=activation).numpy()
                assert got.dtype == np.dtype(dtype)
                np.testing.assert_allclose(got, want, rtol=rtol, atol=rtol * max(np.abs(want).max(), 1e-3))
    none = on(np.zeros((0, 8)), "float32")
    small = [[on(values(s, "float32"), "float32")] * 4 for s in ((4, 8), (4, 8), (8, 4))]
    for lead in ((0,), (2, 0), (0, 3)):
        got = F.fused_moe(on(np.zeros((*lead, 4)), "float32"), on(np.zeros((*lead, 8)), "float16"), *small, 2, 4).numpy()
        assert got.shape == (*lead, 8) and got.dtype == np.float32
    with pytest.raises(ValueError, match="activation"):
        F.fused_moe(none, none, *small, 2, 4, activation="cubic")
    for args in ((None, none), (none, None)):
        with pytest.raises(RuntimeError, match="is None"):
            F.fused_moe(*args, *small, 2, 4)


def _tensor(name, sample_builder, dtypes=_FLOATS):
    return DoorInfo.tensor("nbxtensor.nn.functional", name, dtypes=dtypes, sample_builder=sample_builder)


def _contract(name, check, requires_device=True):
    return DoorInfo.contract("nbxtensor.nn.functional", name, check, requires_device=requires_device)


TABLE = (
    _tensor("selu", _selu),
    _tensor("mse_loss", _mse_loss, ("float16", "float32")),
    _tensor("relu", _pointwise(lambda x: np.where(x < 0, 0.0, x), refused=False)),
    _tensor("leaky_relu", _pointwise(lambda x, s=0.01: np.where(x >= 0, x, s * x), ((), (0.2,)))),
    _tensor("elu", _pointwise(_elu_ref, ((), (0.5,)))),
    _tensor("celu", _pointwise(_celu_ref, ((), (0.5,), (2.0,)))),
    _tensor("gelu", _pointwise(_gelu_ref, ((), ("tanh",)), edges=False)),
    _tensor("silu", _pointwise(_silu, edges=False)),
    _tensor("mish", _pointwise(_mish_ref, edges=False)),
    _tensor("softplus", _pointwise(_softplus_ref, ((), (2.0,), (0.5, 3.0)), span=30.0)),
    _tensor("sigmoid", _pointwise(_sigmoid, refused=False), (*_FLOATS, "int32", "bool")),
    _tensor("tanh", _pointwise(np.tanh, refused=False), (*_FLOATS, "int32", "bool")),
    _tensor("threshold", _pointwise(lambda x, t, v: np.where(x <= t, v, x), ((0.5, -7.0), (-1.0, 0.0)), refused=False)),
    _tensor("prelu", _prelu),
    _tensor("glu", _glu),
    _contract("dropout", _dropout_contract),
    _tensor("softmax", _along(_softmax_ref)),
    _tensor("log_softmax", _along(_log_softmax_ref)),
    _tensor("safe_softmax", _along(_safe_softmax_ref, hidden=True)),
    _tensor("normalize", _normalize),
    _tensor("layer_norm", _layer_norm),
    _tensor("rms_norm", _rms_norm),
    _tensor("group_norm", _group_norm),
    _tensor("group_norm_statistics", _group_statistics),
    _tensor("group_norm_partial_sums", _group_partial_sums),
    _tensor("group_norm_from_sums", _group_from_sums, ("float32",)),
    _tensor("group_norm_apply", _group_apply),
    _tensor("batch_norm", _batch_norm),
    _tensor("linear", _linear),
    _tensor("embedding", _embedding),
    _tensor("nll_loss", _nll_loss),
    _tensor("avg_pool1d", _pool(_AVG1, _avg_pool_ref, 1)),
    _tensor("avg_pool2d", _pool(_AVG2, _avg_pool_ref, 2)),
    _tensor("max_pool2d", _pool(_MAX2, _max_pool_ref, 2, indices=True)),
    _tensor("max_pool3d", _pool(_MAX3, _max_pool_ref, 3, indices=True)),
    _tensor("adaptive_avg_pool2d", _adaptive),
    _tensor("unfold", _unfold),
    _tensor("fold", _fold),
    _tensor("interpolate", _interpolate),
    _tensor("scaled_dot_product_attention", _attention),
    _tensor("lstm", _lstm, ("float16", "float32")),
    _tensor("gated_delta_rule", _delta_rule(_DELTA)),
    _tensor("gated_delta_rule_scan", _delta_rule(_DELTA_SCAN)),
    _contract("gated_delta_rule_shapes", _delta_shapes),
    _contract("gated_delta_rule_dtypes", _delta_dtypes, False),
    _tensor("tiled_conv2d", _tiled_conv2d),
    _tensor("tiled_upsample_conv2d", _tiled_upsample),
    _contract("make_upsample_proxy_interceptor", _proxy_contract),
    _contract("band_streamed_chain", _chain_contract),
    _contract("resolve_chain_weights", _chain_weights, False),
    _contract("pair", _pair, False),
    _contract("tile_starts", _tile_starts, False),
    _contract("tile_window", _tile_window),
    _contract("add_inplace", _add_inplace),
    _contract("l2_normalize", _l2_normalize, False),
    _contract("pool_hidden", _pool_hidden, False),
    _contract("fused_moe", _fused_moe),
)
