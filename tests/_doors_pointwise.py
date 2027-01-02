"""The doors that compute each element on its own (`_door_core.py` says how a record is written).

Every reference is NumPy's, computed in float64 on the very values the door receives, then rounded to the type due. A
rounding error is stated in units of that type's last place (`ulps`), none where IEEE 754 leaves one answer. float64
is not in these lists: one of the two backends holds none, and `test_an_operation_asked_in_fp64_is_computed_in_fp64`
proves it on the other.
"""
from __future__ import annotations

import functools

import numpy as np

from _door_core import AsDtype, DoorInfo, DoorSample, values

FLOATS = ("float32", "float16", "bfloat16")
WHOLE = ("int32", "uint8", "int8", "int16", "int64")
BITS = WHOLE + ("bool",)
ALL = FLOATS + BITS
EPS = {"float16": 2.0**-10, "bfloat16": 2.0**-7}            # every other type is computed in float32
TINY = 2.0**-126                                            # under it a backend may round an arithmetic result to zero
SPECIAL = (np.nan, np.inf, -np.inf, 0.0, -0.0, 1e-40, -1e-40, 1.4e-45, -1.4e-45, 6e-8, -6e-8, 3e-5, 1.0, -1.0, 0.5, -0.5,
           1.5, 2.5, -2.5, 3.0, 7.0, 65504.0, 1e30, -1e30, 3.38e38)
NORMAL = tuple(x for x in SPECIAL if not 0 < abs(x) < TINY)  # a product or a quotient may read a smaller operand as zero
SUBNORMAL = tuple(x for x in SPECIAL if 0 < abs(x) < TINY)
DIVIDED = tuple(x for x in SPECIAL if not 1e30 <= abs(x) < np.inf)          # by DIVISOR: a quotient under 2^46
DIVISOR = tuple(x for x in DIVIDED if x not in SUBNORMAL)

ONE = {"petit": [(), (7,), (3, 21)], "moyen": [(1_025,), (5, 7, 101)], "grand": [(1_048_579,)],
       "vide": [(0,), (2, 0, 4)]}
TWO = {"petit": [((), ()), ((7,), (7,)), ((3, 1, 5), (4, 1)), ((3, 21), ()), ((), (5,))],
       "moyen": [((1_025,), (1_025,)), ((5, 7, 101), (7, 1)), ((101,), (11, 101))],
       "grand": [((1_048_579,), (1_048_579,))], "vide": [((0,), (0,)), ((2, 0, 4), (1, 0, 4))]}


# ---- the values given, and the type due ----------------------------------------------------------------------------

def _bf16(x):
    """`x` at the nearest bfloat16, halves to even, held in float32."""
    with np.errstate(over="ignore", invalid="ignore"):
        bits = np.atleast_1d(np.asarray(x, np.float32)).view(np.uint32)
    near = (bits + 0x7FFF + ((bits >> 16) & 1)) & 0xFFFF0000
    return np.where(np.isnan(x), np.float32(np.nan), near.astype(np.uint32).view(np.float32).reshape(np.shape(x)))


def _as(x, dtype):
    """The array `x` as the door is to receive it in `dtype`."""
    with np.errstate(over="ignore", invalid="ignore"):
        return AsDtype(_bf16(x), "bfloat16") if dtype == "bfloat16" else np.asarray(x).astype(dtype)


def _draw(shape, dtype, low=-3.0, high=3.0, start=0):
    if dtype.startswith("complex"):
        return _join(values(shape, "float64", low, high, start), values(shape, "float64", low, high, start + 7)).astype(dtype)
    if dtype in WHOLE:
        info = np.iinfo(dtype)
        low, high = max(low, info.min), min(high, info.max)
    return _as(values(shape, "float32" if dtype == "bfloat16" else dtype, low, high, start), dtype)


def _wide(x):
    """An operand in the type its reference is computed in."""
    x = getattr(x, "values", x)
    if not isinstance(x, (np.ndarray, np.generic)):
        return x                                            # a Python number, or an option's word
    return x.astype(np.complex128 if x.dtype.kind == "c" else np.float64)


def _due(dtype, fn, *, own=False, result=None):
    """The reference `fn` of the sample's operands: in float64 rounded to `dtype` (float32 for a whole number or a
    boolean); in the operands' own whole type when `own`; of type `result` when the door always answers in one."""
    def reference(*args, **kwargs):
        with np.errstate(all="ignore"):
            if own and dtype in BITS:
                return np.asarray(fn(*args, **kwargs)).astype(result or dtype)
            out = np.asarray(fn(*map(_wide, args), **{k: _wide(v) for k, v in kwargs.items()}))
            if result:
                return out.astype(result)
            if dtype == "complex64" and out.dtype.kind == "f":
                return out.astype(np.float32)               # a real number read from complex ones
            return out.astype(np.float32) if dtype in BITS else _bf16(out).astype(np.float64) if dtype == "bfloat16" else out
    return reference


def _close(dtype, ulps, atol=0.0):
    """The error allowed: `ulps` units of the last place, and `atol` such units of 1. `atol=None`: no error at all but
    a result under TINY, which may be a zero."""
    eps = EPS.get(dtype, 2.0**-23)
    return {"rtol": ulps * eps, "atol": (atol or 0.0) * eps + (TINY if ulps or atol or atol is None else 0.0)}


def _refused(*args, error=TypeError, says="", **kwargs):
    return DoorSample(args, kwargs, expected_error=(error, says))


# ---- builders ------------------------------------------------------------------------------------------------------

NOT_REAL = [_refused(np.ones(3, np.complex64))]
NOT_REALS = [_refused(np.ones(3, np.complex64), np.ones(3, np.complex64)), _refused(np.ones(3, np.complex64), 2),
             _refused(np.ones(3, np.float32), np.ones(3, np.complex64))]


def _unary(fn, low=-3.0, high=3.0, *, ulps=0.0, atol=0.0, own=False, result=None, special=SPECIAL, refused=(),
           complex_ulps=None, complex_cross=True):
    def build(regime, dtype):
        units = complex_ulps if complex_ulps and dtype == "complex64" else ulps
        given = [_draw(s, dtype, low, high, 11 * i) for i, s in enumerate(ONE[regime])]
        if regime == "petit":
            if dtype in FLOATS:
                given.append(_as(special, dtype))
            elif dtype in WHOLE:
                info = np.iinfo(dtype)
                given.append(np.array([info.min, info.min + 1, 0, 1, info.max] if own or result else [0, 1, 2], dtype))
            elif dtype == "complex64" and complex_cross:
                given.append(_complex_cross((np.nan, np.inf, -np.inf, 0.0, -0.0, 1.5, -2.5)))
        want = _due(dtype, fn, own=own, result=result)
        found = [DoorSample((x,), reference_fn_or_value=want, **_close(dtype, units, atol)) for x in given]
        return found + (list(refused) if regime == "petit" else [])
    return build


def _complex_cross(parts):
    parts = np.array(parts, np.float32)
    out = np.empty((parts.size, parts.size), np.complex64)
    out.real, out.imag = parts[:, None], parts
    return out


def _binary(fn, low=-3.0, high=3.0, *, second=None, ulps=0.0, atol=0.0, own=False, result=None, cross=SPECIAL,
            cross_second=None, complex_atol=None, numbers=(2, 1.5), mixed=True, refused=(), **kwargs):
    """`second`: the range of the second operand when it is not the first's. `cross`: special values met two by two,
    with `cross_second` when the second operand takes others. `complex_atol`: `atol` for complex operands.
    `numbers`: the second operand as a Python number. `mixed`: two operands of different types."""
    def build(regime, dtype):
        close = functools.partial(_close, ulps=(24 if complex_atol and dtype == "complex64" else ulps),
                                  atol=complex_atol if dtype == "complex64" else atol)
        lo, hi = second or (low, high)
        given = [(_draw(s, dtype, low, high, 11 * i), _draw(t, dtype, lo, hi, 101 + 13 * i))
                 for i, (s, t) in enumerate(TWO[regime])]
        want = _due(dtype, fn, own=own, result=result)
        found = [DoorSample(pair, kwargs, want, **close(dtype)) for pair in given]
        if regime != "petit":
            return found
        if dtype in FLOATS and cross:
            met = np.array(cross)[:, None], np.array(cross_second or cross)
            found.append(DoorSample((_as(met[0], dtype), _as(met[1], dtype)), kwargs, want, **close(dtype)))
        x = _draw((3, 7), dtype, low, high, 5)
        for n in numbers:
            if isinstance(n, float) and dtype in BITS:
                due = _due("float32", fn, result=result or "float32")
            elif dtype == "bool":
                continue
            else:
                due = want
            if dtype != "bool":
                found.append(DoorSample((x, n), kwargs, due, **close("float32" if dtype in BITS else dtype)))
        if mixed and dtype == "int32":
            found.append(DoorSample((x, _draw((7,), "float32", lo, hi, 31)), kwargs,
                                    _due("float32", fn, result=result or "float32"), **close("float32")))
        if mixed and dtype == "float16":
            found.append(DoorSample((x, _draw((3, 1), "float32", lo, hi, 31)), kwargs,
                                    _due("float32", fn, result=result or "float32"), **close("float32")))
        return found + list(refused)
    return build


def _ternary(fn, *, atol=0.0, complex_atol=24, own=False, kwargs=({},), weight=False, second=(0.5, 3.0)):
    """Three operands, broadcast. `weight`: the third may be a Python number, in [0, 1)."""
    shapes = {"petit": [((), (), ()), ((7,), (7,), (7,)), ((3, 1, 5), (4, 1), (5,)), ((3, 21), (), (21,))],
              "moyen": [((1_025,),) * 3, ((5, 7, 101), (7, 1), (5, 1, 101))], "grand": [((1_048_579,),) * 3],
              "vide": [((0,),) * 3, ((2, 0, 4), (1, 0, 4), (0, 1))]}

    def build(regime, dtype):
        lo, hi = (0.0, 1.0) if weight else second
        want, found = _due(dtype, fn, own=own), []
        close = _close(dtype, 2, complex_atol if dtype == "complex64" else atol)
        for i, (a, b, c) in enumerate(shapes[regime]):
            args = (_draw(a, dtype, -3, 3, 11 * i), _draw(b, dtype, -3, 3, 101 + 13 * i), _draw(c, dtype, lo, hi, 211 + 17 * i))
            found += [DoorSample(args, kw, want, **close) for kw in kwargs]
            if weight:
                found += [DoorSample((*args[:2], w), {}, want, **close) for w in (0.25, 0.75, 1.0)]
        if regime == "petit" and dtype in FLOATS:
            met = np.array([np.nan, np.inf, -np.inf, 0.0, 1.5])
            found.append(DoorSample((_as(met[:, None], dtype), _as([1.0, np.nan, -2.0], dtype)[:, None, None]
                                     if dtype != "bfloat16" else AsDtype(_bf16([1.0, np.nan, -2.0])[:, None, None], dtype),
                                     _as([0.5, 1.0], dtype)), {}, want, **close))
        return found
    return build


# ---- references NumPy does not have under that name ----------------------------------------------------------------

def _erf(x):
    """Taylor's series under 2, Lentz's continued fraction of erfc above: both to the last places of float64."""
    x = np.atleast_1d(np.asarray(x, np.float64))
    a = np.minimum(np.abs(np.nan_to_num(x, nan=0.0)), 7.0)
    near, term, total = np.minimum(a, 2.0), np.minimum(a, 2.0), np.minimum(a, 2.0)
    for n in range(1, 60):
        term = term * -(near * near) / n
        total = total + term / (2 * n + 1)
    far, tail = np.maximum(a, 2.0), np.zeros_like(a)
    for k in range(80, 0, -1):
        tail = (k / 2) / (far + tail)
    beyond = 1.0 - np.exp(-far * far) / (np.sqrt(np.pi) * (far + tail))
    out = np.copysign(np.where(a < 2.0, 2.0 / np.sqrt(np.pi) * total, beyond), x)
    return np.where(np.isnan(x), np.nan, out)


def _shaped(fn):
    return lambda x, *rest: fn(x, *rest).reshape(np.shape(x))


def _sigmoid(x):
    return np.where(x < 0, np.exp(np.minimum(x, 0)) / (1 + np.exp(np.minimum(x, 0))), 1 / (1 + np.exp(-np.maximum(x, 0)))) \
        if np.ndim(x) or not np.isnan(x) else np.asarray(x)


def _angle(x):
    return np.arctan2(x.imag, x.real) if np.iscomplexobj(x) else np.where(np.isnan(x), x, np.where(x < 0, np.pi, 0.0))


def _whole_divide(rounded):
    """The quotient of whole numbers in their own type, `rounded` ("floor" or "trunc")."""
    def quotient(x, y, **_):
        if np.asarray(x).dtype.kind not in "iu" and not isinstance(x, int):
            return np.floor_divide(x, y) if rounded == "floor" else np.trunc(np.divide(x, y))
        down = np.floor_divide(x, y)
        return down if rounded == "floor" else np.where((down < 0) & (down * y != x), down + 1, down)
    return quotient


def _addcdiv(x, a, b, value=1):
    return x + value * np.divide(a, b)


def _addcmul(x, a, b, value=1):
    return x + value * a * b


def _lerp(x, end, w):
    """From the nearer end, as the door's two formulas do: they part at an infinity only."""
    return np.where(np.abs(w) < 0.5, x + w * (end - x), end - (end - x) * (1 - w))


def _clamp(x, min=None, max=None):
    x = np.asarray(x)
    out = x if min is None else np.maximum(x, min)
    return out if max is None else np.minimum(out, max)


# ---- doors whose arguments no shared builder writes ----------------------------------------------------------------

def _clamps(regime, dtype):
    bounds = [{"min": -1, "max": 2}, {"min": 1}, {"max": 1}, {"min": 2, "max": -1}] if dtype in WHOLE else \
             [{"min": -1.5, "max": 2.0}, {"min": -0.25}, {"max": 0.5}, {"min": 1.0, "max": -1.0}, {"min": float("nan")}]
    if dtype == "uint8":
        bounds = [{"min": 1, "max": 2}, {"min": 1}, {"max": 1}]
    given = [_draw(s, dtype) for s in ONE[regime]] + ([_as(SPECIAL, dtype)] if regime == "petit" and dtype in FLOATS else [])
    want = _due(dtype, _clamp, own=True)
    found = [DoorSample((x,), kw, want) for x in given for kw in bounds]
    found += [DoorSample((x,), {"min": _draw(np.shape(getattr(x, "values", x)), dtype, -2, 0, 5),
                                "max": _draw(np.shape(getattr(x, "values", x)), dtype, 0, 2, 9)}, want) for x in given]
    if dtype == "int32":
        found += [DoorSample((x, -1.5, 1.5), {}, _due("float32", _clamp, result="float32")) for x in given]
    if regime == "petit":
        found += [_refused(given[0], error=ValueError, says="min and max"), _refused(np.ones(3, np.complex64), 0, 1)]
    return found


def _nan_to_num(regime, dtype):
    def fn(x, nan=0.0, posinf=None, neginf=None):
        top = {"float16": 65504.0, "bfloat16": float(_bf16(3.38953139e38)),
               "float32": float(np.finfo(np.float32).max)}.get(dtype, float(np.finfo(np.float32).max))
        if np.iscomplexobj(x):
            return _join(fn(x.real, nan, posinf, neginf), fn(x.imag, nan, posinf, neginf))
        x = np.where(np.isnan(x), nan, x)
        return np.where(x == np.inf, top if posinf is None else posinf,
                        np.where(x == -np.inf, -top if neginf is None else neginf, x))
    given = [_draw(s, dtype) for s in ONE[regime]]
    if dtype in BITS:
        return [DoorSample((x,), {}, x) for x in given]
    if regime in ("moyen", "grand"):
        for x in given:
            flat = getattr(x, "values", x).reshape(-1)
            flat[::7], flat[3::11], flat[5::13] = np.nan, np.inf, -np.inf
    if regime == "petit":
        given.append(_complex_cross((np.nan, np.inf, -np.inf, -0.0, 1.5)) if dtype == "complex64" else _as(SPECIAL, dtype))
    return [DoorSample((x,), kw, _due(dtype, fn)) for x in given
            for kw in ({}, {"nan": -1.5, "posinf": 9.0}, {"nan": 2.0, "posinf": 3.0, "neginf": -4.0})]


def _bucketize(regime, dtype):
    shapes = {"petit": [((), 5), ((7,), 1), ((3, 21), 9), ((4,), 0)], "moyen": [((1_025,), 1_024), ((5, 7, 101), 17)],
              "grand": [((1_048_579,), 4_097)], "vide": [((0,), 0), ((2, 0, 4), 0)]}[regime]
    found = []
    for i, (s, n) in enumerate(shapes):
        edges = np.sort(getattr(e := _draw((n,), dtype, -3, 3, 7 * i), "values", e))
        pairs = [(_draw(s, dtype, -4, 4, 50 * i), _as(edges, dtype))]
        if regime == "petit" and i == 0 and dtype in FLOATS:
            pairs.append((_as(SPECIAL, dtype), _as([-np.inf, -1.0, -1e-40, 0.0, 1e-40, 1.0, 2.5, np.inf], dtype)))
        if regime == "petit" and i == 1 and dtype == "int32":       # two types: compared in the wider one
            pairs.append((_draw((9,), dtype), np.array([-2.5, -0.5, 0.5, 2.0], np.float32)))
        for x, b in pairs:
            for right in (False, True):
                for narrow in (False, True):
                    def want(x, b, *, out_int32, right):
                        found = np.searchsorted(getattr(b, "values", b), getattr(x, "values", x), "right" if right else "left")
                        return np.asarray(found).astype(np.int32 if out_int32 else np.int64)
                    found.append(DoorSample((x, b), {"out_int32": narrow, "right": right}, want))
    if regime == "petit":
        found.append(_refused(np.zeros(3, np.float32), np.zeros((2, 2), np.float32), error=ValueError))
        found += NOT_REALS[::2]
    return found


def _isin(regime, dtype):
    shapes = {"petit": [((), 3), ((7,), 1), ((3, 21), 5)], "moyen": [((1_025,), 33), ((5, 7, 101), 4)],
              "grand": [((1_048_579,), 5)], "vide": [((0,), 0), ((2, 0, 4), 0)]}[regime]
    found = []
    for i, (s, n) in enumerate(shapes):
        x = _draw(s, dtype, -50, 50, 3 * i)
        pool = np.resize(getattr(x, "values", x).reshape(-1)[::2], n)
        pairs = [(x, _as(pool, dtype))]
        if regime == "petit" and i == 0 and dtype in FLOATS:
            pairs.append((_as(SPECIAL, dtype), _as([0.0, np.nan, 1e-40, np.inf, 2.5], dtype)))
        if regime == "petit" and i == 0 and dtype == "int64":       # whole numbers float64 itself cannot tell apart
            pairs.append((2**62 + np.arange(7), np.array([2**62 + 1, 2**62 + 4])))
        for invert in (False, True):
            found += [DoorSample(pair, {"invert": invert}, lambda x, t, invert: np.isin(
                getattr(x, "values", x), getattr(t, "values", t), invert=invert)) for pair in pairs]
        if regime == "petit":
            found.append(DoorSample((x, _as(np.unique(pool), dtype)), {"assume_unique": True}, lambda x, t,
                                    assume_unique: np.isin(
                getattr(x, "values", x), getattr(t, "values", t))))
    return found


def _fill_where(regime, dtype):
    found = []
    for i, (s, m) in enumerate({**TWO, "petit": [((), ()), ((7,), (7,)), ((3, 4, 5), (4, 1)), ((3, 21), ())]}[regime]):
        if regime == "moyen" and i == 2:
            s, m = m, s
        x, mask = _draw(s, dtype, start=11 * i), values(m, "bool", start=29 * i)
        pairs = [(x, mask)]
        if regime == "petit" and i == 1 and dtype in FLOATS:
            pairs.append((_as(SPECIAL, dtype), np.arange(len(SPECIAL)) % 3 == 0))
        for value in ((True, False) if dtype == "bool" else (2, 0) if dtype in WHOLE else (1.5, float("-inf"), float("nan"))
                      if dtype in FLOATS else (1.5, 2.0 - 1.0j)):
            found += [DoorSample((*pair, value), {}, _due(dtype, lambda x, m, v: np.where(m, v, x), own=True)) for pair in pairs]
    return found


def _complex(regime, dtype):
    out = np.complex64
    found = [DoorSample((_draw(s, dtype), _draw(t, dtype, start=77)), {},
                        lambda re, im: _join(_wide(re), _wide(im)).astype(out)) for s, t in TWO[regime]]
    if regime == "petit":
        met = np.array([np.nan, np.inf, -np.inf, 0.0, -0.0, 1e-40, 1.5])
        found.append(DoorSample((_as(met[:, None], dtype), _as(met, dtype)), {},
                                lambda re, im: _join(_wide(re), _wide(im)).astype(out)))
    return found


def _join(re, im):
    re, im = np.broadcast_arrays(re, im)
    out = np.empty(re.shape, np.complex128)
    out.real, out.imag = re, im
    return out


def _parts(fn, real_too=False, refused=()):
    """Doors that read the parts of a complex tensor."""
    def build(regime, dtype):
        found = [DoorSample((_draw(s, dtype),), {}, fn) for s in ONE[regime]]
        if regime == "petit":
            if dtype == "complex64":
                found.append(DoorSample((_complex_cross((np.nan, np.inf, 0.0, -0.0, 1e-40, -2.5)),), {}, fn))
            found += refused
        return found
    return build


def _part(fn):
    return lambda regime, dtype: _parts(_due(dtype, fn, own=True))(regime, dtype)


def _view_as_complex(regime, dtype):
    shapes = {"petit": [(2,), (7, 2), (3, 5, 2)], "moyen": [(1_031, 2), (5, 7, 101, 2)], "grand": [(524_309, 2)],
              "vide": [(0, 2), (2, 0, 4, 2)]}[regime]
    out = "complex128" if dtype == "float64" else "complex64"
    found = [DoorSample((values(s, dtype),), reference_fn_or_value=lambda x: _join(x[..., 0], x[..., 1]).astype(out))
             for s in shapes]
    if regime == "petit":
        found.append(DoorSample((np.array([[np.nan, 1.0], [-0.0, np.inf], [6e-8, -2.5]], dtype),),
                                reference_fn_or_value=lambda x: _join(x[..., 0], x[..., 1]).astype(out)))
        found += [_refused(np.zeros((3, 2), refused), says=refused) for refused in ("int32", "bool", "complex64")]
        found += [_refused(np.zeros((), dtype), error=RuntimeError), _refused(np.zeros((2, 3), dtype), error=RuntimeError)]
    return found


def _shifts(fn):
    def build(regime, dtype):
        info = np.iinfo(dtype)
        low, high, found = max(info.min, -2**31), min(info.max, 2**31), []
        for i, (s, t) in enumerate(TWO[regime]):
            found.append(DoorSample((_draw(s, dtype, low, high, 11 * i), _draw(t, dtype, 0, info.bits, 101 + i)), {},
                                    lambda x, y: np.asarray(fn(x, y)).astype(dtype)))
        if regime == "petit":
            found.append(DoorSample((_draw((3, 7), dtype, low, high), 3), {}, lambda x, n: fn(x, x.dtype.type(n))))
            found += [_refused(np.ones(3, a), np.ones(3, b)) for a, b in
                      (("float32", "int32"), ("int32", "float32"), ("bool", "bool"), ("complex64", "int32"))]
        return found
    return build


NO_BITS = tuple(_refused(np.ones(3, a), np.ones(3, b)) for a, b in
                (("float32", "float32"), ("int32", "float32"), ("float16", "int32"), ("complex64", "complex64")))


def _bits(fn):
    def build(regime, dtype):
        info = None if dtype == "bool" else np.iinfo(dtype)
        low, high = (0, 1) if info is None else (max(info.min, -2**31), min(info.max, 2**31))
        return _binary(fn, low, high, own=True, numbers=(3,), mixed=False, refused=NO_BITS)(regime, dtype)
    return build


def _bitwise_not(regime, dtype):
    info = None if dtype == "bool" else np.iinfo(dtype)
    low, high = (0, 1) if info is None else (max(info.min, -2**31), min(info.max, 2**31))
    return _unary(np.bitwise_not, low, high, own=True,
                  refused=[_refused(np.ones(3, t)) for t in ("float32", "float16", "complex64")])(regime, dtype)


def _also(build, more):
    """`build`, and the samples `more(dtype)` adds to the small regime."""
    return lambda regime, dtype: [*build(regime, dtype), *(more(dtype) if regime == "petit" else ())]


def _alpha(fn):
    """`alpha`, a factor of the second operand."""
    def more(dtype):
        if dtype == "bool":
            return []
        x, y = _draw((3, 7), dtype, 0, 9), _draw((7,), dtype, 0, 3, 50)
        alpha = 2 if dtype in WHOLE else -1.5
        return [DoorSample((x, y), {"alpha": alpha}, _due(dtype, lambda a, b, alpha: fn(a, alpha * b), own=True),
                           **_close(dtype, 1, 8))]
    return more


def _rounding(dtype):
    if dtype == "complex64":
        return [_refused(np.ones(3, dtype), np.ones(3, dtype), rounding_mode=mode) for mode in ("floor", "trunc")]
    x, y = (_draw((3, 21), dtype, -99, 99), _draw((21,), dtype, 1, 9, 40))
    return [DoorSample((x, y), {"rounding_mode": None}, _due(dtype, lambda a, b, rounding_mode: np.divide(a, b)),
                       **_close(dtype, 1)),
            *(DoorSample((x, y), {"rounding_mode": mode}, _due(dtype, _whole_divide(mode), own=True))
              for mode in ("floor", "trunc")
              if dtype != "bool")]


def _bases(dtype):
    """A Python number raised to a tensor."""
    if dtype == "complex64":
        exps = np.array([0.0 + 0.0j, 1.0 + 0.0j, 0.5 + 1.5j, -1.0 + 0.5j, 0.0 + 2.0j, 2.0 - 1.0j], np.complex64)
        return [DoorSample((base, exps), {}, _due(dtype, np.power), **_close(dtype, 24, 64))
                for base in (2.0, -2.0, 0.0, 1.0, 1.5 - 0.5j)]
    return [] if dtype in BITS else [
        DoorSample((base, _as([-2.0, -1.0, -0.5, -0.0, 0.0, 0.5, 1.0, 3.0, np.inf, -np.inf, np.nan], dtype)), {},
                   _due(dtype, np.power), **_close(dtype, 2)) for base in (2.0, 0.5, 0.0, -2.0, 1.0)]


def _exponents(dtype):
    """A tensor raised to a Python number: NumPy's own table of IEEE 754's special cases."""
    if dtype == "complex64":
        pts = np.array([0.0 + 0.0j, 1.0 + 0.0j, -2.0 + 0.0j, 1.5 + 2.0j, -1.0 - 1.5j, 0.0 + 2.5j], np.complex64)
        return [DoorSample((pts, n), {}, _due(dtype, np.power), **_close(dtype, 24, 64))
                for n in (0, 1, 2, -1, 0.5, 1.5 + 0.5j, -0.5 + 1.0j)]
    if dtype in BITS:
        return [DoorSample((_draw((9,), dtype, -5, 6), n), {}, _due(dtype, lambda x, n: np.asarray(x ** n), own=True))
                for n in (0, 1, 2, 3) if dtype != "bool"]

    def power(x, n):                                        # the number is read in float32 too; as an array, because
        return np.power(x, np.full_like(x, np.float32(n)))  # NumPy may take a lone 0.5 for a square root: NaN at -inf

    due = _due(dtype, power)
    return [DoorSample((_as(SPECIAL, dtype), n), {}, due, **_close(dtype, 2))
            for n in (0, 1, 2, 3, -1, -2, -3, 0.5, -0.5, 1.5, 2.2, 11, -9.0, float("inf"), float("nan"))]


def _subnormals(fn):
    """Operands under TINY, met by values that leave the result under it or whole."""
    def more(dtype):
        small, by = np.array(SUBNORMAL)[:, None], np.array([1.0, -1.0, 0.5, 3.0])
        return [DoorSample((_as(small, dtype), _as(by, dtype)), {}, _due(dtype, fn), **_close(dtype, 0, None))] \
            if dtype in ("float32", "bfloat16") else []
    return more


def _other_types(fn, kwargs, whole):
    """Three operands of whole numbers (`whole`: the type due), then of three types, met in the widest."""
    def more(dtype):
        if dtype != "float32":
            return []
        given = [_draw(s, "int32", lo, 9, 7 * lo + 40) for s, lo in (((3, 7), -9), ((7,), -5), ((3, 1), 1))]
        mixed = _draw((3, 7), "float16"), _draw((7,), "float32", start=9), _draw((3, 1), "bfloat16", 1, 3)
        return [*(DoorSample(tuple(given), kw, _due("int32" if whole == "int32" else "float32", fn, own=True,
                                                    result="float32" if whole != "int32" else None), **_close("float32", 2, 64))
                  for kw in kwargs),
                DoorSample(mixed, {}, _due("float32", fn), **_close("float32", 2, 12))]
    return more


def _complex_pow_more(dtype):
    """Complex pow edge cases: mixed complex/real/int operands and 0**w rules."""
    if dtype != "complex64":
        return []
    zc = _draw((3, 7), "complex64", 0.5, 3.0, 13)
    rf = _draw((7,), "float32", 0.5, 3.0, 29)
    ri = _draw((7,), "int32", 0, 4, 41)
    zeros_z = np.array([0.0 + 0.0j, 0.0 + 0.0j, 0.0 + 0.0j, 0.0 + 0.0j, 1.0 + 2.0j], np.complex64)
    edge_w = np.array([0.0 + 0.0j, 1.0 + 0.0j, 0.5 + 2.0j, -1.0 + 0.0j, 0.0 + 0.0j], np.complex64)
    zero_neg_w = np.array([0.0 + 1.0j, -1.0 + 2.0j], np.complex64)
    zeros_2 = np.array([0.0 + 0.0j, 0.0 + 0.0j], np.complex64)
    pairs = [
        (zc, rf), (rf, zc), (zc, ri), (ri, zc),
        (rf, 1.5 - 0.5j), (ri, 1.5 - 0.5j),
        (zeros_z, edge_w), (zeros_2, zero_neg_w),
    ]
    return [DoorSample(pair, {}, _due("complex64", np.power), **_close("complex64", 24, 64)) for pair in pairs]


def _complexes(fn, *, atol=24, result=None, specials=False):
    """A complex tensor and a real one, in both orders; a complex number, beside a complex tensor and beside a real one;
    when `specials`, zeros, infinities and NaNs of either part met two by two."""
    def more(dtype):
        if dtype != "complex64":
            return []
        x, y = _draw((3, 7), dtype), _draw((7,), "float32", 1, 3, 60)
        pairs = [(x, y), (y, x), (x, 2.0 - 1.5j), (y, 2.0 - 1.5j), (x, x)]
        if specials:
            met = _complex_cross((np.nan, np.inf, 0.0, -0.0, 1.5))
            pairs += [(met.reshape(-1, 1), met.reshape(-1)), (met, 0), (met, 1.5)]
        return [DoorSample(pair, {}, _due(dtype, fn, result=result),
                           **_close(dtype, 0, None if result else atol)) for pair in pairs]
    return more


def _reverse(fn):
    return lambda x, y: fn(y, x)


def _door(name, builder, dtypes=ALL, *, out=True):
    """The record of `nbxtensor.<name>`, its alias, and the refusal of `out=` where the door has one."""
    def build(regime, dtype):
        found = list(builder(regime, dtype))
        if out and regime == "petit":
            first = next(s for s in found if s.expected_error is None)
            found.append(_refused(*first.args_np, error=NotImplementedError, says="out",
                                  **{**first.kwargs_np, "out": np.zeros(3, np.float32)}))
        return found
    return DoorInfo.tensor("nbxtensor", name, dtypes=dtypes, sample_builder=build, aliases=(("nbxtensor.functional", name),))


NUMBERS = FLOATS + WHOLE                    # every real type but the boolean

TABLE = (
    _door("abs", _unary(np.abs, own=True, complex_ulps=2), ALL + ("complex64",)),
    _door("add", _also(_also(_binary(np.add, own=True, atol=None), _alpha(np.add)), _complexes(np.add)), ALL + ("complex64",)),
    _door("addcdiv", _also(_ternary(_addcdiv, atol=4, kwargs=({}, {"value": -0.5})),
                           _other_types(_addcdiv, ({}, {"value": 2}), "float32")),
          FLOATS + ("complex64",)),
    _door("addcmul", _also(_ternary(_addcmul, atol=12, own=True, complex_atol=64, kwargs=({}, {"value": 2})),
                           _other_types(_addcmul, ({}, {"value": 2}), "int32")),
          FLOATS + ("complex64",)),
    _door("angle", _unary(_angle, ulps=2), ALL + ("complex64",)),
    _door("bitwise_and", _bits(np.bitwise_and), BITS),
    _door("bitwise_left_shift", _shifts(np.left_shift), WHOLE),
    _door("bitwise_not", _bitwise_not, BITS),
    _door("bitwise_or", _bits(np.bitwise_or), BITS),
    _door("bitwise_right_shift", _shifts(np.right_shift), WHOLE),
    _door("bucketize", _bucketize, NUMBERS),
    _door("ceil", _unary(np.ceil, -99, 99, own=True, refused=NOT_REAL), NUMBERS),
    _door("clamp", _clamps, NUMBERS),
    _door("clip", _clamps, NUMBERS),
    _door("complex", _complex, FLOATS),
    _door("cos", _unary(np.cos, -30, 30, ulps=2, refused=NOT_REAL)),
    _door("div", _also(_also(_also(_binary(np.divide, ulps=1, second=(1, 4), complex_atol=24, cross=NORMAL), _rounding),
                             _subnormals(np.divide)), _complexes(np.divide)), ALL + ("complex64",)),
    _door("eq", _also(_binary(np.equal, result="bool"), _complexes(np.equal, result="bool", specials=True)),
          ALL + ("complex64",)),
    _door("erf", _unary(_shaped(_erf), ulps=2, refused=NOT_REAL)),
    _door("exp", _unary(np.exp, -60, 60, ulps=2, complex_ulps=6, complex_cross=False), ALL + ("complex64",)),
    _door("exp2", _unary(np.exp2, -90, 90, ulps=2, refused=NOT_REAL)),
    _door("fill_where", _fill_where, ALL + ("complex64",), out=False),
    _door("floor", _unary(np.floor, -99, 99, own=True, refused=NOT_REAL), NUMBERS),
    _door("floor_divide", _binary(_whole_divide("floor"), -99, 99, second=(1, 9), own=True, cross=DIVIDED, cross_second=DIVISOR,
                                  refused=NOT_REALS), NUMBERS),
    _door("ge", _binary(np.greater_equal, result="bool", refused=NOT_REALS)),
    _door("gt", _binary(np.greater, result="bool", refused=NOT_REALS)),
    _door("imag", _part(np.imag), ("complex64",) + NUMBERS, out=False),
    _door("isfinite", _unary(np.isfinite, result="bool"), ALL + ("complex64",), out=False),
    _door("isin", _isin, ALL + ("complex64",), out=False),
    _door("isinf", _unary(np.isinf, result="bool"), ALL + ("complex64",), out=False),
    _door("isnan", _unary(np.isnan, result="bool"), ALL + ("complex64",), out=False),
    _door("le", _binary(np.less_equal, result="bool", refused=NOT_REALS)),
    _door("lerp", _ternary(_lerp, atol=4, weight=True), FLOATS + ("complex64",)),
    _door("log", _unary(np.log, 0, 9, ulps=2, refused=NOT_REAL)),
    _door("log10", _unary(np.log10, 0, 9, ulps=2, refused=NOT_REAL)),
    _door("log2", _unary(np.log2, 0, 9, ulps=2, refused=NOT_REAL)),
    _door("logical_and", _also(_binary(np.logical_and, result="bool"),
                               _complexes(np.logical_and, result="bool", specials=True)), ALL + ("complex64",)),
    _door("logical_not", _unary(np.logical_not, result="bool"), ALL + ("complex64",)),
    _door("logical_or", _also(_binary(np.logical_or, result="bool"), _complexes(np.logical_or, result="bool", specials=True)),
          ALL + ("complex64",)),
    _door("logical_xor", _also(_binary(np.logical_xor, result="bool"),
                               _complexes(np.logical_xor, result="bool", specials=True)), ALL + ("complex64",)),
    _door("lt", _binary(np.less, result="bool", refused=NOT_REALS)),
    _door("maximum", _binary(np.maximum, own=True, refused=NOT_REALS)),
    _door("minimum", _binary(np.minimum, own=True, refused=NOT_REALS)),
    _door("mul", _also(_also(_binary(np.multiply, own=True, atol=None, complex_atol=24, cross=NORMAL), _subnormals(np.multiply)),
                       _complexes(np.multiply)), ALL + ("complex64",)),
    _door("nan_to_num", _nan_to_num, ALL + ("complex64",)),
    _door("ne", _also(_binary(np.not_equal, result="bool"), _complexes(np.not_equal, result="bool", specials=True)),
          ALL + ("complex64",)),
    _door("neg", _unary(np.negative, own=True), NUMBERS + ("complex64",)),
    _door("pow", _also(_also(_also(_binary(np.power, 0.25, 3.0, second=(0.25, 3.0), ulps=2, complex_atol=64, own=True,
                                           numbers=(2,), mixed=False), _bases), _exponents), _complex_pow_more),
          NUMBERS + ("complex64",)),
    _door("real", _part(np.real), ("complex64",) + NUMBERS, out=False),
    _door("reciprocal", _unary(lambda x: np.divide(1.0, x), 1, 9, ulps=1, refused=NOT_REAL)),
    _door("remainder", _binary(np.remainder, -99, 99, second=(1, 9), own=True, atol=None, cross=DIVIDED, cross_second=DIVISOR,
                                  refused=NOT_REALS), NUMBERS),
    _door("round", _also(_unary(lambda x: x if x.dtype.kind in "iu" else np.rint(x), -9, 9, own=True, refused=NOT_REAL),
                         lambda dtype: [_refused(np.ones(3, np.float32), error=NotImplementedError, decimals=2)]),
          NUMBERS),
    _door("rsqrt", _unary(lambda x: 1 / np.sqrt(x), 0, 9, ulps=2, refused=NOT_REAL)),
    _door("sigmoid", _unary(_sigmoid, -20, 20, ulps=2, refused=NOT_REAL)),
    _door("sin", _unary(np.sin, -30, 30, ulps=2, refused=NOT_REAL)),
    _door("sqrt", _unary(np.sqrt, 0, 9, ulps=1, refused=NOT_REAL)),
    _door("sub", _also(_also(_binary(np.subtract, own=True, atol=None), _alpha(np.subtract)), _complexes(np.subtract)),
          NUMBERS + ("complex64",)),
    _door("sub_from", _also(_binary(_reverse(np.subtract), own=True, atol=None), _complexes(_reverse(np.subtract))),
          NUMBERS + ("complex64",), out=False),
    _door("tan", _unary(np.tan, -30, 30, ulps=2, refused=NOT_REAL)),
    _door("tanh", _unary(np.tanh, ulps=2, refused=NOT_REAL)),
    _door("trunc", _unary(np.trunc, -99, 99, own=True, refused=NOT_REAL), NUMBERS),
    _door("view_as_complex", _view_as_complex, ("float16", "float32", "float64"), out=False),
    _door("view_as_real", _parts(lambda x: np.stack([x.real, x.imag], -1),
                                 refused=[_refused(np.ones((3, 2), t)) for t in ("float32", "int32")]),
          ("complex64",), out=False),
)
