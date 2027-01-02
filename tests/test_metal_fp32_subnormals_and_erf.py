"""A float32 below the smallest normal number (1.18e-38) is a number: it compares, orders, clamps and changes sign as
IEEE 754 says, bit for bit, and `erf` is exact to a few units in the last place.

An Apple GPU reads such a number as zero wherever it computes or compares; the answers asked here are those of NumPy on
the same bits (`math.erf` in fp64 for erf). Everything goes through the public doors, on small, medium, large and empty
tensors, with the second operand a tensor, a tensor read by its strides, a broadcast one and a number."""
import math

import numpy as np
import pytest

import nbxtensor as nt
import nbxtensor.functional as functional
import nbxtensor.fused_ops as fused_ops
import nbxtensor.nn.functional as F
from nbxtensor._impl.ops.elementwise_wrappers import glu_wrapper

SIGN = 0x80000000
# 0, 1.4e-45, 1e-40, the largest subnormal, the smallest normal and the next, 1e-30, 1 and the next, the largest, inf
ONE_SIDE = [0x00000000, 0x00000001, 0x000116C2, 0x007FFFFF, 0x00800000, 0x00800001, 0x0DA24260, 0x3F800000, 0x3F800001,
            0x7F7FFFFF, 0x7F800000]
NAMED = np.array([bits | sign for bits in ONE_SIDE for sign in (0, SIGN)] + [0x7FC00000, 0xFFC00000], np.uint32)
SIZES = {"small": None, "medium": 4099, "large": (1 << 21) + 7, "empty": 0}
SUB, LEAST = np.float32(1e-40), np.float32(1.4e-45)

COMPARE = {"eq": np.equal, "ne": np.not_equal, "lt": np.less, "le": np.less_equal, "gt": np.greater,
           "ge": np.greater_equal}
PAIR = {"minimum": np.minimum, "maximum": np.maximum}


def _numbers(bits):
    return np.asarray(bits, np.uint32).view(np.float32)


def _values(size, seed):
    """Every named value (small); else a third of any bits at all, a third of subnormals and a third of named values."""
    if SIZES[size] is None:
        return _numbers(NAMED)
    rng, n = np.random.default_rng(seed), SIZES[size]
    any_bits = rng.integers(0, 1 << 32, n, dtype=np.uint32)
    subnormal = any_bits & np.uint32(0x807FFFFF)
    named = NAMED[rng.integers(0, len(NAMED), n)]
    return _numbers(np.choose(rng.integers(0, 3, n), [any_bits, subnormal, named]))


def _pairs(size):
    if SIZES[size] is None:                                      # every named value beside every other
        x, y = np.meshgrid(_values(size, 0), _values(size, 0), indexing="ij")
        return x.reshape(-1).copy(), y.reshape(-1).copy()
    return _values(size, 1), _values(size, 2)


def _card(values, strided=False):
    """`values` on the card, as one run of memory or as every other element of one."""
    if not strided:
        return nt.Tensor.from_numpy(values, device=0)
    return nt.Tensor.from_numpy(np.stack([values, np.full_like(values, 7)], axis=1), device=0)[:, 0]


def _same(ours, want, label=""):
    """The same booleans, or the same float32 bits; a NaN is any NaN."""
    got, want = np.ascontiguousarray(ours.numpy()), np.ascontiguousarray(want)
    assert got.shape == want.shape and got.dtype == want.dtype, (label, got.shape, want.shape, got.dtype, want.dtype)
    if want.dtype == np.float32:
        nan = np.isnan(want)
        np.testing.assert_array_equal(np.isnan(got), nan, err_msg=f"{label}: NaN")
        got, want = (np.where(nan, np.uint32(0), a.view(np.uint32)) for a in (got, want))
    wrong = np.flatnonzero(got != want)
    assert wrong.size == 0, (f"{label}: {wrong.size} of {want.size} differ, the first at {wrong[0]}: "
                             f"{got.reshape(-1)[wrong[0]]!r} for {want.reshape(-1)[wrong[0]]!r}")


def _ordered(pick, x, y):
    """minimum or maximum in which -0.0 is below +0.0, as IEEE 754-2019 orders them; NaN beside anything is NaN."""
    bits = x.view(np.uint32) | y.view(np.uint32) if pick is np.minimum else x.view(np.uint32) & y.view(np.uint32)
    return np.where((x == 0) & (y == 0), _numbers(bits), pick(x, y)).astype(np.float32)


def _clamped(x, low, high):
    for pick, bound in ((np.maximum, low), (np.minimum, high)):
        if bound is not None:
            x = _ordered(pick, x, np.broadcast_to(np.float32(bound), x.shape).copy())
    return x


def test_numpy_reads_a_subnormal_as_a_number():
    """The reference itself must not flush them: a process that set its CPU so would compare zeros with zeros."""
    assert LEAST > 0 and SUB > LEAST and -SUB < 0 and np.float32(-0.0) == 0
    assert np.count_nonzero(_values("large", 1)) > SIZES["large"] * 0.9


@pytest.mark.parametrize("door", [nt, functional], ids=["nbxtensor", "functional"])
def test_the_named_pairs(door):
    """Each critical pair, written out: 1.4e-45 is above zero, -1.4e-45 under it, and the two zeros are equal."""
    pairs = [(SUB, 0.0), (-SUB, 0.0), (SUB, -0.0), (LEAST, SUB), (-SUB, SUB), (-0.0, 0.0), (LEAST, 0.0), (-LEAST, 0.0)]
    x, y = (_card(np.array(side, np.float32)) for side in zip(*pairs))
    above = [True, False, True, False, False, False, True, False]
    below = [False, True, False, True, True, False, False, True]
    equal = [False] * 5 + [True] + [False] * 2
    for name, want in {"gt": above, "lt": below, "eq": equal, "ne": [not e for e in equal],
                       "ge": [a or e for a, e in zip(above, equal)],
                       "le": [b or e for b, e in zip(below, equal)]}.items():
        assert getattr(door, name)(x, y).numpy().tolist() == want, name


@pytest.mark.parametrize("size", SIZES)
@pytest.mark.parametrize("layout", ["tensor", "strided"])
@pytest.mark.parametrize("name", [*COMPARE, *PAIR])
def test_two_tensors(name, layout, size):
    x, y = _pairs(size)
    ours = getattr(nt, name)(_card(x, layout == "strided"), _card(y, layout == "strided"))
    _same(ours, COMPARE[name](x, y) if name in COMPARE else _ordered(PAIR[name], x, y), name)


@pytest.mark.parametrize("size", SIZES)
@pytest.mark.parametrize("name", [*COMPARE, *PAIR])
def test_a_broadcast_operand(name, size):
    """One column beside a row of three thresholds: read at stride 0, no copy of either."""
    x, row = _values(size, 3)[:, None], _numbers([0x00000000, 0x000116C2, 0x800116C2])[None]
    wide = (np.broadcast_to(a, (x.shape[0], 3)).copy() for a in (x, row))
    ours = getattr(nt, name)(_card(x), _card(row))
    _same(ours, COMPARE[name](x, row) if name in COMPARE else _ordered(PAIR[name], *wide), name)


@pytest.mark.parametrize("number", [0.0, -0.0, float(LEAST), float(SUB), -float(SUB), 1.0, math.inf, math.nan])
@pytest.mark.parametrize("name", [*COMPARE, *PAIR])
def test_a_number_beside_a_tensor(name, number):
    for size in SIZES:
        x = _values(size, 4)
        beside = np.full_like(x, number)
        want = COMPARE[name](x, beside) if name in COMPARE else _ordered(PAIR[name], x, beside)
        _same(getattr(nt, name)(_card(x), number), want, f"{name}, {size}, {number}")
        if name in COMPARE:                                     # the number first: an ordered comparison mirrors itself
            _same(getattr(nt, name)(number, _card(x)), COMPARE[name](beside, x), f"{number} first, {name}, {size}")


@pytest.mark.parametrize("size", SIZES)
@pytest.mark.parametrize("low, high", [(0.0, None), (None, 0.0), (float(LEAST), float(SUB)), (-float(SUB), float(SUB)),
                                       (-1.0, 1.0), (None, -float(SUB)), (float(SUB), None)])
@pytest.mark.parametrize("name", ["clamp", "clip"])
def test_clamp_to_numbers(name, low, high, size):
    x = _values(size, 5)
    for strided in (False, True):
        _same(getattr(nt, name)(_card(x, strided), low, high), _clamped(x, low, high), f"{name} [{low}, {high}]")


@pytest.mark.parametrize("size", SIZES)
def test_clamp_to_tensors(size):
    x = _values(size, 6)
    low, high = np.full_like(x, -SUB), np.full_like(x, SUB)
    _same(nt.clamp(_card(x), _card(low), _card(high)), _clamped(x, -SUB, SUB), "both bounds")
    _same(nt.clamp(_card(x), _card(low), float(SUB)), _clamped(x, -SUB, SUB), "one bound")


ALONE = {"abs": (nt.abs, lambda x: _numbers(x.view(np.uint32) & ~np.uint32(SIGN))),
         "neg": (nt.neg, lambda x: _numbers(x.view(np.uint32) ^ np.uint32(SIGN))),
         "relu": (F.relu, lambda x: _ordered(np.maximum, x, np.zeros_like(x)))}


@pytest.mark.parametrize("size", SIZES)
@pytest.mark.parametrize("strided", [False, True])
@pytest.mark.parametrize("name", ALONE)
def test_abs_neg_relu(name, strided, size):
    operation, expected = ALONE[name]
    x = _values(size, 7)
    _same(operation(_card(x, strided)), expected(x), name)


def test_the_bits_of_a_subnormal():
    x = np.array([SUB, -SUB, LEAST, -LEAST], np.float32)
    bits = [int(b) for b in x.view(np.uint32)]
    of = lambda t: [int(b) for b in t.numpy().view(np.uint32)]
    assert bits == [0x000116C2, 0x800116C2, 0x00000001, 0x80000001]
    assert of(nt.abs(_card(x))) == [0x000116C2, 0x000116C2, 1, 1]
    assert of(nt.neg(_card(x))) == [0x800116C2, 0x000116C2, 0x80000001, 1]
    assert of(F.relu(_card(x))) == [0x000116C2, 0, 1, 0]


@pytest.mark.parametrize("strided", [False, True])
@pytest.mark.parametrize("size", SIZES)
def test_nonzero(size, strided):
    x = _values(size, 8)
    _same(nt.nonzero(_card(x, strided)), np.argwhere(x != 0).astype(np.int64), "nonzero")


@pytest.mark.parametrize("size", ["medium", "large"])
def test_nonzero_of_a_table(size):
    x = _values(size, 9)
    x = x[:x.size // 7 * 7].reshape(-1, 7)
    _same(nt.nonzero(_card(x)), np.argwhere(x != 0).astype(np.int64), "nonzero of a table")


def test_is_nonzero():
    for value in _values("small", 0):
        assert nt.is_nonzero(_card(np.array([value], np.float32))) is bool(value != 0), value


def _erf(x):
    return np.array([math.erf(v) for v in x.astype(np.float64).tolist()], np.float64).astype(np.float32)


def _steps(a, b):
    """How many float32 apart two arrays are, entry by entry, the two zeros being one number."""
    a, b = (v.view(np.int32).astype(np.int64) for v in (a, b))
    a, b = (np.where(v < 0, -(v & 0x7FFFFFFF), v) for v in (a, b))
    return np.abs(a - b)


ERF_RANGES = {"all": (-6.0, 6.0), "near zero": (-1e-4, 1e-4), "the middle": (0.5, 2.5), "the tail": (3.0, 6.0),
              "under one": (-1.0, 1.0)}


@pytest.mark.parametrize("size", ["medium", "large"])
@pytest.mark.parametrize("name", ERF_RANGES)
def test_erf_over_a_range(name, size):
    x = np.linspace(*ERF_RANGES[name], {"medium": 4099, "large": (1 << 18) + 3}[size]).astype(np.float32)
    for strided in (False, True):
        steps = _steps(nt.erf(_card(x, strided)).numpy(), _erf(x))
        worst = int(steps.argmax())
        assert steps[worst] <= 4, f"erf({x[worst]!r}) is {steps[worst]} float32 away"


def test_erf_of_every_magnitude():
    """The same number of values in each power of two, the subnormal ones included."""
    bits = np.random.default_rng(10).integers(0, 0x7F800000, 1 << 17, dtype=np.uint32)
    x = _numbers(bits | np.where(np.arange(bits.size) % 2, np.uint32(SIGN), np.uint32(0)).astype(np.uint32))
    steps = _steps(nt.erf(_card(x)).numpy(), _erf(x))
    worst = int(steps.argmax())
    assert steps[worst] <= 4, f"erf({x[worst]!r}) is {steps[worst]} float32 away, {int((steps > 4).sum())} past 4"


def test_erf_of_the_named_values():
    x = np.array([math.inf, -math.inf, 0.0, -0.0, math.nan, 1e-10, -1e-10], np.float32)
    got = functional.erf(_card(x)).numpy()
    assert got[:4].tolist() == [1.0, -1.0, 0.0, 0.0] and np.isnan(got[4])
    assert np.signbit(got[:4]).tolist() == [False, True, False, True]
    assert _steps(got[5:], _erf(x[5:])).max() <= 4
    assert nt.erf(_card(np.empty(0, np.float32))).numpy().shape == (0,)


def _gelu(x):
    """x * (1 + erf(x / sqrt(2))) / 2 in fp64, by erfc: below zero nothing cancels."""
    return np.array([v * 0.5 * math.erfc(-v / math.sqrt(2)) if v > -math.inf else math.nan
                     for v in x.astype(np.float64).tolist()], np.float64)


def _within(ours, want, most, x, label):
    steps = _steps(ours, want.astype(np.float32))
    worst = int(steps.argmax())
    assert steps[worst] <= most, (f"{label}({x[worst]!r}) is {steps[worst]} float32 away, "
                                  f"{int((steps > most).sum())} of {x.size} past {most}")


GELU_RANGES = {"all": (-15.0, 15.0), "near zero": (-1e-4, 1e-4), "under one": (-1.0, 1.0), "the middle": (-3.0, -0.5),
               "the tail": (-14.5, -3.0), "above": (0.5, 6.0)}


def _gelu_inputs(name, n):
    if name != "every magnitude":
        return np.linspace(*GELU_RANGES[name], n).astype(np.float32)
    bits = np.random.default_rng(11).integers(0, 0x7F800000, n, dtype=np.uint32)
    return _numbers(bits | np.where(np.arange(n) % 2, np.uint32(SIGN), np.uint32(0)).astype(np.uint32))


@pytest.mark.parametrize("size", ["medium", "large"])
@pytest.mark.parametrize("name", [*GELU_RANGES, "every magnitude"])
def test_gelu_is_within_two_steps(name, size):
    x = _gelu_inputs(name, {"medium": 4099, "large": (1 << 18) + 3}[size])
    for strided in (False, True):
        _within(F.gelu(_card(x, strided)).numpy(), _gelu(x), 2, x, "gelu")


@pytest.mark.parametrize("name", [*GELU_RANGES, "every magnitude"])
def test_a_gelu_gate_is_within_two_steps(name):
    """`gelu(x) * other` rounded once: the fused GEGLU, and GLU with a gelu gate."""
    x = _gelu_inputs(name, (1 << 18) + 3)
    other = np.random.default_rng(12).uniform(1.0, 4.0, x.size).astype(np.float32)
    other[1::2] *= -1
    with np.errstate(over="ignore"):
        want = _gelu(x) * other.astype(np.float64)
        inside = (np.abs(want) >= 2.0 ** -126) & (np.abs(want) < 2.0 ** 127) & (np.abs(_gelu(x)) >= 2.0 ** -126)
    x, other, want = x[inside], other[inside], want[inside]
    _within(fused_ops.fused_geglu(_card(x), _card(other)).numpy(), want, 2, x, "fused_geglu")
    _within(glu_wrapper(_card(np.stack([other, x])), 0, "gelu").numpy()[0], want, 2, x, "glu")


def test_a_gate_below_the_normal_numbers_is_not_read_as_zero():
    """The gelu is subnormal and its product by a large number is not: two steps of the gelu, times that number."""
    x = np.concatenate([np.linspace(-14.1, -13.2, 4096), np.linspace(-2e-38, 2e-38, 4097)]).astype(np.float32)
    gate = _gelu(x)
    x, gate = (v[(np.abs(gate) < 2.0 ** -126) & (gate != 0)] for v in (x, gate))
    assert x.size > 4096
    other = np.where(np.arange(x.size) % 2, 1e10, -3e20).astype(np.float32)
    for ours in (fused_ops.fused_geglu(_card(x), _card(other)).numpy(),
                 glu_wrapper(_card(np.stack([other, x])), 0, "gelu").numpy()[0]):
        off = np.abs(ours.astype(np.float64) / other - gate) / 2.0 ** -149
        assert off.max() <= 2.01, (x[off.argmax()], off.max())


def _eye_product(door, x):
    """`door` on x and the identity, without then with the gelu. The product is x to the rounding of a product: a V100
    carries an fp32 operand in two fp16 halves, and one float32 of x is two hundred of the gelu at -13."""
    table = x[:x.size // 64 * 64].reshape(-1, 64)
    eye = np.eye(64, dtype=np.float32)
    if door == "mm":
        operands = table, eye
    elif door == "addmm":
        operands = np.zeros_like(table), table, eye
    else:
        table = table[:table.shape[0] // 4 * 4].reshape(4, -1, 64)
        operands = table, np.stack([eye] * 4)
    operands = [_card(o) for o in operands]
    product = getattr(nt, door)(*operands).numpy()
    bound = np.abs(table).max(-1, keepdims=True).astype(np.float64) * 2.0 ** -21
    assert (np.abs(product.astype(np.float64) - table) <= bound).all()
    return product, getattr(nt, f"{door}_epilogue")(*operands, epilogue="gelu").numpy()


@pytest.mark.parametrize("door", ["mm", "addmm", "bmm"])
@pytest.mark.parametrize("name", GELU_RANGES)
def test_a_gelu_epilogue_is_within_two_steps(name, door):
    product, ours = _eye_product(door, _gelu_inputs(name, 64 * 256))
    product = product.reshape(-1)
    _within(ours.reshape(-1), _gelu(product), 2, product, f"{door}_epilogue")


def test_gelu_of_the_named_values():
    x = np.array([math.inf, -math.inf, math.nan, 0.0, -0.0, -20.0, 20.0, 3e38, -3e38], np.float32)
    got = F.gelu(_card(x)).numpy()
    assert got[0] == math.inf and np.isnan(got[1]) and np.isnan(got[2])
    assert got[3:].tolist() == [0.0, 0.0, 0.0, 20.0, x[7], 0.0]
    assert np.signbit(got[3:]).tolist() == [False, True, True, False, False, True]
    assert F.gelu(_card(np.empty(0, np.float32))).numpy().shape == (0,)
