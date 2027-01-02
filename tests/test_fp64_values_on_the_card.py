"""The values of the element-wise operations over float64, on a card whose kernels hold it, against a reference
computed in higher precision (mpmath, 60 digits: numpy's own float64 functions carry an error of their own).

The bound of a function is in units in the last place of float64, counted from the correctly rounded value, as the figure
NVIDIA publishes for its device library is; for a formula of several such steps, the bound its steps add up to. Arithmetic
is held to the exact value: half a unit. The largest error met is printed (`-s`)."""
import math

import numpy as np
import pytest

from nbxtensor.backend import capabilities, device_facts, runtime

mpmath = pytest.importorskip("mpmath")


def _card() -> bool:
    try:
        return runtime.gpu_backend() != "metal" and device_facts.kernels_carry_fp64()
    except Exception:                    # no device on this host
        return False


pytestmark = pytest.mark.skipif(not _card(), reason="no card whose kernels hold float64")

import nbxtensor as nt                                                                # noqa: E402
from nbxtensor._impl.ops import elementwise_wrappers as ew, reduction_wrappers as red  # noqa: E402

M = mpmath.mp.clone()
M.dps = 60


@pytest.fixture(autouse=True)
def _declared():
    held = capabilities._BACKEND_HAS_FP64
    capabilities.set_backend_has_fp64(True)
    yield
    capabilities._BACKEND_HAS_FP64 = held


def _t(a):
    return nt.Tensor.from_numpy(np.asarray(a))


def _ulps(got, exact, rounded=False):
    """The largest distance from `got` to the exact values, or to these correctly rounded, in units in the last place."""
    worst = 0.0
    for g, e in zip(np.asarray(got).reshape(-1).tolist(), exact):
        f = float(e)
        if math.isnan(f) or math.isinf(f) or f == 0.0:
            assert (math.isnan(f) and math.isnan(g)) or g == f, (g, f)
            continue
        worst = max(worst, float(abs(M.mpf(g) - (M.mpf(f) if rounded else e)) / M.mpf(math.ulp(f))))
    return worst


_rng = np.random.default_rng(3838)
WIDE = np.concatenate([_rng.normal(size=400), _rng.uniform(-30, 30, 400), [0.1, -0.1, 1 / 3, 1e-9, -1e-9, 1e-300, 1.0, -1.0]])
POSITIVE = np.concatenate([_rng.uniform(1e-6, 4, 400), 10.0 ** _rng.uniform(-200, 200, 400), [0.1, 1 / 3, 1.0, 1 + 2 ** -40]])
ANGLES = np.concatenate([_rng.uniform(-1024, 1024, 800), [0.1, 1 / 3, 3.0, 1e-8]])
sig = lambda x: 1 / (1 + M.exp(-x))

UNARY = [
    ("reciprocal", ew.reciprocal, lambda x: 1 / x, POSITIVE, 1), ("sqrt", ew.sqrt_wrapper, M.sqrt, POSITIVE, 1),
    ("rsqrt", ew.rsqrt, lambda x: 1 / M.sqrt(x), POSITIVE, 2),
    ("sin", ew.sin, M.sin, ANGLES, 2), ("cos", ew.cos, M.cos, ANGLES, 2), ("tan", ew.tan_wrapper, M.tan, ANGLES, 2),
    ("exp", ew.exp, M.exp, WIDE, 1), ("exp2", ew.exp2_wrapper, lambda x: M.power(2, x), WIDE, 1),
    ("log", ew.log_wrapper, M.log, POSITIVE, 1), ("log2", ew.log2_wrapper, lambda x: M.log(x, 2), POSITIVE, 1),
    ("log10", ew.log10_wrapper, lambda x: M.log10(x), POSITIVE, 1), ("tanh", ew.tanh_wrapper, M.tanh, WIDE, 1), ("erf", ew.erf, M.erf, WIDE, 2),
    ("sigmoid", ew.sigmoid_wrapper, sig, WIDE, 4), ("silu", ew.silu, lambda x: x * sig(x), WIDE, 5),
    ("elu", ew.elu, lambda x: x if x > 0 else M.expm1(x), WIDE, 2),
    # torch's own definition: the input itself past its threshold of 20
    ("softplus", ew.softplus_wrapper, lambda x: x if x > 20 else M.log1p(M.exp(x)), WIDE, 4),
    ("log_sigmoid", ew.log_sigmoid_wrapper, lambda x: -M.log1p(M.exp(-x)), WIDE, 4),
    ("mish", ew.mish, lambda x: x * M.tanh(M.log1p(M.exp(x))), WIDE, 6),
]


@pytest.mark.parametrize("name,op,exact,points,bound", UNARY, ids=[u[0] for u in UNARY])
def test_a_function_of_fp64_elements_is_the_fp64_one(name, op, exact, points, bound):
    out = op(_t(points))
    assert out.numpy().dtype == np.float64
    err = _ulps(out.numpy(), [exact(M.mpf(float(v))) for v in points], rounded=True)
    print(f"[fp64] {name}: {err:.3f} ulp (bound {bound})")
    assert err <= bound


NUMBERS = [0.1, 1 / 3, math.log(10000.0), 56.0, 1e-20, -7.3]
BINARY = [("add", ew.add, lambda a, b: a + b), ("sub", ew.sub, lambda a, b: a - b), ("mul", ew.mul, lambda a, b: a * b),
          ("div", ew.div, lambda a, b: a / b)]


@pytest.mark.parametrize("name,op,exact", BINARY, ids=[b[0] for b in BINARY])
@pytest.mark.parametrize("form", ["number", "device number", "tensors", "number first", "strided"])
def test_arithmetic_is_correctly_rounded_whatever_carries_the_number(name, op, exact, form):
    worst = 0.0
    for c in NUMBERS:
        points = WIDE[WIDE != 0]
        x, mp = _t(points), [M.mpf(float(v)) for v in points]
        if form == "number":
            out, ref = op(x, c), [exact(v, M.mpf(c)) for v in mp]
        elif form == "number first":
            out, ref = op(c, x), [exact(M.mpf(c), v) for v in mp]
        elif form == "device number":
            out, ref = op(x, _t(np.float64(c))), [exact(v, M.mpf(c)) for v in mp]
        elif form == "tensors":
            out, ref = op(x, _t(np.full(points.shape, c))), [exact(v, M.mpf(c)) for v in mp]
        else:
            pairs = _t(np.stack([points, points + 1], -1))
            out, ref = op(pairs[:, 0], c), [exact(v, M.mpf(c)) for v in mp]
        worst = max(worst, _ulps(out.numpy(), ref))
    print(f"[fp64] {name}, {form}: {worst:.3f} ulp")
    assert worst <= 0.5 + 1e-9


@pytest.mark.parametrize("base", [10000.0, 256.0, 1 / 3])
def test_a_number_to_the_power_of_a_tensor(base):
    e = np.concatenate([np.arange(0, 56, 2) / 56.0, _rng.uniform(-20, 20, 300)])
    err = _ulps(ew.pow_wrapper(base, _t(e)).numpy(), [M.power(M.mpf(base), M.mpf(float(v))) for v in e])
    print(f"[fp64] {base} ** x: {err:.3f} ulp")
    assert err <= 2


@pytest.mark.parametrize("exponent", [1, 2, 3, -1, -2, 7, 0.5, -0.5, 0.1, 2.7])
def test_a_tensor_to_the_power_of_a_number(exponent):
    x = POSITIVE[(POSITIVE > 1e-30) & (POSITIVE < 1e30)]
    err = _ulps(ew.pow_wrapper(_t(x), exponent).numpy(), [M.power(M.mpf(float(v)), M.mpf(exponent)) for v in x])
    print(f"[fp64] x ** {exponent}: {err:.3f} ulp")
    assert err <= 2


def test_the_edges_are_ieees():
    edge = np.array([0.0, -0.0, np.inf, -np.inf, np.nan, 5e-324, 1.7e308])
    with np.errstate(all="ignore"):
        for op, ref in ((ew.exp, np.exp), (ew.sqrt_wrapper, np.sqrt), (ew.log_wrapper, np.log), (ew.reciprocal, lambda v: 1 / v),
                        (ew.tanh_wrapper, np.tanh), (ew.round_wrapper, np.rint), (ew.floor_wrapper, np.floor)):
            got, want = op(_t(edge)).numpy(), ref(edge)
            assert np.array_equal(got, want, equal_nan=True), (op, got, want)
            nz = ~np.isnan(want)
            assert np.array_equal(np.signbit(got[nz]), np.signbit(want[nz])), (op, got, want)


def test_rounding_keeps_a_whole_number_whole():
    for dtype, big in ((np.float32, 2 ** 23), (np.float64, 2 ** 52)):
        x = np.array([big + 1, big + 3, -(big + 1), 0.5, 1.5, 2.5, -0.5, np.nextafter(dtype(0.5), dtype(0))], dtype)
        assert np.array_equal(ew.round_wrapper(_t(x)).numpy(), np.rint(x))


def test_ranges_sums_and_scans():
    # start + i * step, in one rounding where the card fuses the two operations and in two where it does not
    steps = nt.arange(0.1, 700.0, 0.1, dtype="float64").numpy()
    assert steps.shape == (6999,) and _ulps(steps, [M.mpf(0.1) + i * M.mpf(0.1) for i in range(6999)]) <= 1
    x = _rng.normal(size=(7, 5000))
    assert np.allclose(red.sum_wrapper(_t(x), 1).numpy(), [math.fsum(r) for r in x], rtol=1e-13, atol=1e-13)
    assert np.allclose(red.cumsum_wrapper(_t(x), 1).numpy(), np.cumsum(x, 1), rtol=1e-12, atol=1e-12)
    assert np.allclose(red.std_wrapper(_t(x)).numpy(), x.std(ddof=1), rtol=1e-13)
    i = np.full(9000, 2 ** 22 + 1, np.int64)
    assert np.array_equal(red.cumsum_wrapper(_t(i), 0).numpy(), np.cumsum(i))


def test_strided_tensor_pow_is_computed_in_fp64():
    base = np.stack([POSITIVE[:64], POSITIVE[64:128]], -1)
    exp_ = np.stack([_rng.uniform(-2.0, 2.0, 64), _rng.uniform(-2.0, 2.0, 64)], -1)
    out = ew.pow_wrapper(_t(base)[:, 0], _t(exp_)[:, 0])
    assert out.numpy().dtype == np.float64
    ref = [M.power(M.mpf(float(a)), M.mpf(float(b))) for a, b in zip(base[:, 0], exp_[:, 0])]
    err = _ulps(out.numpy(), ref)
    print(f"[fp64] strided x ** y: {err:.3f} ulp")
    assert err <= 2


def test_a_complex128_product_is_computed_in_fp64():
    a, b = (_rng.normal(size=(3, 40, 6)) + 1j * _rng.normal(size=(3, 40, 6)) for _ in range(2))
    out = ew.mul(_t(a), _t(b[:, :1]))
    assert out.numpy().dtype == np.complex128
    assert np.abs(out.numpy() - a * b[:, :1]).max() < 1e-15 * 8
    assert np.array_equal(_t(a).to("complex64").numpy(), a.astype(np.complex64))


def test_complex128_pow_is_computed_in_fp64():
    a = _rng.uniform(0.3, 2.5, size=(4, 12)) + 1j * _rng.uniform(-2.0, 2.0, size=(4, 12))
    b = _rng.uniform(-1.5, 2.0, size=(1, 12)) + 1j * _rng.uniform(-1.5, 1.5, size=(1, 12))
    out = ew.pow_wrapper(_t(a), _t(b))
    assert out.numpy().dtype == np.complex128
    ref = np.power(a, b)
    rel = np.abs(out.numpy() - ref) / np.maximum(1.0, np.abs(ref))
    assert rel.max() < 1e-12
    # 0**0 = 1+0j, 0**w = 0 for Re(w) > 0, nan+nanj for Re(w) <= 0
    z0 = np.array([0 + 0j, 0 + 0j, 0 + 0j, 0 + 0j], np.complex128)
    w0 = np.array([0 + 0j, 1.5 + 2j, -1 + 0j, 0 + 1j], np.complex128)
    got0 = ew.pow_wrapper(_t(z0), _t(w0)).numpy()
    assert got0[0] == 1.0 + 0.0j and got0[1] == 0.0 + 0.0j
    assert np.isnan(got0[2].real) and np.isnan(got0[2].imag)
    assert np.isnan(got0[3].real) and np.isnan(got0[3].imag)


def _same_table(ours, ref, what):
    """Within a few units in fp64, and the same fp32 once cast, as the graph casts it."""
    got = ours.numpy()
    assert got.dtype == ref.dtype == np.float64
    moved = int((ours.to("float32").numpy() != ref.astype(np.float32)).sum())
    print(f"[fp64] {what}: largest gap {np.abs(got - ref).max():.2e}, fp32 values that differ {moved} of {ref.size}")
    assert np.abs(got - ref).max() <= 1e-12 and moved <= ref.size * 1e-6 + 1


def _exact_table(positions, freqs, fn):
    return np.array([[float(fn(M.mpf(float(p)) * M.mpf(float(f)))) for f in freqs] for p in positions])


def test_the_rotary_tables_of_an_image_transformer():
    for d, theta in ((16, 10000), (56, 10000), (56, 256.0), (32, 256.0)):
        t = nt.arange(0, d, 2, dtype="float64")
        freqs = ew.reciprocal(ew.pow_wrapper(theta, ew.div(t, d)))
        want = np.array([float(1 / M.power(theta, M.mpf(2 * i) / d)) for i in range(d // 2)])
        assert np.abs(freqs.numpy() / want - 1).max() < 1e-15
        pos = np.arange(0, 512, 7, dtype=np.float64)
        ang = ew.mul(_t(pos).unsqueeze(-1), freqs)
        for op, fn in ((ew.cos, M.cos), (ew.sin, M.sin)):
            _same_table(op(ang), _exact_table(pos, freqs.numpy(), fn), f"rotary {d} {theta} {fn.__name__}")


def test_the_sine_table_of_a_patch_embedding():
    half = 576 // 2
    omega = ew.reciprocal(ew.pow_wrapper(10000, ew.div(nt.arange(half // 2, dtype="float64"), half / 2.0)))
    pos = np.arange(128, dtype=np.float32) / np.float32(2.0)
    ang = ew.mul(_t(pos).unsqueeze(-1), omega)
    _same_table(ew.sin(ang), _exact_table(pos, omega.numpy(), M.sin), "patch embedding sin")
