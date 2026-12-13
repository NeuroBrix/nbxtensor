"""The reference of the fused residual RMS norm adds its operands where the kernel does: widened to float32 and summed
there (one float32 rounding), not in unrounded float64. On rows whose operands nearly cancel that rounding is a large share
of what is left and the norm amplifies it, so an unrounded reference judged a correct fp32 kernel by an error it did not
make. Card-less: the tensors and the wrapper are replaced, the reference is the shipped one."""
from types import SimpleNamespace

import numpy as np
import pytest

from nbxtensor.ops import autotune_harness as H
from nbxtensor.ops.oracles import fp64 as F

EPS = 1e-6


def _cancelling(rows=96, feat=2048, seed=0):
    """fp32 x and r whose sum is tiny against them: x + r keeps only a few low bits of its operands."""
    rng = np.random.default_rng(seed)
    x = rng.standard_normal((rows, feat)).astype(np.float32)
    r = (-x + rng.standard_normal((rows, feat)).astype(np.float32) * np.float32(1e-3)).astype(np.float32)
    return x, r


def _norm(z):
    return z / np.sqrt((z * z).mean(axis=-1, keepdims=True) + EPS)


def _kernel_norm(x, r):
    """What the kernel computes before its output cast: fp32 sum, fp32-rounded inputs to the norm, in float64 here."""
    return _norm((x + r).astype(np.float64))


def _reference(monkeypatch, x, r, dtype="fp32", weight=None):
    monkeypatch.setattr(H, "upload", lambda a: a)
    import nbxtensor.fused_ops as FO
    monkeypatch.setattr(FO, "fused_residual_rms_norm", lambda *a, **k: (None, None))
    arrays = iter([x, r] + ([weight] if weight is not None else []))
    k = SimpleNamespace(key=(x.shape[0], x.shape[1], weight is not None), d=lambda i, default: dtype,
                        room=SimpleNamespace(refuse=lambda *a: None), short=False, values=True,
                        arr=lambda shape, dt: next(arrays))
    _, oracle, _ = H._residual_rms_norm(k)[0:3]
    return oracle()


def test_the_helper_is_the_fp32_sum_of_widened_operands():
    x, r = _cancelling(8, 64)
    assert F.sum_in_fp32(x, r).tobytes() == (x + r).astype(np.float64).tobytes()
    h = np.float16(1.0009765625), np.float16(-1.0)
    got = F.sum_in_fp32(np.array([h[0]]), np.array([h[1]]))
    assert got[0] == float(np.float32(h[0]) + np.float32(h[1]))


def test_the_fp32_sum_moves_the_norm_by_under_a_millionth_never_by_the_tolerance():
    """Measured, to keep the claim honest: near-cancelling operands add exactly in float32, and any other sum rounds by at
    most 6e-8 of itself, so the reference's sum model is a faithfulness matter, not a tolerance one."""
    x, r = _cancelling()
    unrounded = _norm(x.astype(np.float64) + r.astype(np.float64))
    assert np.abs(unrounded - _kernel_norm(x, r)).max() < 1e-6


def test_the_reference_is_the_norm_of_the_fp32_sum(monkeypatch):
    x, r = _cancelling()
    got = _reference(monkeypatch, x, r)
    assert np.abs(got - _kernel_norm(x, r)).max() == 0.0


def test_the_weight_still_multiplies_the_norm(monkeypatch):
    x, r = _cancelling(16, 128, seed=2)
    w = np.random.default_rng(5).standard_normal(128).astype(np.float32)
    got = _reference(monkeypatch, x, r, weight=w)
    assert np.abs(got - _kernel_norm(x, r) * w.astype(np.float64)).max() == 0.0


def test_half_operands_are_summed_in_fp32_too(monkeypatch):
    rng = np.random.default_rng(1)
    x = rng.standard_normal((8, 64)).astype(np.float16)
    r = rng.standard_normal((8, 64)).astype(np.float16)
    got = _reference(monkeypatch, x, r, dtype="fp16")
    want = _norm(x.astype(np.float32).astype(np.float64) + r.astype(np.float32).astype(np.float64))
    assert np.abs(got - want).max() == 0.0


def test_a_reference_that_sums_in_half_is_caught(monkeypatch):
    x, r = _cancelling()
    monkeypatch.setattr(F, "sum_in_fp32", lambda a, b: (F.f64(a) + F.f64(b)).astype(np.float16).astype(np.float64))
    assert np.abs(_reference(monkeypatch, x, r) - _kernel_norm(x, r)).max() > 1e-4


# ---- the half-weight norm: a float32 value at a rounding midpoint may round either way -------------------------------

def _half_weight_case(rows, feat=2048, seed=0):
    """The kernel's output where its normalised row is off by two float32 ulps (the approximate reciprocal square root):
    `fp16(z32) * w` in float32. Returns (x, w, out, reference_inputs)."""
    rng = np.random.default_rng(seed)
    x = rng.standard_normal((rows, feat)).astype(np.float32)
    w = rng.uniform(0.5, 1.5, feat).astype(np.float32)
    z = _norm(x.astype(np.float64))
    z32 = (z * (1.0 + 2.0 * np.finfo(np.float32).eps)).astype(np.float32)
    out = (z32.astype(np.float16).astype(np.float32) * w).astype(np.float64)
    return x, w, out


def _oracle(x, w):
    return F.rownorm_oracle(x, w, None, False, round_to="fp16")()


@pytest.mark.parametrize("rows", [80, 128])
def test_two_float32_ulps_at_a_midpoint_fail_the_point_reference_and_pass_the_band(rows):
    x, w, out = _half_weight_case(rows)
    ref = _oracle(x, w)
    point = F.oracle_deviation(out, np.asarray(ref))                  # the old reference: only the centre
    assert point > 1e-4, point
    assert F.oracle_deviation(out, ref) < 1e-6


@pytest.mark.parametrize("rows", [80, 128])
def test_a_real_error_beside_a_midpoint_still_fails(rows):
    x, w, out = _half_weight_case(rows, seed=1)
    ref = _oracle(x, w)
    bad = out.copy()
    bad[3, 5] += 3e-4 * float(np.abs(np.asarray(ref)).max())          # a real error, nowhere near a midpoint's width
    assert F.oracle_deviation(bad, ref) > 1e-4


def test_a_band_that_is_the_point_or_too_wide_is_caught(monkeypatch):
    x, w, out = _half_weight_case(80)
    monkeypatch.setattr(F, "_fp32_ulp_band", lambda z, feat: np.zeros_like(z))           # mutant: no band
    assert F.oracle_deviation(out, _oracle(x, w)) > 1e-4
    monkeypatch.setattr(F, "_fp32_ulp_band", lambda z, feat: np.abs(z) * 1e-2)           # mutant: a band that hides everything
    ref = _oracle(x, w)
    bad = out.copy()
    bad[3, 5] += 3e-4 * float(np.abs(np.asarray(ref)).max())
    assert F.oracle_deviation(bad, ref) <= 1e-4


def test_the_band_holds_on_row_windows_too(monkeypatch):
    x, w, out = _half_weight_case(80)
    monkeypatch.setattr(F, "row_windows", lambda m, n, cap: [(0, 40), (40, 80)])
    ref = _oracle(x, w)
    assert isinstance(ref, F.RowWindowedOracle)
    assert F.oracle_deviation(out, ref) < 1e-6
    bad = out.copy()
    bad[60, 7] += 3e-4 * float(np.abs(np.asarray(out)).max())
    assert F.oracle_deviation(bad, ref) > 1e-4


def test_a_norm_without_a_rounding_is_still_the_point_reference():
    x, w, _ = _half_weight_case(8)
    ref = F.rownorm_oracle(x, w, None, False)()
    assert not isinstance(ref, F.Bracketed)


# ---- the band's width is pinned: a flip near a midpoint passes, a flip a few times farther does not ----------------------

def _flip_at(ulps_lo, ulps_hi, rows=128, feat=2048, seed=4, bias=None):
    """An output whose element j is the OTHER fp16 rounding of z, chosen where z stands `ulps_lo..ulps_hi` float32 ulps
    (of |z|) from an fp16 rounding midpoint, |z| in [2, 4) so that one fp16 step is above the tolerance. Returns
    (reference, out, scale of the reference)."""
    rng = np.random.default_rng(seed)
    x = rng.standard_normal((rows, feat)).astype(np.float32)
    w = rng.uniform(1.0, 1.5, feat).astype(np.float32)
    ref = F.rownorm_oracle(x, w, bias, False, round_to="fp16")()
    z = _norm(x.astype(np.float64))
    lo16 = z.astype(np.float16).astype(np.float64)
    below = np.where(lo16 <= z, lo16, np.nextafter(lo16.astype(np.float16), np.float16(-np.inf)).astype(np.float64))
    above = np.nextafter(below.astype(np.float16), np.float16(np.inf)).astype(np.float64)
    mid = (below + above) / 2
    d = np.abs(z - mid) / (np.finfo(np.float32).eps * np.abs(z))
    ok = (np.abs(z) >= 2) & (d >= ulps_lo) & (d <= ulps_hi)
    assert ok.sum() > 0
    j = tuple(np.argwhere(ok)[0])
    rounded_down = z[j] < mid[j]
    other = above[j] if rounded_down else below[j]
    out = np.asarray(ref).copy()
    out[j] = other * w[j[1]] + (0.0 if bias is None else bias[j[1]])
    return ref, out


@pytest.mark.parametrize("ulps", [(0.5, 5.0), (7.0, 8.5)])
def test_a_flip_within_the_derived_band_passes(ulps):
    """Up to its edge (nine ulps at 2048 features): a band narrower than derived would refuse a valid kernel."""
    ref, out = _flip_at(*ulps)
    assert F.oracle_deviation(out, ref) < 1e-6


@pytest.mark.parametrize("ulps", [(18.0, 24.0), (60.0, 80.0)])
def test_a_flip_about_twice_the_band_or_more_away_from_a_midpoint_fails(ulps):
    """The band the certificate forgives is nine ulps at 2048 features: a flip at about twice that is an error."""
    ref, out = _flip_at(*ulps)
    assert F.oracle_deviation(out, ref) > 1e-4


def test_the_band_is_the_derived_width_not_a_hundred_times_it(monkeypatch):
    monkeypatch.setattr(F, "_fp32_ulp_band", lambda z, feat: 100 * (int(np.ceil(np.log2(feat))) // 2 + 4)
                        * np.finfo(np.float32).eps * np.abs(z))
    ref, out = _flip_at(18.0, 24.0)
    assert F.oracle_deviation(out, ref) <= 1e-4          # the mutant forgives it: the test above is what catches it


def test_the_bias_follows_the_band():
    bias = np.random.default_rng(9).standard_normal(2048).astype(np.float32)
    ref, out = _flip_at(0.5, 5.0, bias=bias.astype(np.float64))
    assert F.oracle_deviation(out, ref) < 1e-6
    far_ref, far_out = _flip_at(18.0, 24.0, bias=bias.astype(np.float64))
    assert F.oracle_deviation(far_out, far_ref) > 1e-4
