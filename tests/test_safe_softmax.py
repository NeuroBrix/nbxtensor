"""`_safe_softmax` is `softmax` but for a row whose entries are all -inf (a fully masked row): 0 where softmax gives NaN,
as torch's. Every other row keeps softmax's bits, a NaN or a +inf still gives NaN, and the tuning key is softmax's.

What this test would do if the code were wrong: `_safe_softmax` launched as softmax -> NaN on the masked rows, red; a
guard that also hides a NaN -> red on `[-inf, nan]`; a guard that moves a finite row -> red at the bit comparison; `safe`
read by the tuning key -> red at the key comparison."""
from __future__ import annotations

import numpy as np
import pytest

import nbxtensor as nbx
import nbxtensor.nn.functional as F
from nbxtensor.tuning import resolve_op
from nbxtensor.dtype.nbx_dtype import DType
from nbxtensor.ops import launch_keys as LK
from nbxtensor.ops.autotune_cache import key_of
from nbxtensor.tensor import Tensor

F32, F16, BF16 = DType.float32, DType.float16, DType.bfloat16
INF, NAN = np.inf, np.nan
DOORS = {"op": lambda x, dim, **kw: resolve_op("_safe_softmax")(x, dim, **kw), "nbxtensor": nbx.safe_softmax,
         "nn.functional": F.safe_softmax}
#: Row lengths: one program per block of rows, then one tile at a time past `SOFTMAX_FUSED_MAX_FEAT`
FEATS = [1, 2, 7, 64, 1000, 4096, 16384, 16385, 32000]


def _t(a, dt=F32):
    x = Tensor.from_numpy(np.ascontiguousarray(a, dtype=np.float32), device=0)
    return x if dt == F32 else x.to(dt)


def _n(x):
    return (x if x.nbx_dtype == F32 else x.to(F32)).numpy()


def _rows(feat, seed=0):
    """Rows 0 and 3 fully masked, row 1 finite, row 2 finite but masked on all entries save its last."""
    a = np.random.default_rng(seed).standard_normal((4, feat)).astype(np.float32)
    a[[0, 3]] = -INF
    a[2, :-1] = -INF
    return a


def _want(a, axis=-1):
    """The reference in float64; a row all -inf is 0."""
    a = a.astype(np.float64)
    top = a.max(axis, keepdims=True)
    e = np.exp(a - np.where(top == -INF, 0.0, top))
    total = e.sum(axis, keepdims=True)
    return e / np.where(total == 0.0, 1.0, total)


@pytest.mark.parametrize("door", DOORS)
@pytest.mark.parametrize("feat", FEATS)
def test_a_fully_masked_row_gives_zero_where_softmax_gives_nan(needs_device, door, feat):
    a = _rows(feat)
    got = _n(DOORS[door](_t(a), -1))
    assert (got[[0, 3]] == 0.0).all()
    assert np.allclose(got, _want(a), rtol=2e-5, atol=1e-7)
    assert (got[2, :-1] == 0.0).all() and got[2, -1] == 1.0
    for plain in (nbx.softmax, F.softmax):
        there = _n(plain(_t(a), -1))
        assert np.isnan(there[[0, 3]]).all(), "softmax itself is unchanged"
        assert there[[1, 2]].tobytes() == got[[1, 2]].tobytes(), "a row with a finite entry keeps softmax's bits"


@pytest.mark.parametrize("feat", FEATS)
@pytest.mark.parametrize("dt", [F32, F16, BF16], ids=["fp32", "fp16", "bf16"])
def test_a_finite_input_keeps_the_bits_of_softmax(needs_device, feat, dt):
    x = _t(np.random.default_rng(1).standard_normal((5, feat)) * 4, dt)
    got, plain = nbx.safe_softmax(x, -1), nbx.softmax(x, -1)
    assert got.nbx_dtype == plain.nbx_dtype == dt
    assert _n(got).tobytes() == _n(plain).tobytes()


@pytest.mark.parametrize("dt", [F32, F16, BF16], ids=["fp32", "fp16", "bf16"])
def test_a_nan_or_a_positive_infinity_still_gives_nan(needs_device, dt):
    a = np.array([[INF, 0], [NAN, 0], [-INF, NAN], [NAN, -INF], [INF, -INF], [-INF, 2.5], [-INF, -INF]], np.float32)
    got = _n(nbx.safe_softmax(_t(a, dt), -1))
    assert np.isnan(got[:2]).all() and np.isnan(got[2:4]).all()
    assert got[5].tolist() == [0.0, 1.0] and got[6].tolist() == [0.0, 0.0]
    # +inf beside -inf: exp(-inf - inf) = 0 over NaN is NaN too
    assert np.isnan(got[4]).all()


@pytest.mark.parametrize("name", ["safe_softmax", "softmax", "log_softmax"])
@pytest.mark.parametrize("feat", [16385, 32000])
@pytest.mark.parametrize("at", [0, 5000, -1])
@pytest.mark.parametrize("rest", ["masked", "finite after"])
def test_a_nan_in_a_long_row_reaches_every_entry(needs_device, name, feat, at, rest):
    """A tile whose other entries are all -inf hides its NaN from the maximum: the row is NaN all the same, for each of
    the three functions of the looped kernel, and the finite row beside it is not."""
    a = np.full((3, feat), -INF, np.float32)
    if rest == "finite after":
        a[0, feat // 2:] = 1.0
    a[0, at] = NAN
    a[1, feat // 2:] = 1.0
    got = _n(getattr(F, name)(_t(a), -1))
    assert np.isnan(got[0]).all() and not np.isnan(got[1]).any()
    assert (got[2] == 0.0).all() if name == "safe_softmax" else np.isnan(got[2]).all()


@pytest.mark.parametrize("shape,dim", [((6, 8), 0), ((6, 8), 1), ((3, 7, 5), 0), ((3, 7, 5), 1), ((3, 7, 5), -1),
                                       ((3, 7, 5), -2), ((16385, 2), 0)])
def test_each_axis_of_a_contiguous_and_of_a_transposed_input(needs_device, shape, dim):
    a = np.random.default_rng(2).standard_normal(shape).astype(np.float32)
    np.moveaxis(a, dim, -1)[0] = -INF
    want = _want(a, dim)
    got = _n(nbx.safe_softmax(_t(a), dim))
    assert (np.moveaxis(got, dim, -1)[0] == 0.0).all() and np.allclose(got, want, rtol=2e-5, atol=1e-7)
    turned = _t(np.swapaxes(a, 0, -1)).transpose(0, -1)
    assert not turned.is_contiguous()
    assert _n(nbx.safe_softmax(turned, dim)).tobytes() == got.tobytes()


@pytest.mark.parametrize("dt", [F32, F16, BF16], ids=["fp32", "fp16", "bf16"])
@pytest.mark.parametrize("value,want", [(-INF, 0.0), (3.0, 1.0), (INF, NAN), (NAN, NAN)])
@pytest.mark.parametrize("dim", [0, -1])
def test_a_tensor_of_no_dimension(needs_device, dt, value, want, dim):
    x = _t(np.array([value]), dt).view(())
    got = nbx.safe_softmax(x, dim)
    assert got.shape == x.shape and got.nbx_dtype == dt
    assert np.array_equal(_n(got), np.float32(want), equal_nan=True)


@pytest.mark.parametrize("shape", [(0, 8), (4, 0)])
def test_an_empty_input_gives_an_empty_output(needs_device, shape):
    got = nbx.safe_softmax(_t(np.zeros(shape)), -1)
    assert tuple(got.shape) == shape and got.nbx_dtype == F32


@pytest.mark.parametrize("door", DOORS)
@pytest.mark.parametrize("asked", [F32, "float32"], ids=["DType", "text"])
@pytest.mark.parametrize("dt", [F16, BF16], ids=["fp16", "bf16"])
def test_the_input_is_cast_to_the_dtype_asked_first(needs_device, door, asked, dt):
    x = _t(_rows(64), dt)
    got = DOORS[door](x, -1, dtype=asked)
    assert got.nbx_dtype == F32
    assert got.numpy().tobytes() == nbx.safe_softmax(x.to(F32), -1).numpy().tobytes()


def test_the_functional_door_asks_for_its_dim():
    with pytest.raises(TypeError, match="safe_softmax: name the dim"):
        F.safe_softmax(object())


class _Launched(Exception):
    """The launch reached: its key is read, nothing runs."""


@pytest.mark.parametrize("feat", [64, 16384, 16385])
@pytest.mark.parametrize("dt", [F32, F16], ids=["fp32", "fp16"])
def test_the_tuning_key_is_the_one_of_softmax(needs_device, monkeypatch, feat, dt):
    from nbxtensor._impl.ops import softmax as S
    tuner = S.softmax_forward_looped_kernel if feat > LK.SOFTMAX_FUSED_MAX_FEAT else S.softmax_forward_kernel
    seen = []

    def run(*args, **kwargs):
        seen.append((key_of(tuner, args, kwargs), kwargs["safe"]))
        raise _Launched
    monkeypatch.setattr(tuner, "run", run)
    x = _t(np.zeros((3, feat)), dt)
    for call in (lambda: nbx.safe_softmax(x, -1), lambda: resolve_op("_softmax")(x, -1)):
        with pytest.raises(_Launched):
            call()
    (safe_key, safe), (plain_key, plain) = seen
    assert safe is True and plain is False
    assert safe_key == plain_key == LK.softmax_launches(3, feat, False, dt, dt)[0][1] and len(safe_key) == 5
