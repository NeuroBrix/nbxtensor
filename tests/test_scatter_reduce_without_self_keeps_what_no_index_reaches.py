"""scatter_reduce with include_self=False (aten): a position some index reaches is the reduction of the values
scattered there ALONE; a position no index reaches keeps the input's value. The wrapper filled the whole output with the
mode's identity (0, -inf, +inf), so every unreached position lost the input; amax and amin also passed the infinity to
`empty_like` as its dtype and crashed. Proven against numpy on floating and integer dtypes, along a middle dim, with
duplicates; include_self=True is unchanged, and a mode the wrapper does not run is refused by name before any launch."""
import zlib

import numpy as np
import pytest

from nbxtensor.tensor import Tensor

MODES = ["sum", "prod", "amax", "amin"]
DTYPES = [np.float32, np.float16, np.int32, np.int64]
CASES = [(m, d) for m in MODES for d in DTYPES]
_REDUCE = {"sum": np.add, "prod": np.multiply, "amax": np.maximum, "amin": np.minimum}


def _accelerator():
    """Skip only on a machine with no accelerator at all; any other error fails the test."""
    from nbxtensor.memory.allocator import DeviceAllocator
    if DeviceAllocator.device_count() == 0:
        pytest.skip("no accelerator on this machine")


def _coords(index, dim):
    c = list(np.indices(index.shape))
    c[dim] = index
    return tuple(c)


def _case(mode, dtype, include_self):
    rng = np.random.default_rng(zlib.crc32(repr((mode, np.dtype(dtype).name, include_self)).encode()))
    shape, dim = (3, 4, 5), 1
    out_shape = (3, 9, 5)                          # 9 positions along dim, 4 sources: some positions are never reached
    if np.issubdtype(dtype, np.integer):
        lo, hi = (-3, 4) if mode == "prod" else (-50, 50)
        x = rng.integers(lo, hi, size=out_shape).astype(dtype)
        src = rng.integers(lo, hi, size=shape).astype(dtype)
    else:
        x = rng.uniform(0.5, 1.5, size=out_shape).astype(dtype) if mode == "prod" else rng.standard_normal(out_shape).astype(dtype)
        src = rng.uniform(0.5, 1.5, size=shape).astype(dtype) if mode == "prod" else rng.standard_normal(shape).astype(dtype)
    index = rng.integers(0, 6, size=shape, dtype=np.int64)    # positions 6, 7, 8 never reached; duplicates likely
    reached = np.zeros(out_shape, dtype=bool)
    reached[_coords(index, dim)] = True
    if include_self:
        ref = x.copy()
    else:
        ref = x.copy()
        if mode == "sum":
            ident = 0
        elif mode == "prod":
            ident = 1
        elif np.issubdtype(dtype, np.integer):
            ident = np.iinfo(dtype).min if mode == "amax" else np.iinfo(dtype).max
        else:
            ident = -np.inf if mode == "amax" else np.inf
        ref[reached] = ident
    _REDUCE[mode].at(ref, _coords(index, dim), src)
    return x, index, src, dim, ref, reached


@pytest.mark.parametrize("include_self", [False, True], ids=["without-self", "with-self"])
@pytest.mark.parametrize("mode,dtype", CASES, ids=[f"{m}-{np.dtype(d).name}" for m, d in CASES])
def test_scatter_reduce_without_self_keeps_what_no_index_reaches(mode, dtype, include_self):
    _accelerator()
    from nbxtensor._impl.ops.reduction_wrappers import scatter_reduce_wrapper
    x, index, src, dim, ref, reached = _case(mode, dtype, include_self)
    got = scatter_reduce_wrapper(Tensor.from_numpy(x), dim, Tensor.from_numpy(index),
                                 Tensor.from_numpy(src), mode, include_self=include_self).numpy()
    assert np.array_equal(got[~reached], x[~reached]), "a position no index reaches lost the input's value"
    if mode in ("sum", "prod") and not np.issubdtype(dtype, np.integer):
        tol = 3e-3 if dtype == np.float16 else 1e-5
        np.testing.assert_allclose(got.astype(np.float32), ref.astype(np.float32), rtol=tol, atol=tol)
    else:
        assert np.array_equal(got, ref)


@pytest.mark.parametrize("include_self", [False, True], ids=["without-self", "with-self"])
@pytest.mark.parametrize("mode", ["amax", "amin"])
@pytest.mark.parametrize("dtype", ["float16", "bfloat16"])
def test_an_extremum_of_a_16_bit_float_is_aten_s_a_nan_met_included(dtype, mode, include_self):
    """No 16-bit atomic maximum exists: one owner per cell. Exact on values the 16 bits hold, along each dim, over more
    cells than one tile; a NaN among the values reduced is the result, as aten's."""
    _accelerator()
    from nbxtensor._impl.ops.reduction_wrappers import scatter_reduce_wrapper
    from nbxtensor.dtype.nbx_dtype import DType
    rng = np.random.default_rng(3)
    for dim, shape, out_shape in ((0, (6, 700), (9, 700)), (1, (5, 40), (5, 60)), (1, (3, 4, 129), (3, 9, 129))):
        x = rng.integers(-100, 101, out_shape).astype(np.float32)
        src = rng.integers(-100, 101, shape).astype(np.float32)
        x.flat[1], src.flat[2] = np.nan, np.nan
        index = rng.integers(0, out_shape[dim] - 2, shape, dtype=np.int64)
        at = _coords(index, dim)
        ref = x.copy()
        if not include_self:
            ref[at] = -np.inf if mode == "amax" else np.inf
        _REDUCE[mode].at(ref, at, src)
        got = scatter_reduce_wrapper(Tensor.from_numpy(x).to(DType[dtype]), dim, Tensor.from_numpy(index),
                                     Tensor.from_numpy(src).to(DType[dtype]), mode, include_self=include_self)
        assert got.nbx_dtype == DType[dtype] and np.isnan(ref).any()
        assert np.array_equal(got.to(DType.float32).numpy(), ref, equal_nan=True), (dim, shape)
    index[0, 0, 0] = out_shape[1]
    with pytest.raises((IndexError, RuntimeError), match="scatter_reduce"):
        scatter_reduce_wrapper(Tensor.from_numpy(x).to(DType[dtype]), dim, Tensor.from_numpy(index),
                               Tensor.from_numpy(src).to(DType[dtype]), mode, include_self=include_self).numpy()


def test_the_scatters_that_run_one_owner_per_cell():
    from nbxtensor._impl.ops.scatter_op import reduced_by_owner
    all_dtypes = ("float32", "float16", "bfloat16", "int32", "int64")
    owned = {(m, d) for m in (*MODES, "add") for d in all_dtypes if reduced_by_owner(m, d)}
    assert owned == (
        {(m, "int64") for m in (*MODES, "add")}
        | {(m, d) for m in ("amax", "amin") for d in ("float16", "bfloat16")}
        | {("prod", d) for d in all_dtypes}
    )


@pytest.mark.parametrize("include_self", [False, True], ids=["without-self", "with-self"])
@pytest.mark.parametrize("dtype", [np.float32, np.float16, np.int32, np.int64], ids=["f32", "f16", "i32", "i64"])
def test_scatter_reduce_mean_precision_and_include_self(dtype, include_self):
    """mean divides in accumulation dtype: float32 for f32/f16, exact int64 floor division for ints (including
    negative quotients and int64 values past 2**24)."""
    _accelerator()
    from nbxtensor._impl.ops.reduction_wrappers import scatter_reduce_wrapper
    rng = np.random.default_rng(4310)
    shape, out_shape, dim = (3, 4, 5), (3, 9, 5), 1
    if dtype is np.int64:
        base = np.int64(1 << 30)
        x = (base + rng.integers(-50, 50, size=out_shape, dtype=np.int64))
        src = (-base - rng.integers(1, 50, size=shape, dtype=np.int64))
    elif np.issubdtype(dtype, np.integer):
        x = rng.integers(-50, 50, size=out_shape).astype(dtype)
        src = rng.integers(-50, 50, size=shape).astype(dtype)
    else:
        x = rng.standard_normal(out_shape).astype(dtype)
        src = rng.standard_normal(shape).astype(dtype)
    index = rng.integers(0, 6, size=shape, dtype=np.int64)
    coords = _coords(index, dim)
    reached = np.zeros(out_shape, dtype=bool)
    reached[coords] = True
    if np.issubdtype(dtype, np.integer):
        acc = x.astype(np.int64).copy() if include_self else np.zeros(out_shape, dtype=np.int64)
        cnt = np.ones(out_shape, dtype=np.int64) if include_self else np.zeros(out_shape, dtype=np.int64)
        np.add.at(acc, coords, src.astype(np.int64))
        np.add.at(cnt, coords, 1)
        ref = np.where(cnt > 0, np.floor_divide(acc, np.where(cnt > 0, cnt, 1)), x.astype(np.int64)).astype(dtype)
    else:
        acc = x.astype(np.float64).copy() if include_self else np.zeros(out_shape, dtype=np.float64)
        cnt = np.ones(out_shape, dtype=np.float64) if include_self else np.zeros(out_shape, dtype=np.float64)
        np.add.at(acc, coords, src.astype(np.float64))
        np.add.at(cnt, coords, 1.0)
        ref = np.where(cnt > 0, acc / np.where(cnt > 0, cnt, 1.0), x.astype(np.float64)).astype(dtype)
    got = scatter_reduce_wrapper(Tensor.from_numpy(x), dim, Tensor.from_numpy(index),
                                 Tensor.from_numpy(src), "mean", include_self=include_self).numpy()
    assert np.array_equal(got[~reached], x[~reached])
    if np.issubdtype(dtype, np.integer):
        assert np.array_equal(got, ref)
    else:
        tol = 3e-3 if dtype == np.float16 else 1e-5
        np.testing.assert_allclose(got.astype(np.float32), ref.astype(np.float32), rtol=tol, atol=tol)


def test_scatter_reduce_mean_float64_preserves_53_bit_mantissa():
    """On backends supporting float64 (CUDA), scatter_reduce mean divides in float64 without truncating to 24 bits."""
    _accelerator()
    from nbxtensor.backend.runtime import gpu_backend
    if gpu_backend() == "metal":
        pytest.skip("Metal refuses float64")
    from nbxtensor._impl.ops.reduction_wrappers import scatter_reduce_wrapper
    x = np.array([[1.0, 2.0, 3.0]], dtype=np.float64)
    src = np.array([[1.0 + 1e-12, 1.0 + 3e-12]], dtype=np.float64)
    idx = np.array([[0, 0]], dtype=np.int64)
    got = scatter_reduce_wrapper(Tensor.from_numpy(x), 1, Tensor.from_numpy(idx),
                                 Tensor.from_numpy(src), "mean", include_self=False).numpy()
    want = np.array([[1.0 + 2e-12, 2.0, 3.0]], dtype=np.float64)
    np.testing.assert_allclose(got, want, rtol=1e-14, atol=1e-15)


@pytest.mark.parametrize("mode", ["median"])
def test_a_mode_the_wrapper_does_not_run_is_refused_by_name_before_any_launch(mode):
    from nbxtensor._impl.ops.reduction_wrappers import scatter_reduce_wrapper
    with pytest.raises(RuntimeError, match=f"scatter_reduce mode '{mode}' not implemented"):
        scatter_reduce_wrapper(None, 0, None, None, mode, include_self=False)
