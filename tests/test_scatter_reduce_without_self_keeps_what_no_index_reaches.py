"""scatter_reduce with include_self=False (aten): a position some index reaches is the reduction of the values
scattered there ALONE; a position no index reaches keeps the input's value. The wrapper filled the whole output with the
mode's identity (0, -inf, +inf), so every unreached position lost the input; amax and amin also passed the infinity to
`empty_like` as its dtype and crashed. Proven against numpy on floating and integer dtypes, along a middle dim, with
duplicates; include_self=True is unchanged, and a mode the wrapper does not run is refused by name before any launch."""
import zlib

import numpy as np
import pytest

from nbxtensor.tensor import Tensor

MODES = ["sum", "amax", "amin"]
DTYPES = [np.float32, np.float16, np.int32, np.int64]
#: Triton has no float16 atomic max / min ("atomic_max does not support fp16", on main as here): a half amax / amin
#: is outside these kernels whatever include_self says, so the half cases run the sum only
CASES = [(m, d) for m in MODES for d in DTYPES if not (d == np.float16 and m != "sum")]
_REDUCE = {"sum": np.add, "amax": np.maximum, "amin": np.minimum}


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
        x = rng.integers(-50, 50, size=out_shape).astype(dtype)
        src = rng.integers(-50, 50, size=shape).astype(dtype)
    else:
        x = rng.standard_normal(out_shape).astype(dtype)
        src = rng.standard_normal(shape).astype(dtype)
    index = rng.integers(0, 6, size=shape, dtype=np.int64)    # positions 6, 7, 8 never reached; duplicates likely
    reached = np.zeros(out_shape, dtype=bool)
    reached[_coords(index, dim)] = True
    if include_self:
        ref = x.copy()
    else:
        ref = x.copy()
        ident = 0 if mode == "sum" else (
            (np.iinfo(dtype).min if mode == "amax" else np.iinfo(dtype).max) if np.issubdtype(dtype, np.integer)
            else (-np.inf if mode == "amax" else np.inf))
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
    if mode == "sum" and not np.issubdtype(dtype, np.integer):
        tol = 2e-3 if dtype == np.float16 else 1e-5
        np.testing.assert_allclose(got.astype(np.float32), ref.astype(np.float32), rtol=tol, atol=tol)
    else:
        assert np.array_equal(got, ref)


@pytest.mark.parametrize("mode", ["prod", "mean", "median"])
def test_a_mode_the_wrapper_does_not_run_is_refused_by_name_before_any_launch(mode):
    from nbxtensor._impl.ops.reduction_wrappers import scatter_reduce_wrapper
    with pytest.raises(RuntimeError, match=f"scatter_reduce mode '{mode}' not implemented"):
        scatter_reduce_wrapper(None, 0, None, None, mode, include_self=False)
