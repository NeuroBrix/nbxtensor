"""`mm` at 2 to 8 rows where the matrix unit does not take the GEMM: one launch (`gemv_rows_kernel`) that reads each weight
tile once for all rows, bit-for-bit what one GEMV launch per row gives (the same K sub-chunks, the same pairwise tree, a
running sum a row). What this test would do if the code were wrong: a row's sum mixing another's, a sub-chunk skipped
or doubled at a K that is no multiple of the chunk, rows per program moving a bit, the output of another dtype than the
product's, the key a launch forms differing from the GEMV's (red)."""
import numpy as np
import pytest

from nbxtensor import device as DEV
from nbxtensor._impl.ops import linalg_wrappers as lw
from nbxtensor.dtype.nbx_dtype import DType
from nbxtensor.memory.allocator import DeviceAllocator
from nbxtensor.ops import launch_keys as lk
from nbxtensor.tensor import Tensor


@pytest.fixture(autouse=True)
def _accelerator():
    if DeviceAllocator.device_count() == 0:
        pytest.skip("no accelerator on this machine")


def _dev(a):
    return Tensor.from_numpy(a).to_device(DEV.current())


def _row_loop(w_t, a):
    """The reference: one GEMV launch per row, the weight read M times."""
    return np.stack([lw.mv_wrapper(w_t, _dev(a[i])).numpy() for i in range(a.shape[0])])


@pytest.mark.parametrize("rows", [2, 3, 4, 5, 6, 7, 8])
@pytest.mark.parametrize("n,k", [(512, 384), (333, 700), (96, 128), (257, 1024)])      # K not a multiple of the chunk, N of a tile
def test_rows_are_the_row_loop_bit_for_bit(rows, n, k):
    rng = np.random.default_rng(rows * 1000 + n)
    w = (rng.standard_normal((n, k)) * 0.1).astype(np.float16)
    a = rng.standard_normal((rows, k)).astype(np.float16)
    w_t, a_t = _dev(w), _dev(a)
    want = _row_loop(w_t, a)
    out = lw._nt.empty((rows, n), device=a_t.device, dtype=lw._matmul_out_dtype(w_t))
    lw.gemv_rows_wrapper(w_t, a_t, out)
    assert out.numpy().tobytes() == want.tobytes()


@pytest.mark.parametrize("rows", [2, 5, 8])
def test_a_transposed_weight_view_and_a_widened_activation_give_the_same_bytes(rows):
    """The pre-transposed weight (a (K, N) stride view of an (N, K) buffer) read in place, an fp32 activation over an fp16
    weight (the Volta upcast): the bytes of the rows' GEMVs."""
    rng = np.random.default_rng(7 + rows)
    n, k = 300, 520
    w = (rng.standard_normal((n, k)) * 0.1).astype(np.float16)
    a = rng.standard_normal((rows, k)).astype(np.float32)
    w_t = _dev(w)
    bt = w_t.t().t()                                  # (N, K) through a double transpose: the same strides
    want = _row_loop(bt, a)
    out = lw._nt.empty((rows, n), device=_dev(a).device, dtype=lw._matmul_out_dtype(bt))
    lw.gemv_rows_wrapper(bt, _dev(a), out)
    assert out.numpy().tobytes() == want.tobytes()


@pytest.mark.parametrize("rows", [1, 2, 4, 5, 8])
def test_mm_routes_the_rows_and_matches_the_row_loop(rows):
    rng = np.random.default_rng(31 + rows)
    n, k = 384, 640
    w = (rng.standard_normal((k, n)) * 0.1).astype(np.float16)      # a (K, N) weight as a model holds it
    a = rng.standard_normal((rows, k)).astype(np.float16)
    if not lk.gemv_takes(DType.float16, DType.float16, rows):
        pytest.skip(f"this device's file runs {rows} rows on the matrix GEMM, not as GEMV rows")
    got = lw.mm(_dev(a), _dev(w)).numpy()
    bt = _dev(np.ascontiguousarray(w.T))
    want = _row_loop(bt, a)
    assert got.dtype == np.float16 or got.dtype == np.float32
    assert got.astype(np.float32).tobytes() == want.astype(got.dtype).astype(np.float32).tobytes()


def test_the_rule_the_wrapper_the_cost_and_the_census_share(monkeypatch):
    from nbxtensor._impl.ops import _configs
    half = DType.float16
    real = _configs.active_vendor_profile
    for declared, top in ((None, 4), (6, 6), (8, 8)):
        prof = {k: v for k, v in real().items() if k != "gemv_rows"}
        if declared is not None:
            prof["gemv_rows"] = {"max_rows": declared}
        monkeypatch.setattr(_configs, "active_vendor_profile", lambda prof=prof: prof)
        assert lk.gemv_rows_max() == top
        assert all(lk.gemv_takes(half, half, m) for m in range(1, 5))
        assert not lk.gemv_takes(half, half, 9)
        for m in range(5, 9):
            assert lk.gemv_takes(half, half, m) == (m <= top and not lk.matrix_unit_takes(half, half, m))
            launches = lk.mm_launches(m, 512, 512, half, half, True)
            assert (launches[0][0] == lk.GEMV_VEC) == lk.gemv_takes(half, half, m)


@pytest.mark.parametrize("bad", [3, 9, True, "8"])
def test_a_device_file_row_count_outside_the_kernels_is_refused_by_name(monkeypatch, bad):
    from nbxtensor._impl.ops import _configs
    monkeypatch.setattr(_configs, "active_vendor_profile", lambda: {"gemv_rows": {"max_rows": bad}})
    with pytest.raises(ValueError, match="gemv_rows.max_rows"):
        lk.gemv_rows_max()


def test_activation_rows_that_are_not_k_contiguous_give_the_same_bytes():
    """A (K, M) buffer viewed as (M, K): the rows are strided along K, read as the contiguous ones are."""
    rng = np.random.default_rng(3)
    n, k, rows = 200, 300, 3
    w = (rng.standard_normal((n, k)) * 0.1).astype(np.float16)
    a = rng.standard_normal((rows, k)).astype(np.float16)
    w_t = _dev(w)
    out = lw._nt.empty((rows, n), device=w_t.device, dtype=lw._matmul_out_dtype(w_t))
    lw.gemv_rows_wrapper(w_t, _dev(np.ascontiguousarray(a.T)).t(), out)
    assert out.numpy().tobytes() == _row_loop(w_t, a).tobytes()
