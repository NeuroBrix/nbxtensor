"""`PagedKVCache(kv_quant="fp8")`: a row of K or V is a byte a value (float8 e4m3fn codes of x / scale, scale = max|x| / 448,
round to nearest even, saturating) and one float32 scale. What this test would do if the code were wrong: a code
off by one at a rounding tie or in the subnormal range, a sign lost, a scale of the wrong row, the decode step reading
codes it did not write, the host tier or spill decoding differently from the card (red). The reference is a brute-force
table of the 127 finite e4m3fn values built from the format's definition, not from the kernel's arithmetic."""
import numpy as np
import pytest

from nbxtensor import device as DEV
from nbxtensor._impl.ops.paged_kv_fp8 import dequantize_fp8_numpy
from nbxtensor._impl.ops.paged_kv_quant import dequantize_pages_numpy
from nbxtensor.dtype.nbx_dtype import DType
from nbxtensor.memory.allocator import DeviceAllocator
from nbxtensor.memory.paged_kv import PagedKVCache
from nbxtensor.tensor import Tensor

HK, H, D, PT = 2, 8, 64, 64


def _table():
    t = np.zeros(127, np.float32)
    for c in range(127):
        e, m = c >> 3, c & 7
        t[c] = m * 2.0 ** -9 if e == 0 else (1 + m / 8) * 2.0 ** (e - 7)
    return t


TABLE = _table()


def _reference(x):
    """x float32 `[..., D]` -> (codes, scale): nearest finite code, a tie to the even code, saturating at 448."""
    scale = np.maximum(np.abs(x).max(-1, keepdims=True) / np.float32(448), np.float32(1e-8)).astype(np.float32)
    d = np.abs(np.abs(x / scale)[..., None] - TABLE)
    best = d.argmin(-1)
    two = np.sort(d, -1)
    tie = two[..., 0] == two[..., 1]
    return np.where(tie & (best % 2 == 1), best + 1, best), scale


def _dev(a):
    return Tensor.from_numpy(a).to_device(DEV.current())


@pytest.fixture
def accelerator():
    if DeviceAllocator.device_count() == 0:
        pytest.skip("no accelerator on this machine")


def _cache(layers=1, kv_quant="fp8", cap=512):
    return PagedKVCache(layers, HK, D, D, cap, DType.float16, PT, False, kv_quant=kv_quant)


def _decoded(codes, scale, x):
    sign = np.where(x < 0, np.float32(-1), np.float32(1))      # fp32 throughout, as the kernel multiplies (fp64 would round once, not twice)
    return (sign * TABLE[codes] * scale).astype(np.float16)


def test_the_host_decode_is_the_format_for_all_127_finite_codes():
    codes = np.arange(127, dtype=np.uint8)
    got = dequantize_fp8_numpy(np.concatenate([codes, codes | 128])[None], np.ones(1, np.float32), np.float32)[0]
    assert got[:127].tolist() == TABLE.tolist() and got[127:].tolist() == (-TABLE).tolist()
    assert dequantize_pages_numpy(codes[None], np.full(1, 2.0, np.float32), None, "fp8", DType.float32)[0, 126] == 896.0


def test_the_pool_is_a_byte_a_value_with_no_zero_point():
    c = _cache()
    kp, vp, ks, vs, kz, vz = c._new_pools(3, 0)
    assert kp.nbx_dtype == DType.uint8 and tuple(kp.shape) == (3, HK, PT, D) and kz is None and vz is None
    assert c.clone_empty().kv_quant == "fp8"


def test_append_and_gather_give_the_reference_codes_bit_for_bit(accelerator):
    rng = np.random.default_rng(1)
    x = (rng.standard_normal((1, HK, 100, D)) * rng.choice([0.01, 1, 30], (1, HK, 100, 1))).astype(np.float16)
    x[0, 0, 0, :] = 0.0                                              # a zero row: scale floor, zero codes
    x[0, 0, 1, :] = np.float16(1e-6)                                 # a row far below the subnormal step of its scale
    c = _cache()
    c.prefill(0, _dev(x), _dev(x))
    codes, scale = _reference(x.astype(np.float32))
    want = _decoded(codes, scale, x)
    for which in ("k", "v"):
        got = c.gather_pages(0, which, 100, HK, DType.float16).numpy()
        assert got.tobytes() == want.tobytes()


def test_rounding_ties_and_the_saturation_edge(accelerator):
    # one row whose max is 448 (scale 1): the values sit exactly on the midpoints between neighbouring codes
    mids = ((TABLE[:126] + TABLE[1:127]) / 2).astype(np.float32)
    row = np.zeros(D, np.float32)
    row[0] = 448.0
    rows = []
    for i in range(0, mids.size, D - 1):
        r = row.copy()
        chunk = mids[i:i + D - 1]
        r[1:1 + chunk.size] = chunk
        rows.append(r)
    x = np.stack(rows).astype(np.float32)
    x16 = x.astype(np.float16)
    n = x16.shape[0]
    xk = np.broadcast_to(x16[None, None], (1, HK, n, D)).copy()
    c = _cache()
    c.prefill(0, _dev(xk), _dev(xk))
    got = c.gather_pages(0, "k", n, HK, DType.float16).numpy()[0, 0]
    codes, scale = _reference(x16.astype(np.float32))
    assert got.tobytes() == _decoded(codes, scale, x16).tobytes()
    assert np.abs(got).max() == 448.0


def test_the_decode_step_appends_the_reference_codes_and_attends_over_them(accelerator):
    rng = np.random.default_rng(5)
    prompt = 70
    fp8, ref = _cache(), _cache(kv_quant="none")
    kv = rng.standard_normal((2, 1, HK, prompt, D)).astype(np.float16)
    for c in (fp8, ref):
        c.prefill(0, _dev(kv[0]), _dev(kv[1]))
    q = rng.standard_normal((1, H, 1, D)).astype(np.float16)
    k = rng.standard_normal((1, HK, 1, D)).astype(np.float16)
    v = rng.standard_normal((1, HK, 1, D)).astype(np.float16)
    out = fp8.decode(0, _dev(q), _dev(k), _dev(v), D ** -0.5).numpy().astype(np.float32)
    exact = ref.decode(0, _dev(q), _dev(k), _dev(v), D ** -0.5).numpy().astype(np.float32)
    assert fp8.get_cache_len() == prompt + 1
    # the step's own row was written as the reference codes
    codes, scale = _reference(k.astype(np.float32))
    got = fp8.gather_pages(0, "k", prompt + 1, HK, DType.float16).numpy()[:, :, prompt:]
    assert got.tobytes() == _decoded(codes, scale, k).tobytes()
    # attention over e4m3fn keys and values stays near the fp16 cache's
    cos = float((out * exact).sum() / (np.linalg.norm(out) * np.linalg.norm(exact)))
    assert cos > 0.999 and np.abs(out - exact).max() < 0.05


def test_a_row_count_other_than_one_is_refused_by_name(accelerator):
    c = _cache()
    c.prefill(0, _dev(np.zeros((1, HK, 8, D), np.float16)), _dev(np.zeros((1, HK, 8, D), np.float16)))
    q = _dev(np.zeros((1, H, 2, D), np.float16))
    kv = _dev(np.zeros((1, HK, 2, D), np.float16))
    with pytest.raises(RuntimeError, match="kv_quant 'fp8'"):
        c.decode_rows(0, q, kv, kv, 1.0)


def test_bytes_a_token_are_half_of_fp16_and_one_scale(accelerator):
    c = _cache()
    kp, _vp, ks, _vs, _kz, _vz = c._new_pools(1, 0)
    per_token = (kp.numel() + ks.numel() * 4) // (HK * PT)
    assert per_token == D + 4 and (D * 2) / per_token > 1.8


def test_a_dense_sweep_of_values_is_the_format_at_scale_one(accelerator):
    """Rows whose max is 448 have scale exactly 1, so the values after it reach the encoder as they are: a dense
    sweep over the normal range, the subnormal range and the edge, in rows of its own."""
    rng = np.random.default_rng(9)
    vals = np.concatenate([rng.uniform(-448, 448, 4096), rng.uniform(-0.02, 0.02, 2048),
                           [0.0, -0.0, 448.0, -448.0, 440.0, 0.015625, 2.0 ** -10, 2.0 ** -9 * 1.5, 2.0 ** -9 * 0.5]])
    vals = np.concatenate([vals, np.zeros(-vals.size % (D - 1))]).astype(np.float16).reshape(-1, D - 1)
    x = np.concatenate([np.full((vals.shape[0], 1), 448.0, np.float16), vals], axis=1)
    n = x.shape[0]
    xk = np.broadcast_to(x[None, None], (1, HK, n, D)).copy()
    c = _cache(cap=n + PT)
    c.prefill(0, _dev(xk), _dev(xk))
    got = c.gather_pages(0, "k", n, HK, DType.float16).numpy()[0, 1]
    codes, scale = _reference(x.astype(np.float32))
    assert (scale == 1.0).all()
    assert got.tobytes() == _decoded(codes, scale, x).tobytes()


def test_many_rows_of_any_scale_give_the_reference_bytes(accelerator):
    """Scales that are not a power of two (a row's max / 448 is rarely exact): the stored scale and every code must be the
    correctly rounded ones, or an exact fp16 tie of code x scale or a value at a code midpoint rounds the other way. A
    backend whose plain `/` is approximate fails here, where rows of scale 1 cannot."""
    rng = np.random.default_rng(7)
    rows = 400
    x = (rng.standard_normal((1, HK, rows, D)) * rng.choice([0.013, 0.37, 1, 7.3, 30], (1, HK, rows, 1))).astype(np.float16)
    c = _cache(cap=1024)
    c.prefill(0, _dev(x), _dev(x))
    codes, scale = _reference(x.astype(np.float32))
    want = _decoded(codes, scale, x)
    for which in ("k", "v"):
        assert c.gather_pages(0, which, rows, HK, DType.float16).numpy().tobytes() == want.tobytes()
