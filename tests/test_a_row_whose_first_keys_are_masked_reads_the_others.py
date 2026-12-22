"""An attention row whose first keys are all masked attends the keys it does read (a sliding window past its length, a
left-padded prompt). The flash kernels walk the keys tile by tile under a running maximum: from -inf, a first tile
wholly masked gave -inf - (-inf) = NaN, carried through the later tiles and then scrubbed to 0 by the guard of a fully
masked row - a silent zero for a row that reads keys. A row that reads no key at all stays 0, its log-sum-exp -inf."""
import numpy as np
import pytest

from nbxtensor import DType, Tensor, device
from nbxtensor._impl.ops import attention_wrappers as A
from nbxtensor.backend import launcher

H, HK, TQ, TK, D = 4, 2, 70, 330, 64


def _mask(kind):
    q, k = np.arange(TQ)[:, None] + TK - TQ, np.arange(TK)[None, :]
    if kind == "window":
        return (k <= q) & (k > q - 20)
    if kind == "left padding":
        return (k <= q) & (k >= 200)
    out = (k <= q) & (k > q - 20)
    out[7] = False                                                         # one row reads nothing
    return out


@pytest.mark.parametrize("dtype", [DType.float16, DType.float32, DType.bfloat16], ids=["fp16", "fp32", "bf16"])
@pytest.mark.parametrize("route", ["unit", "dot", "math"])
@pytest.mark.parametrize("kind", ["window", "left padding", "a row with no key"])
def test_a_row_whose_first_keys_are_masked_reads_the_others(kind, route, dtype, monkeypatch):
    if device.count() == 0:
        pytest.skip("needs a GPU device: none visible on this host")
    rng = np.random.default_rng(11)
    up = lambda a: Tensor.from_numpy(np.ascontiguousarray(a), device=0)
    qt, kt, vt = (up(rng.standard_normal((1, h, t, D)).astype(np.float32)).to(dtype)
                  for h, t in ((H, TQ), (HK, TK), (HK, TK)))
    q, k, v = (t.to(DType.float32).numpy() for t in (qt, kt, vt))              # the values as `dtype` holds them
    if route == "unit" and A._lk.unit_flash(D, qt._dtype, kt._dtype, vt._dtype) is None:
        pytest.skip("the profile declares no matrix unit for these operands")
    if route == "dot":
        monkeypatch.setattr(A._lk, "unit_flash", lambda *a, **kw: None)
    monkeypatch.setattr(A._lk, "sdpa_route", lambda *a, **kw: ("math" if route == "math" else "flash", 0))
    launcher.drop_op_plans()
    ok, scale = _mask(kind), D ** -0.5
    mask = up(np.where(ok, 0.0, -np.inf).astype(np.float32))
    got, lse = A.scaled_dot_product_attention_wrapper(qt, kt, vt, attn_mask=mask, scale=scale, k_pre_transposed=False,
                                                      return_lse=True)
    launcher.drop_op_plans()
    got, lse = got.to(DType.float32).numpy()[0].astype(np.float64), lse.numpy()[0].astype(np.float64)
    reads = ok.any(-1)
    for h in range(H):
        kh, vh = (x[0, h // (H // HK)].astype(np.float64) for x in (k, v))
        s = np.where(ok, q[0, h].astype(np.float64) @ kh.T * scale, -np.inf)[reads]
        m = s.max(-1, keepdims=True)
        p = np.exp(s - m)
        assert np.abs(got[h][reads] - p @ vh / p.sum(-1, keepdims=True)).max() < 1e-2
        assert np.abs(lse[h][reads] - (m[:, 0] + np.log(p.sum(-1)))).max() < 1e-2
    assert (got[:, ~reads] == 0).all() and np.isneginf(lse[:, ~reads]).all()
