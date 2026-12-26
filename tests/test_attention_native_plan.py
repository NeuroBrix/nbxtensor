"""scaled_dot_product_attention replays from the native op plan on a device, with the bytes of the first call."""
from __future__ import annotations

import numpy as np
import pytest


def _device():
    nbx = pytest.importorskip("nbxtensor")
    from nbxtensor import device as D
    try:
        device = D.Device.default()
    except Exception:
        pytest.skip("a device is required")
    if device.kind == "cpu":
        pytest.skip("a device is required")
    return nbx, device


def _qkv(nbx, dev, seed, shape=(2, 8, 256, 64)):
    rng = np.random.default_rng(seed)
    return [nbx.tensor(rng.normal(size=shape).astype(np.float16), device=dev) for _ in range(3)]


def _hit(nbx, F, q, k, v, causal, scale_bits=0, store_half=False):
    from nbxtensor.backend import launcher as L
    res = F._NATIVE.op_sdpa_fast(nbx.Tensor, q, k, v, 1 if causal else 0, scale_bits, store_half,
                                 L._fast_op_stream()[0], 0)
    return res


def _expect_hit(hit):
    assert hit is not None, "a warm attention call must replay from the native plan"


def _sdpa(nbx, q, k, v, **kw):
    from nbxtensor import nn
    return nn.functional.scaled_dot_product_attention(q, k, v, **kw)


@pytest.fixture
def dev_nbx():
    nbx, dev = _device()
    from nbxtensor.backend import launcher as L
    L.reset_caches()
    return nbx, dev


@pytest.mark.parametrize("causal", [False, True])
def test_a_warm_sdpa_hits_the_plan_with_the_same_bytes(dev_nbx, causal):
    import nbxtensor.nn.functional as F
    nbx, dev = dev_nbx
    q, k, v = _qkv(nbx, dev, 1)
    first = _sdpa(nbx, q, k, v, is_causal=causal).numpy()
    for _ in range(2):
        again = _sdpa(nbx, q, k, v, is_causal=causal)
    hit = _hit(nbx, F, q, k, v, causal)
    _expect_hit(hit)
    assert again.numpy().tobytes() == first.tobytes()
    assert hit.numpy().tobytes() == first.tobytes()


def test_a_custom_scale_keeps_its_own_plan(dev_nbx):
    import struct
    import nbxtensor.nn.functional as F
    nbx, dev = dev_nbx
    q, k, v = _qkv(nbx, dev, 2)
    plain = _sdpa(nbx, q, k, v).numpy()
    scaled = _sdpa(nbx, q, k, v, scale=0.05).numpy()
    for _ in range(2):
        again = _sdpa(nbx, q, k, v, scale=0.05)
    assert again.numpy().tobytes() == scaled.tobytes()
    assert scaled.tobytes() != plain.tobytes()
    bits = struct.unpack("<q", struct.pack("<d", 0.05))[0]
    hit = _hit(nbx, F, q, k, v, False, bits)
    _expect_hit(hit)
    assert hit.numpy().tobytes() == scaled.tobytes()
    assert _sdpa(nbx, q, k, v).numpy().tobytes() == plain.tobytes()


def test_a_reset_drops_the_plan_and_the_next_call_is_the_same(dev_nbx):
    import nbxtensor.nn.functional as F
    from nbxtensor.backend import launcher as L
    nbx, dev = dev_nbx
    q, k, v = _qkv(nbx, dev, 3)
    first = _sdpa(nbx, q, k, v).numpy()
    _sdpa(nbx, q, k, v)
    _expect_hit(_hit(nbx, F, q, k, v, False))
    L.reset_caches()
    assert _hit(nbx, F, q, k, v, False) is None
    assert L._OP_PLAN_KEEPALIVE == []
    assert _sdpa(nbx, q, k, v).numpy().tobytes() == first.tobytes()


def _matmul_hit(nbx, a, b, store_half=False):
    from nbxtensor.backend import launcher as L
    import nbxtensor.nn.functional as F
    return F._NATIVE.op_matmul_fast(nbx.Tensor, a, b, store_half, L._fast_op_stream()[0], 0)


@pytest.mark.parametrize("pattern", ["qqq", "qkk", "qkv"])
def test_sdpa_hits_its_own_plan_whatever_buffers_the_inputs_share(dev_nbx, pattern):
    import nbxtensor.nn.functional as F
    nbx, dev = dev_nbx
    q, k, v = _qkv(nbx, dev, 4)
    ins = {"qqq": (q, q, q), "qkk": (q, k, k), "qkv": (q, k, v)}[pattern]
    ref = _sdpa(nbx, *ins).numpy()
    from nbxtensor.backend import launcher as L
    L.reset_caches()
    for _ in range(3):
        again = _sdpa(nbx, *ins)
    _expect_hit(_hit(nbx, F, *ins, False))
    assert again.numpy().tobytes() == ref.tobytes()
    # every other pattern still gives its own bytes
    for other in ("qqq", "qkk", "qkv"):
        o = {"qqq": (q, q, q), "qkk": (q, k, k), "qkv": (q, k, v)}[other]
        got = _sdpa(nbx, *o).numpy()
        L.reset_caches()
        assert got.tobytes() == _sdpa(nbx, *o).numpy().tobytes()


def test_matmul_hits_its_own_plan_aliased_or_not(dev_nbx):
    from nbxtensor.backend import launcher as L
    nbx, dev = dev_nbx
    a = nbx.tensor(np.random.default_rng(5).normal(size=(64, 64)).astype(np.float16), device=dev)
    b = nbx.tensor(np.random.default_rng(6).normal(size=(64, 64)).astype(np.float16), device=dev)
    L.reset_caches()
    ref_aa = nbx.matmul(a, a).numpy()
    ref_ab = nbx.matmul(a, b).numpy()
    L.reset_caches()
    for _ in range(3):
        assert nbx.matmul(a, a).numpy().tobytes() == ref_aa.tobytes()
        assert nbx.matmul(a, b).numpy().tobytes() == ref_ab.tobytes()
    for x, y, ref in ((a, a, ref_aa), (a, b, ref_ab)):
        hit = _matmul_hit(nbx, x, y)
        assert hit is not None, "a warm matmul must replay from the native plan"
        assert hit.numpy().tobytes() == ref.tobytes()
    assert _matmul_hit(nbx, a, b.narrow(0, 0, 63)) is None, "the rows of the second operand are in the native key"


def test_a_call_with_several_launches_falls_back_to_the_plain_path(dev_nbx):
    from nbxtensor.backend import launcher as L
    nbx, dev = dev_nbx
    q, k, v = _qkv(nbx, dev, 7, shape=(1, 2, 33, 64))
    mask = nbx.tensor(np.zeros((33, 33), dtype=np.float16), device=dev)
    ref = _sdpa(nbx, q, k, v, attn_mask=mask).numpy()
    for _ in range(3):
        assert _sdpa(nbx, q, k, v, attn_mask=mask).numpy().tobytes() == ref.tobytes()


def test_a_told_matmul_replays_its_own_plan_and_never_the_conservative_one(dev_nbx):
    from nbxtensor.backend import launcher as L
    nbx, dev = dev_nbx
    a = nbx.tensor(np.random.default_rng(8).normal(size=(64, 64)).astype(np.float16), device=dev)
    b = nbx.tensor(np.random.default_rng(9).normal(size=(64, 64)).astype(np.float16), device=dev)
    L.reset_caches()
    for _ in range(3):
        told = nbx.matmul(a, b, contract_half=True)
    hit = _matmul_hit(nbx, a, b, store_half=True)
    assert hit is not None, "a warm told matmul must replay from its native plan"
    assert hit.dtype == told.dtype and hit.numpy().tobytes() == told.numpy().tobytes()
    assert _matmul_hit(nbx, a, b, store_half=False) is None, "a told plan is never served to a conservative call"
