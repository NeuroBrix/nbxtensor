"""The doors that reduce, reshape, create, sample or index (`_door_core.py` says how a record is written)."""
from __future__ import annotations

import math

import numpy as np
import pytest

import nbxtensor as nt
from nbxtensor import memory, random as nbx_random

from _door_core import AsDtype, DoorInfo, DoorSample, values

_MIB = 1 << 20


# ---- helpers -------------------------------------------------------------------------------------------------------

def _raw(x):
    return x.values if isinstance(x, AsDtype) else x


def _as_input(arr, dtype):
    if dtype == "bfloat16":
        u = np.asarray(arr, dtype=np.float32).view(np.uint32)
        bf = np.asarray(u & np.uint32(0xFFFF0000), dtype=np.uint32).view(np.float32)
        return AsDtype(bf, "bfloat16")
    return arr


def _vals(shape, dtype, low=-3.0, high=3.0, start=0):
    return _as_input(values(shape, dtype, low, high, start=start), dtype)


def _numel(shape):
    return int(np.prod(shape, dtype=np.int64))


def _ref_dtype(dtype):
    return np.float64 if dtype in ("float16", "bfloat16", "float32") else np.dtype(dtype)


def _fill_val(dtype):
    if dtype == "bool":
        return True
    if dtype == "uint8":
        return 7
    if dtype in ("int8", "int16", "int32", "int64"):
        return -5
    return 2.5


def _rtol_atol(dtype, *, f32=(2e-5, 1e-6), f16=(5e-3, 5e-3), bf16=(2e-2, 2e-2)):
    if dtype == "float32":
        return f32
    if dtype == "float16":
        return f16
    if dtype == "bfloat16":
        return bf16
    return (0.0, 0.0)


def _std_shapes(regime):
    return {
        "petit": [(), (1,), (7,), (3, 5)],
        "moyen": [(1_025,), (5, 7, 37)],
        "grand": [(1_048_579,)],
        "vide": [(0,), (2, 0, 4)],
    }[regime]


def _nd_shapes(regime):
    return {
        "petit": [(2, 3), (2, 3, 5)],
        "moyen": [(32, 41), (4, 17, 19)],
        "grand": [(1_024, 1_025)],
        "vide": [(0, 3), (2, 0, 4)],
    }[regime]


# ---- contracts (host/creation/random/in-place) ---------------------------------------------------------------------

def _from_numpy(device):
    for shape in ((1,), (3, 5), (32, 33), (1_048_579,), (0,), (2, 0, 4)):
        for dt in ("float32", "float16", "int32", "int64", "uint8", "bool"):
            arr = values(shape, dt, 0 if dt == "uint8" else -10, 10)
            t = nt.from_numpy(arr, device=device)
            assert t.shape == shape and t.nbx_dtype.name.rstrip("_") == dt
            np.testing.assert_array_equal(t.numpy(), arr)
        if _numel(shape) >= _MIB and device is not None:
            memory.release_cached()
    # CPU shares contiguous host memory
    host = np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float32)
    t_cpu = nt.from_numpy(host, device="cpu")
    assert t_cpu.device.kind == "cpu"
    host[0] = 99.0
    assert float(t_cpu.numpy()[0]) == 99.0


def _from_bytes(device):
    for dt, np_dt in (("float32", np.float32), ("float16", np.float16), ("int32", np.int32), ("uint8", np.uint8)):
        for n in (1, 13, 2_048, 1_048_576, 0):
            arr = values((n,), dt, 0 if dt == "uint8" else -10, 10).astype(np_dt)
            t = nt.from_bytes(arr.tobytes(), dtype=dt, device=device)
            assert t.shape == (n,) and t.nbx_dtype.name.rstrip("_") == dt
            np.testing.assert_array_equal(t.numpy(), arr)
            if n >= _MIB and device is not None:
                memory.release_cached()
    # bfloat16 raw bits + count & offset
    bf_f32 = np.array([1.0, -2.5, 0.25, 4.0], dtype=np.float32)
    bf_u16 = (bf_f32.view(np.uint32) >> np.uint32(16)).astype(np.uint16)
    t_bf = nt.from_bytes(bf_u16.tobytes(), dtype="bfloat16", count=2, offset=2, device=device)
    assert t_bf.shape == (2,) and t_bf.nbx_dtype.name == "bfloat16"
    np.testing.assert_array_equal(t_bf.float().numpy(), bf_f32[1:3])
    with pytest.raises(ValueError):
        nt.from_bytes(b"\x00\x01\x02", dtype="float32", device=device)


def _frombuffer(device):
    for dt, np_dt in (("float32", np.float32), ("float16", np.float16), ("int64", np.int64), ("uint8", np.uint8)):
        for n in (1, 11, 2_048, 1_048_576, 0):
            arr = values((n,), dt, 0 if dt == "uint8" else -10, 10).astype(np_dt)
            buf = bytearray(arr.tobytes())
            t = nt.frombuffer(memoryview(buf), dtype=dt, device=device)
            assert t.shape == (n,) and t.nbx_dtype.name.rstrip("_") == dt
            np.testing.assert_array_equal(t.numpy(), arr)
            if n >= _MIB and device is not None:
                memory.release_cached()
    # count + offset
    arr = np.arange(8, dtype=np.int32)
    t_sub = nt.frombuffer(arr.tobytes(), dtype="int32", count=3, offset=8, device=device)
    np.testing.assert_array_equal(t_sub.numpy(), arr[2:5])
    with pytest.raises(ValueError):
        nt.frombuffer(b"\x00\x01", dtype="int32", device=device)


def _functional_tensor(device):
    # Python scalars
    assert nt.functional.tensor(True, device=device).nbx_dtype.name.rstrip("_") == "bool"
    assert nt.functional.tensor(7, device=device).nbx_dtype.name == "int64"
    assert nt.functional.tensor(1.5, device=device).nbx_dtype.name == "float32"
    # Nested list + bfloat16 cast
    t_bf = nt.functional.tensor([[1.0, -2.5], [0.5, 4.0]], dtype="bfloat16", device=device)
    assert t_bf.shape == (2, 2) and t_bf.nbx_dtype.name == "bfloat16"
    np.testing.assert_array_equal(t_bf.float().numpy(), np.array([[1.0, -2.5], [0.5, 4.0]], dtype=np.float32))
    # NumPy arrays across petit / moyen / grand / vide
    for shape in ((7,), (32, 33), (1_048_579,), (0,)):
        arr = values(shape, "float32")
        t = nt.functional.tensor(arr, device=device)
        assert t.shape == shape and t.nbx_dtype.name == "float32"
        np.testing.assert_array_equal(t.numpy(), arr)
        if _numel(shape) >= _MIB and device is not None:
            memory.release_cached()
    # CPU copy does not alias source array
    host = np.array([1.0, 2.0, 3.0], dtype=np.float32)
    t_cpu = nt.functional.tensor(host, device="cpu")
    host[0] = 42.0
    assert float(t_cpu.numpy()[0]) == 1.0
    # Passing an existing Tensor is refused
    with pytest.raises(TypeError):
        nt.functional.tensor(t_cpu)


def _empty(device):
    for shape in ((), (1,), (7,), (3, 5), (1_025,), (32, 41), (1_048_579,), (0,), (2, 0, 4)):
        for dt in ("float16", "bfloat16", "float32", "int32", "int64", "uint8", "bool"):
            t = nt.empty(shape, dtype=dt, device=device)
            assert t.shape == shape
            assert t.nbx_dtype.name.rstrip("_") == dt
            assert t.numel() == _numel(shape)
        if _numel(shape) >= _MIB and device is not None:
            memory.release_cached()
    # Variadic size form
    tv = nt.empty(2, 3, 4, dtype="float32", device=device)
    assert tv.shape == (2, 3, 4) and tv.nbx_dtype.name == "float32"


def _empty_like(device):
    for shape in ((), (7,), (32, 41), (1_048_579,), (0,), (2, 0, 4)):
        for dt in ("float16", "bfloat16", "float32", "int32", "int64", "uint8", "bool"):
            base = nt.zeros(shape, dtype=dt, device=device)
            t = nt.empty_like(base)
            assert t.shape == shape and t.nbx_dtype == base.nbx_dtype and t.numel() == _numel(shape)
        if _numel(shape) >= _MIB and device is not None:
            memory.release_cached()
    base = nt.zeros((3, 5), dtype="float32", device=device)
    t_cast = nt.empty_like(base, dtype="int32")
    assert t_cast.shape == (3, 5) and t_cast.nbx_dtype.name == "int32"


def _rand(device):
    for dt in ("float16", "bfloat16", "float32"):
        for shape in ((1,), (7,), (3, 5), (2_048,), (1_048_576,), (0,), (2, 0, 4)):
            t = nt.rand(shape, dtype=dt, device=device)
            assert t.shape == shape and t.nbx_dtype.name == dt
            arr = (t.float() if dt == "bfloat16" else t).numpy()
            if arr.size > 0:
                assert np.all(np.isfinite(arr))
                assert float(arr.min()) >= 0.0 and float(arr.max()) <= 1.0
            if _numel(shape) >= _MIB and device is not None:
                memory.release_cached()
    # Reproducibility under seed
    nbx_random.manual_seed(4310)
    a = nt.rand((64,), dtype="float32", device=device).numpy()
    nbx_random.manual_seed(4310)
    b = nt.rand((64,), dtype="float32", device=device).numpy()
    np.testing.assert_array_equal(a, b)


def _randn(device):
    for dt in ("float16", "bfloat16", "float32"):
        for shape in ((1,), (7,), (3, 5), (2_048,), (1_048_576,), (0,), (2, 0, 4)):
            t = nt.randn(shape, dtype=dt, device=device)
            assert t.shape == shape and t.nbx_dtype.name == dt
            arr = (t.float() if dt == "bfloat16" else t).numpy()
            if arr.size > 0:
                assert np.all(np.isfinite(arr))
            if _numel(shape) >= _MIB and dt == "float32":
                assert abs(float(arr.mean())) < 0.05
                assert 0.9 < float(arr.std()) < 1.1
            if _numel(shape) >= _MIB and device is not None:
                memory.release_cached()
    nbx_random.manual_seed(4310)
    a = nt.randn((64,), dtype="float32", device=device).numpy()
    nbx_random.manual_seed(4310)
    b = nt.randn((64,), dtype="float32", device=device).numpy()
    np.testing.assert_array_equal(a, b)


def _randn_like(device):
    for dt in ("float16", "bfloat16", "float32"):
        for shape in ((7,), (32, 41), (1_048_576,), (0,), (2, 0, 4)):
            base = nt.zeros(shape, dtype=dt, device=device)
            t = nt.randn_like(base)
            assert t.shape == shape and t.nbx_dtype.name == dt
            arr = (t.float() if dt == "bfloat16" else t).numpy()
            if arr.size > 0:
                assert np.all(np.isfinite(arr))
            if _numel(shape) >= _MIB and device is not None:
                memory.release_cached()
    base = nt.zeros((64,), dtype="float32", device=device)
    nbx_random.manual_seed(4310)
    a = nt.randn_like(base).numpy()
    nbx_random.manual_seed(4310)
    b = nt.randn_like(base).numpy()
    np.testing.assert_array_equal(a, b)


def _make_bitmask(rows, vocab, allowed_mod):
    words = -(-vocab // 32)
    bits = np.zeros((rows, words * 32), dtype=np.uint8)
    for r in range(rows):
        idx = np.arange(r % allowed_mod, vocab, allowed_mod)
        if idx.size == 0 and vocab > 0:
            idx = np.array([0])
        bits[r, idx] = 1
    packed = np.packbits(bits.reshape(rows, words, 32)[:, :, ::-1], axis=2).view(">u4").astype(np.uint32)
    return packed.view(np.int32).reshape(rows, words), bits[:, :vocab].astype(bool)


def _apply_token_bitmask(device):
    for rows, vocab, mod in ((1, 37, 3), (2, 2_048, 5), (2, 524_288, 7)):
        logits_np = values((rows, vocab), "float32", -5.0, 5.0)
        mask_i32, allowed = _make_bitmask(rows, vocab, mod)
        t = nt.from_numpy(logits_np, device=device)
        ret = nt.apply_token_bitmask(t, mask_i32)
        assert ret is None
        want = np.where(allowed, logits_np, np.float32(-np.inf))
        np.testing.assert_array_equal(t.numpy(), want)
        if rows * vocab >= _MIB and device is not None:
            memory.release_cached()
    # Empty bitmask (0 allowed tokens) is refused
    t_small = nt.from_numpy(values((1, 32), "float32"), device=device)
    with pytest.raises(RuntimeError):
        nt.apply_token_bitmask(t_small, np.zeros((1, 1), dtype=np.int32))
    # Wrong dtype refused
    t_f16 = nt.from_numpy(values((1, 32), "float16"), device=device)
    with pytest.raises(ValueError):
        nt.apply_token_bitmask(t_f16, np.ones((1, 1), dtype=np.int32))


# ---- creation ops (tensor) -----------------------------------------------------------------------------------------

def _zeros(regime, dtype):
    shapes = _std_shapes(regime)
    ref = lambda s, dtype=None: np.zeros(s, dtype=_ref_dtype(dtype))
    samples = [DoorSample((s,), {"dtype": dtype}, ref, elements=_numel(s)) for s in shapes]
    if regime == "petit":
        samples.append(DoorSample((2, 3), {"dtype": dtype},
                                  lambda *a, dtype=None: np.zeros(a, dtype=_ref_dtype(dtype)), elements=6))
    return samples


def _ones(regime, dtype):
    shapes = _std_shapes(regime)
    ref = lambda s, dtype=None: np.ones(s, dtype=_ref_dtype(dtype))
    samples = [DoorSample((s,), {"dtype": dtype}, ref, elements=_numel(s)) for s in shapes]
    if regime == "petit":
        samples.append(DoorSample((2, 3), {"dtype": dtype},
                                  lambda *a, dtype=None: np.ones(a, dtype=_ref_dtype(dtype)), elements=6))
    return samples


def _full(regime, dtype):
    shapes = _std_shapes(regime)
    val = _fill_val(dtype)
    ref = lambda s, v, dtype=None: np.full(s, v, dtype=_ref_dtype(dtype))
    return [DoorSample((s, val), {"dtype": dtype}, ref, elements=_numel(s)) for s in shapes]


def _arange(regime, dtype):
    is_half = dtype in ("float16", "bfloat16")
    if regime == "petit":
        cases = [(0, 10, 1), (2, 17, 3), (10, 2, -2)]
    elif regime == "moyen":
        cases = [(0, 2048, 1)] if is_half else [(0, 4096, 1), (100, 4196, 2)]
    elif regime == "grand":
        if is_half:
            # float16 overflows past 65504; step 0.0005 over [0, 524.288) gives 1,048,576 finite values
            cases = [(0.0, 524.288, 0.0005)]
        else:
            cases = [(0, 1_048_576, 1)]
    else:
        cases = [(5, 5, 1), (5, 2, 1)]
    rtol, atol = _rtol_atol(dtype, f32=(1e-6, 1e-6), f16=(2e-3, 1e-3), bf16=(1e-2, 1e-2))

    def _ref(start, end, step, dtype=None):
        if (step > 0 and start >= end) or (step < 0 and start <= end):
            return np.empty((0,), dtype=_ref_dtype(dtype))
        n = int(math.ceil((end - start) / step))
        vals = start + np.arange(n, dtype=np.float64 if dtype in ("float16", "bfloat16", "float32") else np.int64) * step
        return vals.astype(_ref_dtype(dtype))

    samples = []
    for start, end, step in cases:
        n = 0 if ((step > 0 and start >= end) or (step < 0 and start <= end)) else int(math.ceil((end - start) / step))
        samples.append(DoorSample((start, end, step), {"dtype": dtype}, _ref, rtol=rtol, atol=atol, elements=n))
    return samples


def _zeros_like(regime, dtype):
    return [DoorSample((_vals(s, dtype),), reference_fn_or_value=lambda x: np.zeros(_raw(x).shape, dtype=_ref_dtype(dtype)))
            for s in _std_shapes(regime)]


def _ones_like(regime, dtype):
    return [DoorSample((_vals(s, dtype),), reference_fn_or_value=lambda x: np.ones(_raw(x).shape, dtype=_ref_dtype(dtype)))
            for s in _std_shapes(regime)]


def _full_like(regime, dtype):
    val = _fill_val(dtype)
    return [DoorSample((_vals(s, dtype), val), reference_fn_or_value=lambda x, v: np.full(_raw(x).shape, v, dtype=_ref_dtype(dtype)))
            for s in _std_shapes(regime)]


# ---- reductions & orderings ----------------------------------------------------------------------------------------

def _sum(regime, dtype):
    is_int = dtype in ("int32", "int64")
    low, high = (-5, 5) if is_int else (-1.0, 1.0)
    cases = {
        "petit": [((), {}), ((7,), {}), ((3, 5), {"dim": 1}), ((3, 5), {"dim": 0, "keepdim": True}),
                  ((2, 3, 4), {"dim": (0, 2)})],
        "moyen": [((1_025,), {}), ((32, 41), {"dim": 1}), ((4, 17, 19), {"dim": (1, 2), "keepdim": True})],
        "grand": [((1_048_579,), {}), ((1_024, 1_025), {"dim": 1})],
        "vide": [((0,), {}), ((2, 0, 4), {"dim": 1, "keepdim": True})],
    }[regime]
    rtol, atol = _rtol_atol(dtype, f32=(2e-5, 1e-4), f16=(5e-3, 5e-2), bf16=(2e-2, 1e-1))
    out_dt = np.int64 if is_int else np.float64

    def _ref(x, dim=None, keepdim=False):
        return np.asarray(_raw(x).astype(out_dt).sum(axis=dim, keepdims=keepdim), dtype=out_dt)

    return [DoorSample((_vals(s, dtype, low, high),), kw, _ref, rtol=rtol, atol=atol) for s, kw in cases]


def _mean(regime, dtype):
    cases = {
        "petit": [((), {}), ((7,), {}), ((3, 5), {"dim": 1}), ((3, 5), {"dim": 0, "keepdim": True}),
                  ((2, 3, 4), {"dim": (0, 2)})],
        "moyen": [((1_025,), {}), ((32, 41), {"dim": 1}), ((4, 17, 19), {"dim": (1, 2), "keepdim": True})],
        "grand": [((1_048_579,), {}), ((1_024, 1_025), {"dim": 1})],
        "vide": [((0,), {}), ((2, 0, 4), {"dim": 1, "keepdim": True})],
    }[regime]
    rtol, atol = _rtol_atol(dtype, f32=(2e-5, 1e-5), f16=(3e-3, 3e-3), bf16=(2e-2, 2e-2))

    def _ref(x, dim=None, keepdim=False):
        a = _raw(x).astype(np.float64)
        with np.errstate(invalid="ignore"):
            return np.asarray(a.mean(axis=dim, keepdims=keepdim), dtype=np.float64)

    return [DoorSample((_vals(s, dtype),), kw, _ref, rtol=rtol, atol=atol) for s, kw in cases]


def _prod(regime, dtype):
    # Values close to 1 so grand product stays finite
    low, high = (0.99999, 1.00001) if regime == "grand" else (0.7, 1.3)
    cases = {
        "petit": [((), {}), ((7,), {}), ((3, 5), {"dim": 1}), ((3, 5), {"dim": 0, "keepdim": True})],
        "moyen": [((1_025,), {}), ((32, 41), {"dim": 1})],
        "grand": [((1_024, 1_025), {"dim": 1})],
        "vide": [((0,), {}), ((2, 0, 4), {"dim": 1, "keepdim": True})],
    }[regime]
    if regime == "moyen":
        low, high = (0.98, 1.02)
    rtol, atol = _rtol_atol(dtype, f32=(5e-4, 1e-5), f16=(2e-2, 1e-2), bf16=(5e-2, 2e-2))

    def _ref(x, dim=None, keepdim=False):
        return np.asarray(_raw(x).astype(np.float64).prod(axis=dim, keepdims=keepdim), dtype=np.float64)

    return [DoorSample((_vals(s, dtype, low, high),), kw, _ref, rtol=rtol, atol=atol) for s, kw in cases]


def _amax(regime, dtype):
    cases = {
        "petit": [((), {}), ((7,), {}), ((3, 5), {"dim": 1}), ((3, 5), {"dim": 0, "keepdim": True}),
                  ((2, 3, 4), {"dim": (0, 2)})],
        "moyen": [((1_025,), {}), ((32, 41), {"dim": 1})],
        "grand": [((1_048_579,), {}), ((1_024, 1_025), {"dim": 1})],
    }
    if regime == "vide":
        return [
            DoorSample((_vals((0,), dtype),), expected_error=RuntimeError),
            DoorSample((_vals((2, 0, 4), dtype),), {"dim": 1}, expected_error=IndexError),
        ]
    def _ref(x, dim=(), keepdim=False):
        ax = None if dim == () else dim
        a = _raw(x)
        return np.asarray(a.max(axis=ax, keepdims=keepdim), dtype=_ref_dtype(dtype))

    return [DoorSample((_vals(s, dtype, -20, 20),), kw, _ref) for s, kw in cases[regime]]


def _max(regime, dtype):
    if regime == "vide":
        return [
            DoorSample((_vals((0,), dtype),), expected_error=RuntimeError),
            DoorSample((_vals((2, 0, 4), dtype),), {"dim": 1}, expected_error=IndexError),
            # Elementwise maximum form handles empty cleanly
            DoorSample((_vals((2, 0, 4), dtype), _vals((2, 0, 4), dtype, start=5)),
                       reference_fn_or_value=lambda x, y: np.maximum(_raw(x), _raw(y)).astype(_ref_dtype(dtype))),
        ]
    # Use distinct values along reduced dim for unambiguous argmax tie-breaking
    def _distinct(shape):
        n = _numel(shape)
        if dtype in ("int32", "int64"):
            arr = (np.arange(n, dtype=np.int64) * 37 % 1009 - 500).astype(dtype).reshape(shape)
            return arr
        return _vals(shape, dtype, -50.0, 50.0)

    cases_all = {"petit": [(), (7,)], "moyen": [(1_025,)], "grand": [(1_048_579,)]}[regime]
    cases_dim = {"petit": [((3, 5), 1, False), ((3, 5), 0, True)],
                 "moyen": [((32, 41), 1, False)],
                 "grand": [((1_024, 1_025), 1, False)]}[regime]
    samples = []
    for s in cases_all:
        samples.append(DoorSample((_distinct(s),),
                                  reference_fn_or_value=lambda x: np.asarray(_raw(x).max(), dtype=_ref_dtype(dtype))))
    for s, d, kd in cases_dim:
        def _ref_dim(x, dim=None, keepdim=False):
            a = _raw(x)
            v = np.asarray(a.max(axis=dim, keepdims=keepdim), dtype=_ref_dtype(dtype))
            idx = np.asarray(a.argmax(axis=dim, keepdims=keepdim), dtype=np.int64)
            return (v, idx)
        # Ensure unique max per slice by adding a tiny ramp along dim for float16/bfloat16
        arr = _distinct(s)
        if dtype in ("float16", "bfloat16", "float32"):
            raw = _raw(arr).copy()
            # put a clear unique maximum at a deterministic index per row
            idx_max = np.arange(raw.shape[1 - d] if raw.ndim == 2 else 1) % raw.shape[d]
            if d == 1:
                raw[np.arange(raw.shape[0]), idx_max] = 100.0
            else:
                raw[idx_max, np.arange(raw.shape[1])] = 100.0
            arr = _as_input(raw, dtype)
        else:
            raw = arr.copy()
            idx_max = np.arange(raw.shape[1 - d]) % raw.shape[d]
            if d == 1:
                raw[np.arange(raw.shape[0]), idx_max] = 10000
            else:
                raw[idx_max, np.arange(raw.shape[1])] = 10000
            arr = raw
        samples.append(DoorSample((arr,), {"dim": d, "keepdim": kd}, _ref_dim))
    if regime == "petit":
        samples.append(DoorSample((_vals((3, 5), dtype), _vals((3, 5), dtype, start=17)),
                                  reference_fn_or_value=lambda x, y: np.maximum(_raw(x), _raw(y)).astype(_ref_dtype(dtype))))
    return samples


def _min(regime, dtype):
    if regime == "vide":
        return [
            DoorSample((_vals((0,), dtype),), expected_error=RuntimeError),
            DoorSample((_vals((2, 0, 4), dtype),), {"dim": 1}, expected_error=IndexError),
            DoorSample((_vals((2, 0, 4), dtype), _vals((2, 0, 4), dtype, start=5)),
                       reference_fn_or_value=lambda x, y: np.minimum(_raw(x), _raw(y)).astype(_ref_dtype(dtype))),
        ]
    def _distinct(shape):
        n = _numel(shape)
        if dtype in ("int32", "int64"):
            return (np.arange(n, dtype=np.int64) * 37 % 1009 - 500).astype(dtype).reshape(shape)
        return _vals(shape, dtype, -50.0, 50.0)

    cases_all = {"petit": [(), (7,)], "moyen": [(1_025,)], "grand": [(1_048_579,)]}[regime]
    cases_dim = {"petit": [((3, 5), 1, False), ((3, 5), 0, True)],
                 "moyen": [((32, 41), 1, False)],
                 "grand": [((1_024, 1_025), 1, False)]}[regime]
    samples = []
    for s in cases_all:
        samples.append(DoorSample((_distinct(s),),
                                  reference_fn_or_value=lambda x: np.asarray(_raw(x).min(), dtype=_ref_dtype(dtype))))
    for s, d, kd in cases_dim:
        def _ref_dim(x, dim=None, keepdim=False):
            a = _raw(x)
            v = np.asarray(a.min(axis=dim, keepdims=keepdim), dtype=_ref_dtype(dtype))
            idx = np.asarray(a.argmin(axis=dim, keepdims=keepdim), dtype=np.int64)
            return (v, idx)
        arr = _distinct(s)
        if dtype in ("float16", "bfloat16", "float32"):
            raw = _raw(arr).copy()
            idx_min = np.arange(raw.shape[1 - d]) % raw.shape[d]
            if d == 1:
                raw[np.arange(raw.shape[0]), idx_min] = -100.0
            else:
                raw[idx_min, np.arange(raw.shape[1])] = -100.0
            arr = _as_input(raw, dtype)
        else:
            raw = arr.copy()
            idx_min = np.arange(raw.shape[1 - d]) % raw.shape[d]
            if d == 1:
                raw[np.arange(raw.shape[0]), idx_min] = -10000
            else:
                raw[idx_min, np.arange(raw.shape[1])] = -10000
            arr = raw
        samples.append(DoorSample((arr,), {"dim": d, "keepdim": kd}, _ref_dim))
    if regime == "petit":
        samples.append(DoorSample((_vals((3, 5), dtype), _vals((3, 5), dtype, start=17)),
                                  reference_fn_or_value=lambda x, y: np.minimum(_raw(x), _raw(y)).astype(_ref_dtype(dtype))))
    return samples


def _argmax(regime, dtype):
    if regime == "vide":
        return [
            DoorSample((_vals((0,), dtype),), expected_error=IndexError),
            DoorSample((_vals((2, 0, 4), dtype),), {"dim": 1}, expected_error=IndexError),
        ]
    def _with_unique_peak(shape, dim):
        raw = _raw(_vals(shape, dtype, -20.0, 20.0)).copy()
        peak = 1000 if dtype in ("int32", "int64") else 100.0
        if dim is None:
            flat = raw.reshape(-1)
            flat[len(flat) // 3] = peak
        else:
            if dim == 1:
                raw[np.arange(raw.shape[0]), np.arange(raw.shape[0]) % raw.shape[1]] = peak
            else:
                raw[np.arange(raw.shape[1]) % raw.shape[0], np.arange(raw.shape[1])] = peak
        return _as_input(raw, dtype)

    cases = {
        "petit": [((7,), None, False), ((3, 5), 1, False), ((3, 5), 0, True)],
        "moyen": [((1_025,), None, False), ((32, 41), 1, False)],
        "grand": [((1_048_579,), None, False), ((1_024, 1_025), 1, False)],
    }[regime]
    ref = lambda x, dim=None, keepdim=False: np.asarray(_raw(x).argmax(axis=dim, keepdims=keepdim), dtype=np.int64)
    return [DoorSample((_with_unique_peak(s, d),), {"dim": d, "keepdim": kd}, ref) for s, d, kd in cases]


def _argmin(regime, dtype):
    if regime == "vide":
        return [
            DoorSample((_vals((0,), dtype),), expected_error=IndexError),
            DoorSample((_vals((2, 0, 4), dtype),), {"dim": 1}, expected_error=IndexError),
        ]
    def _with_unique_valley(shape, dim):
        raw = _raw(_vals(shape, dtype, -20.0, 20.0)).copy()
        valley = -1000 if dtype in ("int32", "int64") else -100.0
        if dim is None:
            flat = raw.reshape(-1)
            flat[len(flat) // 3] = valley
        else:
            if dim == 1:
                raw[np.arange(raw.shape[0]), np.arange(raw.shape[0]) % raw.shape[1]] = valley
            else:
                raw[np.arange(raw.shape[1]) % raw.shape[0], np.arange(raw.shape[1])] = valley
        return _as_input(raw, dtype)

    cases = {
        "petit": [((7,), None, False), ((3, 5), 1, False), ((3, 5), 0, True)],
        "moyen": [((1_025,), None, False), ((32, 41), 1, False)],
        "grand": [((1_048_579,), None, False), ((1_024, 1_025), 1, False)],
    }[regime]
    ref = lambda x, dim=None, keepdim=False: np.asarray(_raw(x).argmin(axis=dim, keepdims=keepdim), dtype=np.int64)
    return [DoorSample((_with_unique_valley(s, d),), {"dim": d, "keepdim": kd}, ref) for s, d, kd in cases]


def _all(regime, dtype):
    cases = {
        "petit": [((), {}), ((7,), {}), ((3, 5), {"dim": 1}), ((3, 5), {"dim": 0, "keepdim": True})],
        "moyen": [((1_025,), {}), ((32, 41), {"dim": 1})],
        "grand": [((1_048_579,), {}), ((1_024, 1_025), {"dim": 1})],
        "vide": [((0,), {}), ((2, 0, 4), {"dim": 1, "keepdim": True})],
    }[regime]
    ref = lambda x, dim=None, keepdim=False: np.asarray(_raw(x).astype(bool).all(axis=dim, keepdims=keepdim), dtype=bool)
    samples = []
    for s, kw in cases:
        arr = _vals(s, dtype, 0, 2) if dtype != "bool" else values(s, "bool")
        samples.append(DoorSample((arr,), kw, ref))
    if regime == "petit":
        # all-nonzero case
        ones = _as_input(np.ones((3, 5), dtype="float32" if dtype == "bfloat16" else dtype), dtype)
        samples.append(DoorSample((ones,), {"dim": 1}, ref))
    return samples


def _any(regime, dtype):
    cases = {
        "petit": [((), {}), ((7,), {}), ((3, 5), {"dim": 1}), ((3, 5), {"dim": 0, "keepdim": True})],
        "moyen": [((1_025,), {}), ((32, 41), {"dim": 1})],
        "grand": [((1_048_579,), {}), ((1_024, 1_025), {"dim": 1})],
        "vide": [((0,), {}), ((2, 0, 4), {"dim": 1, "keepdim": True})],
    }[regime]
    ref = lambda x, dim=None, keepdim=False: np.asarray(_raw(x).astype(bool).any(axis=dim, keepdims=keepdim), dtype=bool)
    samples = []
    for s, kw in cases:
        arr = _vals(s, dtype, 0, 2) if dtype != "bool" else values(s, "bool")
        samples.append(DoorSample((arr,), kw, ref))
    if regime == "petit":
        zeros = _as_input(np.zeros((3, 5), dtype="float32" if dtype == "bfloat16" else dtype), dtype)
        samples.append(DoorSample((zeros,), {"dim": 1}, ref))
    return samples


def _std(regime, dtype):
    cases = {
        "petit": [((7,), {}), ((3, 5), {"dim": 1}), ((3, 5), {"dim": 0, "keepdim": True, "correction": 0})],
        "moyen": [((1_025,), {}), ((32, 41), {"dim": 1})],
        "grand": [((1_048_579,), {}), ((1_024, 1_025), {"dim": 1})],
        "vide": [((0,), {}), ((2, 0, 4), {"dim": 1, "keepdim": True})],
    }[regime]
    rtol, atol = _rtol_atol(dtype, f32=(5e-5, 1e-5), f16=(5e-3, 5e-3), bf16=(2e-2, 2e-2))

    def _ref(x, dim=None, correction=1, keepdim=False):
        a = _raw(x).astype(np.float64)
        with np.errstate(invalid="ignore", divide="ignore"):
            return np.asarray(a.std(axis=dim, ddof=correction, keepdims=keepdim), dtype=np.float64)

    return [DoorSample((_vals(s, dtype),), kw, _ref, rtol=rtol, atol=atol) for s, kw in cases]


def _var(regime, dtype):
    cases = {
        "petit": [((7,), {}), ((3, 5), {"dim": 1}), ((3, 5), {"dim": 0, "keepdim": True, "correction": 0})],
        "moyen": [((1_025,), {}), ((32, 41), {"dim": 1})],
        "grand": [((1_048_579,), {}), ((1_024, 1_025), {"dim": 1})],
        "vide": [((0,), {}), ((2, 0, 4), {"dim": 1, "keepdim": True})],
    }[regime]
    rtol, atol = _rtol_atol(dtype, f32=(5e-5, 1e-5), f16=(5e-3, 5e-3), bf16=(2e-2, 2e-2))

    def _ref(x, dim=None, correction=1, keepdim=False):
        a = _raw(x).astype(np.float64)
        with np.errstate(invalid="ignore", divide="ignore"):
            return np.asarray(a.var(axis=dim, ddof=correction, keepdims=keepdim), dtype=np.float64)

    return [DoorSample((_vals(s, dtype),), kw, _ref, rtol=rtol, atol=atol) for s, kw in cases]


def _norm(regime, dtype):
    cases = {
        "petit": [((), {}), ((7,), {}), ((3, 5), {"dim": 1}), ((3, 5), {"dim": 0, "keepdim": True})],
        "moyen": [((1_025,), {}), ((32, 41), {"dim": 1})],
        "grand": [((1_048_579,), {}), ((1_024, 1_025), {"dim": 1})],
        "vide": [((0,), {}), ((2, 0, 4), {"dim": 1, "keepdim": True})],
    }[regime]
    rtol, atol = _rtol_atol(dtype, f32=(5e-5, 1e-5), f16=(5e-3, 5e-3), bf16=(2e-2, 2e-2))

    def _ref(x, p="fro", dim=None, keepdim=False):
        a = _raw(x).astype(np.float64)
        return np.asarray(np.sqrt(np.sum(a * a, axis=dim, keepdims=keepdim)), dtype=np.float64)

    samples = [DoorSample((_vals(s, dtype, -2.0, 2.0),), kw, _ref, rtol=rtol, atol=atol) for s, kw in cases]
    if regime == "petit":
        samples.append(DoorSample((_vals((7,), dtype),), {"p": 1}, expected_error=NotImplementedError))
    return samples


def _cumsum(regime, dtype):
    is_int = dtype in ("int32", "int64")
    low, high = (-3, 3) if is_int else (-0.5, 0.5)
    cases = {
        "petit": [((7,), 0), ((3, 5), 1), ((3, 5), 0)],
        "moyen": [((1_025,), 0), ((32, 41), 1)],
        "grand": [((1_024, 1_025), 1)],
        "vide": [((0,), 0), ((2, 0, 4), 1)],
    }[regime]
    rtol, atol = _rtol_atol(dtype, f32=(5e-5, 1e-4), f16=(1e-2, 5e-2), bf16=(3e-2, 1e-1))
    out_dt = np.int64 if is_int else np.float64
    ref = lambda x, dim: np.asarray(_raw(x).astype(out_dt).cumsum(axis=dim), dtype=out_dt)
    return [DoorSample((_vals(s, dtype, low, high), d), reference_fn_or_value=ref, rtol=rtol, atol=atol)
            for s, d in cases]


def _softmax_ref(x, dim):
    a = _raw(x).astype(np.float64)
    if a.size == 0:
        return np.empty_like(a)
    m = a.max(axis=dim, keepdims=True)
    e = np.exp(a - m)
    return e / e.sum(axis=dim, keepdims=True)


def _softmax(regime, dtype):
    cases = {
        "petit": [((7,), -1), ((3, 5), 1), ((3, 5), 0)],
        "moyen": [((32, 41), -1), ((4, 17, 19), 1)],
        "grand": [((1_024, 1_025), -1)],
        "vide": [((0,), 0), ((2, 0, 4), 1)],
    }[regime]
    rtol, atol = _rtol_atol(dtype, f32=(2e-5, 1e-6), f16=(3e-3, 3e-3), bf16=(2e-2, 2e-2))
    return [DoorSample((_vals(s, dtype, -4.0, 4.0), d), reference_fn_or_value=_softmax_ref, rtol=rtol, atol=atol)
            for s, d in cases]


def _safe_softmax_ref(x, dim):
    a = _raw(x).astype(np.float64)
    if a.size == 0:
        return np.empty_like(a)
    m = a.max(axis=dim, keepdims=True)
    all_ninf = np.isneginf(m)
    m_safe = np.where(all_ninf, 0.0, m)
    e = np.exp(a - m_safe)
    s = e.sum(axis=dim, keepdims=True)
    return np.where(all_ninf, 0.0, e / np.where(s == 0.0, 1.0, s))


def _safe_softmax(regime, dtype):
    cases = {
        "petit": [((7,), -1), ((3, 5), 1)],
        "moyen": [((32, 41), -1)],
        "grand": [((1_024, 1_025), -1)],
        "vide": [((0,), 0), ((2, 0, 4), 1)],
    }[regime]
    rtol, atol = _rtol_atol(dtype, f32=(2e-5, 1e-6), f16=(3e-3, 3e-3), bf16=(2e-2, 2e-2))
    samples = [DoorSample((_vals(s, dtype, -4.0, 4.0), d), reference_fn_or_value=_safe_softmax_ref,
                          rtol=rtol, atol=atol) for s, d in cases]
    if regime == "petit":
        # Fully masked (-inf) row must produce 0, not NaN
        raw = _raw(_vals((3, 5), dtype, -4.0, 4.0)).copy()
        raw[1, :] = -np.inf
        samples.append(DoorSample((_as_input(raw, dtype), -1), reference_fn_or_value=_safe_softmax_ref,
                                  rtol=rtol, atol=atol))
    return samples


def _unique_rows(shape, dtype, dim):
    """Build array with strictly distinct values along `dim` so sort/topk indices are unique."""
    n_axis = shape[dim]
    n_total = _numel(shape)
    if n_total == 0:
        return _vals(shape, dtype)
    order = np.argsort(values((n_axis,), "float32", 0.0, 1.0))
    if dtype in ("int32", "int64"):
        base = (order - n_axis // 2).astype(dtype)
    elif dtype == "float32":
        base = (order.astype(np.float32) - n_axis / 2.0) * np.float32(0.25)
    else:
        # float16/bfloat16: keep values distinct within representable precision (max n_axis <= 1025)
        base = (order.astype(np.float32) - n_axis / 2.0)
        if dtype == "float16":
            base = base.astype(np.float16)
    reps = list(shape)
    reps[dim] = 1
    bshape = [1] * len(shape)
    bshape[dim] = n_axis
    arr = np.broadcast_to(base.reshape(bshape), shape).copy()
    return _as_input(arr, dtype)


def _sort(regime, dtype):
    cases = {
        "petit": [((7,), -1, False), ((3, 5), 1, True), ((3, 5), 0, False), ((3, 5), 0, True)],
        "moyen": [((32, 41), -1, False), ((32, 41), -1, True), ((41, 32), 0, False), ((41, 32), 0, True)],
        "grand": [((4_096, 257), -1, False), ((257, 4_096), 0, False), ((257, 4_096), 0, True)],
        "vide": [((0,), -1, False), ((2, 0, 4), 1, False)],
    }[regime]

    def _ref(x, dim=-1, descending=False):
        a = _raw(x)
        if a.size == 0:
            return (np.empty(a.shape, dtype=_ref_dtype(dtype)), np.empty(a.shape, dtype=np.int64))
        idx = np.argsort(-a if descending else a, axis=dim, kind="stable").astype(np.int64)
        vals = np.take_along_axis(a, idx, axis=dim).astype(_ref_dtype(dtype))
        return (vals, idx)

    return [DoorSample((_unique_rows(s, dtype, d),), {"dim": d, "descending": desc}, _ref)
            for s, d, desc in cases]


def _topk(regime, dtype):
    cases = {
        "petit": [((7,), 3, -1, True), ((3, 5), 2, 1, False), ((3, 5), 2, 0, True)],
        "moyen": [((32, 41), 5, -1, True), ((32, 41), 5, -1, False), ((41, 32), 4, 0, True)],
        "grand": [((4_096, 257), 4, -1, True), ((257, 4_096), 4, 0, True)],
        "vide": [((2, 0, 4), 0, 1, True), ((0, 5), 2, 1, True)],
    }[regime]

    def _ref(x, k, dim=-1, largest=True, sorted=True):
        a = _raw(x)
        d = dim % a.ndim
        if a.size == 0 or k == 0:
            out_shape = list(a.shape)
            out_shape[d] = k
            return (np.empty(out_shape, dtype=_ref_dtype(dtype)), np.empty(out_shape, dtype=np.int64))
        idx = np.argsort(-a if largest else a, axis=d, kind="stable").astype(np.int64)
        sl = [slice(None)] * a.ndim
        sl[d] = slice(0, k)
        idx = idx[tuple(sl)]
        vals = np.take_along_axis(a, idx, axis=d).astype(_ref_dtype(dtype))
        return (vals, idx)

    return [DoorSample((_unique_rows(s, dtype, d), k), {"dim": d, "largest": lg, "sorted": True}, _ref)
            for s, k, d, lg in cases]


def _quantile(regime, dtype):
    if regime == "vide":
        return [
            DoorSample((_vals((0,), dtype), 0.5), expected_error=ValueError),
            DoorSample((_vals((2, 0, 4), dtype), 0.5), {"dim": 1}, expected_error=ValueError),
        ]
    cases = {
        "petit": [((7,), 0.5, None, False), ((3, 5), 0.25, 1, False), ((3, 5), 0.75, 0, True)],
        "moyen": [((1_025,), 0.5, None, False), ((32, 41), 0.3, 1, False)],
        "grand": [((4_096, 257), 0.5, 1, False)],
    }[regime]

    def _ref(x, q, dim=None, keepdim=False):
        a = _raw(x).astype(np.float64)
        return np.asarray(np.quantile(a, q, axis=dim, keepdims=keepdim), dtype=np.float64)

    samples = [DoorSample((_vals(s, dtype), q), {"dim": d, "keepdim": kd}, _ref, rtol=1e-5, atol=1e-5)
               for s, q, d, kd in cases]
    if regime == "petit":
        samples.append(DoorSample((_vals((7,), dtype), 1.5), expected_error=ValueError))
        for bad_dt in ("float16", "bfloat16", "int32"):
            samples.append(DoorSample((_vals((7,), bad_dt), 0.5), expected_error=TypeError))
    return samples


def _bincount(regime, dtype):
    cases = {
        "petit": [(7, 10, 0, False), (15, 5, 12, False), (11, 6, 0, True)],
        "moyen": [(4_096, 64, 0, False), (2_048, 32, 40, True)],
        "grand": [(1_048_576, 128, 0, False)],
        "vide": [(0, 1, 0, False), (0, 1, 5, False)],
    }[regime]
    samples = []
    for n, upper, minlength, weighted in cases:
        idx = values((n,), dtype, 0, upper)
        if weighted:
            w = values((n,), "float32", -2.0, 2.0)
            ref = lambda x, weights=None, minlength=0: np.bincount(x, weights=weights.astype(np.float64),
                                                                   minlength=minlength).astype(np.float32)
            samples.append(DoorSample((idx,), {"weights": w, "minlength": minlength}, ref, rtol=1e-4, atol=1e-4))
        else:
            ref = lambda x, minlength=0: np.bincount(x, minlength=minlength).astype(np.int64)
            samples.append(DoorSample((idx,), {"minlength": minlength}, ref))
    return samples


def _histc(regime, dtype):
    # Place samples at bin interiors (away from bin edges) so counts are exact (rtol=0, atol=0)
    # even in float16, and keep bin counts within float16's exact integer range (<= 2048) for float16 grand.
    cases = {
        "petit": [((16,), 4, -2.0, 2.0), ((3, 5), 4, 0.0, 0.0)],
        "moyen": [((4_096,), 32 if dtype == "bfloat16" else 16, -4.0, 4.0)],
        "grand": [((1_048_576,), 1024 if dtype in ("float16", "bfloat16") else 32, -4.0, 4.0)],
        "vide": [((0,), 4, -1.0, 1.0)],
    }[regime]

    def _interior_vals(shape, bins, lo, hi):
        n = _numel(shape)
        if n == 0:
            return _vals(shape, dtype)
        eff_lo, eff_hi = (-2.0, 2.0) if lo == hi else (lo, hi)
        width = (eff_hi - eff_lo) / bins
        bin_ids = values((n,), "int32", 0, bins)
        centers = eff_lo + (bin_ids.astype(np.float64) + 0.5) * width
        if lo == hi and n >= 2:
            centers[0] = eff_lo + 0.5 * width
            centers[-1] = eff_hi - 0.5 * width
        return _as_input(centers.astype("float32" if dtype == "bfloat16" else dtype).reshape(shape), dtype)

    def _ref(x, bins=100, min=0, max=0):
        a = _raw(x).astype(np.float64).reshape(-1)
        if a.size == 0:
            return np.zeros((bins,), dtype=np.float64)
        lo, hi = (float(a.min()), float(a.max())) if min == max else (float(min), float(max))
        if lo == hi:
            lo, hi = lo - 0.5, hi + 0.5
        counts, _ = np.histogram(a, bins=bins, range=(lo, hi))
        return counts.astype(np.float64)

    rtol = 2.0**-7 if (dtype == "bfloat16" and regime == "grand") else 0.0
    return [DoorSample((_interior_vals(s, b, lo, hi),), {"bins": b, "min": lo, "max": hi}, _ref, rtol=rtol, atol=0.0)
            for s, b, lo, hi in cases]


def _nonzero(regime, dtype):
    shapes = {
        "petit": [(7,), (3, 5)],
        "moyen": [(32, 41)],
        "grand": [(1_024, 1_025)],
        "vide": [(0,), (2, 0, 4)],
    }[regime]
    ref = lambda x: np.argwhere(_raw(x) != 0).astype(np.int64)
    samples = []
    for s in shapes:
        # Mix of zeros and non-zeros
        raw = values(s, "int32", 0, 3)
        arr = (raw != 0) if dtype == "bool" else _as_input(raw.astype("float32" if dtype == "bfloat16" else dtype), dtype)
        samples.append(DoorSample((arr,), reference_fn_or_value=ref))
    return samples


def _trace(regime, dtype):
    shapes = {
        "petit": [(1, 1), (3, 5), (5, 3)],
        "moyen": [(40, 40), (32, 48)],
        "grand": [(1_024, 1_024)],
        "vide": [(0, 4), (4, 0), (0, 0)],
    }[regime]
    is_int = dtype in ("int32", "int64")
    out_dt = np.int64 if is_int else np.float64
    rtol, atol = _rtol_atol(dtype, f32=(2e-5, 1e-4), f16=(5e-3, 5e-2), bf16=(2e-2, 1e-1))
    ref = lambda x: np.asarray(np.trace(_raw(x).astype(out_dt)), dtype=out_dt)
    return [DoorSample((_vals(s, dtype, -2, 2),), reference_fn_or_value=ref, rtol=rtol, atol=atol) for s in shapes]


def _numel_op(regime, dtype):
    return [DoorSample((_vals(s, dtype),), reference_fn_or_value=lambda x: np.int64(_raw(x).size))
            for s in _std_shapes(regime)]


def _equal(regime, dtype):
    shapes = _std_shapes(regime)
    samples = []
    for s in shapes:
        a = _vals(s, dtype)
        samples.append(DoorSample((a, a), reference_fn_or_value=np.bool_(True)))
    if regime != "vide":
        s = shapes[-1]
        a = _vals(s, dtype, 1, 5)
        b_raw = _raw(a).copy()
        flat_b = b_raw.reshape(-1)
        flat_b[0] = (not bool(flat_b[0])) if dtype == "bool" else 0
        b = _as_input(b_raw, dtype)
        samples.append(DoorSample((a, b), reference_fn_or_value=np.bool_(False)))
    return samples


def _is_nonzero(regime, dtype):
    if regime == "vide":
        return [DoorSample((_vals((0,), dtype),), expected_error=nt.errors.ShapeRefused)]
    if regime == "petit":
        one = _as_input(np.ones((1,), dtype="float32" if dtype == "bfloat16" else dtype), dtype)
        zero = _as_input(np.zeros((1,), dtype="float32" if dtype == "bfloat16" else dtype), dtype)
        return [
            DoorSample((one,), reference_fn_or_value=np.bool_(True)),
            DoorSample((zero,), reference_fn_or_value=np.bool_(False)),
            DoorSample((_vals((3,), dtype),), expected_error=nt.errors.ShapeRefused),
        ]
    # moyen & grand have > 1 element: mathematically refused by is_nonzero
    shape = (1_025,) if regime == "moyen" else (1_048_579,)
    return [DoorSample((_vals(shape, dtype),), expected_error=nt.errors.ShapeRefused)]


# ---- shapes, views, joins, padding, triangles ----------------------------------------------------------------------

def _cat_like(regime, dtype):
    cases = {
        "petit": [([(2, 3), (4, 3)], 0), ([(2, 3), (2, 5), (2, 1)], 1)],
        "moyen": [([(32, 41), (20, 41)], 0), ([(32, 33), (32, 23)], 1)],
        "grand": [([(1_024, 1_025), (512, 1_025)], 0)],
        "vide": [([(0, 3), (0, 3)], 0), ([(2, 0, 4), (2, 0, 4)], 1)],
    }[regime]
    ref = lambda ts, dim=0: np.concatenate([_raw(t) for t in ts], axis=dim).astype(_ref_dtype(dtype))
    return [DoorSample(([ _vals(s, dtype, start=i * 19) for i, s in enumerate(shapes) ],), {"dim": d}, ref)
            for shapes, d in cases]


def _stack(regime, dtype):
    cases = {
        "petit": [((3, 5), 2, 0), ((3, 5), 3, 1), ((3, 5), 2, -1)],
        "moyen": [((32, 41), 2, 0), ((32, 41), 2, 1)],
        "grand": [((1_024, 1_025), 2, 0)],
        "vide": [((0, 3), 2, 0), ((2, 0, 4), 2, 1)],
    }[regime]
    ref = lambda ts, dim=0: np.stack([_raw(t) for t in ts], axis=dim).astype(_ref_dtype(dtype))
    return [DoorSample(([ _vals(s, dtype, start=i * 19) for i in range(k) ],), {"dim": d}, ref)
            for s, k, d in cases]


def _where(regime, dtype):
    cases = {
        "petit": [((7,), (7,), (7,)), ((3, 1), (3, 5), (1, 5))],
        "moyen": [((32, 41), (32, 41), (32, 41))],
        "grand": [((1_048_579,), (1_048_579,), (1_048_579,))],
        "vide": [((0,), (0,), (0,)), ((2, 0, 4), (2, 0, 4), (2, 0, 4))],
    }[regime]
    ref = lambda c, x, y: np.where(c, _raw(x), _raw(y)).astype(_ref_dtype(dtype))
    return [DoorSample((values(sc, "bool"), _vals(sx, dtype), _vals(sy, dtype, start=23)),
                       reference_fn_or_value=ref) for sc, sx, sy in cases]


def _pad(regime, dtype):
    cases = {
        "petit": [((3, 5), (1, 2, 1, 0), "constant", 0.0), ((3, 5), (1, 1, 1, 1), "reflect", 0.0),
                  ((3, 5), (1, 2, 1, 1), "replicate", 0.0)],
        "moyen": [((32, 41), (2, 3, 1, 2), "constant", 1.0), ((32, 41), (2, 2, 1, 1), "replicate", 0.0)],
        "grand": [((1_024, 1_025), (1, 1, 0, 0), "constant", 0.0)],
        "vide": [((0, 4), (1, 1), "constant", 0.0), ((2, 0, 4), (1, 1), "constant", 0.0)],
    }[regime]

    def _ref(x, pad, mode="constant", value=0.0):
        a = _raw(x)
        ndim = a.ndim
        pairs = [(0, 0)] * ndim
        for i in range(0, len(pad), 2):
            axis = ndim - 1 - (i // 2)
            pairs[axis] = (pad[i], pad[i + 1])
        if mode == "constant":
            out = np.pad(a, pairs, mode="constant", constant_values=value)
        elif mode == "reflect":
            out = np.pad(a, pairs, mode="reflect")
        elif mode == "replicate":
            out = np.pad(a, pairs, mode="edge")
        else:
            raise ValueError(mode)
        return out.astype(_ref_dtype(dtype))

    return [DoorSample((_vals(s, dtype), p), {"mode": m, "value": v}, _ref) for s, p, m, v in cases]


def _atleast_1d(regime, dtype):
    ref = lambda x: np.atleast_1d(_raw(x)).astype(_ref_dtype(dtype))
    return [DoorSample((_vals(s, dtype),), reference_fn_or_value=ref) for s in _std_shapes(regime)]


def _atleast_2d(regime, dtype):
    ref = lambda x: np.atleast_2d(_raw(x)).astype(_ref_dtype(dtype))
    return [DoorSample((_vals(s, dtype),), reference_fn_or_value=ref) for s in _std_shapes(regime)]


def _broadcast_tensors(regime, dtype):
    cases = {
        "petit": [((3, 1), (1, 5)), ((1,), (2, 3, 4))],
        "moyen": [((32, 41), (1, 41))],
        "grand": [((1_024, 1_025), (1, 1_025))],
        "vide": [((2, 0, 1), (1, 1, 4))],
    }[regime]
    ref = lambda a, b: tuple(x.astype(_ref_dtype(dtype)) for x in np.broadcast_arrays(_raw(a), _raw(b)))
    return [DoorSample((_vals(sa, dtype), _vals(sb, dtype, start=11)), reference_fn_or_value=ref)
            for sa, sb in cases]


def _chunk(regime, dtype):
    cases = {
        "petit": [((7,), 3, 0), ((3, 5), 2, 1)],
        "moyen": [((32, 41), 4, 1)],
        "grand": [((1_024, 1_025), 4, 0)],
        "vide": [((0, 4), 2, 0), ((2, 0, 4), 2, 2)],
    }[regime]

    def _ref(x, chunks, dim=0):
        a = _raw(x)
        n = a.shape[dim]
        if n == 0:
            return (a.astype(_ref_dtype(dtype)),)
        step = int(math.ceil(n / chunks))
        cuts = list(range(step, n, step))
        return tuple(p.astype(_ref_dtype(dtype)) for p in np.split(a, cuts, axis=dim))

    return [DoorSample((_vals(s, dtype), c), {"dim": d}, _ref) for s, c, d in cases]


def _clone(regime, dtype):
    ref = lambda x: _raw(x).copy().astype(_ref_dtype(dtype))
    return [DoorSample((_vals(s, dtype),), reference_fn_or_value=ref) for s in _std_shapes(regime)]


def _flatten(regime, dtype):
    cases = {
        "petit": [((), 0, -1), ((2, 3, 4), 0, -1), ((2, 3, 4), 1, 2)],
        "moyen": [((4, 17, 19), 1, 2), ((32, 41), 0, -1)],
        "grand": [((1_024, 1_025), 0, -1)],
        "vide": [((0,), 0, -1), ((2, 0, 4), 1, 2)],
    }[regime]

    def _ref(x, start_dim=0, end_dim=-1):
        a = _raw(x)
        if a.ndim == 0:
            return a.reshape((1,)).astype(_ref_dtype(dtype))
        sd = start_dim % a.ndim
        ed = end_dim % a.ndim
        new_shape = a.shape[:sd] + (int(np.prod(a.shape[sd:ed + 1], dtype=np.int64)),) + a.shape[ed + 1:]
        return a.reshape(new_shape).astype(_ref_dtype(dtype))

    return [DoorSample((_vals(s, dtype), sd, ed), reference_fn_or_value=_ref) for s, sd, ed in cases]


def _flip(regime, dtype):
    cases = {
        "petit": [((7,), (0,)), ((3, 5), (1,)), ((2, 3, 4), (0, 2))],
        "moyen": [((32, 41), (0, 1)), ((4, 17, 19), (2,))],
        "grand": [((1_024, 1_025), (1,))],
        "vide": [((0,), (0,)), ((2, 0, 4), (1, 2))],
    }[regime]
    ref = lambda x, dims: np.flip(_raw(x), axis=dims).copy().astype(_ref_dtype(dtype))
    return [DoorSample((_vals(s, dtype), dims), reference_fn_or_value=ref) for s, dims in cases]


def _movedim(regime, dtype):
    cases = {
        "petit": [((2, 3, 4), 0, 2), ((2, 3, 4), (0, 2), (2, 0)), ((2, 3, 4), (0, 1), (2, 0))],
        "moyen": [((4, 17, 19), 2, 0), ((4, 17, 19), (0, 2), (2, 0)), ((4, 17, 19), (0, 1), (2, 0))],
        "grand": [((64, 128, 129), 0, -1), ((64, 128, 129), (0, 2), (2, 0)), ((64, 128, 129), (0, 1), (2, 0))],
        "vide": [((2, 0, 4), 0, 2)],
    }[regime]
    ref = lambda x, src, dst: np.moveaxis(_raw(x), src, dst).astype(_ref_dtype(dtype))
    return [DoorSample((_vals(s, dtype), src, dst), reference_fn_or_value=ref) for s, src, dst in cases]


def _narrow(regime, dtype):
    cases = {
        "petit": [((7,), 0, 2, 4), ((3, 5), 1, 1, 3)],
        "moyen": [((32, 41), 1, 5, 20)],
        "grand": [((1_024, 1_025), 0, 100, 512)],
        "vide": [((2, 0, 4), 1, 0, 0), ((0, 5, 4), 1, 2, 0)],
    }[regime]

    def _ref(x, dim, start, length):
        a = _raw(x)
        sl = [slice(None)] * a.ndim
        sl[dim] = slice(start, start + length)
        return a[tuple(sl)].astype(_ref_dtype(dtype))

    return [DoorSample((_vals(s, dtype), d, st, ln), reference_fn_or_value=_ref) for s, d, st, ln in cases]


def _permute(regime, dtype):
    cases = {
        "petit": [((2, 3, 4), (2, 0, 1)), ((3, 5), (1, 0))],
        "moyen": [((4, 17, 19), (1, 2, 0))],
        "grand": [((64, 128, 129), (2, 0, 1))],
        "vide": [((2, 0, 4), (2, 1, 0))],
    }[regime]
    ref = lambda x, dims: np.transpose(_raw(x), dims).astype(_ref_dtype(dtype))
    return [DoorSample((_vals(s, dtype), dims), reference_fn_or_value=ref) for s, dims in cases]


def _shuffled(x, factor):
    n, c_rr, h, w = _raw(x).shape
    c = c_rr // (factor * factor)
    blocks = _raw(x).reshape(n, c, factor, factor, h, w)
    return blocks.transpose(0, 1, 4, 2, 5, 3).reshape(n, c, h * factor, w * factor)


def _pixel_shuffle(regime, dtype):
    cases = {
        "petit": [((1, 4, 2, 2), 2), ((1, 12, 2, 2), 2), ((2, 9, 1, 3), 3)],
        "moyen": [((2, 20, 6, 9), 2), ((3, 63, 9, 11), 3)],
        "grand": [((1, 12, 257, 341), 2)],
        "vide": [((0, 12, 2, 2), 2), ((2, 0, 2, 2), 2), ((2, 12, 0, 2), 2)],
    }[regime]
    return [DoorSample((_vals(s, dtype, 0 if dtype == "uint8" else -100, 100), f),
                       reference_fn_or_value=lambda x, f: _shuffled(x, f).astype(_ref_dtype(dtype)))
            for s, f in cases]


def _unshuffled(x, factor):
    n, c, h, w = x.shape
    blocks = x.reshape(n, c, h // factor, factor, w // factor, factor)
    return blocks.transpose(0, 1, 3, 5, 2, 4).reshape(n, c * factor * factor, h // factor, w // factor)


def _pixel_unshuffle(regime, dtype):
    cases = {"petit": [((1, 1, 2, 2), 2), ((1, 3, 4, 4), 2), ((2, 1, 3, 9), 3)],
             "moyen": [((2, 5, 12, 18), 2), ((3, 7, 27, 33), 3)],
             "grand": [((1, 3, 514, 682), 2)],
             "vide": [((0, 3, 4, 4), 2), ((2, 0, 4, 4), 2), ((2, 3, 0, 4), 2)]}[regime]
    return [DoorSample((values(s, dtype, 0 if dtype == "uint8" else -100, 100), f), reference_fn_or_value=_unshuffled)
            for s, f in cases]


def _repeat_interleave(regime, dtype):
    cases = {
        "petit": [((5,), 3, None), ((3, 4), 2, 1), ((3, 4), 2, 0)],
        "moyen": [((32, 41), 3, 1)],
        "grand": [((1_048_576,), 2, 0)],
        "vide": [((0,), 2, 0), ((2, 0, 4), 2, 1)],
    }[regime]
    ref = lambda x, repeats=None, dim=None: np.repeat(_raw(x), repeats, axis=dim).astype(_ref_dtype(dtype))
    return [DoorSample((_vals(s, dtype), rep), {"dim": d}, ref) for s, rep, d in cases]


def _reshape(regime, dtype):
    cases = {
        "petit": [((6,), (2, 3)), ((2, 3, 4), (-1, 4))],
        "moyen": [((32, 41), (41, 32)), ((4, 17, 19), (-1,))],
        "grand": [((1_024, 1_024), (512, 2_048))],
        "vide": [((0,), (0, 4)), ((2, 0, 4), (0, 8))],
    }[regime]
    ref = lambda x, shape: _raw(x).reshape(shape).astype(_ref_dtype(dtype))
    return [DoorSample((_vals(s, dtype), target), reference_fn_or_value=ref) for s, target in cases]


def _roll(regime, dtype):
    cases = {
        "petit": [((7,), 2, 0), ((3, 5), -2, 1), ((3, 5), (1, -1), (0, 1)), ((3, 5), 4, None)],
        "moyen": [((32, 41), 7, 1), ((32, 41), (-3, 5), (0, 1))],
        "grand": [((1_024, 1_025), 13, 1)],
        "vide": [((0,), 2, 0), ((2, 0, 4), 1, 1)],
    }[regime]
    ref = lambda x, shifts, dims=None: np.roll(_raw(x), shifts, axis=dims).astype(_ref_dtype(dtype))
    return [DoorSample((_vals(s, dtype), sh), {"dims": d}, ref) for s, sh, d in cases]


def _select(regime, dtype):
    cases = {
        "petit": [((3, 5), 0, 1), ((3, 5), 1, -1)],
        "moyen": [((32, 41), 1, 17)],
        "grand": [((1_024, 1_025), 0, 500)],
        "vide": [((2, 0, 4), 0, 1), ((2, 0, 4), 2, 2)],
    }[regime]
    ref = lambda x, dim, index: np.take(_raw(x), index, axis=dim).astype(_ref_dtype(dtype))
    return [DoorSample((_vals(s, dtype), d, idx), reference_fn_or_value=ref) for s, d, idx in cases]


def _split(regime, dtype):
    cases = {
        "petit": [((7,), 3, 0), ((3, 5), [2, 3], 1)],
        "moyen": [((32, 41), 10, 1), ((32, 41), [11, 15, 15], 1)],
        "grand": [((1_024, 1_025), 256, 0)],
        "vide": [((0, 4), 2, 0), ((2, 0, 4), [0, 0], 1)],
    }[regime]

    def _ref(x, sec, dim=0):
        a = _raw(x)
        n = a.shape[dim]
        if isinstance(sec, int):
            if n == 0:
                return ()
            cuts = list(range(sec, n, sec))
        else:
            cuts = list(np.cumsum(sec)[:-1])
        return tuple(p.astype(_ref_dtype(dtype)) for p in np.split(a, cuts, axis=dim))

    return [DoorSample((_vals(s, dtype), sec), {"dim": d}, _ref) for s, sec, d in cases]


def _squeeze(regime, dtype):
    cases = {
        "petit": [((1, 5, 1), None), ((1, 5, 1), 0), ((3, 5), 0)],
        "moyen": [((1, 32, 41, 1), None), ((1, 32, 41), 0)],
        "grand": [((1, 1_048_579, 1), None)],
        "vide": [((1, 0, 1), None), ((1, 0, 4), 0)],
    }[regime]

    def _ref(x, dim=None):
        a = _raw(x)
        if dim is None:
            return np.squeeze(a).astype(_ref_dtype(dtype))
        return np.squeeze(a, axis=dim).astype(_ref_dtype(dtype)) if a.shape[dim] == 1 else a.astype(_ref_dtype(dtype))

    return [DoorSample((_vals(s, dtype),), {} if d is None else {"dim": d}, _ref) for s, d in cases]


def _t(regime, dtype):
    shapes = {
        "petit": [(), (7,), (3, 5)],
        "moyen": [(32, 41)],
        "grand": [(1_024, 1_025)],
        "vide": [(0,), (0, 4), (4, 0)],
    }[regime]
    ref = lambda x: _raw(x).T.astype(_ref_dtype(dtype))
    return [DoorSample((_vals(s, dtype),), reference_fn_or_value=ref) for s in shapes]


def _tensor_split(regime, dtype):
    cases = {
        "petit": [((7,), 3, 0), ((3, 5), [2, 4], 1)],
        "moyen": [((32, 41), 5, 1), ((32, 41), [10, 25], 1)],
        "grand": [((1_024, 1_025), 4, 0)],
        "vide": [((0, 4), 2, 0), ((2, 0, 4), [0], 1)],
    }[regime]

    def _ref(x, sec, dim=0):
        a = _raw(x)
        return tuple(p.astype(_ref_dtype(dtype)) for p in np.array_split(a, sec, axis=dim))

    return [DoorSample((_vals(s, dtype), sec), {"dim": d}, _ref) for s, sec, d in cases]


def _transpose(regime, dtype):
    cases = {
        "petit": [((3, 5), 0, 1), ((2, 3, 4), 0, 2)],
        "moyen": [((4, 17, 19), 1, 2)],
        "grand": [((1_024, 1_025), 0, 1)],
        "vide": [((2, 0, 4), 0, 2)],
    }[regime]
    ref = lambda x, d0, d1: np.swapaxes(_raw(x), d0, d1).astype(_ref_dtype(dtype))
    return [DoorSample((_vals(s, dtype), d0, d1), reference_fn_or_value=ref) for s, d0, d1 in cases]


def _tril(regime, dtype):
    cases = {
        "petit": [((3, 5), 0), ((4, 4), -1), ((2, 3, 4), 1)],
        "moyen": [((32, 41), 0), ((4, 17, 19), -2)],
        "grand": [((1_024, 1_025), 0)],
        "vide": [((0, 4), 0), ((2, 0, 4), 0)],
    }[regime]
    ref = lambda x, diagonal=0: np.tril(_raw(x), k=diagonal).astype(_ref_dtype(dtype))
    return [DoorSample((_vals(s, dtype),), {"diagonal": diag}, ref) for s, diag in cases]


def _triu(regime, dtype):
    cases = {
        "petit": [((3, 5), 0), ((4, 4), 1), ((2, 3, 4), -1)],
        "moyen": [((32, 41), 0), ((4, 17, 19), 2)],
        "grand": [((1_024, 1_025), 0)],
        "vide": [((0, 4), 0), ((2, 0, 4), 0)],
    }[regime]
    ref = lambda x, diagonal=0: np.triu(_raw(x), k=diagonal).astype(_ref_dtype(dtype))
    return [DoorSample((_vals(s, dtype),), {"diagonal": diag}, ref) for s, diag in cases]


def _unbind(regime, dtype):
    cases = {
        "petit": [((3, 5), 0), ((3, 5), 1)],
        "moyen": [((4, 17, 19), 0)],
        "grand": [((4, 512, 513), 0)],
        "vide": [((0, 4), 0), ((2, 0, 4), 0)],
    }[regime]
    ref = lambda x, dim=0: tuple(np.take(_raw(x), i, axis=dim).astype(_ref_dtype(dtype))
                                 for i in range(_raw(x).shape[dim]))
    return [DoorSample((_vals(s, dtype),), {"dim": d}, ref) for s, d in cases]


def _unsqueeze(regime, dtype):
    cases = {
        "petit": [((), 0), ((7,), 0), ((3, 5), -1)],
        "moyen": [((32, 41), 1)],
        "grand": [((1_048_579,), 0)],
        "vide": [((0,), 0), ((2, 0, 4), 1)],
    }[regime]
    ref = lambda x, dim: np.expand_dims(_raw(x), axis=dim).astype(_ref_dtype(dtype))
    return [DoorSample((_vals(s, dtype), d), reference_fn_or_value=ref) for s, d in cases]


# ---- indexing & scatter --------------------------------------------------------------------------------------------

def _gather(regime, dtype):
    cases = {
        "petit": [((3, 5), 1, (3, 4)), ((3, 5), 0, (2, 5))],
        "moyen": [((32, 41), 1, (32, 20))],
        "grand": [((1_024, 1_025), 1, (1_024, 512))],
        "vide": [((3, 5), 1, (3, 0)), ((0, 5), 1, (0, 3))],
    }[regime]
    ref = lambda x, dim, idx: np.take_along_axis(_raw(x), idx, axis=dim).astype(_ref_dtype(dtype))
    samples = []
    for s, d, si in cases:
        idx = values(si, "int64", 0, max(1, s[d]))
        samples.append(DoorSample((_vals(s, dtype), d, idx), reference_fn_or_value=ref))
    return samples


def _index_select(regime, dtype):
    cases = {
        "petit": [((5, 4), 0, 3), ((3, 5), 1, 4)],
        "moyen": [((32, 41), 1, 25)],
        "grand": [((1_024, 1_025), 0, 512)],
        "vide": [((5, 4), 0, 0), ((2, 0, 4), 2, 2)],
    }[regime]
    ref = lambda x, dim, idx: np.take(_raw(x), idx, axis=dim).astype(_ref_dtype(dtype))
    samples = []
    for s, d, k in cases:
        idx = values((k,), "int64", 0, max(1, s[d]))
        samples.append(DoorSample((_vals(s, dtype), d, idx), reference_fn_or_value=ref))
    return samples


def _index_add(regime, dtype):
    cases = {
        "petit": [((5, 4), 0, [0, 2, 0], (3, 4), 1), ((3, 5), 1, [4, 1, 4], (3, 3), 2)],
        "moyen": [((32, 41), 0, None, (20, 41), 1)],
        "grand": [((1_024, 1_025), 0, None, (256, 1_025), 1)],
        "vide": [((5, 4), 0, [], (0, 4), 1)],
    }[regime]
    rtol, atol = _rtol_atol(dtype, f32=(2e-5, 1e-5), f16=(5e-3, 5e-3), bf16=(2e-2, 2e-2))

    def _ref(x, dim, idx, src, alpha=1):
        out = _raw(x).astype(_ref_dtype(dtype)).copy()
        s = _raw(src).astype(_ref_dtype(dtype)) * alpha
        for k, target in enumerate(idx):
            sl_out = [slice(None)] * out.ndim
            sl_src = [slice(None)] * s.ndim
            sl_out[dim] = int(target)
            sl_src[dim] = k
            out[tuple(sl_out)] += s[tuple(sl_src)]
        return out

    samples = []
    for s, d, raw_idx, s_src, alpha in cases:
        idx = np.array(raw_idx, dtype=np.int64) if raw_idx is not None else values((s_src[d],), "int64", 0, s[d])
        samples.append(DoorSample((_vals(s, dtype, -2, 2), d, idx, _vals(s_src, dtype, -2, 2, start=13)),
                                  {"alpha": alpha}, _ref, rtol=rtol, atol=atol))
    return samples


def _scatter(regime, dtype):
    # Use unique indices along `dim` so scatter write order is deterministic
    cases = {
        "petit": [((3, 5), 1, (3, 3)), ((4, 3), 0, (2, 3))],
        "moyen": [((32, 41), 1, (32, 20))],
        "grand": [((1_024, 1_025), 1, (1_024, 256))],
        "vide": [((3, 5), 1, (3, 0))],
    }[regime]

    def _unique_idx(s, d, si):
        if _numel(si) == 0:
            return np.empty(si, dtype=np.int64)
        k = si[d]
        base = np.arange(k, dtype=np.int64)
        bshape = [1] * len(si)
        bshape[d] = k
        return np.broadcast_to(base.reshape(bshape), si).copy()

    def _ref(x, dim, idx, src=None, value=None):
        out = _raw(x).astype(_ref_dtype(dtype)).copy()
        if idx.size == 0:
            return out
        vals = np.full(idx.shape, value, dtype=_ref_dtype(dtype)) if value is not None else _raw(src).astype(_ref_dtype(dtype))
        np.put_along_axis(out, idx, vals, axis=dim)
        return out

    samples = []
    for s, d, si in cases:
        idx = _unique_idx(s, d, si)
        samples.append(DoorSample((_vals(s, dtype), d, idx, _vals(si, dtype, start=29)), reference_fn_or_value=_ref))
    if regime == "petit":
        idx = _unique_idx((3, 5), 1, (3, 3))
        samples.append(DoorSample((_vals((3, 5), dtype), 1, idx), {"value": _fill_val(dtype)}, _ref))
    return samples


def _scatter_add(regime, dtype):
    cases = {
        "petit": [((3, 5), 1, (3, 6)), ((4, 3), 0, (5, 3))],
        "moyen": [((32, 41), 1, (32, 30))],
        "grand": [((1_024, 1_025), 1, (1_024, 256))],
        "vide": [((3, 5), 1, (3, 0))],
    }[regime]
    rtol, atol = _rtol_atol(dtype, f32=(2e-5, 1e-5), f16=(5e-3, 5e-3), bf16=(2e-2, 2e-2))

    def _ref(x, dim, idx, src):
        out = _raw(x).astype(_ref_dtype(dtype)).copy()
        if idx.size == 0:
            return out
        s = _raw(src).astype(_ref_dtype(dtype))
        coords = list(np.indices(idx.shape, dtype=np.int64))
        coords[dim] = idx
        np.add.at(out, tuple(coords), s)
        return out

    samples = []
    for s, d, si in cases:
        idx = values(si, "int64", 0, s[d])
        samples.append(DoorSample((_vals(s, dtype, -2, 2), d, idx, _vals(si, dtype, -2, 2, start=31)),
                                  reference_fn_or_value=_ref, rtol=rtol, atol=atol))
    return samples


def _scatter_reduce(regime, dtype):
    cases = {
        "petit": [
            ((3, 5), 1, (3, 6), m, inc)
            for m in ("sum", "prod", "mean", "amax", "amin")
            for inc in (True, False)
        ],
        "moyen": [((32, 41), 1, (32, 30), "sum", True), ((32, 41), 1, (32, 30), "amax", False),
                  ((32, 41), 1, (32, 30), "mean", False), ((32, 41), 1, (32, 30), "prod", False)],
        "grand": [((1_024, 1_025), 1, (1_024, 256), "sum", True)],
        "vide": [((3, 5), 1, (3, 0), "sum", True)],
    }[regime]
    is_float = dtype in ("float16", "bfloat16", "float32")
    rtol, atol = _rtol_atol(dtype, f32=(2e-5, 1e-5), f16=(5e-3, 5e-3), bf16=(2e-2, 2e-2))

    def _ref(x, dim, idx, src, reduce, include_self=True):
        out_dt = _ref_dtype(dtype)
        if not is_float:
            a = _raw(x).astype(np.int64)
            s = _raw(src).astype(np.int64)
            if idx.size == 0:
                return a.astype(out_dt)
            coords = tuple(idx if i == dim else g for i, g in enumerate(np.indices(idx.shape, dtype=np.int64)))
            touched = np.zeros(a.shape, dtype=bool)
            touched[coords] = True
            if reduce == "sum":
                out = a.copy() if include_self else np.zeros_like(a)
                np.add.at(out, coords, s)
                res = out if include_self else np.where(touched, out, a)
            elif reduce == "mean":
                acc = a.copy() if include_self else np.zeros_like(a)
                cnt = np.ones(a.shape, dtype=np.int64) if include_self else np.zeros(a.shape, dtype=np.int64)
                np.add.at(acc, coords, s)
                np.add.at(cnt, coords, 1)
                res = np.where(cnt > 0, np.floor_divide(acc, np.where(cnt > 0, cnt, 1)), a)
            elif reduce == "prod":
                out = a.copy() if include_self else np.ones_like(a)
                np.multiply.at(out, coords, s)
                res = out if include_self else np.where(touched, out, a)
            else:
                init_val = np.iinfo(np.int64).min if reduce == "amax" else np.iinfo(np.int64).max
                out = a.copy() if include_self else np.full_like(a, init_val)
                if reduce == "amax":
                    np.maximum.at(out, coords, s)
                else:
                    np.minimum.at(out, coords, s)
                res = out if include_self else np.where(touched, out, a)
            return res.astype(out_dt)
        a = _raw(x).astype(np.float64)
        s = _raw(src).astype(np.float64)
        if idx.size == 0:
            return a.copy()
        coords = tuple(idx if i == dim else g for i, g in enumerate(np.indices(idx.shape, dtype=np.int64)))
        touched = np.zeros(a.shape, dtype=bool)
        touched[coords] = True
        if reduce == "sum":
            out = a.copy() if include_self else np.zeros_like(a)
            np.add.at(out, coords, s)
            return out if include_self else np.where(touched, out, a)
        if reduce == "mean":
            acc = a.copy() if include_self else np.zeros_like(a)
            cnt = np.ones(a.shape, dtype=np.float64) if include_self else np.zeros(a.shape, dtype=np.float64)
            np.add.at(acc, coords, s)
            np.add.at(cnt, coords, 1.0)
            return np.where(cnt > 0, acc / np.where(cnt > 0, cnt, 1.0), a)
        if reduce == "prod":
            out = a.copy() if include_self else np.ones_like(a)
            np.multiply.at(out, coords, s)
            return out if include_self else np.where(touched, out, a)
        init_val = -np.inf if reduce == "amax" else np.inf
        out = a.copy() if include_self else np.full_like(a, init_val)
        if reduce == "amax":
            np.maximum.at(out, coords, s)
        else:
            np.minimum.at(out, coords, s)
        return out if include_self else np.where(touched, out, a)

    samples = []
    for s, d, si, red, inc in cases:
        # Leave at least one unreached position along dim in petit when include_self=False
        idx_hi = max(1, s[d] - 1) if (regime == "petit" and not inc and s[d] > 1) else s[d]
        idx = values(si, "int64", 0, idx_hi)
        if dtype == "uint8":
            lo, hi = (1, 3) if red == "prod" else (0, 5)
        elif dtype in ("int32", "int64"):
            lo, hi = (-2, 3) if red == "prod" else (-5, 5)
        else:
            lo, hi = (0.5, 1.5) if red == "prod" else (-2.0, 2.0)
        samples.append(DoorSample((_vals(s, dtype, lo, hi), d, idx, _vals(si, dtype, lo, hi, start=37), red),
                                  {"include_self": inc}, _ref, rtol=rtol, atol=atol))
    if regime == "moyen" and dtype in ("float16", "bfloat16"):
        # Many repeated indices hitting one slot (256 * ~500 > 65504): kills a half-precision accumulator while fp32 stays exact.
        rep_idx = np.zeros((4, 256), dtype=np.int64)
        rep_x = _vals((4, 4), dtype, 1.0, 2.0)
        rep_src = _vals((4, 256), dtype, 400.0, 600.0, start=91)
        samples.append(DoorSample((rep_x, 1, rep_idx, rep_src, "mean"),
                                  {"include_self": False}, _ref, rtol=rtol, atol=atol))
    return samples


def _select_scatter(regime, dtype):
    cases = {
        "petit": [((3, 5), (5,), 0, 1), ((3, 5), (3,), 1, -1)],
        "moyen": [((32, 41), (32,), 1, 17)],
        "grand": [((1_024, 1_025), (1_025,), 0, 500)],
        "vide": [((2, 0, 4), (0, 4), 0, 1)],
    }[regime]

    def _ref(x, src, dim, index):
        out = _raw(x).astype(_ref_dtype(dtype)).copy()
        sl = [slice(None)] * out.ndim
        sl[dim] = index
        out[tuple(sl)] = _raw(src).astype(_ref_dtype(dtype))
        return out

    return [DoorSample((_vals(s, dtype), _vals(ss, dtype, start=41), d, idx), reference_fn_or_value=_ref)
            for s, ss, d, idx in cases]


def _slice_scatter(regime, dtype):
    cases = {
        "petit": [((3, 6), (3, 3), 1, 1, 4, 1), ((3, 6), (3, 3), 1, 0, 6, 2)],
        "moyen": [((32, 41), (32, 15), 1, 5, 20, 1)],
        "grand": [((1_024, 1_025), (512, 1_025), 0, 100, 612, 1)],
        "vide": [((3, 6), (3, 0), 1, 2, 2, 1), ((2, 0, 4), (2, 0, 2), 2, 1, 3, 1)],
    }[regime]

    def _ref(x, src, dim=0, start=None, end=None, step=1):
        out = _raw(x).astype(_ref_dtype(dtype)).copy()
        sl = [slice(None)] * out.ndim
        sl[dim] = slice(start, end, step)
        out[tuple(sl)] = _raw(src).astype(_ref_dtype(dtype))
        return out

    return [DoorSample((_vals(s, dtype), _vals(ss, dtype, start=43)),
                       {"dim": d, "start": st, "end": en, "step": step}, _ref)
            for s, ss, d, st, en, step in cases]


# ---- sampling ops (deterministic tensor doors) ---------------------------------------------------------------------

def _bernoulli(regime, dtype):
    # Deterministic probabilities {0.0, 1.0} test the full kernel across all 4 regimes with exact output
    ref = lambda p: _raw(p).astype(np.float64)
    samples = []
    for s in _std_shapes(regime):
        p = values(s, "bool").astype("float32" if dtype == "bfloat16" else dtype)
        samples.append(DoorSample((_as_input(p, dtype),), reference_fn_or_value=ref))
    return samples


def _multinomial(regime, dtype):
    # One-hot probability rows -> deterministic exact index
    cases = {
        "petit": [((5,), 1, False), ((3, 7), 1, False), ((3, 7), 3, True)],
        "moyen": [((32, 41), 1, False), ((32, 41), 2, True)],
        "grand": [((1_024, 1_025), 1, False)],
        "vide": [((0, 5), 1, False)],
    }[regime]
    samples = []
    for s, ns, rep in cases:
        raw = np.zeros(s, dtype="float32" if dtype == "bfloat16" else dtype)
        if len(s) == 1:
            target = 3
            raw[target] = 1.0
            want = np.full((ns,), target, dtype=np.int64)
        else:
            rows, cols = s
            targets = (np.arange(rows, dtype=np.int64) * 3 + 1) % cols if rows > 0 else np.empty((0,), dtype=np.int64)
            if rows > 0:
                raw[np.arange(rows), targets] = 1.0
            want = np.repeat(targets[:, None], ns, axis=1).astype(np.int64)
        samples.append(DoorSample((_as_input(raw, dtype), ns), {"replacement": rep}, want))
    return samples


def _outside_nucleus(regime, dtype):
    cases = {
        "petit": [((7,), 0.7), ((3, 5), 0.6)],
        "moyen": [((32, 41), 0.8)],
        "grand": [((1_024, 1_025), 0.9)],
        "vide": [((0,), 0.5), ((2, 0, 4), 0.5)],
    }[regime]

    def _make_cum(shape):
        if _numel(shape) == 0:
            return _vals(shape, dtype)
        w = np.abs(values(shape, "float32", 0.1, 2.0))
        p = w / w.sum(axis=-1, keepdims=True)
        c = np.cumsum(p, axis=-1)
        return _as_input(c.astype("float32" if dtype == "bfloat16" else dtype), dtype)

    def _ref(cum, top_p):
        past = _raw(cum) > top_p
        shifted = np.zeros_like(past, dtype=bool)
        if past.shape[-1] > 1:
            shifted[..., 1:] = past[..., :-1]
        return shifted

    return [DoorSample((_make_cum(s), top_p), reference_fn_or_value=_ref) for s, top_p in cases]


def _penalize_repeats(regime, dtype):
    cases = {
        "petit": [((1, 16), [0, 3, 7, 12], 1.25), ((1, 16), [1, 2], 1.0)],
        "moyen": [((1, 4_096), [0, 17, 512, 4_095], 1.3)],
        "grand": [((1, 1_048_576), [0, 1_024, 524_288, 1_048_575], 1.2)],
        "vide": [((1, 0), [], 1.25)],
    }[regime]

    def _ref(logits, seen_ids, penalty):
        out = _raw(logits).astype(np.float64).copy()
        if penalty == 1.0 or len(seen_ids) == 0:
            return out
        flat = out.reshape(-1)
        for tid in set(int(i) for i in seen_ids):
            if 0 <= tid < flat.size:
                flat[tid] = flat[tid] / penalty if flat[tid] > 0 else flat[tid] * penalty
        return out

    rtol, atol = _rtol_atol(dtype, f32=(2e-5, 1e-6), f16=(5e-3, 5e-3), bf16=(2e-2, 2e-2))
    return [DoorSample((_vals(s, dtype, -4.0, 4.0), ids, pen), reference_fn_or_value=_ref, rtol=rtol, atol=atol)
            for s, ids, pen in cases]


# ---- TABLE (86 doors, 86+ aliases) ---------------------------------------------------------------------------------

_FLOATS = ("float16", "bfloat16", "float32")
_FLOATS_F16_F32 = ("float16", "float32")
_ALL_COMMON = ("float16", "bfloat16", "float32", "int32", "int64", "uint8", "bool")
_NUM_COMMON = ("float16", "bfloat16", "float32", "int32", "int64")

TABLE = (
    # ---- Contracts (10 doors) ----
    DoorInfo.contract("nbxtensor", "from_numpy", _from_numpy,
                      aliases=(("nbxtensor.functional", "from_numpy"),), requires_device=True),
    DoorInfo.contract("nbxtensor", "from_bytes", _from_bytes,
                      aliases=(("nbxtensor.functional", "from_bytes"),), requires_device=True),
    DoorInfo.contract("nbxtensor", "frombuffer", _frombuffer,
                      aliases=(("nbxtensor.functional", "frombuffer"),), requires_device=True),
    DoorInfo.contract("nbxtensor.functional", "tensor", _functional_tensor, requires_device=True),
    DoorInfo.contract("nbxtensor", "empty", _empty,
                      aliases=(("nbxtensor.functional", "empty"),), requires_device=True),
    DoorInfo.contract("nbxtensor", "empty_like", _empty_like,
                      aliases=(("nbxtensor.functional", "empty_like"),), requires_device=True),
    DoorInfo.contract("nbxtensor", "rand", _rand,
                      aliases=(("nbxtensor.functional", "rand"),), requires_device=True),
    DoorInfo.contract("nbxtensor", "randn", _randn,
                      aliases=(("nbxtensor.functional", "randn"),), requires_device=True),
    DoorInfo.contract("nbxtensor", "randn_like", _randn_like,
                      aliases=(("nbxtensor.functional", "randn_like"),), requires_device=True),
    DoorInfo.contract("nbxtensor", "apply_token_bitmask", _apply_token_bitmask,
                      aliases=(("nbxtensor.functional", "apply_token_bitmask"),), requires_device=True),

    # ---- Creation (7 doors) ----
    DoorInfo.tensor("nbxtensor", "zeros", dtypes=_ALL_COMMON, sample_builder=_zeros,
                    aliases=(("nbxtensor.functional", "zeros"),)),
    DoorInfo.tensor("nbxtensor", "ones", dtypes=_ALL_COMMON, sample_builder=_ones,
                    aliases=(("nbxtensor.functional", "ones"),)),
    DoorInfo.tensor("nbxtensor", "full", dtypes=_ALL_COMMON, sample_builder=_full,
                    aliases=(("nbxtensor.functional", "full"),)),
    DoorInfo.tensor("nbxtensor", "arange", dtypes=_NUM_COMMON, sample_builder=_arange,
                    aliases=(("nbxtensor.functional", "arange"),)),
    DoorInfo.tensor("nbxtensor", "zeros_like", dtypes=_ALL_COMMON, sample_builder=_zeros_like,
                    aliases=(("nbxtensor.functional", "zeros_like"),)),
    DoorInfo.tensor("nbxtensor", "ones_like", dtypes=_ALL_COMMON, sample_builder=_ones_like,
                    aliases=(("nbxtensor.functional", "ones_like"),)),
    DoorInfo.tensor("nbxtensor", "full_like", dtypes=_ALL_COMMON, sample_builder=_full_like,
                    aliases=(("nbxtensor.functional", "full_like"),)),

    # ---- Reductions & orderings (26 doors) ----
    DoorInfo.tensor("nbxtensor", "sum", dtypes=_NUM_COMMON, sample_builder=_sum,
                    aliases=(("nbxtensor.functional", "sum"),)),
    DoorInfo.tensor("nbxtensor", "mean", dtypes=_FLOATS, sample_builder=_mean,
                    aliases=(("nbxtensor.functional", "mean"),)),
    DoorInfo.tensor("nbxtensor", "prod", dtypes=_FLOATS, sample_builder=_prod,
                    aliases=(("nbxtensor.functional", "prod"),)),
    DoorInfo.tensor("nbxtensor", "amax", dtypes=_NUM_COMMON, sample_builder=_amax,
                    aliases=(("nbxtensor.functional", "amax"),)),
    DoorInfo.tensor("nbxtensor", "max", dtypes=_NUM_COMMON, sample_builder=_max,
                    aliases=(("nbxtensor.functional", "max"),)),
    DoorInfo.tensor("nbxtensor", "min", dtypes=_NUM_COMMON, sample_builder=_min,
                    aliases=(("nbxtensor.functional", "min"),)),
    DoorInfo.tensor("nbxtensor", "argmax", dtypes=_NUM_COMMON, sample_builder=_argmax,
                    aliases=(("nbxtensor.functional", "argmax"),)),
    DoorInfo.tensor("nbxtensor", "argmin", dtypes=_NUM_COMMON, sample_builder=_argmin,
                    aliases=(("nbxtensor.functional", "argmin"),)),
    DoorInfo.tensor("nbxtensor", "all", dtypes=("bool", "int32", "float32"), sample_builder=_all,
                    aliases=(("nbxtensor.functional", "all"),)),
    DoorInfo.tensor("nbxtensor", "any", dtypes=("bool", "int32", "float32"), sample_builder=_any,
                    aliases=(("nbxtensor.functional", "any"),)),
    DoorInfo.tensor("nbxtensor", "std", dtypes=_FLOATS, sample_builder=_std,
                    aliases=(("nbxtensor.functional", "std"),)),
    DoorInfo.tensor("nbxtensor", "var", dtypes=_FLOATS, sample_builder=_var,
                    aliases=(("nbxtensor.functional", "var"),)),
    DoorInfo.tensor("nbxtensor", "norm", dtypes=_FLOATS, sample_builder=_norm,
                    aliases=(("nbxtensor.functional", "norm"),)),
    DoorInfo.tensor("nbxtensor", "cumsum", dtypes=_NUM_COMMON, sample_builder=_cumsum,
                    aliases=(("nbxtensor.functional", "cumsum"),)),
    DoorInfo.tensor("nbxtensor", "softmax", dtypes=_FLOATS, sample_builder=_softmax,
                    aliases=(("nbxtensor.functional", "softmax"),)),
    DoorInfo.tensor("nbxtensor", "safe_softmax", dtypes=_FLOATS, sample_builder=_safe_softmax,
                    aliases=(("nbxtensor.functional", "safe_softmax"),)),
    DoorInfo.tensor("nbxtensor", "sort", dtypes=_NUM_COMMON, sample_builder=_sort,
                    aliases=(("nbxtensor.functional", "sort"),)),
    DoorInfo.tensor("nbxtensor", "topk", dtypes=_NUM_COMMON, sample_builder=_topk,
                    aliases=(("nbxtensor.functional", "topk"),)),
    DoorInfo.tensor("nbxtensor", "quantile", dtypes=("float32",), sample_builder=_quantile,
                    aliases=(("nbxtensor.functional", "quantile"),)),
    DoorInfo.tensor("nbxtensor", "bincount", dtypes=("int32", "int64"), sample_builder=_bincount,
                    aliases=(("nbxtensor.functional", "bincount"),)),
    DoorInfo.tensor("nbxtensor", "histc", dtypes=_FLOATS, sample_builder=_histc,
                    aliases=(("nbxtensor.functional", "histc"),)),
    DoorInfo.tensor("nbxtensor", "nonzero", dtypes=("bool", "int32", "float32", "float16"), sample_builder=_nonzero,
                    aliases=(("nbxtensor.functional", "nonzero"),)),
    DoorInfo.tensor("nbxtensor", "trace", dtypes=_NUM_COMMON, sample_builder=_trace,
                    aliases=(("nbxtensor.functional", "trace"),)),
    DoorInfo.tensor("nbxtensor", "numel", dtypes=("float32", "int32"), sample_builder=_numel_op,
                    aliases=(("nbxtensor.functional", "numel"),)),
    DoorInfo.tensor("nbxtensor", "equal", dtypes=("float32", "float16", "int32", "bool"), sample_builder=_equal,
                    aliases=(("nbxtensor.functional", "equal"),)),
    DoorInfo.tensor("nbxtensor", "is_nonzero", dtypes=("bool", "int32", "float32"), sample_builder=_is_nonzero,
                    aliases=(("nbxtensor.functional", "is_nonzero"),)),

    # ---- Shapes, views, joins, padding, triangles (30 doors) ----
    DoorInfo.tensor("nbxtensor", "cat", dtypes=_ALL_COMMON, sample_builder=_cat_like,
                    aliases=(("nbxtensor.functional", "cat"),)),
    DoorInfo.tensor("nbxtensor", "concat", dtypes=_ALL_COMMON, sample_builder=_cat_like,
                    aliases=(("nbxtensor.functional", "concat"),)),
    DoorInfo.tensor("nbxtensor", "stack", dtypes=_ALL_COMMON, sample_builder=_stack,
                    aliases=(("nbxtensor.functional", "stack"),)),
    DoorInfo.tensor("nbxtensor", "where", dtypes=_ALL_COMMON, sample_builder=_where,
                    aliases=(("nbxtensor.functional", "where"),)),
    DoorInfo.tensor("nbxtensor", "pad", dtypes=_FLOATS, sample_builder=_pad,
                    aliases=(("nbxtensor.functional", "pad"), ("nbxtensor.nn.functional", "pad"))),
    DoorInfo.tensor("nbxtensor", "atleast_1d", dtypes=("float32", "float16", "int32"), sample_builder=_atleast_1d,
                    aliases=(("nbxtensor.functional", "atleast_1d"),)),
    DoorInfo.tensor("nbxtensor", "atleast_2d", dtypes=("float32", "float16", "int32"), sample_builder=_atleast_2d,
                    aliases=(("nbxtensor.functional", "atleast_2d"),)),
    DoorInfo.tensor("nbxtensor", "broadcast_tensors", dtypes=("float32", "float16", "int32"),
                    sample_builder=_broadcast_tensors,
                    aliases=(("nbxtensor.functional", "broadcast_tensors"),)),
    DoorInfo.tensor("nbxtensor", "chunk", dtypes=("float32", "float16", "int32"), sample_builder=_chunk,
                    aliases=(("nbxtensor.functional", "chunk"),)),
    DoorInfo.tensor("nbxtensor", "clone", dtypes=_ALL_COMMON, sample_builder=_clone,
                    aliases=(("nbxtensor.functional", "clone"),)),
    DoorInfo.tensor("nbxtensor", "flatten", dtypes=("float32", "float16", "int32"), sample_builder=_flatten,
                    aliases=(("nbxtensor.functional", "flatten"),)),
    DoorInfo.tensor("nbxtensor", "flip", dtypes=_NUM_COMMON, sample_builder=_flip,
                    aliases=(("nbxtensor.functional", "flip"),)),
    DoorInfo.tensor("nbxtensor", "movedim", dtypes=("float32", "float16", "int32"), sample_builder=_movedim,
                    aliases=(("nbxtensor.functional", "movedim"),)),
    DoorInfo.tensor("nbxtensor", "narrow", dtypes=("float32", "float16", "int32"), sample_builder=_narrow,
                    aliases=(("nbxtensor.functional", "narrow"),)),
    DoorInfo.tensor("nbxtensor", "permute", dtypes=("float32", "float16", "int32"), sample_builder=_permute,
                    aliases=(("nbxtensor.functional", "permute"),)),
    DoorInfo.tensor("nbxtensor", "pixel_shuffle", dtypes=("float16", "float32", "int32", "uint8"),
                    sample_builder=_pixel_shuffle,
                    aliases=(("nbxtensor.functional", "pixel_shuffle"),
                             ("nbxtensor.nn.functional", "pixel_shuffle"))),
    DoorInfo.tensor("nbxtensor", "pixel_unshuffle", dtypes=("float16", "float32", "int32", "uint8"),
                    sample_builder=_pixel_unshuffle,
                    aliases=(("nbxtensor.functional", "pixel_unshuffle"),
                             ("nbxtensor.nn.functional", "pixel_unshuffle"))),
    DoorInfo.tensor("nbxtensor", "repeat_interleave", dtypes=_NUM_COMMON, sample_builder=_repeat_interleave,
                    aliases=(("nbxtensor.functional", "repeat_interleave"),)),
    DoorInfo.tensor("nbxtensor", "reshape", dtypes=("float32", "float16", "int32"), sample_builder=_reshape,
                    aliases=(("nbxtensor.functional", "reshape"),)),
    DoorInfo.tensor("nbxtensor", "roll", dtypes=_NUM_COMMON, sample_builder=_roll,
                    aliases=(("nbxtensor.functional", "roll"),)),
    DoorInfo.tensor("nbxtensor", "select", dtypes=("float32", "float16", "int32"), sample_builder=_select,
                    aliases=(("nbxtensor.functional", "select"),)),
    DoorInfo.tensor("nbxtensor", "split", dtypes=("float32", "float16", "int32"), sample_builder=_split,
                    aliases=(("nbxtensor.functional", "split"),)),
    DoorInfo.tensor("nbxtensor", "squeeze", dtypes=("float32", "float16", "int32"), sample_builder=_squeeze,
                    aliases=(("nbxtensor.functional", "squeeze"),)),
    DoorInfo.tensor("nbxtensor", "t", dtypes=("float32", "float16", "int32"), sample_builder=_t,
                    aliases=(("nbxtensor.functional", "t"),)),
    DoorInfo.tensor("nbxtensor", "tensor_split", dtypes=("float32", "float16", "int32"), sample_builder=_tensor_split,
                    aliases=(("nbxtensor.functional", "tensor_split"),)),
    DoorInfo.tensor("nbxtensor", "transpose", dtypes=("float32", "float16", "int32"), sample_builder=_transpose,
                    aliases=(("nbxtensor.functional", "transpose"),)),
    DoorInfo.tensor("nbxtensor", "tril", dtypes=_NUM_COMMON, sample_builder=_tril,
                    aliases=(("nbxtensor.functional", "tril"),)),
    DoorInfo.tensor("nbxtensor", "triu", dtypes=_NUM_COMMON, sample_builder=_triu,
                    aliases=(("nbxtensor.functional", "triu"),)),
    DoorInfo.tensor("nbxtensor", "unbind", dtypes=("float32", "float16", "int32"), sample_builder=_unbind,
                    aliases=(("nbxtensor.functional", "unbind"),)),
    DoorInfo.tensor("nbxtensor", "unsqueeze", dtypes=("float32", "float16", "int32"), sample_builder=_unsqueeze,
                    aliases=(("nbxtensor.functional", "unsqueeze"),)),

    # ---- Indexing & scatter (9 doors) ----
    DoorInfo.tensor("nbxtensor", "gather", dtypes=_NUM_COMMON, sample_builder=_gather,
                    aliases=(("nbxtensor.functional", "gather"),)),
    DoorInfo.tensor("nbxtensor", "gather_rows", dtypes=_NUM_COMMON, sample_builder=_index_select,
                    aliases=(("nbxtensor.functional", "gather_rows"),)),
    DoorInfo.tensor("nbxtensor", "index_select", dtypes=_NUM_COMMON, sample_builder=_index_select,
                    aliases=(("nbxtensor.functional", "index_select"),)),
    DoorInfo.tensor("nbxtensor", "index_add", dtypes=_FLOATS, sample_builder=_index_add,
                    aliases=(("nbxtensor.functional", "index_add"),)),
    DoorInfo.tensor("nbxtensor", "scatter", dtypes=_NUM_COMMON, sample_builder=_scatter,
                    aliases=(("nbxtensor.functional", "scatter"),)),
    DoorInfo.tensor("nbxtensor", "scatter_add", dtypes=_FLOATS, sample_builder=_scatter_add,
                    aliases=(("nbxtensor.functional", "scatter_add"),)),
    DoorInfo.tensor("nbxtensor", "scatter_reduce", dtypes=_ALL_COMMON, sample_builder=_scatter_reduce,
                    aliases=(("nbxtensor.functional", "scatter_reduce"),)),
    DoorInfo.tensor("nbxtensor", "select_scatter", dtypes=("float32", "float16", "int32"),
                    sample_builder=_select_scatter,
                    aliases=(("nbxtensor.functional", "select_scatter"),)),
    DoorInfo.tensor("nbxtensor", "slice_scatter", dtypes=("float32", "float16", "int32"),
                    sample_builder=_slice_scatter,
                    aliases=(("nbxtensor.functional", "slice_scatter"),)),

    # ---- Sampling (4 tensor doors) ----
    DoorInfo.tensor("nbxtensor", "bernoulli", dtypes=_FLOATS, sample_builder=_bernoulli,
                    aliases=(("nbxtensor.functional", "bernoulli"),)),
    DoorInfo.tensor("nbxtensor", "multinomial", dtypes=_FLOATS, sample_builder=_multinomial,
                    aliases=(("nbxtensor.functional", "multinomial"),)),
    DoorInfo.tensor("nbxtensor", "outside_nucleus", dtypes=_FLOATS, sample_builder=_outside_nucleus,
                    aliases=(("nbxtensor.functional", "outside_nucleus"),)),
    DoorInfo.tensor("nbxtensor", "penalize_repeats", dtypes=("float32",), sample_builder=_penalize_repeats,
                    aliases=(("nbxtensor.functional", "penalize_repeats"),)),
)
