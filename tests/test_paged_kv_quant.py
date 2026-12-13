import ast
import inspect
from pathlib import Path
import numpy as np
import pytest

from nbxtensor._impl.ops import paged_kv_quant as pkq
from nbxtensor._impl.ops.paged_kv_quant import (
    VALID_KV_QUANT_MODES,
    dequantize_pages_numpy,
    validate_kv_quant_mode,
)
from nbxtensor.dtype import DType
from nbxtensor.memory.paged_kv import PagedKVCache


def test_validate_kv_quant_mode_valid_and_refusals():
    assert VALID_KV_QUANT_MODES == ("none", "int8", "int4_asymmetric", "fp8")
    assert validate_kv_quant_mode(None) == "none"
    assert validate_kv_quant_mode("") == "none"
    assert validate_kv_quant_mode("none") == "none"
    assert validate_kv_quant_mode("INT8") == "int8"
    assert validate_kv_quant_mode("int4_asymmetric", k_head_dim=128, v_head_dim=128) == "int4_asymmetric"

    for bad in ("2-bit", "int2", "fp8_e5m2", "int4", "unknown"):
        with pytest.raises(ValueError, match="ZERO FALLBACK"):
            validate_kv_quant_mode(bad)

    with pytest.raises(ValueError, match="ZERO FALLBACK"):
        validate_kv_quant_mode("int4_asymmetric", k_head_dim=63, v_head_dim=64)
    with pytest.raises(ValueError, match="ZERO FALLBACK"):
        validate_kv_quant_mode("int4_asymmetric", k_head_dim=64, v_head_dim=65)


def test_dequantize_pages_numpy_int8_accuracy():
    rng = np.random.default_rng(42)
    x = rng.normal(0.0, 1.5, size=(2, 4, 16, 128)).astype(np.float32)
    amax = np.maximum(np.max(np.abs(x), axis=-1, keepdims=True), 1e-8)
    scale = (amax / 127.0).astype(np.float32)
    q = np.clip(np.rint(x / scale), -127.0, 127.0).astype(np.int8)

    rec = dequantize_pages_numpy(q, scale[..., 0], None, "int8", DType.float16)
    assert rec.dtype == np.float16
    assert rec.shape == x.shape
    max_err = float(np.max(np.abs(rec.astype(np.float32) - x)))
    assert max_err < 0.08


def test_dequantize_pages_numpy_int4_asymmetric_accuracy():
    rng = np.random.default_rng(7)
    x = rng.normal(0.5, 1.0, size=(2, 4, 16, 128)).astype(np.float32)
    vmin = np.min(x, axis=-1, keepdims=True)
    vmax = np.max(x, axis=-1, keepdims=True)
    scale = np.maximum((vmax - vmin) / 15.0, 1e-8).astype(np.float32)
    zp = np.clip(np.rint(-vmin / scale), 0.0, 15.0).astype(np.float32)
    q = np.clip(np.rint(x / scale + zp), 0.0, 15.0).astype(np.uint8)
    packed = (q[..., 0::2] | (q[..., 1::2] << 4)).astype(np.uint8)

    rec = dequantize_pages_numpy(packed, scale[..., 0], zp[..., 0], "int4_asymmetric", DType.float16)
    assert rec.dtype == np.float16
    assert rec.shape == x.shape
    mae = float(np.mean(np.abs(rec.astype(np.float32) - x)))
    assert mae < 0.25


def test_paged_kv_cache_kv_quant_config_and_byte_ratios():
    c_none = PagedKVCache(2, 8, 128, 128, 256, DType.float16, 16, False, kv_quant="none")
    c_int8 = PagedKVCache(2, 8, 128, 128, 256, DType.float16, 16, False, kv_quant="int8")
    c_int4 = PagedKVCache(2, 8, 128, 128, 256, DType.float16, 16, False, kv_quant="int4_asymmetric")

    assert c_none.kv_quant == "none"
    assert c_int8.kv_quant == "int8"
    assert c_int4.kv_quant == "int4_asymmetric"
    assert c_int8.clone_empty().kv_quant == "int8"
    assert c_int4.clone_empty().kv_quant == "int4_asymmetric"

    assert PagedKVCache(1, 8, 128, 128, 256, DType.float16, 16, False, kv_quant="float8_e4m3fn").kv_quant == "fp8"
    with pytest.raises(ValueError, match="ZERO FALLBACK"):
        PagedKVCache(1, 8, 128, 128, 256, DType.float16, 16, False, kv_quant="2-bit")

    # Byte reduction per token for D=128, fp16 (256 B/tok baseline)
    fp16_bytes_per_tok = 128 * 2
    int8_bytes_per_tok = 128 * 1 + 4
    int4_bytes_per_tok = 64 * 1 + 4 + 4
    assert fp16_bytes_per_tok / int8_bytes_per_tok > 1.9
    assert fp16_bytes_per_tok / int4_bytes_per_tok > 3.5


def test_paged_kv_quant_zero_torch_and_zero_autotune():
    src = Path(inspect.getfile(pkq)).read_text(encoding="utf-8")
    tree = ast.parse(src)
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert not alias.name.startswith("torch")
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            assert not mod.startswith("torch")
        elif isinstance(node, ast.FunctionDef):
            for dec in node.decorator_list:
                dec_src = ast.unparse(dec)
                assert "autotune" not in dec_src


@pytest.mark.parametrize("mode", ["int8", "int4_asymmetric", "fp8"])
def test_quantized_tier_offload_and_restore_multilayer_bit_exact(monkeypatch, mode):
    import ctypes
    from nbxtensor.memory import paged_kv as pk_mod
    from nbxtensor.memory.kv_host_pages import HostPages

    class _FakeTen:
        def __init__(self, arr: np.ndarray):
            self.arr = np.ascontiguousarray(arr)
            self.shape = self.arr.shape

        def data_ptr(self) -> int:
            return int(self.arr.ctypes.data)

        def numel(self) -> int:
            return int(self.arr.size)

        def element_size(self) -> int:
            return int(self.arr.dtype.itemsize)

    monkeypatch.setattr(pk_mod.DeviceAllocator, "set_device", staticmethod(lambda dev: None))
    monkeypatch.setattr(pk_mod.DeviceAllocator, "sync_device", staticmethod(lambda: None))
    monkeypatch.setattr(
        pk_mod.DeviceAllocator,
        "memcpy",
        staticmethod(lambda dst, src, nbytes, kind: ctypes.memmove(int(dst), int(src), int(nbytes))),
    )

    num_layers, num_pages, h_kv, page_tokens, d = 2, 3, 4, 16, 32
    c = PagedKVCache(num_layers, h_kv, d, d, num_pages * page_tokens, DType.float16, page_tokens, False, kv_quant=mode)
    with pytest.raises(RuntimeError, match="ZERO FALLBACK"):
        c.tier_offload([0], None, [0])

    rng = np.random.default_rng({"int8": 11, "int4_asymmetric": 22, "fp8": 33}[mode])
    is_int4 = mode == "int4_asymmetric"
    pool_dt = np.uint8 if is_int4 or mode == "fp8" else np.int8
    pool_d = d // 2 if is_int4 else d

    orig = []
    for i in range(num_layers):
        c.layer_device[i] = 0
        kp = rng.integers(0 if pool_dt == np.uint8 else -127, 255 if pool_dt == np.uint8 else 127, size=(num_pages, h_kv, page_tokens, pool_d), dtype=pool_dt)
        vp = rng.integers(0 if pool_dt == np.uint8 else -127, 255 if pool_dt == np.uint8 else 127, size=(num_pages, h_kv, page_tokens, pool_d), dtype=pool_dt)
        ks = rng.uniform(0.01, 0.5, size=(num_pages, h_kv, page_tokens)).astype(np.float32)
        vs = rng.uniform(0.01, 0.5, size=(num_pages, h_kv, page_tokens)).astype(np.float32)
        kz = rng.uniform(0.0, 15.0, size=(num_pages, h_kv, page_tokens)).astype(np.float32) if is_int4 else None
        vz = rng.uniform(0.0, 15.0, size=(num_pages, h_kv, page_tokens)).astype(np.float32) if is_int4 else None

        c.k_pools[i], c.v_pools[i] = _FakeTen(kp.copy()), _FakeTen(vp.copy())
        c.k_scales[i], c.v_scales[i] = _FakeTen(ks.copy()), _FakeTen(vs.copy())
        c.k_zps[i] = _FakeTen(kz.copy()) if kz is not None else None
        c.v_zps[i] = _FakeTen(vz.copy()) if vz is not None else None
        orig.append((kp, vp, ks, vs, kz, vz))

    layers, kb, vb = c.tier_layout()
    host = HostPages(2, 2, layers, kb, vb, pinned=False)
    try:
        host.grow()
        c.tier_offload([0, 2], host, [0, 1])
        # Corrupt pages 0 and 2 on device, leaving page 1 untouched
        for i in range(num_layers):
            for ten in (c.k_pools[i], c.v_pools[i], c.k_scales[i], c.v_scales[i], c.k_zps[i], c.v_zps[i]):
                if ten is not None:
                    ten.arr[0] = 0
                    ten.arr[2] = 0
        c.tier_restore(host, [0, 1], [0, 2])
        for i in range(num_layers):
            kp0, vp0, ks0, vs0, kz0, vz0 = orig[i]
            assert np.array_equal(c.k_pools[i].arr, kp0)
            assert np.array_equal(c.v_pools[i].arr, vp0)
            assert np.array_equal(c.k_scales[i].arr, ks0)
            assert np.array_equal(c.v_scales[i].arr, vs0)
            if is_int4:
                assert np.array_equal(c.k_zps[i].arr, kz0)
                assert np.array_equal(c.v_zps[i].arr, vz0)
    finally:
        host.close()
