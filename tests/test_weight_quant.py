import ast
from pathlib import Path
import numpy as np
import pytest

import nbxtensor
from nbxtensor import (
    QuantizedWeight,
    dequantize_weight_2d,
    parse_weight_quant_mode,
    quantize_weight_2d,
    quantized_addmm,
    quantized_linear,
    quantized_matmul,
)
from nbxtensor.dtype import DType
from nbxtensor.tensor import Tensor


def test_parse_weight_quant_mode_and_zero_fallback_refusals():
    assert parse_weight_quant_mode(None) == ("none", False)
    assert parse_weight_quant_mode("none") == ("none", False)
    assert parse_weight_quant_mode("int8") == ("int8", False)
    assert parse_weight_quant_mode("int4") == ("int4", False)
    assert parse_weight_quant_mode("int4_hadamard") == ("int4", True)

    for bad in ("2-bit", "int2", "fp8", "unknown"):
        with pytest.raises(ValueError, match="ZERO FALLBACK"):
            parse_weight_quant_mode(bad)

    w_odd = np.ones((8, 66), dtype=np.float32)
    with pytest.raises(ValueError, match="ZERO FALLBACK"):
        quantize_weight_2d(w_odd, mode="int4", group_size=64)
    with pytest.raises(ValueError, match="ZERO FALLBACK"):
        quantize_weight_2d(np.ones((8, 64), dtype=np.float32), mode="none", hadamard=True)


def test_quantize_dequantize_int8_int4_and_int4_hadamard_accuracy():
    rng = np.random.default_rng(7)
    w = rng.normal(0.0, 0.5, size=(32, 128)).astype(np.float32)
    fp16_bytes = w.shape[0] * w.shape[1] * 2

    qw_none = quantize_weight_2d(w, mode="none")
    assert qw_none.mode == "none"
    assert qw_none.nbytes_total() == w.nbytes

    qw_i8 = quantize_weight_2d(w, mode="int8")
    assert qw_i8.mode == "int8" and not qw_i8.hadamard
    assert fp16_bytes / qw_i8.nbytes_total() > 1.9
    rec_i8 = dequantize_weight_2d(qw_i8, out_dtype=DType.float32).numpy()
    assert float(np.max(np.abs(rec_i8 - w.astype(np.float64)))) < 0.02

    qw_i4 = quantize_weight_2d(w, mode="int4", group_size=64)
    assert qw_i4.mode == "int4" and not qw_i4.hadamard
    assert fp16_bytes / qw_i4.nbytes_total() > 3.5
    rec_i4 = dequantize_weight_2d(qw_i4, out_dtype=DType.float32).numpy()
    assert float(np.mean(np.abs(rec_i4 - w.astype(np.float64)))) < 0.08

    # Outlier-heavy weight where FWHT spreads outlier energy before int4 quantization
    w_out = w.copy()
    w_out[:, 0] *= 15.0
    qw_i4h = quantize_weight_2d(w_out, mode="int4_hadamard", group_size=64)
    assert qw_i4h.mode == "int4" and qw_i4h.hadamard is True
    assert fp16_bytes / qw_i4h.nbytes_total() > 3.5
    rec_i4h = dequantize_weight_2d(qw_i4h, out_dtype=DType.float32).numpy()
    assert float(np.mean(np.abs(rec_i4h - w_out.astype(np.float64)))) < 0.12


def test_quantized_linear_matmul_addmm_and_pretransposed_cpu():
    rng = np.random.default_rng(19)
    x_np = rng.normal(0.0, 0.5, size=(4, 128)).astype(np.float32)
    w_np = rng.normal(0.0, 0.25, size=(48, 128)).astype(np.float32)
    bias_np = rng.normal(0.0, 0.1, size=(48,)).astype(np.float32)

    ref = x_np.astype(np.float64) @ w_np.astype(np.float64).T
    ref_bias = ref + bias_np.astype(np.float64)

    x_t = Tensor.from_numpy(x_np, device="cpu")
    b_t = Tensor.from_numpy(bias_np, device="cpu")

    for mode, mae_lim in (("int8", 0.02), ("int4", 0.25), ("int4_hadamard", 0.25)):
        qw = quantize_weight_2d(w_np, mode=mode, group_size=64)
        out_lin = quantized_linear(x_t, qw, bias=b_t).numpy()
        assert float(np.mean(np.abs(out_lin - ref_bias))) < mae_lim

        qw_t = qw.with_pretransposed(True)
        assert qw_t.pretransposed is True
        out_mm = quantized_matmul(x_t, qw_t).numpy()
        assert float(np.mean(np.abs(out_mm - ref))) < mae_lim

        out_addmm = quantized_addmm(b_t, x_t, qw_t).numpy()
        assert float(np.mean(np.abs(out_addmm - ref_bias))) < mae_lim


def test_weight_quant_red_lines_ast_docstrings_zero_torch_zero_assert():
    assert hasattr(nbxtensor, "QuantizedWeight") and QuantizedWeight is not None
    for rel in (
        "src/nbxtensor/_impl/ops/weight_quant.py",
        "src/nbxtensor/weight_quant.py",
    ):
        src = Path(rel).read_text(encoding="utf-8")
        tree = ast.parse(src)
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert not alias.name.startswith("torch")
            elif isinstance(node, ast.ImportFrom):
                assert not (node.module or "").startswith("torch")
            elif isinstance(node, ast.Assert):
                raise AssertionError(f"Runtime assert found in {rel}:{node.lineno}")
            elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                assert ast.get_docstring(node), f"Missing docstring on {rel}:{node.name}"
            if isinstance(node, ast.FunctionDef):
                for dec in node.decorator_list:
                    assert "autotune" not in ast.unparse(dec)


def test_save_and_load_quantized_weight_nbxq1_roundtrip(tmp_path: Path):
    from nbxtensor import load_quantized_weight, save_quantized_weight

    rng = np.random.default_rng(31)
    w = rng.normal(0.0, 0.5, size=(16, 128)).astype(np.float32)
    for mode in ("none", "int8", "int4", "int4_hadamard"):
        qw = quantize_weight_2d(w, mode=mode, group_size=64)
        if mode != "none":
            qw = qw.with_pretransposed(True)
        out_file = tmp_path / f"w_{mode}.nbxq1"
        save_quantized_weight(qw, out_file)
        loaded = load_quantized_weight(out_file, device="cpu")
        assert loaded.mode == qw.mode
        assert loaded.orig_shape == qw.orig_shape
        assert loaded.orig_dtype == qw.orig_dtype
        assert loaded.group_size == qw.group_size
        assert loaded.hadamard == qw.hadamard
        assert loaded.pretransposed == qw.pretransposed
        assert loaded.nbytes_total() == qw.nbytes_total()
        np.testing.assert_array_equal(loaded.data.numpy(), qw.data.numpy())
        if qw.scale is not None:
            np.testing.assert_array_equal(loaded.scale.numpy(), qw.scale.numpy())

    bad_file = tmp_path / "bad.nbxq1"
    bad_file.write_bytes(b"NOPE012345")
    with pytest.raises(ValueError, match="ZERO FALLBACK"):
        load_quantized_weight(bad_file)


def test_weight_quant_zero_fallback_dtype_and_mixed_device_refusals(monkeypatch):
    with pytest.raises(ValueError, match="ZERO FALLBACK"):
        quantize_weight_2d(np.ones((8, 64), dtype=np.int64), mode="int8")

    qw = quantize_weight_2d(np.ones((8, 64), dtype=np.float16), mode="int8")
    with pytest.raises(ValueError, match="ZERO FALLBACK"):
        dequantize_weight_2d(qw, out_dtype=DType.bfloat16)

    x_cpu = Tensor.from_numpy(np.ones((2, 64), dtype=np.float32), device="cpu")
    from nbxtensor import weight_quant as wq_mod
    monkeypatch.setattr(wq_mod, "_is_cpu_tensor", lambda t: t is x_cpu)
    with pytest.raises(ValueError, match="ZERO FALLBACK.*device mismatch"):
        quantized_linear(x_cpu, qw)
    with pytest.raises(ValueError, match="ZERO FALLBACK.*device mismatch"):
        quantized_matmul(x_cpu, qw)
    b_cpu = Tensor.from_numpy(np.ones((8,), dtype=np.float32), device="cpu")
    with pytest.raises(ValueError, match="ZERO FALLBACK.*device mismatch"):
        quantized_addmm(b_cpu, x_cpu, qw)


def test_save_quantized_weight_atomic_failure_leaves_target_intact(tmp_path, monkeypatch):
    import os
    from nbxtensor import save_quantized_weight

    qw = quantize_weight_2d(np.ones((8, 64), dtype=np.float16), mode="int8")
    target = tmp_path / "existing.nbxq1"
    sentinel = b"SENTINEL_ORIGINAL_BYTES"
    target.write_bytes(sentinel)

    def _fail_replace(_src, _dst):
        raise OSError("simulated replace failure")

    monkeypatch.setattr(os, "replace", _fail_replace)
    with pytest.raises(OSError, match="simulated replace failure"):
        save_quantized_weight(qw, target)

    assert target.read_bytes() == sentinel
    assert list(tmp_path.glob("*.tmp")) == []


def test_quantized_gemv_shapes_pretranspose_and_determinism_cpu():
    """Verify CPU quantized matmul accuracy and determinism across decode/prefill shapes."""
    rng = np.random.default_rng(42)
    for k_dim in (256, 320):
        n_dim = 73
        w_np = rng.normal(0.0, 0.2, size=(n_dim, k_dim)).astype(np.float32)
        for mode, mae_lim in (("int8", 0.02), ("int4", 0.25), ("int4_hadamard", 0.25)):
            qw = quantize_weight_2d(w_np, mode=mode, group_size=64)
            qw_t = qw.with_pretransposed(True)
            for m_dim in (1, 2, 4, 5, 8, 16, 33):
                x_np = rng.normal(0.0, 0.5, size=(m_dim, k_dim)).astype(np.float32)
                ref = x_np.astype(np.float64) @ w_np.astype(np.float64).T
                x_t = Tensor.from_numpy(x_np, device="cpu")
                for w_obj in (qw, qw_t):
                    out1 = quantized_matmul(x_t, w_obj).numpy()
                    out2 = quantized_matmul(x_t, w_obj).numpy()
                    np.testing.assert_array_equal(out1, out2)
                    assert float(np.mean(np.abs(out1 - ref))) < mae_lim


def test_quantized_matmul_gpu_splitk_dispatch_contract(monkeypatch):
    """Verify Split-K GEMV vs tl.dot dispatch thresholds and grid shapes."""
    import nbxtensor._impl.ops.weight_quant as wq_impl

    calls = []

    class _FakeKernel:
        def __init__(self, name):
            self.name = name

        def __getitem__(self, grid):
            def _launch(*args, **kwargs):
                calls.append((self.name, grid, kwargs))
            return _launch

    monkeypatch.setattr(wq_impl, "_quant_gemv_int8_splitk_kernel", _FakeKernel("gemv_int8"))
    monkeypatch.setattr(wq_impl, "_quant_gemv_int4_splitk_kernel", _FakeKernel("gemv_int4"))
    monkeypatch.setattr(wq_impl, "_splitk_reduce_kernel", _FakeKernel("reduce"))
    monkeypatch.setattr(wq_impl, "_quant_matmul_int8_kernel", _FakeKernel("matmul_int8"))
    monkeypatch.setattr(wq_impl, "_quant_matmul_int4_kernel", _FakeKernel("matmul_int4"))
    monkeypatch.setattr(wq_impl, "fwht_last_dim_gpu", lambda x, group_size=64: x)
    import nbxtensor.backend.runtime as rt_mod
    monkeypatch.setattr(rt_mod, "set_device", lambda _t: None)
    monkeypatch.setattr(wq_impl, "_UNIFIED_MEMORY_CACHE", {})
    monkeypatch.setattr(wq_impl, "_host_shares_memory_with_device", lambda: False)
    monkeypatch.setattr(wq_impl._nt, "empty", lambda shape, dtype, device: Tensor.from_numpy(np.zeros(shape, dtype=np.float32), device="cpu"))

    w_i8 = Tensor.from_numpy(np.ones((73, 1024), dtype=np.int8), device="cpu")
    s_i8 = Tensor.from_numpy(np.ones((73,), dtype=np.float32), device="cpu")
    for m_dim, k_dim, expect_splitk in ((1, 1024, 8), (2, 256, 4), (4, 1024, 8), (5, 1024, None), (8, 1024, None)):
        calls.clear()
        a = Tensor.from_numpy(np.ones((m_dim, k_dim), dtype=np.float32), device="cpu")
        a._device_idx = 0
        w_in = w_i8 if k_dim == 1024 else Tensor.from_numpy(np.ones((73, k_dim), dtype=np.int8), device="cpu")
        wq_impl.quantized_matmul_gpu(a, w_in, s_i8, "int8", (73, k_dim), 64, False, False)
        if expect_splitk is not None:
            assert [c[0] for c in calls] == ["gemv_int8", "reduce"]
            assert calls[0][1] == (5, expect_splitk)
            assert calls[0][2]["M_BATCH"] == m_dim
            assert calls[0][2]["M_PAD"] == 1 << (m_dim - 1).bit_length()
            assert calls[1][1] == (1, m_dim)
            assert calls[1][2]["SPLIT_K"] == expect_splitk
        else:
            assert [c[0] for c in calls] == ["matmul_int8"]

    for m_dim, k_dim, expect_splitk in ((1, 1024, 8), (2, 256, 4), (4, 1024, 8), (8, 1024, 8), (9, 1024, None), (16, 1024, None)):
        calls.clear()
        a = Tensor.from_numpy(np.ones((m_dim, k_dim), dtype=np.float32), device="cpu")
        a._device_idx = 0
        w_i4 = Tensor.from_numpy(np.ones((73, k_dim // 2), dtype=np.uint8), device="cpu")
        s_i4 = Tensor.from_numpy(np.ones((73, k_dim // 64), dtype=np.float32), device="cpu")
        wq_impl.quantized_matmul_gpu(a, w_i4, s_i4, "int4", (73, k_dim), 64, False, False)
        if expect_splitk is not None:
            assert [c[0] for c in calls] == ["gemv_int4", "reduce"]
            assert calls[0][1] == (5, expect_splitk)
            assert calls[0][2]["M_BATCH"] == m_dim
            assert calls[0][2]["M_PAD"] == 1 << (m_dim - 1).bit_length()
            assert calls[1][1] == (1, m_dim)
            assert calls[1][2]["SPLIT_K"] == expect_splitk
        else:
            assert [c[0] for c in calls] == ["matmul_int4"]

    # On unified-memory GPUs, int8 Split-K stays enabled while int4 routes to tl.dot,
    # and the unified-memory fact is cached per (backend, device_idx) across hot-path calls.
    unified_reads = 0

    def _unified_true():
        nonlocal unified_reads
        unified_reads += 1
        return True

    monkeypatch.setattr(wq_impl, "_UNIFIED_MEMORY_CACHE", {})
    monkeypatch.setattr(wq_impl, "_host_shares_memory_with_device", _unified_true)
    for m_dim in (1, 4):
        calls.clear()
        a = Tensor.from_numpy(np.ones((m_dim, 1024), dtype=np.float32), device="cpu")
        a._device_idx = 0
        wq_impl.quantized_matmul_gpu(a, w_i8, s_i8, "int8", (73, 1024), 64, False, False)
        assert [c[0] for c in calls] == ["gemv_int8", "reduce"]

    w_i4 = Tensor.from_numpy(np.ones((73, 512), dtype=np.uint8), device="cpu")
    s_i4 = Tensor.from_numpy(np.ones((73, 16), dtype=np.float32), device="cpu")
    for m_dim in (1, 4, 8):
        calls.clear()
        a = Tensor.from_numpy(np.ones((m_dim, 1024), dtype=np.float32), device="cpu")
        a._device_idx = 0
        wq_impl.quantized_matmul_gpu(a, w_i4, s_i4, "int4", (73, 1024), 64, False, False)
        assert [c[0] for c in calls] == ["matmul_int4"]
    assert unified_reads == 1


def test_quantized_matmul_scale_sensitivity_cpu():
    """Verify quantized_matmul scales linearly with QuantizedWeight.scale so scale-drop mutants fail."""
    rng = np.random.default_rng(77)
    w_np = rng.normal(0.0, 20.0, size=(32, 256)).astype(np.float32)
    x_np = rng.normal(0.0, 0.5, size=(4, 256)).astype(np.float32)
    x_t = Tensor.from_numpy(x_np, device="cpu")
    for mode in ("int8", "int4", "int4_hadamard"):
        qw = quantize_weight_2d(w_np, mode=mode, group_size=64)
        out_base = quantized_matmul(x_t, qw).numpy()
        qw_scaled = QuantizedWeight(
            mode=qw.mode,
            data=qw.data,
            scale=Tensor.from_numpy(qw.scale.numpy() * 0.25, device="cpu"),
            orig_shape=qw.orig_shape,
            orig_dtype=qw.orig_dtype,
            group_size=qw.group_size,
            hadamard=qw.hadamard,
            pretransposed=qw.pretransposed,
        )
        out_scaled = quantized_matmul(x_t, qw_scaled).numpy()
        np.testing.assert_allclose(out_scaled, out_base * 0.25, rtol=1e-4, atol=1e-4)


def test_quantized_matmul_gpu_splitk_accuracy_determinism_and_stream_capture():
    """Card-tier GPU test: accuracy, bit-determinism, and captured stream replay for Split-K GEMV vs reference."""
    from nbxtensor.backend.runtime import gpu_backend
    try:
        _probe = Tensor.from_numpy(np.zeros((1,), dtype=np.float16), device=f"{gpu_backend()}:0")
        del _probe
    except Exception as exc:
        pytest.skip(f"card-tier GPU test skipped card-less: {exc}")
    import os
    if os.environ.get("NBX_CARD_TEST") != "1":
        pytest.skip("card-tier GPU test runs on cardq / GPU CI (set NBX_CARD_TEST=1)")

    import nbxtensor
    from nbxtensor import dequantize_weight_2d

    dev = f"{gpu_backend()}:0"
    rng = np.random.default_rng(123)
    cases = [
        (1, 256, 73, "int8", False, DType.float16, 0.03),
        (2, 320, 73, "int4", True, DType.float16, 0.30),
        (5, 384, 73, "int4_hadamard", False, DType.bfloat16, 0.30),
        (8, 1024, 256, "int8", True, DType.float32, 0.03),
        (15, 1024, 256, "int8", False, DType.float16, 0.03),
        (16, 1024, 256, "int8", False, DType.float16, 0.05),
        (1, 4096, 32000, "int8", False, DType.float16, 0.03),
    ]
    for m_dim, k_dim, n_dim, mode, pretrans, dt, mae_lim in cases:
        w_np = rng.normal(0.0, 0.15, size=(n_dim, k_dim)).astype(np.float16)
        x_np = rng.normal(0.0, 0.4, size=(m_dim, k_dim)).astype(np.float16)
        qw = quantize_weight_2d(Tensor.from_numpy(w_np, device=dev), mode=mode, group_size=64)
        if pretrans:
            qw = qw.with_pretransposed(True)
        x_t = Tensor.from_numpy(x_np, device=dev).to(dt)
        ref_w = dequantize_weight_2d(qw, out_dtype=DType.float32).numpy()
        if pretrans:
            ref = x_t.to(DType.float32).numpy() @ ref_w
        else:
            ref = x_t.to(DType.float32).numpy() @ ref_w.T
        out1 = quantized_matmul(x_t, qw).to(DType.float32).numpy()
        out2 = quantized_matmul(x_t, qw).to(DType.float32).numpy()
        np.testing.assert_array_equal(out1, out2)
        assert float(np.mean(np.abs(out1 - ref))) < mae_lim

    # Stream capture and replay determinism on M=1 decode shape
    if hasattr(nbxtensor, "cuda_graph_capture"):
        w_np = rng.normal(0.0, 0.15, size=(2048, 2048)).astype(np.float16)
        x_np = rng.normal(0.0, 0.4, size=(1, 2048)).astype(np.float16)
        qw = quantize_weight_2d(Tensor.from_numpy(w_np, device=dev), mode="int8")
        x_t = Tensor.from_numpy(x_np, device=dev)
        eager = quantized_matmul(x_t, qw).numpy()
        g = nbxtensor.cuda_graph_capture()
        out_g = quantized_matmul(x_t, qw)
        g.end()
        g.launch()
        np.testing.assert_array_equal(out_g.numpy(), eager)


def test_quantized_matmul_gpu_splitk_applies_weight_scale():
    """Card-tier GPU test: non-unit weight scales must be applied in Split-K GEMV (catches scale-drop mutants)."""
    from nbxtensor.backend.runtime import gpu_backend
    try:
        _probe = Tensor.from_numpy(np.zeros((1,), dtype=np.float16), device=f"{gpu_backend()}:0")
        del _probe
    except Exception as exc:
        pytest.skip(f"card-tier GPU test skipped card-less: {exc}")
    import os
    if os.environ.get("NBX_CARD_TEST") != "1":
        pytest.skip("card-tier GPU test runs on cardq / GPU CI (set NBX_CARD_TEST=1)")

    from nbxtensor import dequantize_weight_2d

    dev = f"{gpu_backend()}:0"
    rng = np.random.default_rng(99)
    # Non-unit magnitude (~25.0) ensures scale != 1.0 so dropping `* s` causes >10x error
    w_np = rng.normal(0.0, 25.0, size=(64, 512)).astype(np.float16)
    x_np = rng.normal(0.0, 0.25, size=(4, 512)).astype(np.float16)
    x_t = Tensor.from_numpy(x_np, device=dev)
    for mode in ("int8", "int4", "int4_hadamard"):
        qw = quantize_weight_2d(Tensor.from_numpy(w_np, device=dev), mode=mode, group_size=64)
        ref_w = dequantize_weight_2d(qw, out_dtype=DType.float32).numpy()
        ref = x_t.to(DType.float32).numpy() @ ref_w.T
        out = quantized_matmul(x_t, qw).to(DType.float32).numpy()
        rel_mae = float(np.mean(np.abs(out - ref))) / (float(np.mean(np.abs(ref))) + 1e-6)
        assert rel_mae < 0.05, f"mode={mode} rel_mae={rel_mae}"
