"""Fail-fast GPU door-by-door validation and PyTorch vs nbxtensor ms benchmark."""
from __future__ import annotations

import argparse
import json
import statistics
import time
from pathlib import Path
from typing import Any, Callable, Dict, List

import numpy as np

import nbxtensor as nt
from nbxtensor import device as D, dtype as DT, errors as E, inspect as I, interop, io, memory as M, nn, random as R, shape as S, tuning as T


def _sync(dev_kind: str) -> None:
    D.synchronize()


def _bench_ms(fn: Callable[[], Any], sync_fn: Callable[[], None], warmup: int = 5, rep: int = 25) -> float:
    for _ in range(warmup):
        fn()
    sync_fn()
    samples: List[float] = []
    for _ in range(rep):
        t0 = time.perf_counter()
        fn()
        sync_fn()
        samples.append((time.perf_counter() - t0) * 1000.0)
    return round(statistics.median(samples), 4)


def _assert_close(got, want_np: np.ndarray, name: str, rtol: float = 1e-2, atol: float = 1e-2) -> None:
    got_np = I.host_values(got).reshape(tuple(got.shape))
    if got_np.shape != want_np.shape:
        raise AssertionError(f"{name}: shape {got_np.shape} != {want_np.shape}")
    if want_np.dtype == bool:
        if not np.array_equal(got_np.astype(bool), want_np):
            raise AssertionError(f"{name}: bool mismatch")
        return
    if not np.allclose(got_np.astype(np.float64), want_np.astype(np.float64), rtol=rtol, atol=atol, equal_nan=True):
        diff = float(np.nanmax(np.abs(got_np.astype(np.float64) - want_np.astype(np.float64))))
        raise AssertionError(f"{name}: max_abs={diff} exceeds rtol={rtol}, atol={atol}")


def run_validation(dev: D.Device) -> Dict[str, Any]:
    D.select(dev.index)
    passed: List[str] = []
    failed: List[Dict[str, str]] = []

    def check(name: str, fn: Callable[[], None]) -> None:
        try:
            fn()
            passed.append(name)
        except Exception as exc:
            failed.append({"group": name, "error": f"{type(exc).__name__}: {exc}"})

    # 1. Device & Memory
    def _dev_mem():
        assert D.count() >= 1
        assert D.current() == dev.index
        props = D.properties(dev.index)
        assert props.device.kind == dev.kind
        M.reset_bytes_peak(dev.index)
        t = nt.zeros((256, 256), dtype=nt.DType.float16, device=dev)
        assert M.bytes_in_use(dev.index) >= 256 * 256 * 2
        assert M.bytes_peak(dev.index) >= M.bytes_in_use(dev.index)
        s = M.Stream(dev.index)
        e0 = M.Event(enable_timing=True)
        e1 = M.Event(enable_timing=True)
        e0.record(s)
        _ = nt.add(t, 1.0)
        e1.record(s)
        s.synchronize()
        assert e1.ms_since(e0) >= 0.0
        del t
        M.release_cached(dev.index)

    check("device_and_memory", _dev_mem)

    # 2. Creation, slicing, views, joining
    def _creation_slicing():
        a_np = np.arange(24, dtype=np.float32).reshape(4, 6)
        a = nt.tensor(a_np, device=dev)
        _assert_close(a.reshape((2, 3, 4)), a_np.reshape(2, 3, 4), "reshape")
        _assert_close(nt.transpose(a, 0, 1), a_np.T, "transpose")
        _assert_close(nt.narrow(a, 1, 2, 3), a_np[:, 2:5], "narrow")
        _assert_close(nt.cat([a, a], dim=0), np.concatenate([a_np, a_np], axis=0), "cat")
        _assert_close(nt.stack([a, a], dim=0), np.stack([a_np, a_np], axis=0), "stack")
        idx = nt.tensor(np.array([2, 0], dtype=np.int64), device=dev)
        _assert_close(nt.gather_rows(a, 0, idx), a_np[[2, 0], :], "gather_rows")
        mask = nt.tensor(a_np > 10, device=dev)
        _assert_close(nt.fill_where(a, mask, -1.0), np.where(a_np > 10, -1.0, a_np), "fill_where")
        raw = np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float32).tobytes()
        _assert_close(nt.from_bytes(raw, DT.DType.float32, device=dev), np.array([1, 2, 3, 4], dtype=np.float32), "from_bytes")

    check("creation_slicing_joining", _creation_slicing)

    # 3. Pointwise & reductions
    def _pointwise_reductions():
        rng = np.random.default_rng(7)
        x_np = rng.uniform(0.2, 2.0, size=(8, 16)).astype(np.float32)
        y_np = rng.uniform(0.2, 2.0, size=(8, 16)).astype(np.float32)
        x = nt.tensor(x_np, device=dev)
        y = nt.tensor(y_np, device=dev)
        _assert_close(nt.add(x, y), x_np + y_np, "add")
        _assert_close(nt.sub_from(x, 3.0), 3.0 - x_np, "sub_from")
        _assert_close(nt.mul(x, y), x_np * y_np, "mul")
        _assert_close(nt.div(x, y), x_np / y_np, "div")
        _assert_close(nt.exp(x), np.exp(x_np), "exp")
        _assert_close(nt.sqrt(x), np.sqrt(x_np), "sqrt")
        _assert_close(nt.clamp(x, min=0.5, max=1.5), np.clip(x_np, 0.5, 1.5), "clamp")
        _assert_close(nt.sum(x, dim=-1), x_np.sum(axis=-1), "sum")
        _assert_close(nt.mean(x, dim=-1), x_np.mean(axis=-1), "mean")
        _assert_close(nt.amax(x, dim=-1), x_np.max(axis=-1), "amax")
        _assert_close(nt.argmax(x, dim=-1), x_np.argmax(axis=-1), "argmax", rtol=0, atol=0)

    check("pointwise_and_reductions", _pointwise_reductions)

    # 4. Linear & NN functional
    def _linear_nn():
        rng = np.random.default_rng(11)
        a_np = rng.normal(size=(16, 32)).astype(np.float16)
        b_np = rng.normal(size=(32, 24)).astype(np.float16)
        bias_np = rng.normal(size=(24,)).astype(np.float16)
        a = nt.tensor(a_np, device=dev)
        b = nt.tensor(b_np, device=dev)
        bias = nt.tensor(bias_np, device=dev)
        _assert_close(nt.matmul(a, b), a_np.astype(np.float32) @ b_np.astype(np.float32), "matmul", rtol=2e-2, atol=5e-2)
        _assert_close(nt.matmul_add(bias, a, b), bias_np.astype(np.float32) + a_np.astype(np.float32) @ b_np.astype(np.float32), "matmul_add", rtol=2e-2, atol=5e-2)

        x_np = rng.normal(size=(4, 64)).astype(np.float32)
        w_np = rng.normal(size=(64,)).astype(np.float32)
        x = nt.tensor(x_np, device=dev)
        w = nt.tensor(w_np, device=dev)
        _assert_close(nn.functional.silu(x), x_np / (1.0 + np.exp(-x_np)), "silu", rtol=1e-3, atol=1e-3)
        ex = np.exp(x_np - x_np.max(axis=-1, keepdims=True))
        _assert_close(nn.functional.softmax(x, dim=-1), ex / ex.sum(axis=-1, keepdims=True), "softmax", rtol=1e-3, atol=1e-3)
        rms_want = (x_np / np.sqrt((x_np ** 2).mean(axis=-1, keepdims=True) + 1e-5)) * w_np
        _assert_close(nn.functional.rms_norm(x, (64,), weight=w, eps=1e-5), rms_want, "rms_norm", rtol=1e-3, atol=1e-3)
        norm_want = x_np / np.maximum(np.linalg.norm(x_np, axis=-1, keepdims=True), 1e-12)
        _assert_close(nn.functional.normalize(x, p=2.0, dim=-1, eps=1e-12), norm_want, "normalize", rtol=1e-3, atol=1e-3)

        q_np = rng.normal(size=(1, 2, 16, 32)).astype(np.float16)
        k_np = rng.normal(size=(1, 2, 16, 32)).astype(np.float16)
        v_np = rng.normal(size=(1, 2, 16, 32)).astype(np.float16)
        q, k, v = nt.tensor(q_np, device=dev), nt.tensor(k_np, device=dev), nt.tensor(v_np, device=dev)
        out = nn.functional.scaled_dot_product_attention(q, k, v)
        assert tuple(out.shape) == (1, 2, 16, 32)

    check("linear_and_nn", _linear_nn)

    # 5. Random, IO, Interop, Tuning, Dtype, Shape, Errors
    def _ecosystem_doors():
        arr = R.mt_randn(42, (2, 8), dtype="float32")
        assert arr.shape == (2, 8)
        R.set_run_seed(123)
        u = R.next_uniform((8,))
        assert u.shape == (8,)
        raw_np = np.ones((2, 4), dtype=np.float32)
        t_dl = interop.from_dlpack(raw_np, device=dev)
        _assert_close(t_dl, raw_np, "from_dlpack")
        assert len(interop.host_bytes(t_dl)) == raw_np.nbytes
        assert DT.finfo("float16").bits == 16
        assert DT.FloatLimits is DT.FInfo
        arr_c, _ = io.constant_array(np.array([1.0, 2.0], dtype=np.float32).tobytes(), "float32", (2,), "float32", True)
        assert arr_c.tolist() == [1.0, 2.0]
        assert S.numel((2, 3, 4)) == 24
        assert callable(T.oracles().matmul_oracle)
        assert callable(T.resolve_op("add"))
        assert E.ShapeRefused is not None

    check("random_io_interop_tuning_dtype_shape_errors", _ecosystem_doors)
    return {
        "device": str(dev),
        "passed_groups": passed,
        "failed_groups": failed,
        "count": len(passed),
        "ok": len(failed) == 0,
    }


def run_benchmark(dev: D.Device) -> List[Dict[str, Any]]:
    import torch

    torch_dev = torch.device("cuda" if dev.kind == "cuda" else "mps")

    def sync_torch():
        if dev.kind == "cuda":
            torch.cuda.synchronize()
        elif hasattr(torch, "mps"):
            torch.mps.synchronize()

    def sync_nbx():
        D.synchronize()

    rows: List[Dict[str, Any]] = []

    def add_bench(name: str, nbx_fn: Callable[[], Any], torch_fn: Callable[[], Any]) -> None:
        try:
            nbx_ms = _bench_ms(nbx_fn, sync_nbx)
            th_ms = _bench_ms(torch_fn, sync_torch)
            ratio = round(nbx_ms / th_ms, 3) if th_ms > 0 else None
            rows.append({
                "op": name,
                "nbxtensor_ms": nbx_ms,
                "pytorch_ms": th_ms,
                "ratio_nbx_over_torch": ratio,
                "warm_launches_only": True,
                "certified_only": bool(T.certified().certified_only()),
            })
        except Exception as exc:
            rows.append({"op": name, "error": f"{type(exc).__name__}: {exc}"})

    host_np = np.random.default_rng(0).normal(size=(1024, 1024)).astype(np.float16)
    host_th = torch.from_numpy(host_np)
    nbx_a = nt.tensor(host_np, device=dev)
    th_a = host_th.to(torch_dev)
    nbx_v = nt.zeros((8, 512, 512), dtype=nt.DType.float16, device=dev)
    th_v = torch.zeros((8, 512, 512), dtype=torch.float16, device=torch_dev)
    nbx_parts = [nt.zeros((256, 1024), dtype=nt.DType.float16, device=dev) for _ in range(4)]
    th_parts = [torch.zeros((256, 1024), dtype=torch.float16, device=torch_dev) for _ in range(4)]
    nbx_s = nt.tensor(np.random.default_rng(1).normal(size=(64, 4096)).astype(np.float16), device=dev)
    th_s = torch.randn((64, 4096), dtype=torch.float16, device=torch_dev)
    nbx_w = nt.ones((4096,), dtype=nt.DType.float16, device=dev)
    th_w = torch.ones((4096,), dtype=torch.float16, device=torch_dev)
    nbx_q = nt.tensor(np.random.default_rng(2).normal(size=(2, 8, 256, 64)).astype(np.float16), device=dev)
    th_q = torch.randn((2, 8, 256, 64), dtype=torch.float16, device=torch_dev)

    add_bench("alloc_empty_1024x1024_f16", lambda: nt.empty((1024, 1024), dtype=nt.DType.float16, device=dev), lambda: torch.empty((1024, 1024), dtype=torch.float16, device=torch_dev))
    add_bench("copy_h2d_1024x1024_f16", lambda: nt.tensor(host_np, device=dev), lambda: host_th.to(torch_dev))
    add_bench("copy_d2h_1024x1024_f16", lambda: I.host_values(nbx_a), lambda: th_a.cpu().numpy())
    add_bench("slice_transpose_contig_f16", lambda: nt.transpose(nbx_v, 1, 2).contiguous(), lambda: th_v.transpose(1, 2).contiguous())
    add_bench("cat_4x256x1024_f16", lambda: nt.cat(nbx_parts, dim=0), lambda: torch.cat(th_parts, dim=0))
    add_bench("matmul_1024x1024_f16", lambda: nt.matmul(nbx_a, nbx_a), lambda: torch.matmul(th_a, th_a))
    add_bench("softmax_64x4096_f16", lambda: nn.functional.softmax(nbx_s, dim=-1), lambda: torch.nn.functional.softmax(th_s, dim=-1))
    add_bench("rms_norm_64x4096_f16", lambda: nn.functional.rms_norm(nbx_s, (4096,), weight=nbx_w, eps=1e-5), lambda: th_s * torch.rsqrt(th_s.pow(2).mean(-1, keepdim=True) + 1e-5) * th_w)
    add_bench("sdpa_2x8x256x64_f16", lambda: nn.functional.scaled_dot_product_attention(nbx_q, nbx_q, nbx_q), lambda: torch.nn.functional.scaled_dot_product_attention(th_q, th_q, th_q))
    return rows


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--no-bench", action="store_true")
    parser.add_argument("--json-out", type=str, default="")
    args = parser.parse_args()

    dev = D.Device.default()
    val = run_validation(dev)
    bench = [] if args.no_bench else run_benchmark(dev)
    out = {"validation": val, "benchmark": bench}
    print(json.dumps(out, indent=2))
    if args.json_out:
        Path(args.json_out).write_text(json.dumps(out, indent=2), encoding="utf-8")
    return 0 if val["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
