"""Honest benchmark (certified vs swept, replay cache status) and cProfile host-overhead profiler for #2020."""
from __future__ import annotations

import argparse
import cProfile
import io
import json
import pstats
import statistics
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Tuple

import numpy as np

import nbxtensor as nt
from nbxtensor import device as D, nn
from nbxtensor.ops import autotune_cache as AC, autotune_certified as CERT, launch_observer as LO


class _LaunchRecorder:
    """Passive launch observer: records every autotuned (kernel_name, key, cache_hit_before) during a call."""

    def __init__(self) -> None:
        self.events: List[Dict[str, Any]] = []

    @staticmethod
    def active() -> bool:
        return False

    def record(self, tuned, key) -> None:
        cache = getattr(tuned, "cache", None)
        fn = getattr(tuned, "fn", None)
        kname = getattr(fn, "__qualname__", None) or getattr(tuned, "__name__", str(tuned))
        self.events.append({
            "kernel": kname,
            "key": repr(key),
            "cache_size": len(cache) if isinstance(cache, dict) else None,
            "in_cache": (key in cache) if isinstance(cache, dict) else None,
        })

    @staticmethod
    def shadow_run(*args, **kwargs):
        raise RuntimeError("passive observer")


def _bench_ms(fn: Callable[[], Any], sync_fn: Callable[[], None], warmup: int = 10, rep: int = 200, repeats: int = 3) -> Tuple[float, float]:
    for _ in range(warmup):
        fn()
    sync_fn()
    meds: List[float] = []
    for _ in range(repeats):
        samples: List[float] = []
        for _ in range(rep):
            t0 = time.perf_counter()
            fn()
            sync_fn()
            samples.append((time.perf_counter() - t0) * 1000.0)
        meds.append(round(statistics.median(samples), 4))
    return round(statistics.median(meds), 4), round(max(meds) - min(meds), 4)


def _profile_op(name: str, fn: Callable[[], Any], sync_fn: Callable[[], None], n: int = 100) -> List[Dict[str, Any]]:
    for _ in range(5):
        fn()
    sync_fn()
    pr = cProfile.Profile()
    pr.enable()
    for _ in range(n):
        fn()
    sync_fn()
    pr.disable()
    s = io.StringIO()
    ps = pstats.Stats(pr, stream=s).sort_stats("cumtime")
    rows: List[Dict[str, Any]] = []
    for func, (cc, nc, tt, ct, _callers) in sorted(ps.stats.items(), key=lambda kv: kv[1][3], reverse=True)[:15]:
        filename, lineno, funcname = func
        short_file = filename.split("nbxtensor/")[-1] if "nbxtensor/" in filename else Path(filename).name
        rows.append({
            "func": f"{short_file}:{lineno}:{funcname}",
            "ncalls": nc,
            "tottime_ms_per_call": round((tt / n) * 1000.0, 4),
            "cumtime_ms_per_call": round((ct / n) * 1000.0, 4),
        })
    return rows


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--json-out", type=str, default="")
    parser.add_argument("--no-torch", action="store_true")
    parser.add_argument("--certified-dir", type=str, default="")
    parser.add_argument("--certified-only", action="store_true")
    args = parser.parse_args()

    import os
    from nbxtensor import tuning as T
    if args.certified_dir:
        T.autotune_settings().set_store(Path(args.certified_dir))
    if args.certified_only:
        os.environ["NBX_AUTOTUNE_CERTIFIED_ONLY"] = "1"

    dev = D.Device.default()
    D.select(dev.index)

    # Replay cache and certificate environment info
    replay_path = AC._artifact_path()
    replay_exists = bool(replay_path and Path(replay_path).exists())
    stored_count = len(AC._stored()) if replay_exists else 0
    active_prof = CERT.active_profile()

    torch = None
    torch_dev = None
    if not args.no_torch:
        import torch as _torch
        torch = _torch
        torch_dev = torch.device("cuda" if dev.kind == "cuda" else "mps")

    def sync_nbx() -> None:
        D.synchronize()

    def sync_torch() -> None:
        if torch is None:
            return
        if dev.kind == "cuda":
            torch.cuda.synchronize()
        elif hasattr(torch, "mps"):
            torch.mps.synchronize()

    host_np = np.random.default_rng(0).normal(size=(1024, 1024)).astype(np.float16)
    nbx_a = nt.tensor(host_np, device=dev)
    nbx_v = nt.zeros((4, 512, 512) if args.certified_only else (8, 512, 512),
                     dtype=nt.DType.float32 if args.certified_only else nt.DType.float16, device=dev)
    nbx_parts = [nt.zeros((256, 1024), dtype=nt.DType.float16, device=dev) for _ in range(4)]
    if args.certified_only:
        nbx_mm_a = nt.tensor(np.random.default_rng(3).normal(size=(1024, 2048)).astype(np.float16), device=dev)
        nbx_mm_b = nt.tensor(np.random.default_rng(4).normal(size=(2048, 1024)).astype(np.float16), device=dev)
        nbx_s = nt.tensor(np.random.default_rng(1).normal(size=(1024, 64)).astype(np.float16), device=dev)
        nbx_r = nt.tensor(np.random.default_rng(5).normal(size=(1024, 4096)).astype(np.float32), device=dev)
        nbx_w = nt.ones((4096,), dtype=nt.DType.float32, device=dev)
        nbx_q = nt.tensor(np.random.default_rng(2).normal(size=(1, 8, 3840, 128)).astype(np.float16), device=dev)
    else:
        nbx_mm_a = nbx_a
        nbx_mm_b = nbx_a
        nbx_s = nt.tensor(np.random.default_rng(1).normal(size=(64, 4096)).astype(np.float16), device=dev)
        nbx_r = nbx_s
        nbx_w = nt.ones((4096,), dtype=nt.DType.float16, device=dev)
        nbx_q = nt.tensor(np.random.default_rng(2).normal(size=(2, 8, 256, 64)).astype(np.float16), device=dev)

    if torch is not None:
        host_th = torch.from_numpy(host_np)
        th_a = host_th.to(torch_dev)
        th_v = torch.zeros((4, 512, 512) if args.certified_only else (8, 512, 512),
                           dtype=torch.float32 if args.certified_only else torch.float16, device=torch_dev)
        th_parts = [torch.zeros((256, 1024), dtype=torch.float16, device=torch_dev) for _ in range(4)]
        if args.certified_only:
            th_mm_a = torch.randn((1024, 2048), dtype=torch.float16, device=torch_dev)
            th_mm_b = torch.randn((2048, 1024), dtype=torch.float16, device=torch_dev)
            th_s = torch.randn((1024, 64), dtype=torch.float16, device=torch_dev)
            th_r = torch.randn((1024, 4096), dtype=torch.float32, device=torch_dev)
            th_w = torch.ones((4096,), dtype=torch.float32, device=torch_dev)
            th_q = torch.randn((1, 8, 3840, 128), dtype=torch.float16, device=torch_dev)
        else:
            th_mm_a = th_a
            th_mm_b = th_a
            th_s = torch.randn((64, 4096), dtype=torch.float16, device=torch_dev)
            th_r = th_s
            th_w = torch.ones((4096,), dtype=torch.float16, device=torch_dev)
            th_q = torch.randn((2, 8, 256, 64), dtype=torch.float16, device=torch_dev)
    else:
        host_th = th_a = th_v = th_parts = th_mm_a = th_mm_b = th_s = th_r = th_w = th_q = None

    ops: List[Tuple[str, Callable[[], Any], Callable[[], Any] | None]] = [
        ("alloc_empty_1024x1024_f16",
         lambda: nt.empty((1024, 1024), dtype=nt.DType.float16, device=dev),
         (lambda: torch.empty((1024, 1024), dtype=torch.float16, device=torch_dev)) if torch else None),
        ("copy_h2d_1024x1024_f16",
         lambda: nt.tensor(host_np, device=dev),
         (lambda: host_th.to(torch_dev)) if torch else None),
        ("copy_d2h_1024x1024_f16",
         lambda: nbx_a.numpy(),
         (lambda: th_a.cpu().numpy()) if torch else None),
        ("slice_transpose_contig_f16",
         lambda: nt.transpose(nbx_v, 1, 2).contiguous(),
         (lambda: th_v.transpose(1, 2).contiguous()) if torch else None),
        ("cat_4x256x1024_f16",
         lambda: nt.cat(nbx_parts, dim=0),
         (lambda: torch.cat(th_parts, dim=0)) if torch else None),
        ("matmul_certified" if args.certified_only else "matmul_1024x1024_f16",
         lambda: nt.matmul(nbx_mm_a, nbx_mm_b),
         (lambda: torch.matmul(th_mm_a, th_mm_b)) if torch else None),
        ("softmax_certified" if args.certified_only else "softmax_64x4096_f16",
         lambda: nn.functional.softmax(nbx_s, dim=-1),
         (lambda: torch.nn.functional.softmax(th_s, dim=-1)) if torch else None),
        ("rms_norm_certified" if args.certified_only else "rms_norm_64x4096_f16",
         lambda: nn.functional.rms_norm(nbx_r, (4096,), weight=nbx_w, eps=1e-5),
         (lambda: th_r * torch.rsqrt(th_r.pow(2).mean(-1, keepdim=True) + 1e-5) * th_w) if torch else None),
        ("sdpa_certified" if args.certified_only else "sdpa_2x8x256x64_f16",
         lambda: nn.functional.scaled_dot_product_attention(nbx_q, nbx_q, nbx_q),
         (lambda: torch.nn.functional.scaled_dot_product_attention(th_q, th_q, th_q)) if torch else None),
    ]

    bench_rows: List[Dict[str, Any]] = []
    from triton.runtime.autotuner import Autotuner as _Autotuner
    from nbxtensor.memory.allocator import DeviceAllocator as _DA
    _orig_at_run = _Autotuner.run
    _orig_drv_malloc = _DA._driver_malloc
    _orig_drv_free = _DA._driver_free
    _at_calls = [0]
    _drv_calls = [0, 0]

    def _counted_at_run(self, *a, **kw):
        _at_calls[0] += 1
        return _orig_at_run(self, *a, **kw)

    def _counted_drv_malloc(*a, **kw):
        _drv_calls[0] += 1
        return _orig_drv_malloc(*a, **kw)

    def _counted_drv_free(*a, **kw):
        _drv_calls[1] += 1
        return _orig_drv_free(*a, **kw)

    _Autotuner.run = _counted_at_run
    _DA._driver_malloc = staticmethod(_counted_drv_malloc)
    _DA._driver_free = staticmethod(_counted_drv_free)
    try:
        for name, nbx_fn, th_fn in ops:
            obs = _LaunchRecorder()
            LO.set_launch_observer(obs)
            try:
                # First call to observe cold/warmup launch cache state
                _at_calls[0] = 0
                nbx_fn()
                sync_nbx()
                at_warmup_calls = _at_calls[0]
                warmup_events = list(obs.events)
                obs.events.clear()
                _at_calls[0] = 0
                _drv_calls[0] = 0
                _drv_calls[1] = 0
                nbx_ms, nbx_spread = _bench_ms(nbx_fn, sync_nbx, warmup=10, rep=200, repeats=3)
                at_timed_calls = _at_calls[0]
                drv_malloc_timed = _drv_calls[0]
                drv_free_timed = _drv_calls[1]
                timed_events = list(obs.events)
            finally:
                LO.set_launch_observer(None)

            if th_fn is not None:
                th_ms, th_spread = _bench_ms(th_fn, sync_torch, warmup=10, rep=200, repeats=3)
            else:
                th_ms, th_spread = None, None
            ratio = round(nbx_ms / th_ms, 3) if (th_ms and th_ms > 0) else None
            kernels = sorted({e["kernel"] for e in (warmup_events + timed_events)})
            swept_in_warmup = any(e["in_cache"] is False for e in warmup_events)
            swept_in_timed = any(e["in_cache"] is False for e in timed_events)
            bench_rows.append({
                "op": name,
                "nbxtensor_ms": nbx_ms,
                "nbx_spread_ms": nbx_spread,
                "pytorch_ms": th_ms,
                "th_spread_ms": th_spread,
                "ratio_nbx_over_torch": ratio,
                "kernels": kernels,
                "swept_or_miss_warmup": swept_in_warmup,
                "swept_or_miss_timed": swept_in_timed,
                "autotuner_run_calls_warmup": at_warmup_calls,
                "autotuner_run_calls_timed": at_timed_calls,
                "driver_malloc_calls_timed": drv_malloc_timed,
                "driver_free_calls_timed": drv_free_timed,
                "certified_only": bool(CERT.certified_only()),
            })
    finally:
        _Autotuner.run = _orig_at_run
        _DA._driver_malloc = staticmethod(_orig_drv_malloc)
        _DA._driver_free = staticmethod(_orig_drv_free)

    profiles: Dict[str, List[Dict[str, Any]]] = {}
    for pname, pfn in [
        ("alloc_empty", lambda: nt.empty((1024, 1024), dtype=nt.DType.float16, device=dev)),
        ("copy_d2h", lambda: nbx_a.numpy()),
        ("cat", lambda: nt.cat(nbx_parts, dim=0)),
        ("matmul", lambda: nt.matmul(nbx_mm_a, nbx_mm_b)),
        ("softmax", lambda: nn.functional.softmax(nbx_s, dim=-1)),
    ]:
        profiles[pname] = _profile_op(pname, pfn, sync_nbx, n=100)

    out = {
        "device": str(dev),
        "active_profile": active_prof,
        "certified_dir": str(T.autotune_settings().directory()),
        "certified_only": bool(CERT.certified_only()),
        "bits_epoch": CERT.BITS_EPOCH,
        "replay_cache_path": replay_path,
        "replay_cache_exists": replay_exists,
        "replay_cache_entries": stored_count,
        "warmup": 10,
        "rep": 200,
        "repeats": 3,
        "benchmark": bench_rows,
        "cprofile_top15": profiles,
    }
    print(json.dumps(out, indent=2))
    if args.json_out:
        Path(args.json_out).write_text(json.dumps(out, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
