"""Device-free unit tests for the persistent warm-cache binary fast-load index in launcher.py."""
import json
from types import SimpleNamespace

import pytest


def _setup_fake_env(tmp_path, monkeypatch, artifact_kind="cubin", artifact_bytes=b"FAKE_CUBIN"):
    import triton
    from triton.backends.compiler import GPUTarget
    from nbxtensor.backend import compile_bound, launcher

    monkeypatch.setenv("TRITON_CACHE_DIR", str(tmp_path))
    monkeypatch.delenv("NBX_WARM_CACHE_INDEX", raising=False)
    monkeypatch.setattr(triton.knobs.cache, "dir", str(tmp_path))
    monkeypatch.setattr(triton.knobs.cache, "manager_class", None)
    monkeypatch.setattr(triton.knobs.compilation, "always_compile", False)
    monkeypatch.setattr(triton.knobs.runtime, "add_stages_inspection_hook", None)

    monkeypatch.setattr(launcher, "_WARM_INDEX_BY_ROOT", {})
    monkeypatch.setattr(launcher, "_NBXTENSOR_FP", None)
    monkeypatch.setattr(launcher, "_TARGET", GPUTarget("cuda", 70, 32))
    monkeypatch.setattr(launcher._triton_floor, "ensure", lambda: None)
    monkeypatch.setattr(launcher, "_COMPUTE_CACHE_KEY", lambda kc, spec, opts: "ck_1")
    monkeypatch.setattr(launcher._rt, "_cached_device_idx", lambda: 0)
    monkeypatch.setattr(launcher, "_class_tiles", lambda ba, asked: None)
    monkeypatch.setattr(compile_bound, "precompile", lambda *a, **kw: None)

    load_calls = []
    drv = SimpleNamespace(
        artifact_kind=artifact_kind,
        load=lambda binary, name, shared, **kw: (load_calls.append((bytes(binary), name, shared, kw)) or ("fn", name)),
        load_options=lambda md: {"opt": getattr(md, "build_flags", "")} if hasattr(md, "build_flags") else {},
        block_for=lambda md: (32 * int(md.num_warps), 1, 1),
        trailing_buffers=lambda md: ("trail",),
        target=lambda: GPUTarget("cuda", 70, 32),
    )
    monkeypatch.setattr(launcher, "active_driver", lambda: drv)

    h_hex = "a" * 64
    from triton.runtime.cache import _base32
    h_dir = _base32(h_hex)
    cdir = tmp_path / h_dir
    cdir.mkdir(parents=True)
    md_dict = {
        "name": "mock_kernel",
        "shared": 128,
        "num_warps": 4,
        "num_ctas": 1,
        "global_scratch_size": 0,
        "profile_scratch_size": 0,
    }
    (cdir / "mock_kernel.json").write_text(json.dumps(md_dict), encoding="utf-8")
    (cdir / f"mock_kernel.{artifact_kind}").write_bytes(artifact_bytes)

    sig = {"x": "*fp16", "n": "i32", "BLOCK": "constexpr"}
    compiled = SimpleNamespace(
        hash=h_hex,
        name="mock_kernel",
        metadata=SimpleNamespace(**md_dict),
        asm={artifact_kind: artifact_bytes},
    )

    def fake_fn():
        pass

    kernel = SimpleNamespace(
        __module__="tests.mock",
        __qualname__="mock_kernel",
        __name__="mock_kernel",
        fn=fake_fn,
    )
    return launcher, drv, kernel, compiled, sig, cdir, load_calls


def test_warm_index_records_and_bypasses_compile_on_hit(tmp_path, monkeypatch):
    launcher, drv, kernel, compiled, sig, cdir, load_calls = _setup_fake_env(tmp_path, monkeypatch)

    compile_calls = []
    probe_calls = []
    monkeypatch.setattr(launcher, "_is_triton_disk_cache_hit", lambda *a, **kw: (probe_calls.append(1) or (True, ("src", sig, {}))))
    monkeypatch.setattr(launcher, "_compile", lambda *a, **kw: (compile_calls.append(1) or (compiled, sig)))

    kernel_cache_1 = {}
    monkeypatch.setattr(launcher, "_binder", lambda k: (kernel_cache_1, "kc", "backend"))
    monkeypatch.setattr(launcher, "_bind", lambda k, a, kw: ({}, {}, ["spec1"], {}))

    prep1, _ = launcher.prepare(kernel, (), {})
    assert len(probe_calls) == 1
    assert len(compile_calls) == 1
    assert prep1.function == ("fn", "mock_kernel")
    assert prep1.signature == sig
    assert prep1.shared == 128
    assert prep1.num_warps == 4
    assert prep1.block == (128, 1, 1)
    assert prep1.trailing == ("trail",)

    launcher._flush_warm_index()
    assert (tmp_path / launcher._WARM_INDEX_FILENAME).exists()

    # Simulate a fresh process: clear in-memory index & kernel_cache, and forbid _is_triton_disk_cache_hit / _compile
    launcher._WARM_INDEX_BY_ROOT.clear()
    kernel_cache_2 = {}
    monkeypatch.setattr(launcher, "_binder", lambda k: (kernel_cache_2, "kc", "backend"))
    monkeypatch.setattr(launcher, "_is_triton_disk_cache_hit", lambda *a, **kw: pytest.fail("should bypass disk probe"))
    monkeypatch.setattr(launcher, "_compile", lambda *a, **kw: pytest.fail("should bypass _compile"))

    prep2, _ = launcher.prepare(kernel, (), {})
    assert prep2.function == prep1.function
    assert prep2.signature == prep1.signature
    assert prep2.shared == prep1.shared
    assert prep2.num_warps == prep1.num_warps
    assert prep2.block == prep1.block
    assert prep2.name == prep1.name
    assert prep2.trailing == prep1.trailing
    assert load_calls[-1][0] == b"FAKE_CUBIN"


def test_warm_index_falls_back_cleanly_on_missing_or_corrupt_files(tmp_path, monkeypatch):
    launcher, drv, kernel, compiled, sig, cdir, _ = _setup_fake_env(tmp_path, monkeypatch)

    monkeypatch.setattr(launcher, "_is_triton_disk_cache_hit", lambda *a, **kw: (True, ("src", sig, {})))
    compile_calls = []
    monkeypatch.setattr(launcher, "_compile", lambda *a, **kw: (compile_calls.append(1) or (compiled, sig)))

    kernel_cache = {}
    monkeypatch.setattr(launcher, "_binder", lambda k: (kernel_cache, "kc", "backend"))
    monkeypatch.setattr(launcher, "_bind", lambda k, a, kw: ({}, {}, ["spec1"], {}))

    launcher.prepare(kernel, (), {})
    launcher._flush_warm_index()

    # Delete the artifact file -> must fall back cleanly to _compile without raising
    (cdir / "mock_kernel.cubin").unlink()
    launcher._WARM_INDEX_BY_ROOT.clear()
    kernel_cache.clear()
    prep, _ = launcher.prepare(kernel, (), {})
    assert len(compile_calls) == 2
    assert prep.name == "mock_kernel"

    # Corrupt the index JSON itself -> must fall back cleanly
    (tmp_path / launcher._WARM_INDEX_FILENAME).write_text("{corrupt json", encoding="utf-8")
    launcher._WARM_INDEX_BY_ROOT.clear()
    kernel_cache.clear()
    prep2, _ = launcher.prepare(kernel, (), {})
    assert len(compile_calls) == 3
    assert prep2.name == "mock_kernel"


def test_warm_index_invalidates_on_env_target_or_disable_flag(tmp_path, monkeypatch):
    from triton.backends.compiler import GPUTarget

    launcher, drv, kernel, compiled, sig, cdir, _ = _setup_fake_env(tmp_path, monkeypatch)
    compile_calls = []
    monkeypatch.setattr(launcher, "_is_triton_disk_cache_hit", lambda *a, **kw: (True, ("src", sig, {})))
    monkeypatch.setattr(launcher, "_compile", lambda *a, **kw: (compile_calls.append(1) or (compiled, sig)))

    kernel_cache = {}
    monkeypatch.setattr(launcher, "_binder", lambda k: (kernel_cache, "kc", "backend"))
    monkeypatch.setattr(launcher, "_bind", lambda k, a, kw: ({}, {}, ["spec1"], {}))

    launcher.prepare(kernel, (), {})
    launcher._flush_warm_index()
    assert len(compile_calls) == 1

    # Change target -> miss -> recompiles
    monkeypatch.setattr(launcher, "_TARGET", GPUTarget("cuda", 80, 32))
    kernel_cache.clear()
    launcher.prepare(kernel, (), {})
    assert len(compile_calls) == 2

    # Restore target, change invalidating env var -> miss -> recompiles
    monkeypatch.setattr(launcher, "_TARGET", GPUTarget("cuda", 70, 32))
    monkeypatch.setattr("triton.compiler.compiler.get_cache_invalidating_env_vars", lambda: {"TRITON_TEST_VAR": "1"})
    kernel_cache.clear()
    launcher.prepare(kernel, (), {})
    assert len(compile_calls) == 3

    # Disable via NBX_WARM_CACHE_INDEX=0 -> bypasses fast-load even on matching key
    monkeypatch.setattr("triton.compiler.compiler.get_cache_invalidating_env_vars", lambda: {})
    monkeypatch.setenv("NBX_WARM_CACHE_INDEX", "0")
    kernel_cache.clear()
    launcher.prepare(kernel, (), {})
    assert len(compile_calls) == 4
