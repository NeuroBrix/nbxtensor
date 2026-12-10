"""Device-free unit tests for warm-cache precompile skip, pointer spec_of invariance,
_GridLauncher / _is_ours caching, and lazy per-kernel autotune seeding."""
from types import SimpleNamespace

import pytest


def _mock_ptr(addr: int, dtype: str, shape: tuple, stride: tuple, elem_size: int = 2):
    return SimpleNamespace(
        data_ptr=lambda: addr,
        dtype=dtype,
        shape=shape,
        stride=stride,
        element_size=lambda: elem_size,
    )


def test_spec_of_ignores_shape_and_stride_for_pointers():
    from nbxtensor.backend import compile_bound

    kernel = SimpleNamespace(fn=SimpleNamespace(__module__="nbxtensor.test_mod"), __name__="mock_kernel")
    ptr_a = _mock_ptr(0x1000, "float16", (16, 32), (32, 1))
    ptr_b = _mock_ptr(0x2000, "float16", (64, 128), (128, 1))
    ptr_unaligned = _mock_ptr(0x1004, "float16", (16, 32), (32, 1))
    ptr_fp32 = _mock_ptr(0x1000, "float32", (16, 32), (32, 1), elem_size=4)

    blob_a, _ = compile_bound.spec_of(kernel, (ptr_a,), {"M": 16})
    blob_b, _ = compile_bound.spec_of(kernel, (ptr_b,), {"M": 16})
    blob_unaligned, _ = compile_bound.spec_of(kernel, (ptr_unaligned,), {"M": 16})
    blob_fp32, _ = compile_bound.spec_of(kernel, (ptr_fp32,), {"M": 16})

    assert blob_a == blob_b
    assert blob_a != blob_unaligned
    assert blob_a != blob_fp32


def test_prepare_skips_precompile_on_disk_cache_hit(monkeypatch):
    from nbxtensor.backend import compile_bound, launcher

    precompile_calls = []
    compile_calls = []
    monkeypatch.setattr(compile_bound, "precompile", lambda k, a, kw: precompile_calls.append((k, a, kw)))
    monkeypatch.setattr(launcher._triton_floor, "ensure", lambda: None)
    monkeypatch.setattr(launcher, "_COMPUTE_CACHE_KEY", lambda kc, spec, opts: ("ck", tuple(spec)))
    monkeypatch.setattr(launcher._rt, "_cached_device_idx", lambda: 0)
    monkeypatch.setattr(launcher, "_class_tiles", lambda ba, asked: None)

    sig = {"x": "*fp16"}
    compiled = SimpleNamespace(
        metadata=SimpleNamespace(name="k", shared=0, num_warps=4),
        asm={"ptx": b"mock_ptx"},
    )
    drv = SimpleNamespace(
        artifact_kind="ptx",
        load=lambda *a, **kw: "loaded_fn",
        load_options=lambda md: {},
        block_for=lambda md: (128, 1, 1),
        trailing_buffers=lambda md: (),
    )
    monkeypatch.setattr(launcher, "active_driver", lambda: drv)
    monkeypatch.setattr(
        launcher,
        "_compile",
        lambda *a, **kw: (compile_calls.append(kw.get("prebuilt")) or (compiled, sig)),
    )

    kernel = SimpleNamespace(__name__="mock_k")

    # Case 1: disk cache hit -> precompile is skipped, prebuilt tuple passed to _compile
    prebuilt_hit = ("cached_src", sig, {"num_warps": 4})
    kernel_cache = {}
    monkeypatch.setattr(launcher, "_binder", lambda k: (kernel_cache, "key_cache", "backend"))
    monkeypatch.setattr(launcher, "_bind", lambda k, a, kw: ({}, {}, ["spec1"], {}))
    monkeypatch.setattr(launcher, "_is_triton_disk_cache_hit", lambda *a, **kw: (True, prebuilt_hit))

    prep, _ = launcher.prepare(kernel, (), {})
    assert prep.function == "loaded_fn"
    assert precompile_calls == []
    assert compile_calls[-1] == prebuilt_hit

    # Case 2: disk cache miss (prebuilt=None) -> precompile is called
    kernel_cache2 = {}
    monkeypatch.setattr(launcher, "_binder", lambda k: (kernel_cache2, "key_cache", "backend"))
    monkeypatch.setattr(launcher, "_is_triton_disk_cache_hit", lambda *a, **kw: (False, None))

    launcher.prepare(kernel, (), {})
    assert len(precompile_calls) == 1
    assert compile_calls[-1] is None

    # Case 3: disk cache miss with prebuilt tuple -> precompile is called and prebuilt forwarded
    prebuilt_miss = ("miss_src", sig, {"num_warps": 8})
    kernel_cache3 = {}
    monkeypatch.setattr(launcher, "_binder", lambda k: (kernel_cache3, "key_cache", "backend"))
    monkeypatch.setattr(launcher, "_is_triton_disk_cache_hit", lambda *a, **kw: (False, prebuilt_miss))

    launcher.prepare(kernel, (), {})
    assert len(precompile_calls) == 2
    assert compile_calls[-1] == prebuilt_miss


def test_is_triton_disk_cache_hit_real_cache_dir(tmp_path, monkeypatch):
    import hashlib
    import json
    import triton
    from triton.compiler.compiler import get_cache_invalidating_env_vars, get_cache_key
    from triton.runtime.cache import _base32
    from nbxtensor.backend import launcher

    monkeypatch.setenv("TRITON_CACHE_DIR", str(tmp_path))
    monkeypatch.setattr(triton.knobs.cache, "dir", str(tmp_path))
    monkeypatch.setattr(triton.knobs.cache, "manager_class", None)
    monkeypatch.setattr(triton.knobs.compilation, "always_compile", False)
    monkeypatch.setattr(triton.knobs.runtime, "add_stages_inspection_hook", None)

    packed_options = SimpleNamespace(num_warps=4, num_stages=2)
    signature = {"x": "*fp16"}
    kernel = SimpleNamespace(
        _pack_args=lambda b, kw, ba, spec, opts: (packed_options, signature, {}, {}),
    )
    src = SimpleNamespace(
        name="test_disk_cache_kernel",
        parse_options=lambda: {},
        hash=lambda: "src_hash_123",
    )
    parsed_options = SimpleNamespace(hash=lambda: "opts_hash_456")
    backend = SimpleNamespace(
        parse_options=lambda d: parsed_options,
        hash=lambda: "backend_hash_789",
    )
    monkeypatch.setattr(launcher, "_source", lambda k, sig, ce, attrs: src)

    # Miss: empty TRITON_CACHE_DIR -> False, returns prebuilt tuple, and creates no dirs
    disk_hit, prebuilt = launcher._is_triton_disk_cache_hit(kernel, backend, {}, {}, [], {})
    assert disk_hit is False
    assert prebuilt == (src, signature, packed_options.__dict__)
    assert list(tmp_path.iterdir()) == []

    # Populate __grp__<name>.json + <name>.json at _base32(h)
    key = get_cache_key(src, backend, parsed_options, env_vars=get_cache_invalidating_env_vars())
    h = hashlib.sha256(key.encode("utf-8")).hexdigest()
    cache_dir = tmp_path / _base32(h)
    cache_dir.mkdir(parents=True)
    meta_name = f"{src.name}.json"
    meta_path = cache_dir / meta_name
    meta_path.write_text("{}")
    (cache_dir / f"__grp__{meta_name}").write_text(
        json.dumps({"child_paths": {meta_name: str(meta_path)}})
    )

    # Hit: returns True and the exact prebuilt tuple
    disk_hit, prebuilt = launcher._is_triton_disk_cache_hit(kernel, backend, {}, {}, [], {})
    assert disk_hit is True
    assert prebuilt == (src, signature, packed_options.__dict__)

    # always_compile=True -> (False, None)
    monkeypatch.setattr(triton.knobs.compilation, "always_compile", True)
    disk_hit, prebuilt = launcher._is_triton_disk_cache_hit(kernel, backend, {}, {}, [], {})
    assert disk_hit is False
    assert prebuilt is None


def test_grid_launcher_and_is_ours_caching(monkeypatch):
    from nbxtensor.backend import launcher

    launched = []
    monkeypatch.setattr(launcher, "launch", lambda jf, grid, *a, **kw: launched.append((jf, grid, a, kw)) or "ok")

    jf = SimpleNamespace(fn=SimpleNamespace(__module__="nbxtensor.ops.mm"), __name__="mm_kernel")
    gl = launcher._GridLauncher(jf, (4, 1, 1))
    assert gl(1, 2, flag=True) == "ok"
    assert launched == [(jf, (4, 1, 1), (1, 2), {"flag": True})]

    # _is_ours caches on the jit_fn / internal cache
    assert launcher._is_ours(jf) is True
    # Mutate module after first call: cached result remains True
    jf.fn.__module__ = "foreign.lib"
    assert launcher._is_ours(jf) is True

    foreign = SimpleNamespace(fn=SimpleNamespace(__module__="torch._native.ops"), __name__="bmm")
    assert launcher._is_ours(foreign) is False


def test_lazy_seed_does_not_call_eager_seed(monkeypatch):
    from nbxtensor._impl.ops import _configs as C
    from nbxtensor.ops import autotune_cache as A
    from nbxtensor.ops import autotune_certified as Cert

    monkeypatch.setattr(A, "seed", lambda: (_ for _ in ()).throw(AssertionError("eager seed() must not be called")))
    monkeypatch.setattr(A, "_SEEDED_TUNERS", set())

    cfg = SimpleNamespace(kwargs={"BLOCK": 64}, num_warps=4, num_stages=2)
    stored = {
        "test.lazy::(128, 'fp16')": {"kwargs": {"BLOCK": 64}, "num_warps": 4, "num_stages": 2},
        "test.other::(128, 'fp16')": {"kwargs": {"BLOCK": 64}, "num_warps": 4, "num_stages": 2},
    }
    monkeypatch.setattr(A, "_stored", lambda: stored)
    monkeypatch.setattr(A, "config_from_dict", lambda d: ("cfg", d["kwargs"]["BLOCK"]))
    monkeypatch.setattr(A, "qual_of", lambda at: getattr(at, "__kernel_name__", None))

    noted = []
    overridden = []
    monkeypatch.setattr(Cert, "note_local", lambda n: noted.append(n))
    monkeypatch.setattr(Cert, "override_seeded", lambda tuners=None: overridden.append(tuners) or 0)

    tuned = SimpleNamespace(configs=[cfg], cache={}, __kernel_name__="test.lazy")
    C._seed(tuned)

    assert tuned._nbx_seeded is True
    assert tuned.cache == {(128, "fp16"): ("cfg", 64)}
    assert noted == [1]
    assert overridden == [[("test.lazy", tuned)]]

    # Second call hits _nbx_seeded fast-path: no extra note_local / override_seeded
    C._seed(tuned)
    assert noted == [1]
    assert overridden == [[("test.lazy", tuned)]]

    # A tuner with no matching entries does not trigger override_seeded
    empty_tuned = SimpleNamespace(configs=[cfg], cache={}, __kernel_name__="test.missing")
    C._seed(empty_tuned)
    assert empty_tuned._nbx_seeded is True
    assert empty_tuned.cache == {}
    assert overridden == [[("test.lazy", tuned)]]


def test_disk_cache_probe_warns_once_on_import_or_attr_error_and_propagates_others(monkeypatch, caplog):
    import logging
    from nbxtensor.backend import launcher

    monkeypatch.setattr(launcher, "_DISK_CACHE_PROBE_WARNED", set())

    # AttributeError on kernel._pack_args -> warns once per kernel name and returns (False, None)
    bad_kernel = SimpleNamespace(__name__="probe_attr_err")
    backend = SimpleNamespace()
    with caplog.at_level(logging.WARNING, logger=launcher._log.name):
        assert launcher._is_triton_disk_cache_hit(bad_kernel, backend, {}, {}, [], {}) == (False, None)
        assert launcher._is_triton_disk_cache_hit(bad_kernel, backend, {}, {}, [], {}) == (False, None)
    warnings = [r for r in caplog.records if "probe_attr_err" in r.getMessage()]
    assert len(warnings) == 1

    # ImportError inside probe -> warns once and returns (False, None)
    import builtins
    real_import = builtins.__import__

    def _fail_triton_import(name, *args, **kwargs):
        if name == "triton" or name.startswith("triton."):
            raise ImportError("no triton")
        return real_import(name, *args, **kwargs)

    caplog.clear()
    monkeypatch.setattr(builtins, "__import__", _fail_triton_import)
    imp_kernel = SimpleNamespace(__name__="probe_import_err")
    with caplog.at_level(logging.WARNING, logger=launcher._log.name):
        assert launcher._is_triton_disk_cache_hit(imp_kernel, backend, {}, {}, [], {}) == (False, None)
        assert launcher._is_triton_disk_cache_hit(imp_kernel, backend, {}, {}, [], {}) == (False, None)
    imp_warnings = [r for r in caplog.records if "probe_import_err" in r.getMessage()]
    assert len(imp_warnings) == 1
    monkeypatch.undo()

    # Other exceptions (e.g. ValueError) must propagate
    monkeypatch.setattr(launcher, "_source", lambda *a, **kw: (_ for _ in ()).throw(ValueError("bad source")))
    val_kernel = SimpleNamespace(
        __name__="probe_value_err",
        _pack_args=lambda *a, **kw: (SimpleNamespace(__dict__={}), {}, {}, {}),
    )
    with pytest.raises(ValueError, match="bad source"):
        launcher._is_triton_disk_cache_hit(val_kernel, backend, {}, {}, [], {})
