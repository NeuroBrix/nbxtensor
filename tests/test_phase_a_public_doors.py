"""Unit tests for public tuning, gated_delta_rule, allocator drop, and random doors."""
from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest

from nbxtensor import device, nn, tuning
from nbxtensor.dtype.nbx_dtype import DType


def test_tuning_autotuner_and_profile_doors(tmp_path):
    tuners = tuning.autotuners()
    assert isinstance(tuners, dict)
    with pytest.raises(KeyError):
        tuning.autotuner("__nonexistent_kernel__")

    if tuners:
        k, t = next(iter(tuners.items()))
        assert tuning.autotuner(k) is t

    prof_file = tmp_path / "nvidia" / "test_prof.yml"
    prof_file.parent.mkdir(parents=True)
    prof_file.write_text("autotune:\n  loss_tolerance: 0.02\n", encoding="utf-8")

    before = tuning.hardware_file()
    with tuning.bind_hardware_file(prof_file, exact=True) as bound:
        assert bound["autotune"]["loss_tolerance"] == 0.02
        assert bound["_vendor"] == "nvidia"
        assert bound["_profile"] == "test_prof"
        assert bound["_exact"] is True
        assert tuning.hardware_file()["autotune"]["loss_tolerance"] == 0.02
    assert tuning.hardware_file() == before


def test_tuning_sdpa_math_budget_door():
    budget = tuning.sdpa_math_budget(0)
    assert isinstance(budget, tuning.SdpaMathBudget)
    assert budget.scores_budget_bytes >= 0
    assert budget.min_chunk_rows >= 0
    assert budget.max_chunks >= 0


def test_certified_and_autotune_cache_doors(tmp_path, monkeypatch):
    cert = tuning.certified()
    assert cert.variant_slot(16) == "16g"
    assert cert.entries("nvidia", "__missing_profile__", "mm", "float16") is None

    cache = tuning.autotune_cache()
    monkeypatch.setenv("NEUROBRIX_REPLAY_CACHE", str(tmp_path))
    cache.set_replay_cache_dir(tmp_path)
    try:
        p = cache.artifact_path()
        assert p is None or isinstance(p, Path)
    finally:
        cache.set_replay_cache_dir(None)


def test_nn_functional_gated_delta_rule_doors_and_device_install_help():
    assert "gated_delta_rule_scan" in nn.functional.__all__
    assert "gated_delta_rule_shapes" in nn.functional.__all__
    assert "gated_delta_rule_dtypes" in nn.functional.__all__
    assert callable(nn.functional.gated_delta_rule_scan)
    assert callable(nn.functional.gated_delta_rule_shapes)
    assert callable(nn.functional.gated_delta_rule_dtypes)

    q = SimpleNamespace(shape=(1, 4, 2, 16), nbx_dtype=DType.float16)
    k = SimpleNamespace(shape=(1, 4, 2, 16), nbx_dtype=DType.float16)
    v = SimpleNamespace(shape=(1, 4, 2, 16), nbx_dtype=DType.float16)
    g = SimpleNamespace(shape=(1, 4, 2), nbx_dtype=DType.float32)
    beta = SimpleNamespace(shape=(1, 4, 2), nbx_dtype=DType.float16)
    assert nn.functional.gated_delta_rule_shapes(q, k, v, g, beta) == (1, 4, 2, 2, 16, 16)
    assert nn.functional.gated_delta_rule_dtypes(
        q.nbx_dtype, k.nbx_dtype, v.nbx_dtype, g.nbx_dtype, beta.nbx_dtype, None, DType.float32
    ) == DType.float32

    assert "install_help" in device.__all__
    assert callable(device.install_help)
    assert device.install_help().__doc__


def test_unpinned_cpu_tensor_drop_never_calls_device_free(monkeypatch):
    """Dropping an unpinned host tensor frees nothing through the device or pinned doors. Only frees of ITS address
    are this cell's: the collection below may also drop an earlier test's device tensors, whose frees are theirs."""
    import gc
    from nbxtensor import DType, Tensor
    from nbxtensor.memory.allocator import DeviceAllocator

    gc.collect()                 # the earlier tests' dead device tensors are freed now, not counted as this one's
    device_frees = []
    pinned_frees = []
    monkeypatch.setattr(DeviceAllocator, "free_device",
                        staticmethod(lambda *a, **kw: device_frees.append(a[0] if a else kw.get("ptr"))))
    monkeypatch.setattr(DeviceAllocator, "free_host_pinned",
                        staticmethod(lambda *a, **kw: pinned_frees.append(a[0] if a else kw.get("ptr"))))

    t = Tensor.empty_host((4, 4), DType.float32, pinned=False)
    assert t._owns_data is True
    assert t._device == "cpu"
    assert t._pinned is False
    ptr = t.data_ptr()
    del t
    gc.collect()

    assert ptr not in device_frees
    assert ptr not in pinned_frees


def test_random_mt_randn_remains_callable_after_generator_and_rng_stream():
    import nbxtensor.random as R

    _ = R.Generator(42)
    R.set_run_seed(7)
    try:
        assert callable(R.mt_randn)
        out = R.mt_randn(42, (2, 4))
    finally:
        R.set_run_seed(None)  # the seed is the whole process's: a later draw must not find it
    assert out.shape == (2, 4)


def test_bind_hardware_file_clears_ladder_cache_and_avoids_id_aliasing():
    from nbxtensor import tuning
    from nbxtensor.ops import autotune_bucket

    p1 = {"architecture": "test1", "autotune": {"buckets": {"M": [[64, 1], [128, 1]]}}}
    p2 = {"architecture": "test2", "autotune": {"buckets": {"M": [[256, 1], [512, 1]]}}}
    with tuning.bind_hardware_file(p1):
        l1 = autotune_bucket.ladder_for("M")
        assert l1[0] == (64, 1)
    with tuning.bind_hardware_file(p2):
        l2 = autotune_bucket.ladder_for("M")
        assert l2[0] == (256, 1)


def test_sdpa_math_budget_uses_current_device(monkeypatch):
    from nbxtensor import device, tuning
    from nbxtensor._impl.ops import attention_wrappers

    seen = []
    monkeypatch.setattr(device, "current", lambda: 3)
    monkeypatch.setattr(attention_wrappers, "_sdpa_math_scores_budget_bytes_for", lambda idx: (seen.append(idx) or 1024))
    monkeypatch.setattr(attention_wrappers, "_sdpa_math_min_chunk_rows", lambda: 16)
    monkeypatch.setattr(attention_wrappers, "_sdpa_math_max_chunks", lambda: 8)

    b = tuning.sdpa_math_budget(None)
    assert seen == [3]
    assert b == tuning.SdpaMathBudget(1024, 16, 8)
