"""Unit tests for Phase A public API doors (`tools_library_gaps.tsv` + `mt_randn` callable module)."""
from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest

import nbxtensor
from nbxtensor import device, nn, tuning
from nbxtensor.dtype.nbx_dtype import DType


def test_mt_randn_remains_callable_after_submodule_import():
    """Importing `nbxtensor.random.mt_randn` must never shadow `nbxtensor.random.mt_randn(...)`."""
    import nbxtensor.random.mt_randn  # noqa: F401
    arr = nbxtensor.random.mt_randn(7, (2, 3), dtype="float32")
    assert arr.shape == (2, 3)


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
    import gc
    from nbxtensor import DType, Tensor
    from nbxtensor.memory.allocator import DeviceAllocator

    device_frees = []
    pinned_frees = []
    monkeypatch.setattr(DeviceAllocator, "free_device", staticmethod(lambda *a, **kw: device_frees.append((a, kw))))
    monkeypatch.setattr(DeviceAllocator, "free_host_pinned", staticmethod(lambda *a, **kw: pinned_frees.append((a, kw))))

    t = Tensor.empty_host((4, 4), DType.float32, pinned=False)
    assert t._owns_data is True
    assert t._device == "cpu"
    assert t._pinned is False
    del t
    gc.collect()

    assert device_frees == []
    assert pinned_frees == []
