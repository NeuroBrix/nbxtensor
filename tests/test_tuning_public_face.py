"""Cardless tests for nbxtensor.tuning and nbxtensor.io.read_seconds public contracts."""
from __future__ import annotations

import importlib
import inspect
from types import SimpleNamespace

import pytest

import nbxtensor
from nbxtensor import io, tuning


def test_tuning_all_symbols_have_docstrings():
    assert "tuning" in nbxtensor.__all__
    for name in tuning.__all__:
        obj = getattr(tuning, name)
        assert inspect.getdoc(obj), f"nbxtensor.tuning.{name} missing docstring"


def test_tuning_cost_models_and_oracles_delegate():
    assert callable(tuning.math_attention_cost)
    assert callable(tuning.chunked_math_attention_cost)
    assert callable(tuning.flash_attention_cost)
    assert callable(tuning.conv3d_cost)
    assert callable(tuning.conv3d_chunked_cost)
    fp64 = tuning.oracles()
    assert hasattr(fp64, "matmul_oracle")
    assert callable(tuning.certifying)
    assert isinstance(tuning.certifying(), bool)
    assert isinstance(tuning.launch_key((128, 128, "fp16")), str)
    assert isinstance(tuning.active_hardware(), (tuple, type(None)))


def test_tuning_registry_doors(monkeypatch):
    fake_cfg = SimpleNamespace(kwargs={"BLOCK_M": 64}, num_warps=4, num_stages=2, num_ctas=1, maxnreg=None)
    fake_tuner = SimpleNamespace(configs=[fake_cfg])
    cache_mod = importlib.import_module("nbxtensor.ops.autotune_cache")
    monkeypatch.setattr(cache_mod, "_autotuners", lambda: iter([("nbx.fake_gemm", fake_tuner)]))

    assert tuning.registered_kernels() == ["nbx.fake_gemm"]
    cfgs = tuning.configs_for("nbx.fake_gemm")
    assert cfgs == [{"kwargs": {"BLOCK_M": 64}, "num_warps": 4, "num_stages": 2, "num_ctas": 1, "maxnreg": None}]
    with pytest.raises(KeyError):
        tuning.configs_for("nbx.missing_kernel")


def test_tuning_bind_hardware_restores_previous_state(monkeypatch):
    from nbxtensor.backend import capabilities, device_facts
    from nbxtensor.dtype import policy

    prev_compute = policy.compute()
    monkeypatch.setattr(device_facts, "kernels_carry_fp64", lambda profile=None: False)
    monkeypatch.setattr(capabilities, "_BACKEND_HAS_FP64", True)  # the state found here is given back after the test

    fake_hardware = SimpleNamespace(has_native_bf16=False, devices=[])
    with tuning.bind_hardware(fake_hardware) as bound:
        assert bound is fake_hardware
        assert policy.compute().hardware_profile is fake_hardware
        assert policy.compute().native_bf16 is False
        assert capabilities.backend_has_fp64() is False

    assert policy.compute().hardware_profile is prev_compute.hardware_profile
    assert policy.compute().native_bf16 == prev_compute.native_bf16
    assert capabilities.backend_has_fp64() is True


def test_io_and_tuning_expose_read_seconds():
    assert io.read_seconds is not None
    assert tuning.read_seconds is not None
    assert "read_seconds" in io.__all__


def test_tuning_measure_ms_delegates(monkeypatch):
    harness_mod = importlib.import_module("nbxtensor.ops.autotune_harness")
    monkeypatch.setattr(harness_mod, "time_launch", lambda fn, warmup, rep: 1.5 if fn() == 42 and warmup == 5 and rep == 10 else 0.0)
    assert tuning.measure_ms(lambda: 42, warmup=5, rep=10) == 1.5


def test_tuning_kernel_qual_resolves_registered_autotuners():
    import nbxtensor._impl.ops.wrappers  # ensure autotuners are registered
    tuners = tuning.autotuners()
    assert tuners
    for key, tuner in tuners.items():
        assert tuning.kernel_qual(tuner) == key


def test_tuning_lazy_imports_resolve_all_symbols():
    import ast
    from pathlib import Path

    src_path = Path(tuning.__file__)
    tree = ast.parse(src_path.read_text(), filename=str(src_path))
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module and node.module.startswith("nbxtensor"):
            mod = importlib.import_module(node.module)
            for alias in node.names:
                if alias.name != "*":
                    assert hasattr(mod, alias.name), f"{node.module}.{alias.name} missing (referenced in tuning.py)"


def test_tuning_without_matrix_unit_suppresses_and_restores():
    from nbxtensor._impl.ops import matrix_units

    from pathlib import Path
    volta = Path(__file__).resolve().parents[1] / "src" / "nbxtensor" / "backend" / "devices" / "nvidia" / "volta.yml"
    prev = matrix_units._OVERRIDE
    with tuning.bind_hardware_file(volta):
        assert tuning.matrix_unit()
        with tuning.without_matrix_unit():
            assert tuning.matrix_unit() == {}
            assert matrix_units.matrix_unit() == {}
        assert tuning.matrix_unit()
    assert matrix_units._OVERRIDE is prev
