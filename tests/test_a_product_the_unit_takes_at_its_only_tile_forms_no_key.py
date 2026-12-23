"""A certificate chooses among settings. Where the matrix unit takes a product and the profile declares one tile for how
it carries the operands, there is nothing to choose: the launch forms no key, reads no certificate and records none in a
census shadow. Before, a V100's product of 64 rows or more with an fp32 operand formed one, whose certification measured
the FMA kernel, which never runs there (512 of the 781 matmul and addmm keys of six containers, 2026-12-23)."""
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

import nbxtensor
from nbxtensor._impl.ops import _configs, linalg_wrappers as LW, matrix_units as MU
from nbxtensor.dtype import DType
from nbxtensor.ops import autotune_certified as C, launch_keys as LK

F16, BF16, F32 = DType.float16, DType.bfloat16, DType.float32
DEVICES = Path(nbxtensor.__file__).parent / "backend" / "devices"


def _bind(monkeypatch, rel):
    profile = yaml.safe_load((DEVICES / rel).read_text())
    monkeypatch.setattr(_configs, "active_vendor_profile", lambda: profile)
    monkeypatch.setattr(MU, "_OVERRIDE", None)
    return profile


def _keys(M, a, b, **kw):
    return (LK.mm_launches(M, 3584, 3584, a, b, False) , LK.addmm_launches(M, 3584, 3584, a, b, b, False, **kw))


@pytest.mark.parametrize("a,b", [(F32, F16), (F32, F32), (BF16, BF16), (F16, F32)])
def test_on_a_v100_a_wide_operand_forms_no_key_from_64_rows_on(monkeypatch, a, b):
    _bind(monkeypatch, "nvidia/volta.yml")
    for M in (64, 65, 1000, 32768):
        assert LK.matrix_unit_rules(a, b, M) and _keys(M, a, b) == ([], [])
    for M in (16, 63):
        assert not LK.matrix_unit_rules(a, b, M) and all(len(k) == 1 for k in _keys(M, a, b))


def test_two_tiles_leave_a_choice_and_keep_the_key(monkeypatch):
    _bind(monkeypatch, "nvidia/volta.yml")
    assert not LK.matrix_unit_rules(F16, F16, 1024) and all(len(k) == 1 for k in _keys(1024, F16, F16))


def test_a_bias_the_unit_does_not_take_keeps_its_key(monkeypatch):
    _bind(monkeypatch, "nvidia/volta.yml")
    assert len(_keys(1024, F32, F16, bias_row=False)[1]) == 1


def test_a_device_without_a_unit_keeps_every_key(monkeypatch):
    _bind(monkeypatch, "apple/apple_m4_pro.yml")
    for a, b in ((F32, F16), (BF16, BF16), (F16, F16)):
        assert not LK.matrix_unit_rules(a, b, 1024) and all(len(k) == 1 for k in _keys(1024, a, b))


@pytest.mark.parametrize("tiles,shadow,certifying,route,asked", [
    (1, False, False, "unit", 0), (1, True, False, "unit", 0), (1, False, True, "fma", 0),
    (2, False, False, "unit", 1), (2, True, False, "fma", 0), (2, False, True, "fma", 0)])
def test_the_launch_agrees_with_its_key(monkeypatch, tiles, shadow, certifying, route, asked):
    tile = dict.fromkeys(C._UNIT_TILE_FIELDS, 64)
    seen = []
    monkeypatch.setattr(LW, "_GEMM_ROUTE_CACHE", {})
    monkeypatch.setattr(LW, "_matrix_unit", lambda: {"mm": [tile, {**tile, "block_m": 128}][:tiles]})
    monkeypatch.setattr(LW, "_CERT_MOD", SimpleNamespace(_UNIT_TILE_FIELDS=C._UNIT_TILE_FIELDS, certifying=lambda: certifying,
                                                         ruled_unit_tile=lambda *a: seen.append(1) or dict(tile)))
    monkeypatch.setattr(LW, "_LAUNCH_OBSERVER_FN", lambda: SimpleNamespace(active=lambda: shadow))
    operands = (SimpleNamespace(nbx_dtype=F16),) * 2
    got = LW._gemm_route(SimpleNamespace(__kernel_name__="matmul"), operands, {}, {**tile, "split_a": False, "split_b": False},
                         128, 64, 64, F32)
    assert (got is not None) == (route == "unit") and len(seen) == asked


def test_a_stored_key_says_whether_it_leaves_a_choice(monkeypatch):
    wide, native = (1024, 3584, 3584, True, False, "fp32", "fp16", "fp32"), (1024, 3584, 3584, True, False, "fp16", "fp16", "fp32")
    few = (48,) + wide[1:]
    _bind(monkeypatch, "nvidia/volta.yml")
    assert [LK.key_has_a_choice("matmul", k) for k in (wide, native, few)] == [False, True, True]
    assert not LK.key_has_a_choice("matmul.addmm", wide[:-1] + ("fp16", "fp32"))
    assert LK.key_has_a_choice("baddbmm", wide)
    _bind(monkeypatch, "apple/apple_m4_pro.yml")
    assert LK.key_has_a_choice("matmul", wide)
