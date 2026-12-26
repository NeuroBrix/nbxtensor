"""Windows: the CUDA runtime wheel, the compile child's peak memory; Ampere and newer: strict fp32 in an fp32 GEMM."""
from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

pytest.importorskip("packaging")
from packaging.requirements import Requirement  # noqa: E402

try:
    import tomllib
except ModuleNotFoundError:          # python 3.10
    import tomli as tomllib

PYPROJECT = Path(__file__).resolve().parents[1] / "pyproject.toml"


def _cudart() -> Requirement:
    deps = [Requirement(d) for d in tomllib.loads(PYPROJECT.read_text())["project"]["dependencies"]]
    found = [r for r in deps if r.name == "nvidia-cuda-runtime-cu12"]
    assert len(found) == 1
    return found[0]


@pytest.mark.parametrize("system,machine,asked", [
    ("Linux", "x86_64", True), ("Linux", "aarch64", True), ("Windows", "AMD64", True),
    ("Windows", "ARM64", False), ("Darwin", "arm64", False),
])
def test_the_cuda_runtime_wheel_is_asked_for_where_pypi_publishes_one(system, machine, asked):
    marker = _cudart().marker
    assert marker.evaluate({"platform_system": system, "platform_machine": machine}) is asked


def test_peak_rss_is_a_positive_byte_count_here():
    from nbxtensor.backend.compile_bound import peak_rss_bytes
    peak = peak_rss_bytes()
    assert isinstance(peak, int) and peak > 1 << 20


def test_peak_rss_on_windows_reads_the_working_set_peak(monkeypatch):
    """Windows has no `resource`: the peak is PeakWorkingSetSize of K32GetProcessMemoryInfo, and the module is never imported."""
    import ctypes
    import types
    from nbxtensor.backend import compile_bound

    class _Fn:
        def __init__(self, fn):
            self._fn = fn
            self.argtypes = None
            self.restype = None

        def __call__(self, *a):
            return self._fn(*a)

    def fill(handle, ref, size):
        ref._obj.PeakWorkingSetSize = 123456789
        return 1

    k32 = types.SimpleNamespace(GetCurrentProcess=_Fn(lambda: 1), K32GetProcessMemoryInfo=_Fn(fill))
    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.setattr(ctypes, "WinDLL", lambda *a, **k: k32, raising=False)
    monkeypatch.setattr(ctypes, "get_last_error", lambda: 0, raising=False)
    if not hasattr(ctypes, "wintypes"):
        pytest.importorskip("ctypes.wintypes")
    monkeypatch.setitem(sys.modules, "resource", None)       # an import of it would raise
    assert compile_bound.peak_rss_bytes() == 123456789


from nbxtensor.ops import launch_keys as LK  # noqa: E402

F32, F16, BF16 = LK.DType.float32, LK.DType.float16, LK.DType.bfloat16
DEVICES = Path(__file__).resolve().parents[1] / "src" / "nbxtensor" / "backend" / "devices"
_PAIRS = [(F32, F32), (F32, F16), (F16, F16), (BF16, BF16)]


def _profile(rel):
    import yaml
    return yaml.safe_load((DEVICES / rel).read_text())


def _on(monkeypatch, profile):
    from nbxtensor._impl.ops import _configs
    monkeypatch.setattr(_configs, "active_vendor_profile", lambda: profile)


def _tf32(monkeypatch, value):
    monkeypatch.setattr(LK, "fp32_dot_takes_tf32", lambda: value)


@pytest.mark.parametrize("native_bf16", [True, False])
def test_an_fp32_operand_is_strict_where_the_device_dot_takes_tf32(monkeypatch, native_bf16):
    _tf32(monkeypatch, True)
    assert LK.ieee_dot(F32, F32, F32, False, False, native_bf16)
    assert LK.ieee_dot(F32, F16, F32, False, True, native_bf16)
    assert LK.ieee_dot(F16, F32, F32, False, False, native_bf16)
    assert LK.ieee_dot(F16, F16, F16, True, False, native_bf16)


def test_half_operands_keep_the_tensor_core_path_where_the_dot_takes_tf32(monkeypatch):
    _tf32(monkeypatch, True)
    assert not LK.ieee_dot(F16, F16, F16, False, False, True)
    assert not LK.ieee_dot(BF16, BF16, BF16, False, False, True)


def test_a_device_without_tf32_keeps_the_old_rule_whatever_its_bf16(monkeypatch):
    _tf32(monkeypatch, False)
    for native in (True, False):
        for a, b in _PAIRS:
            for out in (F32, F16):
                assert LK.ieee_dot(a, b, out, False, False, native) is ((not native) and out == F32)


@pytest.mark.parametrize("rel,native", [
    ("apple/apple_m4_pro.yml", True), ("nvidia/volta.yml", False),
    ("nvidia/turing.yml", False), ("amd/cdna2.yml", False), ("nvidia/ampere.yml", True),
    ("amd/cdna3.yml", True)])
@pytest.mark.parametrize("force_accum", [False, True])
def test_the_certified_gemm_keys_of_the_devices_that_have_no_tf32_do_not_move(monkeypatch, rel, native, force_accum):
    """The M4 Pro and the V100 (and Turing) key every fp32 GEMM IEEE_PRECISION as before this rule; only a device that
    states `fp32_dot.tf32_default` keys it strict for fp32 operands."""
    profile = _profile(rel)
    _on(monkeypatch, profile)
    tf32 = bool((profile.get("fp32_dot") or {}).get("tf32_default", False))
    assert tf32 is (rel in ("nvidia/ampere.yml", "amd/cdna3.yml"))
    for a_dt, b_dt in _PAIRS:
        (_, mm), = LK.mm_launches(48, 256, 128, a_dt, b_dt, native, force_accum)       # below the V100's unit
        (_, am), = LK.addmm_launches(48, 256, 128, a_dt, b_dt, a_dt, native, force_accum)
        (_, bm), = LK.bmm_launches(3, 256, 128, a_dt, b_dt, native, force_accum)
        a, b, pa, pb = LK.mm_dtypes(a_dt, b_dt, native, force_accum)
        mm_out = LK.matmul_out_dtype(a, 48, pa, native, force_accum, False)
        a2, b2, bias, pa2, pb2, _ = LK.addmm_dtypes(a_dt, b_dt, a_dt, native, force_accum)
        am_out = LK.matmul_out_dtype(a2, 48, pa2, native, force_accum, False)
        bm_out = LK.bmm_out(3, a_dt, b_dt, native, force_accum, False)
        for key, out in ((mm, mm_out), (am, am_out), (bm, bm_out)):
            old = (not native) and out == F32
            if tf32:
                assert key[3] is (old or LK.ieee_dot(a, b, out, pa, pb, native)), (rel, a_dt, b_dt, key)
            else:
                assert key[3] is old, (rel, a_dt, b_dt, force_accum, key)


class _Launched(Exception):
    pass


def _device():
    pytest.importorskip("numpy")
    nbx = pytest.importorskip("nbxtensor")
    from nbxtensor import device as D
    try:
        dev = D.Device.default()
    except Exception:
        pytest.skip("a device is required")
    if dev.kind == "cpu":
        pytest.skip("a device is required")
    return nbx, dev


@pytest.mark.parametrize("tf32", [True, False])
@pytest.mark.parametrize("native_bf16", [True, False])
@pytest.mark.parametrize("a_dt,b_dt", _PAIRS)
def test_mm_addmm_and_bmm_launch_with_the_flag_the_census_keys(monkeypatch, a_dt, b_dt, native_bf16, tf32):
    """Keyed as it launches: the IEEE_PRECISION each wrapper passes to its kernel is the one `*_launches` keys, across
    the device's TF32 fact and native bf16. 48 rows: below a V100's matrix unit, whose products form no key. Needs a device
    (the wrappers run on tensors); the launch itself never runs."""
    import numpy as np
    nbx, dev = _device()
    from nbxtensor._impl.ops import linalg_wrappers as LW
    real = LW._core._compute()

    class _Compute(type(real)):
        pass

    proxy = _Compute.__new__(_Compute)
    proxy.__dict__.update(real.__dict__)
    _Compute.native_bf16 = property(lambda self: native_bf16)
    # an engine compute dtype is in force and no product is told contract_half: half rows are widened as the census
    # assumes
    object.__setattr__(proxy, "dtype", "float16")
    monkeypatch.setattr(LW._core, "_compute", lambda: proxy)
    _tf32(monkeypatch, tf32)
    seen = []

    def route(kernel, args, kwargs, *rest, **kw):
        seen.append(kwargs["IEEE_PRECISION"])
        raise _Launched

    def guard(launcher_obj):
        def run(*args, **kwargs):
            seen.append(kwargs["IEEE_PRECISION"])
            raise _Launched
        return run

    monkeypatch.setattr(LW, "_gemm_route", route)
    monkeypatch.setattr(LW._core, "_autotune_headroom_guard", guard)
    rng = np.random.default_rng(0)

    def mk(shape, dt):
        try:
            return nbx.tensor(rng.standard_normal(shape).astype(np.float32), device=dev).to(dt)
        except Exception:
            pytest.skip(f"no {dt} on this device")

    fa = LW.NBX_FORCE_FP32_ACCUM
    a, b, bias = mk((48, 256), a_dt), mk((256, 128), b_dt), mk((128,), a_dt)
    with pytest.raises(_Launched):
        LW.mm(a, b)
    with pytest.raises(_Launched):
        LW.addmm(bias, a, b)
    ab, bb = mk((2, 3, 256), a_dt), mk((2, 256, 128), b_dt)
    with pytest.raises(_Launched):
        LW.bmm(ab, bb)
    (_, mm_key), = LK.mm_launches(48, 256, 128, a_dt, b_dt, native_bf16, fa)
    (_, am_key), = LK.addmm_launches(48, 256, 128, a_dt, b_dt, a_dt, native_bf16, fa)
    (_, bm_key), = LK.bmm_launches(3, 256, 128, a_dt, b_dt, native_bf16, fa)
    assert seen == [mm_key[3], am_key[3], bm_key[3]], (seen, mm_key, am_key, bm_key)


def test_a_device_file_stating_a_non_boolean_tf32_fact_is_refused_by_name(monkeypatch):
    _on(monkeypatch, {"fp32_dot": {"tf32_default": "yes"}})
    with pytest.raises(ValueError, match="fp32_dot.tf32_default must be true or false"):
        LK.fp32_dot_takes_tf32()
    _on(monkeypatch, {})
    assert LK.fp32_dot_takes_tf32() is False


@pytest.mark.parametrize("force_accum", [False, True])
@pytest.mark.parametrize("a_dt,b_dt", _PAIRS)
def test_a_product_the_v100_s_matrix_unit_takes_at_its_only_tile_forms_no_key(monkeypatch, a_dt, b_dt, force_accum):
    """64 rows of 256 by 128 with an fp32 or bf16 operand: the V100's unit runs them at its only split tile, so nothing is
    keyed. Two fp16 operands have several tiles to choose from and keep their key, unless an fp32 accumulation widens them
    first; on a device without that unit every pair keeps its own."""
    volta = [1, 1] if a_dt is b_dt is F16 and not force_accum else [0, 0]
    counts = {}
    for rel in ("nvidia/volta.yml", "apple/apple_m4_pro.yml"):
        _on(monkeypatch, _profile(rel))
        counts[rel] = [len(LK.mm_launches(64, 256, 128, a_dt, b_dt, False, force_accum)),
                       len(LK.addmm_launches(64, 256, 128, a_dt, b_dt, a_dt, False, force_accum))]
    assert counts == {"nvidia/volta.yml": volta, "apple/apple_m4_pro.yml": [1, 1]}
