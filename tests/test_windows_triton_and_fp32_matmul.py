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


@pytest.mark.parametrize("native_bf16", [True, False])
def test_an_fp32_operand_is_strict_on_every_card(native_bf16):
    assert LK.ieee_dot(F32, F32, F32, False, False, native_bf16)
    assert LK.ieee_dot(F32, F16, F32, False, True, native_bf16)
    assert LK.ieee_dot(F16, F32, F32, False, False, native_bf16)
    assert LK.ieee_dot(F16, F16, F16, True, False, native_bf16)


def test_half_operands_keep_the_tensor_core_path_on_a_card_with_native_bf16():
    assert not LK.ieee_dot(F16, F16, F16, False, False, True)
    assert not LK.ieee_dot(BF16, BF16, BF16, False, False, True)


def test_a_card_without_native_bf16_keeps_its_old_rule():
    assert LK.ieee_dot(F16, F16, F32, False, False, False)
    assert not LK.ieee_dot(F16, F16, F16, False, False, False)


@pytest.mark.parametrize("a_dt,b_dt", [(F32, F32), (F32, F16), (F16, F16), (BF16, BF16)])
@pytest.mark.parametrize("force_accum", [False, True])
def test_the_census_keys_every_gemm_with_the_rule_the_wrapper_launches_by(a_dt, b_dt, force_accum):
    """The key's IEEE_PRECISION is `ieee_dot` of the operands at launch, with native bf16 on and off."""
    for native in (True, False):
        (_, key), = LK.mm_launches(64, 256, 128, a_dt, b_dt, native, force_accum)
        a, b, pa, pb = LK.mm_dtypes(a_dt, b_dt, native, force_accum)
        out = LK.matmul_out_dtype(a, 64, pa, native, force_accum, False)
        assert key[3] is LK.ieee_dot(a, b, out, pa, pb, native)
        (_, key), = LK.addmm_launches(64, 256, 128, a_dt, b_dt, a_dt, native, force_accum)
        a, b, bias, pa, pb, _ = LK.addmm_dtypes(a_dt, b_dt, a_dt, native, force_accum)
        out = LK.matmul_out_dtype(a, 64, pa, native, force_accum, False)
        assert key[3] is LK.ieee_dot(a, b, out, pa, pb, native)
    (_, key), = LK.bmm_launches(64, 256, 128, a_dt, b_dt, True, force_accum)
    assert key[3] is (F32 in (a_dt, b_dt) or force_accum)


class _Launched(Exception):
    pass


@pytest.mark.parametrize("a_dt,b_dt", [(F32, F32), (F32, F16), (F16, F16)])
def test_the_wrapper_launches_mm_with_the_key_the_census_forms_native_bf16_on(monkeypatch, a_dt, b_dt):
    """Keyed as it launches, on the device: the key of the `mm` launch IS `mm_launches`' key with native bf16 on."""
    np = pytest.importorskip("numpy")
    nbx = pytest.importorskip("nbxtensor")
    from nbxtensor import device as D
    from nbxtensor._impl.ops import linalg_wrappers as LW
    from nbxtensor.ops.autotune_cache import key_of
    try:
        dev = D.Device.default()
    except Exception:
        pytest.skip("a device is required")
    real = LW._core._compute()

    class _Native(type(real)):
        native_bf16 = True

    proxy = _Native.__new__(_Native)
    proxy.__dict__.update(real.__dict__)
    monkeypatch.setattr(LW._core, "_compute", lambda: proxy)
    seen = []

    def route(kernel, args, kwargs, *rest, **kw):
        seen.append(key_of(kernel, args, kwargs))
        raise _Launched

    monkeypatch.setattr(LW, "_gemm_route", route)
    rng = np.random.default_rng(0)
    mk = lambda shape, dt: nbx.tensor(rng.standard_normal(shape).astype(np.float32), device=dev).to(dt)
    a, b = mk((64, 256), a_dt), mk((256, 128), b_dt)
    with pytest.raises(_Launched):
        LW.mm(a, b)
    (_, want), = LK.mm_launches(64, 256, 128, a_dt, b_dt, True, LW.NBX_FORCE_FP32_ACCUM)
    assert seen == [want], (seen, want)
