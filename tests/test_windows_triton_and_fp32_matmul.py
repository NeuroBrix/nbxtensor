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


class _T:
    def __init__(self, dt):
        self.nbx_dtype = dt


@pytest.fixture
def lw():
    from nbxtensor._impl.ops import linalg_wrappers as LW
    return LW


@pytest.mark.parametrize("native_bf16", [True, False])
def test_an_fp32_operand_is_strict_on_every_card(lw, monkeypatch, native_bf16):
    monkeypatch.setattr(lw._core, "_compute", lambda: SimpleNamespace(native_bf16=native_bf16))
    f32, f16 = lw.DType.float32, lw.DType.float16
    assert lw._ieee_dot(_T(f32), _T(f32), f32, False, False)
    assert lw._ieee_dot(_T(f32), _T(f16), f32, False, True)
    assert lw._ieee_dot(_T(f16), _T(f32), f32, False, False)
    assert lw._ieee_dot(_T(f16), _T(f16), f16, True, False)


def test_half_operands_keep_the_tensor_core_path_on_a_card_with_native_bf16(lw, monkeypatch):
    monkeypatch.setattr(lw._core, "_compute", lambda: SimpleNamespace(native_bf16=True))
    f16, bf16 = lw.DType.float16, lw.DType.bfloat16
    assert not lw._ieee_dot(_T(f16), _T(f16), f16, False, False)
    assert not lw._ieee_dot(_T(bf16), _T(bf16), bf16, False, False)


def test_a_card_without_native_bf16_keeps_its_old_rule(lw, monkeypatch):
    monkeypatch.setattr(lw._core, "_compute", lambda: SimpleNamespace(native_bf16=False))
    f16, f32 = lw.DType.float16, lw.DType.float32
    assert lw._ieee_dot(_T(f16), _T(f16), f32, False, False)
    assert not lw._ieee_dot(_T(f16), _T(f16), f16, False, False)
