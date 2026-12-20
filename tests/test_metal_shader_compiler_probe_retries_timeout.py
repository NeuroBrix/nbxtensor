"""Preflight `xcrun metal --version` retries once on TimeoutExpired (#3645).

On macOS 26+, `MetalToolchain` is mounted by `cryptexd`. After a large
unified-memory streaming run pages out idle mounts, the first `xcrun metal`
probe can hit `subprocess.TimeoutExpired` while `cryptexd` faults the cryptex
back in. `_metal_runs` distinguishes that transient timeout (1 retry, >= 20s
timeout) from a genuine missing compiler (`returncode != 0` or `OSError`, which
fails immediately without retry).
"""
from __future__ import annotations

import subprocess
from types import SimpleNamespace

import pytest

from nbxtensor.backend import metal_backend as MB


def test_metal_runs_retries_once_on_timeout_then_succeeds(monkeypatch):
    calls = []

    def fake_run(cmd, **kwargs):
        calls.append((cmd, kwargs.get("timeout")))
        if len(calls) == 1:
            raise subprocess.TimeoutExpired(cmd=cmd, timeout=kwargs.get("timeout"))
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(MB.subprocess, "run", fake_run)
    assert MB._metal_runs(retry_backoff_s=0.0) is True
    assert len(calls) == 2
    assert all(t >= 20.0 for _, t in calls)


def test_metal_runs_fails_after_second_timeout(monkeypatch):
    calls = []

    def fake_run(cmd, **kwargs):
        calls.append(kwargs.get("timeout"))
        raise subprocess.TimeoutExpired(cmd=cmd, timeout=kwargs.get("timeout"))

    monkeypatch.setattr(MB.subprocess, "run", fake_run)
    assert MB._metal_runs(retry_backoff_s=0.0) is False
    assert len(calls) == 2


def test_metal_runs_does_not_retry_genuine_missing_compiler(monkeypatch):
    calls = []

    def fake_run(cmd, **kwargs):
        calls.append(cmd)
        return SimpleNamespace(returncode=1)

    monkeypatch.setattr(MB.subprocess, "run", fake_run)
    assert MB._metal_runs(retry_backoff_s=0.0) is False
    assert len(calls) == 1


def test_metal_runs_does_not_retry_oserror(monkeypatch):
    calls = []

    def fake_run(cmd, **kwargs):
        calls.append(cmd)
        raise FileNotFoundError("xcrun not found")

    monkeypatch.setattr(MB.subprocess, "run", fake_run)
    assert MB._metal_runs(retry_backoff_s=0.0) is False
    assert len(calls) == 1


def test_ensure_triton_metal_or_raise_passes_after_timeout_retry_and_refuses_missing(monkeypatch):
    monkeypatch.setattr(MB.platform, "system", lambda: "Darwin")
    monkeypatch.setattr(MB.shutil, "which", lambda _name: "/usr/bin/xcrun")
    monkeypatch.setattr(MB, "is_apple_silicon", lambda: True)
    monkeypatch.setattr(MB, "triton_metal_available", lambda: True)
    monkeypatch.setattr(MB, "metal_binding_available", lambda: True)
    monkeypatch.setattr(MB, "ensure_metal_toolchain_selected", lambda: None)

    attempts = {"n": 0}

    def fake_run_recover(cmd, **kwargs):
        attempts["n"] += 1
        if attempts["n"] == 1:
            raise subprocess.TimeoutExpired(cmd=cmd, timeout=kwargs.get("timeout"))
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(MB.subprocess, "run", fake_run_recover)
    monkeypatch.setattr(MB, "_METAL_PROBE_RETRY_BACKOFF_S", 0.0)
    # Default argument binds at def time, so test both direct and default path via sleep monkeypatch.
    import time as _time
    monkeypatch.setattr(_time, "sleep", lambda _s: None)
    MB.ensure_triton_metal_or_raise()
    assert attempts["n"] == 2

    def fake_run_missing(cmd, **kwargs):
        return SimpleNamespace(returncode=1)

    monkeypatch.setattr(MB.subprocess, "run", fake_run_missing)
    with pytest.raises(MB.TritonMetalShaderCompilerMissingError):
        MB.ensure_triton_metal_or_raise()
