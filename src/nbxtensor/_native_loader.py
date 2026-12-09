# Copyright (c) 2026 Hocine Benkelaya - NeuroBrix / nbxtensor (Apache-2.0)
"""Single loader for the compiled `_nbxtensor_native` Rust extension.

ZERO FALLBACK: raises ``RuntimeError`` by name whenever ``_nbxtensor_native`` is
absent or fails to load (corrupted binary, wrong ABI, missing symbol).
"""
from __future__ import annotations


def load_native():
    """Import and return ``nbxtensor._nbxtensor_native``, or raise loudly if unavailable."""
    try:
        from nbxtensor import _nbxtensor_native
        return _nbxtensor_native
    except (ImportError, OSError) as exc:
        raise RuntimeError(
            f"ZERO FALLBACK: _nbxtensor_native extension is required and failed to load: {exc}"
        ) from exc
