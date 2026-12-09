# Copyright (c) 2026 Hocine Benkelaya - NeuroBrix / nbxtensor (Apache-2.0)
"""Single loader for the compiled `_nbxtensor_native` Rust extension.

ZERO FALLBACK: raises ``RuntimeError`` by name whenever ``_nbxtensor_native`` is
absent or fails to load (corrupted binary, wrong ABI, missing symbol).
"""
from __future__ import annotations

import importlib


def load_native():
    """Import and return ``nbxtensor._nbxtensor_native``, or raise loudly if unavailable."""
    try:
        return importlib.import_module("nbxtensor._nbxtensor_native")
    except (ImportError, OSError) as exc:
        raise RuntimeError(
            "ZERO FALLBACK: compiled extension 'nbxtensor._nbxtensor_native' is not built "
            f"or failed to load ({exc}). Install a prebuilt nbxtensor wheel or build from "
            "source with maturin (pip install -e .)."
        ) from exc
