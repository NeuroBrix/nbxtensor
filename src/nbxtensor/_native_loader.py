# Copyright (c) 2026 Hocine Benkelaya - NeuroBrix / nbxtensor (Apache-2.0)
"""Single loader for the compiled `_nbxtensor_native` Rust extension.

ZERO FALLBACK:
- Returns ``None`` only when ``ModuleNotFoundError`` specifically reports that
  ``_nbxtensor_native`` has not been built/installed in a pure-Python checkout.
- Any other ``ImportError`` or ``OSError`` (corrupted binary, wrong ABI, missing symbol)
  propagates loudly.
"""
from __future__ import annotations


def load_native():
    """Import and return ``nbxtensor._nbxtensor_native``, or ``None`` if not built."""
    try:
        from nbxtensor import _nbxtensor_native
        return _nbxtensor_native
    except ModuleNotFoundError as exc:
        if exc.name in ("nbxtensor._nbxtensor_native", "_nbxtensor_native"):
            return None
        raise
