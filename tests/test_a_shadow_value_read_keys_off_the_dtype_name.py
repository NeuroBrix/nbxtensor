"""The shadow's benign value-read keys off the dtype NAME, not value.

In a shadow (`nbxtensor.memory.shadow`) no VALUE means anything: `install_shadow()`
replaces `Tensor.item` so a guard's `all(isfinite(x))` reads healthy (True)
and an integer token id reads 0. The dtype was inspected as
`str(self._dtype)`, but DType is an IntEnum, so `str(<DType.bool_: 9>)`
is "9" — "bool" never matched. Two silent failures followed:

  - a bool guard answered 0.0 → `bool(...)` False → the always-on diffusion
    loop-state NaN gate raised at step 1 and the shadow harvested no
    post-loop keys (PixArt-XL / CogVideoX-2b, 2026-09-21; Sana before them);
  - an integer read answered 0.0 (float), not 0 (int), where a token index
    is expected.

Reading `dtype.name` fixes both. Model-free: the helper `_item_value` is
driven with each DType directly (no shadow install, which refuses when a
device is visible). Moved from the library's census with the shadow.
"""
from __future__ import annotations

from nbxtensor._impl.shadow import _item_value as _shadow_item_value
from nbxtensor.dtype.nbx_dtype import DType


def test_a_bool_guard_reads_healthy():
    # the finite gate: bool(all(isfinite(x)).item()) must be truthy in shadow
    v = _shadow_item_value(DType.bool_)
    assert v is True, (
        f"a bool value-read answered {v!r} in shadow — the finite gate then "
        f"reads falsy and refuses the shadow at step 1; read the dtype by name")


def test_an_integer_read_answers_int_one():
    # ONE, not zero, and an int not a float: a size read of 0 shapes an empty
    # tensor (main's 9ea81cd2 rationale); a token id 1 runs the same shapes as 0.
    for dt in (DType.int64, DType.int32):
        v = _shadow_item_value(dt)
        assert v == 1 and isinstance(v, int) and not isinstance(v, bool), (
            f"{dt.name} read answered {v!r} ({type(v).__name__}); a size/index "
            f"read must be int 1, not 0 or float")


def test_a_float_read_answers_float_zero():
    v = _shadow_item_value(DType.float32)
    assert v == 0.0 and isinstance(v, float)
