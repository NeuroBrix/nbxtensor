"""Card-less unit tests for the fast compiled-launch cache in nbxtensor.backend.launcher."""

from __future__ import annotations

import weakref
from dataclasses import dataclass
from typing import Any
from unittest.mock import patch

import nbxtensor.backend.launcher as launcher


@dataclass
class _Param:
    name: str
    is_constexpr: bool = False
    has_default: bool = False
    default: Any = None
    do_not_specialize: bool = False
    do_not_specialize_on_alignment: bool = False
    annotation_type: Any = None


class _FakeKernel:
    def __init__(self, params):
        self.__name__ = "fake_kernel"
        self.params = params


class _FakeTensor:
    def __init__(self, ptr: int, dtype: str = "float16"):
        self._ptr = ptr
        self.dtype = dtype

    def data_ptr(self) -> int:
        return self._ptr


class _FakeDriver:
    wants_scratch_params = False
    wants_extents = False
    grid_count_bits = 32
    grid_item_bits = None

    def __init__(self):
        self.calls = []

    def launch(self, function, grid, block, shared, stream, params, **extra):
        self.calls.append((function, grid, block, shared, stream, list(params), extra))


def _make_prep(names=("x", "n")):
    runtime = tuple((n, "*fp16" if n == "x" else "i32") for n in names)
    return launcher._Prepared(
        function="fn_handle",
        signature={n: t for n, t in runtime},
        shared=0,
        num_warps=4,
        name="fake_kernel",
        block=(128, 1, 1),
    )


def test_fast_launch_cache_hits_and_specializes_by_sig(monkeypatch):
    """Repeated launches with matching specialization skip prepare(); changing int==1, alignment, or constexpr misses."""
    launcher._binders.clear()
    kernel = _FakeKernel([
        _Param("x"),
        _Param("n"),
        _Param("BLOCK", is_constexpr=True),
    ])
    drv = _FakeDriver()
    prep_calls = []

    def fake_prepare(k, args, kwargs):
        prep_calls.append((args, kwargs))
        launcher._binders[id(k)] = (weakref.ref(k), {}, {}, None, {})
        return _make_prep(("x", "n")), {"x": args[0], "n": args[1], "BLOCK": args[2]}

    monkeypatch.setattr(launcher, "prepare", fake_prepare)
    monkeypatch.setattr(launcher, "active_driver", lambda: drv)
    monkeypatch.setattr(launcher, "_stream", lambda: 0)
    monkeypatch.setattr(launcher, "_BUILD", None)
    monkeypatch.setattr(launcher, "_RECORDER", None)

    t_aligned_a = _FakeTensor(0x1000)
    t_aligned_b = _FakeTensor(0x2000)
    t_unaligned = _FakeTensor(0x1004)

    with patch.object(launcher._rt, "_cached_device_idx", return_value=0):
        # 1. Cold miss: n=16 (divisible by 16), aligned ptr, BLOCK=64
        launcher.launch(kernel, (1,), t_aligned_a, 16, 64)
        assert len(prep_calls) == 1

        # 2. Same specialization (n=32 also divisible by 16, different aligned ptr): HIT (no prepare call)
        launcher.launch(kernel, (2,), t_aligned_b, 32, 64)
        assert len(prep_calls) == 1
        assert drv.calls[-1][5] == [("ptr", 0x2000), ("i32", 32)]

        # 3. n=1 specializes as constexpr(1): MISS
        launcher.launch(kernel, (1,), t_aligned_a, 1, 64)
        assert len(prep_calls) == 2

        # 4. n=17 not divisible by 16: MISS
        launcher.launch(kernel, (1,), t_aligned_a, 17, 64)
        assert len(prep_calls) == 3

        # 5. Unaligned pointer: MISS
        launcher.launch(kernel, (1,), t_unaligned, 16, 64)
        assert len(prep_calls) == 4

        # 6. Positional constexpr changed (BLOCK=128): MISS
        launcher.launch(kernel, (1,), t_aligned_a, 16, 128)
        assert len(prep_calls) == 5

        # 7. _binders.clear() invalidates fast_launch_cache
        launcher._binders.clear()
        launcher.launch(kernel, (1,), t_aligned_a, 16, 64)
        assert len(prep_calls) == 6

    # 8. Also hits when _cached_device_idx() is None (falls back to DeviceAllocator.get_device())
    with patch.object(launcher._rt, "_cached_device_idx", return_value=None):
        with patch("nbxtensor.memory.allocator.DeviceAllocator.get_device", return_value=0):
            launcher.launch(kernel, (1,), t_aligned_b, 32, 64)
            assert len(prep_calls) == 6
