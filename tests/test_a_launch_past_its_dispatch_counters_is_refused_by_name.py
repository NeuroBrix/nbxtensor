"""A launch whose grid does not fit the counters its backend's dispatch carries is refused by name, never wrapped.

Measured on the M4 Pro (2026-12-22, card 3715): `sum(x, -1)` over 16 777 216 rows of 8 in fp16 returned 16.3 million
wrong rows. Its autotuner had kept the candidate of one row a program and 8 warps: 2**24 threadgroups of 256 threads,
2**32 threads along axis 0, which a Metal kernel indexes in a 32-bit `uint` - the launch wrapped to no work-item, ran
in 0.13 ms and won the sweep. The rule (`launcher.grid_refusal`) reads two widths each driver declares beside the API
it calls: the group count of an axis, and its groups x threads where the dispatch counts work-items. The seam refuses
before anything is encoded, Metal's own launch checks refuse too (a bound plan reaches the dispatch without the seam),
and the autotuner scores the refused candidate out on every backend. CPU only.
"""
from __future__ import annotations

import inspect
from types import SimpleNamespace

import pytest

from nbxtensor.backend import launcher
from nbxtensor.errors import LaunchTooWide


# --- the rule

def test_the_measured_metal_grid_is_refused_naming_axis_and_numbers():
    why = launcher.grid_refusal("sum_forward_kernel", (1 << 24, 1, 1), (256, 1, 1), None, 32)
    assert why is not None
    assert "sum_forward_kernel" in why and "axis 0" in why and "16777216 groups of 256 threads" in why
    assert "4294967296 work-items" in why and "32 bits" in why


@pytest.mark.parametrize("grid,block,count_bits,item_bits,refused", [
    (((1 << 24) - 1, 1, 1), (256, 1, 1), None, 32, False),   # one group short of the wrap launches
    ((1 << 23, 2, 1), (256, 1, 1), None, 32, False),         # the same threads over two axes: each axis fits
    ((1, 1 << 30, 1), (1, 8, 1), None, 32, True),            # any axis, not only the first
    ((1 << 32, 1, 1), (1, 1, 1), 32, None, True),            # a group count past its 32-bit argument
    (((1 << 32) - 1, 1, 1), (1024, 1, 1), 32, None, False),  # groups only counted: threads never bound here
    ((1 << 40, 1, 1), (1024, 1, 1), None, None, False),      # a dispatch wider than any grid
])
def test_each_width_bounds_only_what_it_counts(grid, block, count_bits, item_bits, refused):
    assert (launcher.grid_refusal("k", grid, block, count_bits, item_bits) is not None) is refused


# --- the widths are declared by each driver, beside the API it calls

def test_each_driver_declares_the_widths_of_its_dispatch():
    from nbxtensor.backend.level_zero_driver import LevelZeroDriver
    from nbxtensor.backend.triton_ext_driver import TritonExtDriver
    declared = {d.__name__: (d.grid_count_bits, d.grid_item_bits)
                for d in (launcher.CudaDriver, launcher.HipDriver, LevelZeroDriver, TritonExtDriver)}
    assert declared == {
        "CudaDriver": (32, None),        # cuLaunchKernel's unsigned int gridDimX, packed as ctypes c_uint
        "HipDriver": (32, 32),           # the HSA dispatch packet counts work-items per axis in uint32
        "LevelZeroDriver": (32, None),   # ze_group_count_t, three uint32 group counts
        "TritonExtDriver": (None, 32),   # MTLSize is 64-bit; thread_position_in_grid is a 32-bit uint
    }


# --- where it is asked

def test_the_seam_refuses_with_the_named_error():
    drv = SimpleNamespace(grid_count_bits=None, grid_item_bits=32)
    kernel = SimpleNamespace(__name__="sum_forward_kernel")
    with pytest.raises(LaunchTooWide, match="ZERO FALLBACK: kernel 'sum_forward_kernel': grid axis 0"):
        launcher._refuse_a_wide_grid(kernel, (1 << 24, 1, 1), (256, 1, 1), drv)
    launcher._refuse_a_wide_grid(kernel, (1 << 20, 1, 1), (256, 1, 1), drv)


def test_both_paths_of_the_seam_ask_before_recording_or_launching():
    """The cached fast path and the first launch each resolve a grid; each asks the rule before its plan recorder
    and before its launch, so a refused grid is never recorded for a replay either."""
    src = inspect.getsource(launcher.launch)
    assert src.count("_refuse_a_wide_grid(kernel, grid, prep.block, active_driver())") == 2
    for at in [i for i in range(len(src)) if src.startswith("_refuse_a_wide_grid(", i)]:
        rest = src[at:]
        assert rest.index("_refuse_a_wide_grid(") < rest.index("_OP_PLAN_RECORDER")


def test_metal_s_own_launch_checks_refuse_a_bound_plan_s_grid(monkeypatch):
    """A frozen plan binds its launch (`metal_dispatch.bind`) without the seam: the Metal checks ask the same rule."""
    from nbxtensor.backend import metal_dispatch
    monkeypatch.setattr(launcher, "_DRIVER", SimpleNamespace(grid_count_bits=None, grid_item_bits=32))
    pipe = SimpleNamespace(name="sum_forward_kernel", max_total_threads_per_threadgroup=1024)
    with pytest.raises(LaunchTooWide, match="sum_forward_kernel"):
        metal_dispatch.check_launch(pipe, 2, (1 << 24, 1, 1), (256, 1, 1), False)
    metal_dispatch.check_launch(pipe, 2, ((1 << 24) - 1, 1, 1), (256, 1, 1), False)


# --- the autotuner scores the refused candidate out, on any backend

def test_the_autotuner_scores_a_refused_grid_out_and_still_raises_anything_else():
    from nbxtensor.ops import autotune_refusals as AR
    AR.reset_announcements()
    said = []

    def refused():
        raise LaunchTooWide("ZERO FALLBACK: kernel 'k': grid axis 0 has 16777216 groups of 256 threads")

    def broken():
        raise RuntimeError("a kernel bug")

    assert AR.exclude_refused_configs(refused, say=said.append)() == [float("inf")] * 3
    assert said and "[AUTOTUNE_REFUSED]" in said[0] and "16777216 groups" in said[0]
    with pytest.raises(RuntimeError, match="a kernel bug"):
        AR.exclude_refused_configs(broken)()
    assert AR.all_refused({"a": [float("inf")] * 3, "b": [float("inf")] * 3})
