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

import weakref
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
    # the blocks an axis holds below its counter's width: CUDA's Compute Capabilities table, and no other driver's
    assert launcher.CudaDriver.grid_axis_limits == (2 ** 31 - 1, 65535, 65535)
    assert [d.grid_axis_limits for d in (launcher.HipDriver, LevelZeroDriver, TritonExtDriver)] == [None] * 3


# --- where it is asked

def test_the_seam_refuses_with_the_named_error():
    drv = SimpleNamespace(grid_count_bits=None, grid_item_bits=32)
    kernel = SimpleNamespace(__name__="sum_forward_kernel")
    with pytest.raises(LaunchTooWide, match="ZERO FALLBACK: kernel 'sum_forward_kernel': grid axis 0"):
        launcher.refuse_a_wide_grid(kernel, (1 << 24, 1, 1), (256, 1, 1), drv)
    launcher.refuse_a_wide_grid(kernel, (1 << 20, 1, 1), (256, 1, 1), drv)


class _Kernel:
    __name__ = "sum_forward_kernel"
    params = [SimpleNamespace(name=n, is_constexpr=False, has_default=False, default=None, do_not_specialize=False,
                              do_not_specialize_on_alignment=False, annotation_type=None) for n in ("x", "n")]


class _Driver:
    """A driver whose dispatch counts groups in 32 bits, noting what reaches it."""
    wants_scratch_params = wants_extents = False
    grid_count_bits, grid_item_bits = 32, None

    def __init__(self):
        self.launched = []

    def launch(self, _function, grid, *_rest, **_names):
        self.launched.append(grid)


def _prepared():
    return launcher._Prepared(function="fn", signature={"x": "*fp16", "n": "i32"}, shared=0, num_warps=4,
                              name="sum_forward_kernel", block=(128, 1, 1))


@pytest.fixture
def seam(monkeypatch):
    """`launcher.launch` down to a driver that only notes: (the kernel, the driver, the preparations made, the
    launches noted for a plan)."""
    kernel, driver, prepared, planned = _Kernel(), _Driver(), [], []

    def prepare(k, args, _kwargs):
        prepared.append(args)
        launcher._binders[id(k)] = (weakref.ref(k), {}, {}, None, {})
        return _prepared(), dict(zip(("x", "n"), args))
    monkeypatch.setattr(launcher, "prepare", prepare)
    monkeypatch.setattr(launcher, "active_driver", lambda: driver)
    monkeypatch.setattr(launcher, "_stream", lambda: 0)
    monkeypatch.setattr(launcher, "_build_native_spec", lambda *_a: "native")
    monkeypatch.setattr(launcher, "_BUILD", None)
    monkeypatch.setattr(launcher, "_RECORDER", None)
    monkeypatch.setattr(launcher, "_OP_PLAN_RECORDER", planned)
    monkeypatch.setattr(launcher._rt, "_cached_device_idx", lambda: 0)
    yield kernel, driver, prepared, planned
    launcher._binders.pop(id(kernel), None)


TOO_WIDE = (1 << 32, 1, 1)


@pytest.mark.parametrize("grid", [TOO_WIDE, lambda _args: TOO_WIDE], ids=["numbers", "callable"])
def test_a_first_launch_too_wide_reaches_neither_the_driver_nor_a_plan(seam, grid):
    kernel, driver, prepared, planned = seam
    with pytest.raises(LaunchTooWide, match="axis 0 has 4294967296 groups"):
        launcher.launch(kernel, grid, SimpleNamespace(data_ptr=lambda: 0x1000, dtype="float16"), 16)
    assert len(prepared) == 1 and driver.launched == [] and planned == []


@pytest.mark.parametrize("grid", [TOO_WIDE, lambda _args: TOO_WIDE], ids=["numbers", "callable"])
def test_a_cached_launch_too_wide_reaches_neither_the_driver_nor_a_plan(seam, monkeypatch, grid):
    """The same specialisation, launched once within the counters: the second launch takes the cached path (nothing is
    prepared again)."""
    kernel, driver, prepared, planned = seam
    x = SimpleNamespace(data_ptr=lambda: 0x1000, dtype="float16")
    launcher.launch(kernel, (4, 1, 1), x, 16)
    assert driver.launched == [(4, 1, 1)] and len(planned) == 1
    native = []
    monkeypatch.setattr(launcher, "_NATIVE", SimpleNamespace(
        fast_arg_sig_u128=launcher._NATIVE.fast_arg_sig_u128,
        cuda_launch=lambda *a: native.append(a), hip_launch=lambda *a: native.append(a),
        ze_launch=lambda *a: native.append(a)))
    with pytest.raises(LaunchTooWide, match="axis 0 has 4294967296 groups"):
        launcher.launch(kernel, grid, x, 16)
    assert len(prepared) == 1, "the second launch did not take the cached path"
    assert driver.launched == [(4, 1, 1)] and native == [] and len(planned) == 1


@pytest.mark.parametrize("how", ["bind", "run"])
def test_a_recorded_launch_asks_the_same_rule_bound_or_live(monkeypatch, how):
    """A frozen plan hands its launches to the driver itself, not through the seam: bound once
    (`prepare_launch`), or live on the stream of a capture."""
    from nbxtensor.backend import frozen_plan
    driver = _Driver()
    driver.prepare_launch = lambda _function, grid, *_rest, **_names: driver.launched.append(grid)
    monkeypatch.setattr(launcher, "active_driver", lambda: driver)
    recorded = frozen_plan._NBXLaunch(_prepared(), ("ptr", "i32"))

    def go(grid):
        if how == "bind":
            return recorded.bind(*grid, (0x1000, 16))
        return recorded.run(*grid, 0, None, None, None, None, None, 0x1000, 16)
    with pytest.raises(LaunchTooWide, match="sum_forward_kernel.*4294967296 groups"):
        go(TOO_WIDE)
    assert driver.launched == []
    go((4, 1, 1))
    assert driver.launched == [(4, 1, 1)]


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
