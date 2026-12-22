"""On Metal, a row sum over 2**24 rows is right or refused by name, never wrong (card 3715).

Before the refusal, `sum(x, -1)` over [16 777 216, 8] in fp16 returned 16.3 million wrong rows: the sweep kept the
candidate whose 2**32 threads wrapped to none. The second test checks the rule's claim that the bound is PER AXIS:
the same 2**32 threads spread over two axes run every program.
"""
from __future__ import annotations

import sys

import numpy as np
import pytest

if sys.platform != "darwin":
    pytest.skip("Metal only", allow_module_level=True)
triton = pytest.importorskip("triton")
import triton.language as tl  # noqa: E402

import nbxtensor  # noqa: E402
from nbxtensor import DType, Tensor  # noqa: E402
from nbxtensor.backend import launcher  # noqa: E402


def _x(rows):
    return (np.random.default_rng(3715).standard_normal((rows, 8)) * 0.1).astype(np.float16)


def test_the_wrapped_candidate_itself_is_refused_by_name():
    """The candidate the sweep kept: one row a program, 8 warps, over 2**24 rows - 2**32 threads on axis 0."""
    from nbxtensor._impl.ops.sum import sum_forward_kernel
    from nbxtensor.errors import LaunchTooWide
    rows = 1 << 24
    x = Tensor.from_numpy(_x(rows))
    out = nbxtensor.empty(rows, dtype=DType.float32)
    with pytest.raises(LaunchTooWide, match="grid axis 0 has 16777216 groups of 256 threads"):
        launcher.launch(sum_forward_kernel.fn, (rows, 1, 1), x, out, rows, 8, rows, 8, 8, 1,
                        BLOCK_SIZE_BATCH=1, BLOCK_SIZE_FEAT=64, num_warps=8)


def test_a_fresh_sweep_of_the_row_sum_over_2_24_rows_is_right(monkeypatch, tmp_path):
    """No certificate and no kept winner (an empty replay cache): the sweep runs, scores the wrapped candidates out,
    and the sum is right."""
    from nbxtensor._impl.ops.sum import sum_forward_kernel
    monkeypatch.setenv("NBX_AUTOTUNE_CERTIFIED", "off")
    monkeypatch.setenv("NEUROBRIX_REPLAY_CACHE", str(tmp_path))
    sum_forward_kernel.cache.clear()
    rows = 1 << 24
    x = _x(rows)
    got = np.asarray(nbxtensor.sum(Tensor.from_numpy(x), -1).numpy()).astype(np.float64)
    want = x.astype(np.float64).sum(-1)
    wrong = int((np.abs(got - want) > 1e-2).sum())
    assert wrong == 0, f"{wrong} of {rows} rows wrong"
    timed = getattr(sum_forward_kernel, "configs_timings", None) or {}
    assert timed and any(t == float("inf") or (isinstance(t, (list, tuple)) and t[0] == float("inf"))
                         for t in timed.values()), "the sweep did not run, or scored no candidate out"


def test_the_wrapped_winner_a_user_s_cache_kept_is_swept_again(monkeypatch, tmp_path, library_log):
    """The setting the sweep of before the refusal kept, in the tuner as a replay cache puts it there: the sum answers,
    right, and the setting is gone."""
    from nbxtensor._impl.ops.sum import sum_forward_kernel
    from nbxtensor.ops import autotune_cache as AC
    monkeypatch.setenv("NBX_AUTOTUNE_CERTIFIED", "off")
    monkeypatch.setenv("NEUROBRIX_REPLAY_CACHE", str(tmp_path))
    rows = 1 << 24
    x = _x(rows)
    nbxtensor.sum(Tensor.from_numpy(x), -1)                         # the key this launch forms
    key = next(k for k in sum_forward_kernel.cache if k[0] == rows)
    wrapped = next(c for c in sum_forward_kernel.configs
                   if rows // c.kwargs["BLOCK_SIZE_BATCH"] * 32 * c.num_warps >= 1 << 32)
    sum_forward_kernel.cache[key] = wrapped
    got = np.asarray(nbxtensor.sum(Tensor.from_numpy(x), -1).numpy()).astype(np.float64)
    assert int((np.abs(got - x.astype(np.float64).sum(-1)) > 1e-2).sum()) == 0
    assert AC.config_to_dict(sum_forward_kernel.cache[key]) != AC.config_to_dict(wrapped)
    assert "is refused at launch and thrown away" in library_log()


def _ours(fn):
    fn.__module__ = "nbxtensor.tests"
    return triton.jit(fn)


def _count_programs(o):
    """o[program] = 1 for every (axis-0, axis-1) program: a program the dispatch dropped leaves its zero."""
    p = tl.program_id(0) * tl.num_programs(1) + tl.program_id(1)
    tl.store(o + p, 1)


def test_2_32_threads_over_two_axes_run_every_program():
    kernel = _ours(_count_programs)
    g0, g1 = 1 << 23, 2                          # 256 threads a group (8 warps): 2**31 per axis, 2**32 in all
    out = nbxtensor.zeros(g0 * g1, dtype=DType.int32)
    launcher.launch(kernel, (g0, g1, 1), out, num_warps=8)
    ran = np.asarray(out.numpy())
    assert int(ran.sum()) == g0 * g1, f"{g0 * g1 - int(ran.sum())} programs never ran"
