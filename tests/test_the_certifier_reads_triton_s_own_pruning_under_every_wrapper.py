"""The library's wrappers of `Autotuner.prune_configs` form ONE chain that every reader walks.

The launcher's screen wraps Triton's prune and marks itself (`_nbx_screened`, `_nbx_upstream`); the bounded prune
(`autotune_refusals.install`) wraps that in turn. Before, the outer wrapper carried neither marker: the certifier's
`autotune_harness.candidate_configs` then read the whole chain instead of Triton's own pruning (certifying over the
screen's survivors and leaving the sweep's bookkeeping on the tuner), and the launcher's guard no longer saw its screen.
Host only: Triton's `Autotuner` with its prune and bench stood in."""
import inspect

import pytest
import triton
from triton.runtime.autotuner import Autotuner

from nbxtensor.ops import autotune_harness as H
from nbxtensor.ops import autotune_refusals as R


def _kernel_fn(x, n):
    """The Python function a `@triton.jit` wraps."""


class _Kernel:
    __name__ = "chain_probe_kernel"
    arg_names = ["x", "n"]

    def __init__(self):
        self.fn = _kernel_fn

    def run(self, *args, **kw):
        pass


@pytest.fixture
def chain(monkeypatch):
    """Triton's own prune, the launcher's screen above it, then the library's install: what a run wires."""
    def triton_own(self, kwargs, *rest):
        return list(self.configs)

    def screen(self, kwargs, *rest):
        return list(triton_own(self, kwargs, *rest))[:1]       # the screen keeps fewer than Triton
    screen._nbx_screened = True
    screen._nbx_upstream = triton_own

    def bench(self, *args, config=None, **kwargs):
        return [1.0]
    monkeypatch.setattr(Autotuner, "prune_configs", screen)
    monkeypatch.setattr(Autotuner, "_bench", bench)
    assert R.install()
    return triton_own


def _tuner():
    k = _Kernel()
    configs = [triton.Config({"BLOCK": b}, num_warps=4) for b in (32, 64, 128)]
    return Autotuner(k, k.arg_names, configs, ["n"], None, None)


def test_the_certifier_reads_triton_s_own_pruning_after_install(chain):
    tuner = _tuner()
    got = H.candidate_configs(tuner, {})
    assert [c.kwargs["BLOCK"] for c in got] == [32, 64, 128], "the certifier read the screen's survivors"
    assert not hasattr(tuner, "_nbx_pruned"), "a certification call left the sweep's bookkeeping on the tuner"


def test_the_outer_wrapper_keeps_the_screen_s_marks(chain):
    outer = Autotuner.prune_configs
    assert getattr(outer, "_nbx_screened", False), "the launcher's guard no longer sees its screen"
    assert R.upstream_prune(outer) is chain


def test_a_second_install_wraps_nothing_twice(chain, monkeypatch):
    first = Autotuner.prune_configs
    monkeypatch.setattr(Autotuner, "_bench", lambda self, *a, config=None, **k: [1.0])   # past the bench guard
    assert R.install()
    assert Autotuner.prune_configs is first


def test_a_launch_whose_arguments_skip_one_is_refused_before_the_bounded_compile(chain, monkeypatch):
    asked = []
    monkeypatch.setattr(R, "_bounded_prune", R._bounded_prune)
    from nbxtensor.backend import compile_bound as CB
    monkeypatch.setattr(CB, "precompile", lambda *a: asked.append(a))
    tuner = _tuner()
    tuner.nargs = {"n": 1}                                    # "x" missing before "n": positions would shift
    with pytest.raises(ValueError, match="skip 'x'"):
        R._bounded_prune(lambda t, k: t.configs[:1], tuner, {})
    assert asked == []
    tuner.nargs = {"x": 0, "n": 1}
    R._bounded_prune(lambda t, k: t.configs[:1], tuner, {})
    assert asked and asked[0][1] == (0, 1)


def test_the_certifier_walks_the_chain_and_reads_no_single_marker():
    src = inspect.getsource(H.candidate_configs)
    assert "upstream_prune" in src
