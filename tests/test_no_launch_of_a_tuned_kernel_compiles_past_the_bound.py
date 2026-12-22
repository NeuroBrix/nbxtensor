"""Every launch path of a tuned kernel that reaches Triton's compile goes through the bounded compile first
(`compile_bound.precompile`), and a candidate that cannot compile within the bound is never launched.

- Every candidate the timer was handed excluded by the bound: before, Triton took `min` over timings all `inf` and
  launched the first, compiling it in-process with no bound. Now the kernel is refused by name, nothing launched.
- The prune leaves ONE config: Triton launches it with no timing, so before with no bounded compile. Now it compiles
  under the bound first, and one that overruns is refused by name, never launched.
Host only: a real Triton `Autotuner` around a stand-in kernel whose `run` records each launch; the bounded compile is
stood in per candidate (no device, no worker)."""
import pytest
import triton
from triton.runtime.autotuner import Autotuner

from nbxtensor.backend import compile_bound as CB
from nbxtensor.ops import autotune_refusals as R


def bound_probe_kernel(x, n):
    """The Python function a `@triton.jit` wraps (Triton's tuner walks `.fn` down to it for its name)."""


bound_probe_kernel.__kernel_name__ = "bound_probe.launch"      # the identity a kernel declares (`kernel_identity`)


class _Kernel:
    """A stand-in for a `@triton.jit` function: its launches recorded, nothing compiled."""
    __name__ = "bound_probe_kernel"
    arg_names = ["x", "n"]

    def __init__(self):
        self.fn = bound_probe_kernel
        self.launched = []

    def run(self, *args, BLOCK=None, **kw):
        self.launched.append(BLOCK)


def _tuner(blocks, prune=None):
    k = _Kernel()
    configs = [triton.Config({"BLOCK": b}, num_warps=4) for b in blocks]
    prune_by = {"early_config_prune": prune} if prune is not None else None
    t = Autotuner(k, k.arg_names, configs, ["n"], None, None, prune_configs_by=prune_by)
    return t, k


@pytest.fixture(autouse=True)
def _installed(monkeypatch):
    assert R.install()
    asked = []

    def precompile(kernel, args, kwargs):
        asked.append(kwargs.get("BLOCK"))
        if kwargs.get("BLOCK") in _OVER:
            raise CB.CompileUnbounded(f"BLOCK={kwargs['BLOCK']}: the candidate's compile did not end within 120 s")
    monkeypatch.setattr(CB, "precompile", precompile)
    _OVER.clear()
    yield asked


_OVER = set()


def test_every_candidate_excluded_refuses_the_kernel_and_launches_none(_installed):
    _OVER.update({32, 64})
    t, k = _tuner([32, 64])
    with pytest.raises(CB.CompileUnbounded, match="bound_probe_kernel: no candidate the timer can launch"):
        t.run(object(), 7)
    assert k.launched == []
    assert sorted(_installed) == [32, 64]           # both asked under the bound, neither compiled outside it


def test_the_one_config_the_prune_leaves_compiles_under_the_bound_before_its_launch(_installed):
    t, k = _tuner([32, 64], prune=lambda configs, nargs, **kw: configs[:1])
    t.run(object(), 8)
    assert _installed == [32] and k.launched == [32]


def test_the_one_config_the_prune_leaves_is_refused_by_name_when_it_overruns(_installed):
    _OVER.add(32)
    t, k = _tuner([32, 64], prune=lambda configs, nargs, **kw: configs[:1])
    with pytest.raises(CB.CompileUnbounded, match="BLOCK=32"):
        t.run(object(), 9)
    assert k.launched == []


# --- a probe that compiles a candidate to read its cost (the flash tile's shared memory) -----------------------------
class _Compiled(Exception):
    """Raised by the stood-in compile: the launcher reached Triton's compile."""


def _launcher_stood_in(monkeypatch):
    from nbxtensor.backend import launcher as L
    from nbxtensor.backend import runtime as RT
    cache = {}
    monkeypatch.setattr(L._triton_floor, "ensure", lambda: None)
    monkeypatch.setattr(L, "_binder", lambda k: (cache, None, None))
    monkeypatch.setattr(L, "_bind", lambda k, a, kw: (dict(kw), {}, (kw.get("BLOCK"),), {}))
    # the launcher's own copy, kept from the process's first real launch: Triton's module is not read again
    monkeypatch.setattr(L, "_COMPUTE_CACHE_KEY", lambda kc, spec, opts: ("key",) + tuple(spec))
    monkeypatch.setattr(RT, "_cached_device_idx", lambda: 0)

    def compile_(*a):
        raise _Compiled()
    monkeypatch.setattr(L, "_compile", compile_)
    return L, cache


def test_every_first_compile_in_prepare_is_under_the_bound_first_and_never_past_it(monkeypatch, _installed):
    L, cache = _launcher_stood_in(monkeypatch)
    k = _Kernel()
    with pytest.raises(_Compiled):
        L.prepare(k, (1,), {"BLOCK": 16})
    assert _installed == [16]                       # asked under the bound before Triton's compile
    _OVER.add(32)
    with pytest.raises(CB.CompileUnbounded, match="BLOCK=32"):
        L.prepare(k, (1,), {"BLOCK": 32})                      # refused: Triton's compile never reached
    _installed.clear()
    with pytest.raises(_Compiled):
        L.prepare(k, (1,), {"BLOCK": 64})                      # a decided setting's first launch: asked too
    assert _installed == [64]
    _installed.clear()
    cache[(( 128,), (), 0)] = "prepared"
    assert L.prepare(k, (1,), {"BLOCK": 128})[0] == "prepared"
    assert _installed == []                         # a hit costs nothing more
