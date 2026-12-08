"""A sweep candidate whose compile did not end within the profile's bound is excluded from the screen AND from what the
screen hands Triton's timer, on every return. Before, when fewer than two candidates ran, the screen handed back the
whole list, the excluded ones included, and the timer compiled one in-process with no bound, inside the compiler where
no alarm reaches (a suite's routing-kernel sweep hung there, its stack dumped, 2026-12-08). When no candidate compiles
within the bound the kernel is refused by name. Host only: the screen reads and restores host buffers (its device
copies stood in by host ones), the compile stubbed per candidate."""
import ctypes

import numpy as np
import pytest
import triton


from nbxtensor.backend import compile_bound as CB
from nbxtensor.backend import launcher as L


@pytest.fixture(autouse=True)
def _host_buffers(monkeypatch):
    """The screen's buffers are host arrays: what it snapshots and restores between candidates is copied on the host."""
    monkeypatch.setattr(L, "_writable_buffers", lambda values: [(v.ctypes.data, v.nbytes, "fp32") for v in values[1:]])
    monkeypatch.setattr(L, "_snapshot", lambda bufs: [ctypes.string_at(a, n) for a, n, _ in bufs])
    monkeypatch.setattr(L, "_restore", lambda bufs, shots: [ctypes.memmove(a, b, n) for (a, n, _), b in zip(bufs, shots)])


class _Kernel:
    compiles_nothing = True                      # writes host buffers: no Triton kernel to compile
    __name__ = "bound_probe_kernel"

    def __init__(self):
        self.__kernel_name__ = "bound_probe.screen"   # the identity a kernel declares (`kernel_identity`)

    def run(self, x, out, B=1, **kw):
        np.copyto(out, x)


def _tuner():
    x = np.arange(64, dtype=np.float32)
    out = np.zeros(64, dtype=np.float32)
    t = type("Tuner", (), {})()
    t.base_fn, t.fn, t.arg_names, t.nargs = _Kernel(), _Kernel(), ["x", "out"], {"x": x, "out": out}
    return t


CONFIGS = [triton.Config({"B": b}, num_warps=4) for b in (1, 2, 4)]


def _overruns(blocks, monkeypatch):
    def precompile(kernel, args, kwargs):
        if kwargs.get("B") in blocks:
            raise CB.CompileUnbounded(f"B={kwargs['B']}: the candidate's compile did not end within 120 s")
    monkeypatch.setattr(CB, "precompile", precompile)
    monkeypatch.setattr(L, "_compile_stamp", lambda: None)


def test_with_one_candidate_left_the_timer_gets_only_that_one(monkeypatch):
    _overruns({2, 4}, monkeypatch)
    kept = L._screen_configs(_tuner(), CONFIGS, ("k", 1))
    assert [c.kwargs["B"] for c in kept] == [1]


def test_with_every_candidate_over_the_bound_the_kernel_is_refused_by_name(monkeypatch):
    _overruns({1, 2, 4}, monkeypatch)
    with pytest.raises(CB.CompileUnbounded, match="bound_probe.screen at key .*every one of the 3 was excluded"):
        L._screen_configs(_tuner(), CONFIGS, ("k", 2))


def test_with_two_candidates_left_the_vote_sees_only_those(monkeypatch):
    _overruns({4}, monkeypatch)
    kept = L._screen_configs(_tuner(), CONFIGS, ("k", 3))
    assert sorted(c.kwargs["B"] for c in kept) == [1, 2]
