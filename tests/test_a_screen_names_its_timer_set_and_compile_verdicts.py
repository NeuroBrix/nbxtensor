"""Each screen writes, in its debug log, the candidates it hands to the timer and each candidate's compile verdict,
sorted, so that a sweep at one compile child and a sweep at N compare line for line (the compile pool's proof: the
same set and the same verdicts at every width)."""
import ctypes
import logging

import numpy as np
import pytest
import triton

from nbxtensor.backend import compile_bound as CB
from nbxtensor.backend import launcher as L


@pytest.fixture(autouse=True)
def _host_buffers(monkeypatch):
    monkeypatch.setattr(L, "_writable_buffers", lambda values: [(v.ctypes.data, v.nbytes, "fp32") for v in values[1:]])
    monkeypatch.setattr(L, "_snapshot", lambda bufs: [ctypes.string_at(a, n) for a, n, _ in bufs])
    monkeypatch.setattr(L, "_restore", lambda bufs, shots: [ctypes.memmove(a, b, n) for (a, n, _), b in zip(bufs, shots)])


class _Kernel:
    compiles_nothing = True

    def run(self, x, out, B=1, **kw):
        if B == 4:
            raise RuntimeError("the backend refuses this tile")
        np.copyto(out, x)


def _tuner():
    t = type("Tuner", (), {})()
    x, out = np.arange(64, dtype=np.float32), np.zeros(64, dtype=np.float32)
    t.base_fn, t.fn, t.arg_names, t.nargs = _Kernel(), _Kernel(), ["x", "out"], {"x": x, "out": out}
    t.__kernel_name__ = "verdict_probe_kernel"    # its own identity (`kernel_identity`): both lines name it
    return t


def test_the_set_and_the_verdicts_are_logged_sorted(monkeypatch, caplog):
    configs = [triton.Config({"B": b}, num_warps=4) for b in (8, 1, 2, 4)]

    def precompile(fn, args, kwargs):
        if kwargs["B"] == 8:
            raise CB.CompileUnbounded("B 8 did not end within the bound")
    monkeypatch.setattr(CB, "precompile", precompile)
    with caplog.at_level(logging.DEBUG, logger=L.__name__):
        kept = L.screen_configs(_tuner(), configs, ("k", 1))
    lines = {r.getMessage().split("]")[0] + "]": r.getMessage() for r in caplog.records}
    verdicts = lines["[AUTOTUNE_SCREEN_VERDICTS]"]
    assert "verdict_probe_kernel at key ('k', 1)" in verdicts
    for b, said in ((1, "ran"), (2, "ran"), (4, "refused"), (8, "excluded by the bound")):
        assert f"B: {b}" in verdicts and said in verdicts
    assert verdicts.index("B: 1") < verdicts.index("B: 2") < verdicts.index("B: 4") < verdicts.index("B: 8")
    timer = lines["[AUTOTUNE_SCREEN_SET]"]
    assert "verdict_probe_kernel at key ('k', 1)" in timer
    assert "B: 8" not in timer and all(f"B: {b}" in timer for b in (1, 2, 4))
    import ast
    assert sorted(str(c) for c in kept) == ast.literal_eval(timer.split("to the timer ", 1)[1])
