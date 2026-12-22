"""A sweep's candidate is compiled in a worker that has no device. The worker imports the kernel's module itself.

What these tests do if the code is wrong: a kernel written beside the caller's script (a user's `kernels.py`) kills
the worker on ModuleNotFoundError, though the caller imported it; a kernel of the script itself (`__main__`) is looked
for in the worker's own program; and a worker that died of a Python error reads "killed by signal 9", the signal its
parent sent it while it was ending."""
import sys
import types

import pytest

from nbxtensor._impl.ops import ew_proof_child as E
from nbxtensor.backend import compile_bound as CB
from nbxtensor.backend import compile_pool

pytest.importorskip("triton")

KERNEL = """import triton
import triton.language as tl


@triton.jit
def one(out_ptr):
    tl.store(out_ptr, 1.0)
"""


@pytest.fixture
def module(tmp_path, monkeypatch):
    (tmp_path / "kernels_beside_the_script.py").write_text(KERNEL)
    monkeypatch.syspath_prepend(str(tmp_path))
    import kernels_beside_the_script as m
    yield m
    sys.modules.pop("kernels_beside_the_script")


def test_the_spec_carries_the_caller_s_import_path_and_the_worker_reads_it(module, tmp_path, monkeypatch):
    from nbxtensor.backend import launcher
    assert CB._named(module.one)
    spec, _key = CB.spec_of(module.one, (), {})
    (tmp_path / "compile.pkl").write_bytes(spec)
    monkeypatch.setattr(sys, "path", [p for p in sys.path if p != str(tmp_path)])      # the worker's own path
    monkeypatch.delitem(sys.modules, "kernels_beside_the_script")
    built = []
    monkeypatch.setattr(launcher, "compile_only", lambda kernel, args, kwargs: built.append(kernel.__name__))
    monkeypatch.delenv(CB.COMPILE_CHILD, raising=False)
    CB.compile_in_worker(str(tmp_path))
    assert built == ["one"]
    before = list(sys.path)
    CB.compile_in_worker(str(tmp_path))                  # a second candidate adds nothing to the worker's path
    assert sys.path == before


def test_the_real_worker_compiles_it(module, needs_device, monkeypatch, tmp_path):
    import numpy as np
    from nbxtensor.tensor import Tensor
    monkeypatch.setenv("TRITON_CACHE_DIR", str(tmp_path / "triton"))
    child = compile_pool._CompileChild()
    spec, key = CB.spec_of(module.one, (Tensor.from_numpy(np.zeros(1, np.float32)),), {})
    try:
        CB.ask_and_settle(str(tmp_path), module.one, {}, spec, key, 120.0, child)
        assert CB.settled(key) is True
    finally:
        CB._SETTLED.pop(key, None)
        child.close()


def test_a_kernel_of_the_main_script_is_never_named_to_a_worker(module, monkeypatch):
    main = types.ModuleType("__main__")
    main.__spec__ = module.__spec__                      # `python -m package.script` gives `__main__` a spec
    main.one = module.one
    monkeypatch.setitem(sys.modules, "__main__", main)
    monkeypatch.setattr(module.one.fn, "__module__", "__main__")
    module.one.__dict__.pop("_nbx_named", None)
    assert CB._named(module.one) is False


def _worker(monkeypatch, program):
    """A `_Worker` whose process is `program`, which reads its job and never replies."""
    import subprocess
    import tempfile
    w = E._Worker()

    def start():
        w.err = tempfile.TemporaryFile("w+")
        w.proc = subprocess.Popen([sys.executable, "-c", program], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                  stderr=w.err, text=True)
    monkeypatch.setattr(w, "_start", start)
    return w


CLOSES = "import os, sys, time; sys.stdin.readline(); os.close(1); "


def test_a_worker_that_is_ending_gives_its_own_exit_code(monkeypatch):
    w = _worker(monkeypatch, CLOSES + "time.sleep(0.5); raise ValueError('the real reason')")
    code, text = w.ask({"mode": "x"}, timeout=30)
    w.kill()
    assert code == 1 and "the real reason" in text, (code, text)


def test_a_worker_that_closed_its_pipe_and_never_ends_is_killed(monkeypatch):
    monkeypatch.setattr(E, "_DYING_SECONDS", 0.2)
    w = _worker(monkeypatch, CLOSES + "time.sleep(60)")
    code, _text = w.ask({"mode": "x"}, timeout=30)
    w.kill()
    assert code != 0 and code != E.TIMED_OUT, code
