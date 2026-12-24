"""Run by `test_no_batched_product_contradicts_an_assumption_of_its_kernel` in a child process started with
TRITON_INTERPRET=1 (Triton's interpreter is chosen when Triton is imported, never in the test's process): the library's
own batched products on host tensors, their kernel launched on the same memory as torch CPU buffers at one
configuration. The interpreter evaluates each `tl.assume` of the kernel and refuses a false one.

One JSON line per case of `_batched_product_cases.CASES`: the inner steps of the launch and those of the same product of
row-major copies, whether the bytes are the latter's, the distance to numpy's, and the refusal if there is one."""
import ctypes
import json
import os
import types

import numpy as np

from _batched_product_cases import CASES, W, case
from nbxtensor.tensor import Tensor

KERNEL = W.baddbmm_kernel
STEPS = [KERNEL.fn.fn.__code__.co_varnames.index(f"stride_{x}") for x in ("am", "ak", "bk", "bn", "om", "on")]
seen = []


def _buffer(x):
    """The memory a host tensor shows, from its first element to its last, as a torch buffer."""
    import torch
    n = 1 + sum((d - 1) * s for d, s in zip(x.shape, x.stride()))
    return torch.from_numpy(np.ctypeslib.as_array(ctypes.cast(x.data_ptr(), ctypes.POINTER(ctypes.c_float)), (n,)))


class Pinned:
    """The tuned kernel launched at its first configuration."""

    def __getitem__(self, grid):
        def launch(*args, **kwargs):
            seen.append([int(args[i]) for i in STEPS])
            args = [_buffer(x) if isinstance(x, Tensor) else x for x in args]
            return KERNEL.fn[grid](*args, **dict(kwargs, **KERNEL.configs[0].kwargs))
        return launch


def _laid(x):
    """`Tensor.contiguous` without its tuned copy kernel: the values laid row-major by numpy."""
    if x.is_contiguous():
        return x
    held = np.lib.stride_tricks.as_strided(_buffer(x).numpy(), tuple(x.shape), tuple(4 * s for s in x.stride()))
    return Tensor.from_numpy(np.ascontiguousarray(held))


def main():
    if os.environ.get("TRITON_INTERPRET") != "1":
        raise SystemExit("_batched_product_interpreter_run.py: run me with TRITON_INTERPRET=1 (the test does)")
    Tensor.contiguous = _laid
    W.baddbmm_kernel = Pinned()
    W.set_device = lambda *_a: None
    W._gemm_unit_tile = lambda *_a: None
    W._core = types.SimpleNamespace(**dict(vars(W._core), _ensure_cuda=lambda t: t,
                                           _autotune_headroom_guard=lambda f: f,
                                           _compute=lambda: types.SimpleNamespace(native_bf16=True)))
    _empty = W._nt.empty
    W._nt = types.SimpleNamespace(**dict(vars(W._nt),
                                         empty=lambda shape, device=None, dtype=None: _empty(shape, dtype, "cpu")))

    for name in CASES:
        run, a, b = case(name)
        seen.clear()
        row = {"name": name}
        try:
            got = run(Tensor.from_numpy).numpy()
            row["steps"] = seen[0]
            full = W.bmm(Tensor.from_numpy(a), Tensor.from_numpy(b)).numpy()
            row["row_major_steps"] = seen[1]
            row["same_bytes"] = got.tobytes() == full.tobytes()
            row["off"] = float(np.abs(got - np.matmul(a, b)).max())
        except Exception as e:
            row["refused"] = f"{type(e).__name__}: {e}"[-300:]
            row["steps"] = seen[0] if seen else None
        print(json.dumps(row), flush=True)


if __name__ == "__main__":
    main()
