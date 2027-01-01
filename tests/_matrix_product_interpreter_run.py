"""Run by `test_no_matrix_product_contradicts_an_assumption_of_its_kernel` (and, for the cases of `_product_shape_cases`,
`test_a_product_reads_no_operand_past_its_end`: `shapes` as the argument) in a child process started with
TRITON_INTERPRET=1 (Triton's interpreter is chosen when Triton is imported, never in the test's process): the
library's own products on host tensors, on a machine with a card or with none, their kernel launched on the same
memory as NumPy CPU buffers at one configuration. The interpreter evaluates each `tl.assume` of the kernel and refuses
a false one.

One JSON line per case of `_matrix_product_cases.CASES`: the inner steps of each launch and those of the same product of
row-major copies, whether the bytes are the latter's, the distance to numpy's, and the refusal if there is one."""
import ctypes
import json
import os
import sys
import types

import numpy as np

from _interp_buffer import _InterpBuffer
from _matrix_product_cases import CASES, W, case
from _product_shape_cases import SHAPE_CASES, shape_case
from nbxtensor.tensor import Tensor

seen = []


def _placed(x):
    return Tensor.from_numpy(x, device="cpu")


def _buffer(x):
    """The memory a host tensor shows, from its first element to its last, as a NumPy interpreter buffer."""
    n = 1 + sum((d - 1) * s for d, s in zip(x.shape, x.stride()))
    return _InterpBuffer(np.ctypeslib.as_array(ctypes.cast(x.data_ptr(), ctypes.POINTER(ctypes.c_float)), (n,)))


class Pinned:
    """A tuned kernel launched at its first configuration (one that is not tuned: at its caller's)."""

    def __init__(self, kernel, *steps):
        self.kernel, self.configs = kernel, getattr(kernel, "configs", None)
        self.steps = [kernel.fn.fn.__code__.co_varnames.index(f"stride_{x}")
                      for x in (("am", "ak", "bk", "bn") + steps if steps else ())]

    def __getitem__(self, grid):
        def launch(*args, **kwargs):
            seen.append([int(args[i]) for i in self.steps])
            args = [_buffer(x) if isinstance(x, Tensor) else x for x in args]
            if self.configs is None:
                return self.kernel[grid](*args, **kwargs)
            tile = self.configs[0].kwargs
            return self.kernel.fn[grid(tile) if callable(grid) else grid](*args, **dict(kwargs, **tile))
        return launch


def _laid(x):
    """`Tensor.contiguous` without its tuned copy kernel: the values laid row-major by numpy."""
    if x.is_contiguous():
        return x
    held = np.lib.stride_tricks.as_strided(_buffer(x).numpy(), tuple(x.shape), tuple(4 * s for s in x.stride()))
    return _placed(np.ascontiguousarray(held))


def _on_the_interpreter():
    """The products' kernels on host memory, no device asked for."""
    if os.environ.get("TRITON_INTERPRET") != "1":
        raise SystemExit("_matrix_product_interpreter_run.py: run me with TRITON_INTERPRET=1 (the test does)")
    Tensor.contiguous = _laid
    W.baddbmm_kernel = Pinned(W.baddbmm_kernel, "om", "on")
    W.matmul_kernel, W.addmm_kernel = (Pinned(k, "cm", "cn") for k in (W.matmul_kernel, W.addmm_kernel))
    W._lk = types.SimpleNamespace(**dict(vars(W._lk), gemv_takes=lambda a, b, M: M <= 4))
    W.set_device = lambda *_a: None
    W._gemm_unit_tile = lambda *_a: None
    # the interpreter's kernels read host memory: the library's refusal of a host operand is not theirs
    W._core = types.SimpleNamespace(**dict(vars(W._core), _ensure_cuda=lambda t: t, refuse_apart=lambda *_a, **_k: None,
                                           _autotune_headroom_guard=lambda f: f,
                                           _compute=lambda: types.SimpleNamespace(native_bf16=True)))
    W._nt = types.SimpleNamespace(**dict(                    # every product here is one of fp32 operands
        vars(W._nt), empty=lambda shape, device=None, dtype=None: _placed(np.empty(shape, np.float32))))


def _by_shape():
    """One JSON line per case of `_product_shape_cases`: the values, or the refusal."""
    from nbxtensor._impl.ops import elementwise_wrappers
    elementwise_wrappers.addr_kernel = Pinned(elementwise_wrappers.addr_kernel)
    elementwise_wrappers.set_device, elementwise_wrappers._nt, elementwise_wrappers._core = W.set_device, W._nt, W._core
    W.addmv_kernel = Pinned(W.addmv_kernel)
    W._gemv_vec.gemv_vec_kernel = Pinned(W._gemv_vec.gemv_vec_kernel)
    W._gemv_vec.gemv_rows_kernel = Pinned(W._gemv_vec.gemv_rows_kernel)
    W.certified_config = lambda kernel, _args, _kwargs: kernel.configs[0]
    for name in ("dot_kernel_small", "dot_kernel_partial", "dot_kernel_reduce"):
        setattr(W, name, Pinned(getattr(W, name)))
    for name in SHAPE_CASES:
        row = {"name": name}
        try:
            row["values"] = shape_case(name)[0](_placed).numpy().tolist()
        except Exception as e:
            row["refused"] = f"{type(e).__name__}: {e}"[-300:]
        print(json.dumps(row), flush=True)


def main():
    _on_the_interpreter()
    if sys.argv[1:] == ["shapes"]:
        return _by_shape()
    for name in CASES:
        run, row_major, product = case(name)
        seen.clear()
        row = {"name": name}
        try:
            got = run(_placed).numpy()
            row["steps"] = list(seen)
            seen.clear()
            full = row_major(_placed).numpy()
            row["row_major_steps"] = list(seen)
            row["same_bytes"] = got.tobytes() == full.tobytes()
            row["off"] = float(np.abs(got - product).max())
        except Exception as e:
            row["refused"] = f"{type(e).__name__}: {e}"[-300:]
            row["steps"] = list(seen)
        print(json.dumps(row), flush=True)


if __name__ == "__main__":
    main()
