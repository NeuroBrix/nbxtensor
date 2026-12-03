"""aten's contract for scatter, scatter_add, scatter_reduce, gather and index_add is 0 <= index < size along `dim`
(unlike index_select, a negative index is NOT counted from the end). An index outside it is refused BY NAME: the
kernels wrote past the output (scatter family), read past the input (gather) or dropped the source row silently
(index_add). Each op runs with an index of `size`, of -1 and of -size-1 in a child process (a CUDA device assert ends
the context: the next sync raises), and the child's output names the op's contract. Each kernel's literal is pinned
equal to its module constant (a @jit body reads no module global, so the kernel repeats it)."""
import ast
import inspect
import os
import subprocess
import sys
import textwrap

import pytest

OPS = ["scatter", "scatter_add", "scatter_reduce_sum", "scatter_reduce_amax", "scatter_reduce_amin",
       "scatter_reduce_amax_without_self", "gather", "index_add"]
NAMES = {"scatter": "scatter: index out of range", "scatter_add": "scatter_add: index out of range",
         "gather": "gather: index out of range", "index_add": "index_add: index out of range"}


def _name(op):
    """The contract the FIRST kernel the op launches names: scatter_reduce's sum runs the scatter_add kernel, and
    without include_self the identity is written first by the scatter kernel, which meets the bad index first."""
    if op == "scatter_reduce_sum":
        return NAMES["scatter_add"]
    if op.endswith("without_self"):
        return NAMES["scatter"]
    return NAMES.get(op, "scatter_reduce: index out of range")


def _accelerator():
    from nbxtensor.memory.allocator import DeviceAllocator
    if DeviceAllocator.device_count() == 0:
        pytest.skip("no accelerator on this machine")


_CHILD = textwrap.dedent('''
    import sys
    import numpy as np
    from nbxtensor.tensor import NBXTensor
    from nbxtensor.ops.index_wrappers import scatter_wrapper, scatter_add_wrapper, gather_wrapper, index_add_wrapper
    from nbxtensor.ops.reduction_wrappers import scatter_reduce_wrapper
    op, bad = sys.argv[1], int(sys.argv[2])
    size = 6
    x = NBXTensor.from_numpy(np.arange(4 * size, dtype=np.float32).reshape(4, size))
    idx = np.zeros((4, 3), dtype=np.int64)
    idx[2, 1] = bad                               # one lane out of range
    src = NBXTensor.from_numpy(np.ones((4, 3), dtype=np.float32))
    index = NBXTensor.from_numpy(idx)
    if op == "scatter":
        out = scatter_wrapper(x, 1, index, src)
    elif op == "scatter_add":
        out = scatter_add_wrapper(x, 1, index, src)
    elif op.startswith("scatter_reduce_"):
        mode = op.split("_")[2]
        out = scatter_reduce_wrapper(x, 1, index, src, mode, include_self=not op.endswith("without_self"))
    elif op == "gather":
        out = gather_wrapper(x, 1, index)
    else:
        ia = np.array([0, bad, 1], dtype=np.int64)
        out = index_add_wrapper(x, 1, NBXTensor.from_numpy(ia), NBXTensor.from_numpy(np.ones((4, 3), np.float32)))
    out.numpy()
    from nbxtensor.memory.allocator import DeviceAllocator
    DeviceAllocator.sync_device()
    print("NOT REFUSED")
''')


@pytest.mark.parametrize("bad", ["size", "-1", "-size-1"])
@pytest.mark.parametrize("op", OPS)
def test_an_index_out_of_range_is_refused_by_name(op, bad):
    _accelerator()
    value = {"size": 6, "-1": -1, "-size-1": -7}[bad]
    r = subprocess.run([sys.executable, "-c", _CHILD, op, str(value)], capture_output=True, text=True, timeout=600,
                       env=dict(os.environ))
    said = r.stdout + r.stderr
    assert "NOT REFUSED" not in said, f"{op} with index {value} ran to the end:\n{said[-2000:]}"
    assert r.returncode != 0, said[-2000:]
    assert _name(op) in said, f"{op} with index {value} failed without naming its contract:\n{said[-2000:]}"


def _literals(fn):
    """The string literals passed to tl.device_assert in the kernel's source."""
    tree = ast.parse(textwrap.dedent(inspect.getsource(fn.fn if hasattr(fn, "fn") else fn)))
    return [n.args[1].value for n in ast.walk(tree) if isinstance(n, ast.Call)
            and ast.unparse(n.func).endswith("device_assert") and len(n.args) > 1]


def test_each_kernel_names_its_module_constant():
    from nbxtensor.ops import gather_op, index_add, scatter_op
    pairs = [(scatter_op.scatter_kernel, scatter_op.SCATTER_OOB),
             (scatter_op.scatter_add_kernel, scatter_op.SCATTER_ADD_OOB),
             (scatter_op.scatter_reduce_amax_kernel, scatter_op.SCATTER_REDUCE_OOB),
             (scatter_op.scatter_reduce_amin_kernel, scatter_op.SCATTER_REDUCE_OOB),
             (gather_op.gather_kernel, gather_op.GATHER_OOB),
             (index_add.index_add_gather_kernel, index_add.INDEX_ADD_OOB)]
    for kernel, const in pairs:
        assert _literals(kernel) == [const], (kernel, _literals(kernel), const)
