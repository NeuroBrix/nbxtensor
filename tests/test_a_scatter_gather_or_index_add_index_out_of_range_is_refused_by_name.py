"""aten's contract for scatter, scatter_add, scatter_reduce, gather and index_add is 0 <= index < size along `dim`
(unlike index_select, a negative index is NOT counted from the end). An index outside it is refused BY NAME: the
kernels wrote past the output (scatter family), read past the input (gather) or dropped the source row silently
(index_add). Each op runs with an index of `size`, of -1 and of -size-1 in a child process, and the child's output
names the op's contract: the kernel stores it into the library's fault word, read at the next device-to-host read.
No bounded kernel compiles in debug mode (it would arm Triton's overflow sanitizer)."""
import ast
import inspect
import os
import subprocess
import sys
import textwrap

import pytest

OPS = ["scatter", "scatter_add", "scatter_reduce_sum", "scatter_reduce_amax", "scatter_reduce_amin",
       "scatter_reduce_amax_without_self", "gather", "index_add", "embedding", "index_select", "index_put",
       "index_put_accumulate", "index_put_accumulate_int64"]
#: ops that count a negative index from the end (torch's index_select / index_put): -1 is in range for them
WRAPS = {"index_select", "index_put", "index_put_accumulate", "index_put_accumulate_int64"}
NAMES = {"scatter": "scatter: index out of range", "scatter_add": "scatter_add: index out of range",
         "gather": "gather: index out of range", "index_add": "index_add: index out of range",
         "embedding": "embedding: index out of range", "index_select": "index_select: index out of range",
         "index_put": "index_put: index out of range",
         "index_put_accumulate": "index_put: index out of range",
         "index_put_accumulate_int64": "index_put: index out of range"}


def _name(op):
    """The op's own contract: every kernel a scatter_reduce launches (the identity's scatter, the reduction) reports
    under the scatter_reduce word."""
    return NAMES.get(op, "scatter_reduce: index out of range")


def _accelerator():
    from nbxtensor.memory.allocator import DeviceAllocator
    if DeviceAllocator.device_count() == 0:
        pytest.skip("no accelerator on this machine")


_CHILD = textwrap.dedent('''
    import sys
    import numpy as np
    from nbxtensor.tensor import Tensor
    from nbxtensor._impl.ops.index_wrappers import (scatter_wrapper, scatter_add_wrapper, gather_wrapper, index_add_wrapper,
                                              embedding, index_select_wrapper, index_put_wrapper)
    from nbxtensor._impl.ops.reduction_wrappers import scatter_reduce_wrapper
    op, bad = sys.argv[1], int(sys.argv[2])
    size = 6
    x = Tensor.from_numpy(np.arange(4 * size, dtype=np.float32).reshape(4, size))
    idx = np.zeros((4, 3), dtype=np.int64)
    idx[2, 1] = bad                               # one lane out of range
    src = Tensor.from_numpy(np.ones((4, 3), dtype=np.float32))
    index = Tensor.from_numpy(idx)
    if op == "scatter":
        out = scatter_wrapper(x, 1, index, src)
    elif op == "scatter_add":
        out = scatter_add_wrapper(x, 1, index, src)
    elif op.startswith("scatter_reduce_"):
        mode = op.split("_")[2]
        out = scatter_reduce_wrapper(x, 1, index, src, mode, include_self=not op.endswith("without_self"))
    elif op == "gather":
        out = gather_wrapper(x, 1, index)
    elif op == "embedding":
        row = {6: 4, -1: -1, -7: -5}[bad]              # the weight x holds 4 rows: 4, -1 and -5 are outside it
        out = embedding(x, Tensor.from_numpy(np.array([0, row, 1], dtype=np.int64)))
    elif op == "index_select":
        out = index_select_wrapper(x, 1, Tensor.from_numpy(np.array([0, bad, 1], dtype=np.int64)))
    elif op.startswith("index_put"):
        rows = Tensor.from_numpy(np.array([0, 4 if bad >= 0 else -5, 1], dtype=np.int64))   # 4 rows: -5 + 4 < 0
        held = np.int64 if op.endswith("int64") else np.float32      # int64: one owner per cell; float32: the atomic
        out = index_put_wrapper(Tensor.from_numpy(x.numpy().astype(held)), [rows],
                                Tensor.from_numpy(np.ones((3, size), held)), "accumulate" in op)
    else:
        ia = np.array([0, bad, 1], dtype=np.int64)
        out = index_add_wrapper(x, 1, Tensor.from_numpy(ia), Tensor.from_numpy(np.ones((4, 3), np.float32)))
    out.numpy()
    from nbxtensor.memory.allocator import DeviceAllocator
    DeviceAllocator.sync_device()
    print("NOT REFUSED")
''')


@pytest.mark.parametrize("bad", ["size", "-1", "-size-1"])
@pytest.mark.parametrize("op", OPS)
def test_an_index_out_of_range_is_refused_by_name(op, bad):
    _accelerator()
    if op in WRAPS and bad == "-1":
        pytest.skip(f"{op} counts a negative index from the end: -1 is in range")
    value = {"size": 6, "-1": -1, "-size-1": -7}[bad]
    r = subprocess.run([sys.executable, "-c", _CHILD, op, str(value)], capture_output=True, text=True, timeout=600,
                       env=dict(os.environ))
    said = r.stdout + r.stderr
    assert "NOT REFUSED" not in said, f"{op} with index {value} ran to the end:\n{said[-2000:]}"
    assert r.returncode != 0, said[-2000:]
    assert _name(op) in said, f"{op} with index {value} failed without naming its contract:\n{said[-2000:]}"


@pytest.mark.parametrize("dtype", ["float32", "int64"])
@pytest.mark.parametrize("accumulate", [False, True])
def test_index_put_into_a_tensor_of_no_row_is_refused_by_name(accumulate, dtype):
    _accelerator()
    import numpy as np
    from nbxtensor.tensor import Tensor
    from nbxtensor._impl.ops.index_wrappers import index_put_wrapper
    x, row = Tensor.from_numpy(np.zeros((0, 3), dtype)), Tensor.from_numpy(np.zeros(1, np.int64))
    with pytest.raises(IndexError, match="index_put: index out of range"):
        index_put_wrapper(x, [row], Tensor.from_numpy(np.ones((1, 3), dtype)), accumulate)


def _call(op, x, dim, index, rows):
    """`op` of `x` at `index` along `dim`, `rows` its source (none for gather)."""
    from nbxtensor.tensor import Tensor
    from nbxtensor._impl.ops import index_wrappers, reduction_wrappers
    x, index, rows = (Tensor.from_numpy(a) for a in (x, index, rows))
    if op == "gather":
        return index_wrappers.gather_wrapper(x, dim, index)
    if op.startswith("scatter_reduce_"):
        return reduction_wrappers.scatter_reduce_wrapper(x, dim, index, rows, op.split("_")[2],
                                                         include_self=not op.endswith("without_self"))
    return getattr(index_wrappers, f"{op}_wrapper")(x, dim, index, rows)


#: the operations that read or write `x` at an index along one dim
ALONG = [op for op in OPS if op.startswith("scatter") or op in ("gather", "index_add")]


@pytest.mark.parametrize("dtype", ["float32", "int64", "bool"])
@pytest.mark.parametrize("shape,dim", [((0,), 0), ((0, 3), 0), ((3, 0), 1), ((3, 0), -1), ((2, 0, 3), 1)],
                         ids=["0", "0x3", "3x0", "3x0 from the end", "2x0x3"])
@pytest.mark.parametrize("op", ALONG)
def test_an_index_into_a_dimension_of_no_element_is_refused_by_name(op, shape, dim, dtype):
    _accelerator()
    import numpy as np
    from nbxtensor.tensor import Tensor
    if op.startswith("scatter_reduce") and dtype == "bool":
        pytest.skip("a boolean reduction is not this contract's")
    rows = np.ones([2 if s == 0 else s for s in shape], dtype)
    for value in (0, -1):
        index = np.full(2 if op == "index_add" else rows.shape, value, np.int64)
        with pytest.raises((RuntimeError, IndexError), match=f"{_name(op)}: .* which holds nothing"):
            _call(op, np.zeros(shape, dtype), dim, index, rows)
    after = Tensor.from_numpy(np.arange(3, dtype=np.float32))       # refused before a launch: no fault is left behind
    assert np.array_equal((after + after).numpy(), [0, 2, 4])


@pytest.mark.parametrize("op", ALONG)
def test_nothing_to_walk_gives_the_tensor_back(op):
    _accelerator()
    import numpy as np
    for shape, dim, width in (((0, 3), 0, 0), ((4, 3), 0, 0), ((3, 0), 0, 2)):      # no index; no element, other dim
        rows = np.ones((width,) + shape[1:], np.float32)
        index = np.zeros(width if op == "index_add" else rows.shape, np.int64)
        x = np.arange(int(np.prod(shape)), dtype=np.float32).reshape(shape)
        got = _call(op, x, dim, index, rows).numpy()
        assert np.array_equal(got, rows if op == "gather" else x), (op, shape)


@pytest.mark.parametrize("rows", [4, 0])
def test_index_add_refuses_by_name_a_source_that_does_not_fit(rows):
    _accelerator()
    import numpy as np
    x = np.zeros((rows, 3), np.float32)
    for held, count in (((1, 2), 1), ((1, 3), 2), ((2, 3), 1), ((3,), 1), ((1, 3), 0)):
        with pytest.raises(RuntimeError, match="index_add along dim 0 .* take a source of shape"):
            _call("index_add", x, 0, np.zeros(count, np.int64), np.ones(held, np.float32))
    with pytest.raises(IndexError, match="index_add: the index is a vector"):
        _call("index_add", x, 0, np.zeros((1, 1), np.int64), np.ones((1, 3), np.float32))


def test_no_bounded_kernel_compiles_in_debug_mode_or_asserts():
    # debug=True keeps tl.device_assert but also arms Triton's integer-overflow sanitizer over the index
    # arithmetic; the refusal goes through the library's fault word instead, armed on every backend
    from nbxtensor._impl.ops import embedding, gather_op, index_add, index_put_op, index_select, scatter_op
    kernels = [scatter_op.scatter_kernel, scatter_op.scatter_add_kernel, scatter_op.scatter_reduce_amax_kernel,
               scatter_op.scatter_reduce_amin_kernel, gather_op.gather_kernel, index_add.index_add_gather_kernel,
               embedding.embedding_kernel, index_put_op.index_put_kernel, index_select.index_select_kernel,
               index_select.index_select_mid_kernel]
    for k in kernels:
        assert not getattr(k, "debug", False), k
        tree = ast.parse(textwrap.dedent(inspect.getsource(k.fn)))
        calls = {ast.unparse(n.func) for n in ast.walk(tree) if isinstance(n, ast.Call)}
        assert not any(c.endswith("device_assert") for c in calls), (k, calls)
        assert any(isinstance(n, ast.Name) and n.id == "FAULT_CODE" for n in ast.walk(tree)), k


def test_each_wrapper_arms_the_word_with_its_ops_contract():
    from nbxtensor.backend import faults
    from nbxtensor._impl.ops import gather_op, index_add, scatter_op
    src = inspect.getsource(__import__("nbxtensor._impl.ops.index_wrappers", fromlist=["x"]))
    src += inspect.getsource(__import__("nbxtensor._impl.ops.reduction_wrappers", fromlist=["x"]))
    for const in ("GATHER_OOB", "SCATTER_OOB", "SCATTER_ADD_OOB", "SCATTER_REDUCE_OOB", "INDEX_ADD_OOB",
                  "EMBEDDING_OOB", "INDEX_SELECT_OOB", "INDEX_PUT_OOB"):
        assert f"fault_channel({const}," in src, const
    assert faults.device_fault_code_cached_armed(gather_op.GATHER_OOB) != 0      # armed: never the disarmed 0
