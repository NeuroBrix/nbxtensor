"""The matrix product kernels assume that a step inside a matrix is above 0; only the step from one matrix to the next
may be 0 (one matrix stretched over the batch). A caller who stretches an operand with `expand` hands in a step of 0 on
every axis of one element too, and an axis of one element counts as row-major whatever its step: the library gives
it the step of a row-major matrix before the launch, and lays out a row or a column repeated inside.

On Triton's interpreter, which evaluates each `tl.assume` (a child process, `_matrix_product_interpreter_run.py`, its
tensors on the host: no card is asked for), for `bmm`, `baddbmm`, `matmul` and `linear`, batch 1 and 3, N = 1, K = 1,
M = 1, two of them and all, and for `mm` and `addmm`, the bias too, in one launch and in bands whose last holds one row:
the kernel refuses nothing, the steps are those of row-major copies, the bytes are theirs. On a device: the same bytes,
and a cost equal to what the allocator hands out.

What this test would do if the code were wrong: an operand stretched with a step of 0 on an inner axis is refused by the
interpreter ("Assume failed", red); a step other than the row-major one makes Triton compile a second kernel for the
same product (red); a repeated row walked by its step of 0 is refused (red); its copy left out of the cost, or counted
where an axis of one element needs none (red).

Without torch (the interpreter's buffers; the library never imports it) the interpreter's part skips by name."""
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from _matrix_product_cases import CASES, W, case, numbers
from nbxtensor._impl.ops import _cost as C
from nbxtensor.tensor import Tensor

HERE = Path(__file__).resolve().parent


@pytest.fixture(scope="module")
def interpreted():
    pytest.importorskip("torch", reason="Triton's interpreter reads torch CPU buffers")
    path = os.pathsep.join([str(HERE.parent / "src"), str(HERE), os.environ.get("PYTHONPATH", "")])
    child = subprocess.run([sys.executable, str(HERE / "_matrix_product_interpreter_run.py")], capture_output=True,
                           text=True, timeout=900, env=dict(os.environ, TRITON_INTERPRET="1", PYTHONPATH=path))
    assert child.returncode == 0, child.stderr[-3000:]
    rows = [json.loads(line) for line in child.stdout.splitlines() if line.startswith("{")]
    return {row["name"]: row for row in rows}


@pytest.mark.parametrize("name", list(CASES))
def test_the_kernel_s_assumptions_hold_and_the_bytes_are_those_of_row_major_copies(interpreted, name):
    row = interpreted[name]
    assert "refused" not in row, row
    assert min(map(min, row["steps"])) > 0 and row["steps"] == row["row_major_steps"]
    assert row["same_bytes"] and row["off"] < 2e-6


def _on(a):
    return Tensor.from_numpy(a).to_device(0)


@pytest.mark.usefixtures("needs_device")
@pytest.mark.parametrize("name", list(CASES))
def test_on_a_device_the_bytes_are_those_of_row_major_copies(name):
    run, row_major, _product = case(name)
    assert run(_on).numpy().tobytes() == row_major(_on).numpy().tobytes()


@pytest.mark.usefixtures("needs_device")
@pytest.mark.parametrize("shape", [(3, 1, 6), (3, 7, 1), (1, 7, 1), (1, 1, 6)])
def test_the_price_of_a_repeated_row_or_column_is_what_it_allocates(shape, counted_allocations):
    B = shape[0]
    a, b = _on(numbers(B, 5, 7)), _on(numbers(*shape)).expand(B, 7, 6)
    spec = [C.Spec(tuple(t.shape), tuple(t.stride()), t.nbx_dtype.name) for t in (a, b)]
    sizes = counted_allocations()
    W.bmm(a, b, allow_strided_b=True)
    made = list(sizes)
    want = [x.nbytes for x in W.bmm_cost(*spec, allow_strided_b=True).buffers]
    assert want == [B * 7 * 6 * 4, B * 5 * 6 * 4]
    assert [n for n in made if n in want] == want and sum(made) - sum(want) <= 64


@pytest.mark.usefixtures("needs_device")
@pytest.mark.parametrize("op", ["mm", "addmm"])
@pytest.mark.parametrize("held, K, copied", [((1, 6), 7, True), ((7, 1), 7, True), ((1, 6), 1, False)])
def test_the_price_of_a_product_of_two_matrices_is_what_it_allocates(op, held, K, copied, counted_allocations):
    """`b` repeats a row or a column and is laid out (`copied`), or is one row, read where it is."""
    M, N = 33, 6
    a, b = _on(numbers(M, K)), _on(numbers(*held)).expand(K, N)
    bias = () if op == "mm" else (_on(numbers(N)),)
    spec = [C.Spec(tuple(t.shape), tuple(t.stride()), t.nbx_dtype.name) for t in (*bias, a, b)]
    sizes = counted_allocations()
    (W.mm if op == "mm" else W.addmm)(*bias, a, b)
    made = list(sizes)
    want = [x.nbytes for x in getattr(W, f"{op}_cost")(*spec).buffers]
    assert want == [K * N * 4] * copied + [M * N * 4]
    assert [n for n in made if n in want] == want and sum(made) - sum(want) <= 64
