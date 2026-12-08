"""How many rows a matrix product may have and still keep its float32 store is a FACT, never a number in the code
(card 1963, ORCH 08/12 02:48 and 03:01): the library ships it as data with its evidence (`policy.yml`,
`shipped_decode_rows_full_precision`), so a standalone user needs no call; an application overrides it through the
public `set_compute(decode_rows_full_precision=N)`; NeuroBrix always passes its own dtype brick's value.

What it would do if the claim were wrong: a literal row bound left in the store rule keeps a 6-row half product in
half when the fact says 8 (red); an unset record does not read the shipped value (red); a shipped file without a
valid value is not refused by name (red)."""
import dataclasses
import inspect
import re

import numpy as np
import pytest

from nbxtensor.dtype import policy as P
from nbxtensor.ops import launch_keys as LK
from nbxtensor.ops.launch_keys import F16, F32


@pytest.fixture
def record():
    before = P.compute()
    yield P.set_compute
    P.set_compute(**{f.name: getattr(before, f.name) for f in dataclasses.fields(before)})


def test_an_undeclared_record_reads_the_shipped_value(record):
    record(decode_rows_full_precision=None)
    shipped = P.shipped_decode_rows_full_precision()
    assert LK.declared_decode_rows() == shipped
    assert LK.matmul_out_dtype(F16, shipped, False, True) == F32
    assert LK.matmul_out_dtype(F16, shipped + 1, False, True) == F16


@pytest.mark.parametrize("text", ["classes: {}\n", "decode_rows_full_precision: 0\n", "decode_rows_full_precision: four\n"])
def test_a_shipped_file_without_a_valid_value_is_refused_by_name(monkeypatch, tmp_path, text):
    bad = tmp_path / "policy.yml"
    bad.write_text(text)
    monkeypatch.setattr(P, "_FILE", bad)
    P.shipped_decode_rows_full_precision.cache_clear()
    try:
        with pytest.raises(ValueError, match="decode_rows_full_precision"):
            P.shipped_decode_rows_full_precision()
    finally:
        monkeypatch.undo()
        P.shipped_decode_rows_full_precision.cache_clear()


@pytest.mark.parametrize("rows, M, want", [(4, 4, F32), (4, 5, F16), (8, 6, F32), (8, 9, F16), (1, 2, F16)])
def test_the_store_follows_the_declared_rows(record, rows, M, want):
    record(decode_rows_full_precision=rows)
    assert LK.matmul_out_dtype(F16, M, False, True) == want


def test_an_explicit_value_is_the_one_used(record):
    record(decode_rows_full_precision=4)
    assert LK.matmul_out_dtype(F16, 6, False, True, decode_rows=8) == F32


def test_a_bad_value_is_refused(record):
    for bad in (0, -1, 2.5, "4", True):
        with pytest.raises(ValueError, match="decode_rows_full_precision"):
            record(decode_rows_full_precision=bad)


def test_the_store_rule_holds_no_row_number():
    src = inspect.getsource(LK.matmul_out_dtype)
    code = "\n".join(l.split("#", 1)[0] for l in src.split('"""')[-1].splitlines())
    assert not re.search(r"\bM\s*(<=|>|<|>=)\s*\d", code), code


def test_the_wrapper_obeys_the_fact(record):
    from nbxtensor.ops import linalg_wrappers as W
    from nbxtensor.tensor import NBXTensor
    record(decode_rows_full_precision=8, native_bf16=True, activations_fp16_safe=False)
    B, M, K, N = 2, 6, 32, 48
    if LK.matrix_unit_takes(F16, F16, M):
        pytest.skip("the matrix unit takes this product here")
    rng = np.random.default_rng(1963)
    a_np = rng.standard_normal((B, M, K)).astype(np.float16)
    b_np = rng.standard_normal((B, K, N)).astype(np.float16)
    a, b = (NBXTensor.from_numpy(x).to(device="cuda:0") for x in (a_np, b_np))
    assert W.bmm(a, b).nbx_dtype == F32
