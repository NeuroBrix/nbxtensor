"""An LSTM is ONE graph op: the calibration that measures a graph op's output never observed its internal products, so
the recurrence stores conservative whatever its caller decides for other ops (2026-10-26: Kokoro-82M's speech became
gibberish when its predictor's LSTM steps stored fp16). The products are called without `contract_half`, so their
store is the conservative one, and no process-wide switch exists that could lift it.

What this test would do if the code were wrong: a recurrence product asked with contract_half=True - RED (device-free:
the products are intercepted, their arguments read)."""
import types

import numpy as np
import pytest

from nbxtensor._impl.ops import elementwise_wrappers as EW, linalg_wrappers as LW
from nbxtensor.dtype import DType
from nbxtensor.dtype import policy as P


class _Stop(Exception):
    pass


def test_the_recurrence_products_are_never_told_half(monkeypatch):
    asked = []

    def _matmul(a, b, contract_half=False):
        asked.append(contract_half)
        raise _Stop

    monkeypatch.setattr(EW._la, "matmul_wrapper", _matmul)
    x = np.zeros((1, 4, 8))
    with pytest.raises(_Stop):
        EW._lstm_run_direction(x, None, None, None, None, None, None, 8, False)
    assert asked == [False]


def test_the_repeated_product_asks_the_conservative_store(monkeypatch):
    """`prepare_recurrent_mm` decides its store once for every step: without half, on both routes."""
    asked = []

    def _store(*_args, contract_half):
        asked.append(contract_half)
        raise _Stop

    monkeypatch.setattr(LW, "_lk", types.SimpleNamespace(**dict(vars(LW._lk), matmul_out_dtype=_store)))
    weight = types.SimpleNamespace(shape=(8, 32), nbx_dtype=DType.float16, to=lambda _dtype: weight)
    for rows in (1, 64):
        with pytest.raises(_Stop):
            LW.prepare_recurrent_mm(weight, rows, DType.float16, "cuda:0")
    assert asked == [False, False]


class _Operand:
    """A tensor's shape, dtype and the conversions it went through: what a launch is handed, without a card."""

    def __init__(self, shape, dtype):
        self.shape, self.ndim, self.nbx_dtype, self.device, self.copied = tuple(shape), len(shape), dtype, "cuda:0", []

    def to(self, dtype):
        return _Operand(self.shape, dtype)

    def t(self):
        return _Operand(self.shape[::-1], self.nbx_dtype)

    def contiguous(self):
        return self

    def stride(self, dim):
        return int(np.prod(self.shape[dim + 1:], dtype=int))

    def __getitem__(self, _row):
        return _Operand(self.shape[1:], self.nbx_dtype)

    def copy_(self, other):
        self.copied.append(other)


@pytest.mark.parametrize("rows,route", [(1, "gemv"), (3, "gemv_rows"), (64, "gemm")])
@pytest.mark.parametrize("state,weight,launched", [
    (DType.float16, DType.float16, (DType.float16, DType.float16)),         # widened in the kernel
    (DType.bfloat16, DType.float32, (DType.float32, DType.float32)),        # the state widened in memory
    (DType.bfloat16, DType.float16, (DType.bfloat16, DType.bfloat16)),      # the weight converted in memory
])
def test_each_step_launches_the_route_and_the_dtypes_of_one_product(monkeypatch, rows, route, state, weight, launched):
    """`prepare_recurrent_mm` without a card: the route of the row count, the operands as `mm_dtypes` casts them, and
    the same output written at each step."""
    launches = _record_the_launches(monkeypatch)
    step = LW.prepare_recurrent_mm(_Operand((8, 32), weight), rows, state, "cuda:0")
    outs = [step(_Operand((rows, 8), state)) for _ in range(3)]
    assert [name for name, *_ in launches] == [route] * 3
    assert {(h, w) for _name, h, w, _out in launches} == {launched}
    stored = DType.bfloat16 if launched[0] == DType.bfloat16 and rows == 64 else DType.float32
    assert outs[0] is outs[1] is outs[2] and (outs[0].shape, outs[0].nbx_dtype) == ((rows, 32), stored)


def test_rows_stored_wider_than_the_product_are_copied_into_its_output(monkeypatch):
    """A row stores as a decode row does, fp32 without native bf16; the product of more rows keeps bf16."""
    launches = _record_the_launches(monkeypatch)
    monkeypatch.setattr(LW, "_lk", types.SimpleNamespace(**dict(vars(LW._lk), gemv_takes=lambda *_a: True)))
    step = LW.prepare_recurrent_mm(_Operand((8, 32), DType.bfloat16), 64, DType.bfloat16, "cuda:0")
    hh = step(_Operand((64, 8), DType.bfloat16))
    (_name, _h, _w, out), = launches
    assert hh.nbx_dtype == DType.bfloat16 and out.nbx_dtype == DType.float32 and hh.copied == [out]


def _record_the_launches(monkeypatch):
    launches = []
    monkeypatch.setattr(LW._core, "_compute", lambda: types.SimpleNamespace(native_bf16=False))
    monkeypatch.setattr(LW._nt, "empty", lambda shape, device=None, dtype=None: _Operand(shape, dtype))
    monkeypatch.setattr(LW, "set_device", lambda _tensor: None)
    monkeypatch.setattr(LW, "_product_operand", lambda x, *_a, **_k: x)
    monkeypatch.setattr(LW, "_gemm_unit_tile", lambda *_a: None)
    monkeypatch.setattr(LW, "_gemv_rows_config", lambda *_a: "tile")
    for name, launch in (("gemv", "_launch_gemv"), ("gemv_rows", "_launch_gemv_rows")):
        monkeypatch.setattr(LW, launch, lambda w, h, out, *_a, _name=name: launches.append(
            (_name, h.nbx_dtype, w.nbx_dtype, out)))
    monkeypatch.setattr(LW, "_launch_gemm", lambda h, w, out, *_a, **_k: launches.append(
        ("gemm", h.nbx_dtype, w.nbx_dtype, out)))
    return launches


def test_no_process_wide_switch_is_left():
    """The compute record holds no store width: its fields are the compute dtype, the hardware facts and the graph
    dtype, nothing a product's store could be switched by."""
    import dataclasses
    assert {f.name for f in dataclasses.fields(P.compute())} == {
        "dtype", "native_bf16", "hardware_profile", "decode_rows_full_precision", "graph_dtype"}
