"""An LSTM is ONE graph op: the calibration that measures a graph op's output never observed its internal products, so
the recurrence stores conservative whatever its caller decides for other ops (2026-10-26: Kokoro-82M's speech became
gibberish when its predictor's LSTM steps stored fp16). The products are called without `contract_half`, so their
store is the conservative one, and no process-wide switch exists that could lift it.

What this test would do if the code were wrong: a recurrence product asked with contract_half=True - RED (device-free:
the products are intercepted, their arguments read)."""
import numpy as np
import pytest

from nbxtensor._impl.ops import elementwise_wrappers as EW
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


def test_no_process_wide_switch_is_left():
    """The compute record holds no store width: its fields are the compute dtype, the hardware facts and the graph
    dtype, nothing a product's store could be switched by."""
    import dataclasses
    assert {f.name for f in dataclasses.fields(P.compute())} == {
        "dtype", "native_bf16", "hardware_profile", "decode_rows_full_precision", "graph_dtype"}
