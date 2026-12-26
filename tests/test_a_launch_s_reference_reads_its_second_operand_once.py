"""The reference of a launched product reads and casts its second operand once for all the row windows of its key, and a
per-row bias on the window's rows only. Read again for each of the three windows, the 5 120 x 32 768 operand of one fp16
product cost most of the 138 s its reference took (2026-12-26).

What these tests would do if the code were wrong: a second read of `b` or of a per-column bias, or a row of a per-row
bias no window reads, fails the counts; one moved bit fails the comparison with the product written here window by
window; an array kept past its key fails on the operand rewritten in place; one kept on a host without room fails the
count. The operands are numpy arrays behind the few methods of a device tensor the reader calls: no card."""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from nbxtensor._impl.ops import screen_oracle as SO
from nbxtensor.dtype.convert import f32_to_bf16_bits
from nbxtensor.dtype.nbx_dtype import DType
from nbxtensor.ops import autotune_harness as H
from nbxtensor.ops.oracles import fp64 as F

pytestmark = pytest.mark.cardless

M, N, K = 600, 40, 24
CAP = 3 * 5 * N * K                                       # three windows of five rows
DTYPES = {"fp16": DType.float16, "fp32": DType.float32, "bf16": DType.bfloat16}


class _OnDevice:
    """A device operand: `reads` receives (its name, the rows that crossed to the host)."""
    _device = "cuda:0"

    def __init__(self, name, bits, dtype, reads):
        self.name, self.bits, self._dtype, self.reads = name, bits, dtype, reads

    shape = property(lambda self: self.bits.shape)

    def __getitem__(self, rows):
        return _OnDevice(self.name, self.bits[rows], self._dtype, self.reads)

    def contiguous(self):
        return self

    def to_host(self):
        self.reads.append((self.name, self.bits.shape[0]))
        return self

    def numpy(self):
        return self.bits.copy()


def _operand(name, shape, dt, reads, seed):
    values = np.random.default_rng(seed).standard_normal(shape).astype(np.float32)
    bits = f32_to_bf16_bits(values) if dt == "bf16" else values.astype(SO._NP[dt])
    return _OnDevice(name, bits, DTYPES[dt], reads)


def _f64(t):
    if t._dtype == DType.bfloat16:
        return (t.bits.astype(np.uint32) << 16).view(np.float32).astype(np.float64)
    return t.bits.astype(np.float64)


def _launch(monkeypatch, dt="fp32", bias=None, epilogue=0, room=True):
    monkeypatch.setattr(F, "ORACLE_MAX_MACS", CAP)
    monkeypatch.setattr(F, "_host_has_room", lambda more: room)
    reads = []
    named = {"a_ptr": _operand("a", (M, K), dt, reads, 1), "b_ptr": _operand("b", (K, N), dt, reads, 2), "K": K,
             "EPILOGUE": epilogue}
    if bias is not None:
        named.update(bias_ptr=_operand("bias", bias, dt, reads, 3), alpha=0.5, beta=2.0)
    qual = "matmul" if bias is None else "matmul.addmm"
    monkeypatch.setattr(SO, "_name_of", lambda tuner: qual)
    return (lambda: H.launch_oracle(qual, SimpleNamespace(nargs=named), {}, SimpleNamespace(shape=(M, N)))), named, reads


def _expected(named, rows):
    """The window's reference as every window computed it alone."""
    r0, r1 = rows
    out = np.ascontiguousarray(_f64(named["a_ptr"])[r0:r1]) @ _f64(named["b_ptr"])
    if named.get("bias_ptr") is not None:
        bias = _f64(named["bias_ptr"])
        out = 0.5 * out + 2.0 * (bias[None, :] if bias.ndim == 1 else bias[r0:r1])
    return SO._apply_epilogue_f64(out, named["EPILOGUE"])


@pytest.mark.parametrize("epilogue", [0, 1, 3])
@pytest.mark.parametrize("bias", [None, (N,), (M, N)], ids=["plain", "column_bias", "row_bias"])
@pytest.mark.parametrize("dt", ["fp16", "fp32", "bf16"])
def test_the_second_operand_crosses_once_and_no_bit_moves(monkeypatch, dt, bias, epilogue):
    launch, named, reads = _launch(monkeypatch, dt, bias, epilogue)
    blocks = launch().blocks
    wins = F.row_windows(M, N, K)
    assert [rows for rows, _ in blocks] == wins and len(wins) == 3
    assert [ref.tobytes() for _, ref in blocks] == [_expected(named, rows).tobytes() for rows in wins]
    assert [n for name, n in reads if name == "a"] == [r1 - r0 for r0, r1 in wins]
    assert [n for name, n in reads if name == "b"] == [K]
    assert [n for name, n in reads if name == "bias"] == ([] if bias is None else [N] if len(bias) == 1
                                                          else [r1 - r0 for r0, r1 in wins])


def test_a_host_without_room_reads_it_for_each_window(monkeypatch):
    launch, named, reads = _launch(monkeypatch, bias=(N,), room=False)
    blocks = launch().blocks
    assert [ref.tobytes() for _, ref in blocks] == [_expected(named, rows).tobytes() for rows, _ in blocks]
    assert [name for name, _ in reads] == ["a", "b", "bias"] * 3


def test_an_operand_rewritten_between_two_keys_is_read_again(monkeypatch):
    launch, named, reads = _launch(monkeypatch, bias=(N,))
    first = launch().blocks
    named["b_ptr"].bits *= 2                              # the same object, the same address, other values
    named["bias_ptr"].bits += 1
    second = launch().blocks
    assert [ref.tobytes() for _, ref in second] == [_expected(named, rows).tobytes() for rows, _ in second]
    assert all(not np.array_equal(x, y) for (_, x), (_, y) in zip(first, second))
    assert [name for name, _ in reads].count("b") == 2


def test_a_window_asked_alone_holds_nothing(monkeypatch):
    _launch_, named, reads = _launch(monkeypatch)
    for rows in ((0, 5), (5, 10)):
        assert SO._mm(named, rows=rows).tobytes() == _expected(named, rows).tobytes()
    assert [name for name, _ in reads] == ["a", "b"] * 2


@pytest.mark.parametrize("room, reads_of_b", [(True, 1), (False, 3)], ids=["held", "no_room"])
def test_the_runtime_screen_reads_it_once_a_key_and_keeps_the_same_candidates(monkeypatch, room, reads_of_b):
    from nbxtensor.backend import launcher as L
    _launch_, named, reads = _launch(monkeypatch, room=room)
    wins = [(0, 5), (300, 305), (595, 600)]
    memory = {}
    good = lambda: np.concatenate([_expected(named, r).astype(np.float32) for r in wins])

    def run(*args, MODE, **meta):
        memory["out"] = good()
        if MODE == "bad":
            memory["out"][-1, -1] += 1.0

    out = SimpleNamespace(shape=(M, N), data_ptr=lambda: 64, _dtype=DType.float32)
    # a host has no card's profile, and the screen invents no tolerance: this one is the test's
    monkeypatch.setattr(L, "_screen_rtol", lambda dtype_name: 1e-3)
    monkeypatch.setattr(L, "_flat_rows", lambda t: (M, N, 4))
    monkeypatch.setattr(L, "_row_windows_for", lambda *a: wins)
    monkeypatch.setattr(L, "_snapshot_ranges", lambda addr, ranges: memory["out"].tobytes())
    tuner = SimpleNamespace(nargs={**named, SO.ORACLES["matmul"][1]: out},
                            fn=SimpleNamespace(run=run, __kernel_name__="matmul"))
    configs = [SimpleNamespace(mode=m, all_kwargs=lambda m=m: {"MODE": m}) for m in ("good", "bad", "good")]
    for key in ("first", "second"):                       # the second key finds other values at the same address
        reads.clear()
        kept = L._screen_on_windows(tuner, "matmul", key, configs, (), {}, [(64, M * N * 4, "fp32")], 4096, 1 << 20)
        assert [c.mode for c in kept] == ["good", "good"]
        assert L.screen_windows_of(key)["adjudicated_by"] == "fp64 oracle"
        assert [name for name, _ in reads].count("b") == reads_of_b
        assert [n for name, n in reads if name == "a"] == [5, 5, 5]
        named["b_ptr"].bits *= 2
