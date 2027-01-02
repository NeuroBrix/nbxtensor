"""The fused LSTM cell step, its pre-allocated output and its repeated product: card-less cells, and one on a card that
compares every bit with a product asked at each step."""
from __future__ import annotations

import numpy as np
import pytest

from nbxtensor._impl.ops import elementwise_wrappers as EW
from nbxtensor.dtype import DType
from nbxtensor.memory.allocator import DeviceAllocator
from nbxtensor.tensor import Tensor


class _FakeTensor:
    def __init__(self, shape, dtype=DType.float16, device="cuda:0", stride_override=None, tag=None):
        self.shape = tuple(shape)
        self.dtype = self.nbx_dtype = dtype
        self.device = device
        self._stride_override = tuple(stride_override) if stride_override is not None else None
        self.tag = tag

    def select(self, dim, idx):
        assert dim == 1
        return _FakeTensor((self.shape[0], self.shape[2]), self.dtype, self.device, tag=idx)

    def stride(self, dim=None):
        if self._stride_override is not None:
            s = self._stride_override
        elif len(self.shape) == 2:
            s = (self.shape[1], 1)
        else:
            s = (self.shape[1] * self.shape[2], self.shape[2], 1)
        return s if dim is None else s[dim]


def _patch_lstm_env(monkeypatch):
    add_calls = []
    monkeypatch.setattr(EW, "add", lambda a, b: (add_calls.append((a.shape, b.shape)) or _FakeTensor(a.shape, a.dtype, a.device)))
    monkeypatch.setattr(EW._la, "matmul_wrapper", lambda a, b: _FakeTensor((*a.shape[:-1], b.shape[-1]), a.dtype, a.device))
    monkeypatch.setattr(EW._core, "refuse_apart", lambda _op, **_operands: None)
    prepared = []

    def _prepare(w, rows, act_dtype, device):
        prepared.append(act_dtype)
        hh = _FakeTensor((rows, w.shape[-1]), act_dtype, device)

        def step(h):
            assert h.nbx_dtype == act_dtype, "a step is handed the dtype it was prepared for"
            return hh
        return step

    monkeypatch.setattr(EW._la, "prepare_recurrent_mm", _prepare)
    monkeypatch.setattr(EW._nt, "empty", lambda shape, device=None, dtype=None: _FakeTensor(shape, dtype, device))
    monkeypatch.setattr(EW._nt, "cat", lambda *a, **k: (_ for _ in ()).throw(AssertionError("cat must not be called")))

    kernel_calls = []

    class _FakeKernel:
        def __getitem__(self, grid):
            def _launch(*args, **kwargs):
                kernel_calls.append((grid, args, kwargs))
            return _launch

    monkeypatch.setattr(EW, "lstm_cell_step_kernel", _FakeKernel())
    return add_calls, kernel_calls, prepared


def test_lstm_run_direction_uses_fused_kernel_and_preallocated_out(monkeypatch):
    B, T, I, H = 2, 5, 4, 8
    x = _FakeTensor((B, T, I))
    w_ih_t = _FakeTensor((I, 4 * H))
    w_hh_t = _FakeTensor((H, 4 * H))
    b_ih = _FakeTensor((4 * H,))
    b_hh = _FakeTensor((4 * H,))
    h0 = _FakeTensor((B, H))
    # Broadcast / expanded c0 with stride(0) == 0 != H: c_in stride must stay 0 while c_out stride is H.
    c0 = _FakeTensor((B, H), stride_override=(0, 1))

    add_calls, kernel_calls, prepared = _patch_lstm_env(monkeypatch)

    out, h_n, c_n = EW._lstm_run_direction(x, w_ih_t, w_hh_t, b_ih, b_hh, h0, c0, H, reverse=False)
    assert out.shape == (B, T, H)
    assert h_n.shape == (B, H)
    assert c_n.shape == (B, H)
    # Biases folded once before the loop: add(b_ih, b_hh) + add(Wx, bias_sum).
    assert len(add_calls) == 2
    assert len(kernel_calls) == T
    assert kernel_calls[0][0] == (B, 1)
    assert kernel_calls[0][2] == {"BLOCK_H": 256}

    # Args: wx_t, hh, c_curr, h_next, c_next, out_t, H, stride_wx_b, stride_hh_b, stride_c_in_b, stride_c_out_b, stride_h_b, stride_out_b
    args0 = kernel_calls[0][1]
    assert args0[9] == 0   # stride_c_in_b from broadcast c0
    assert args0[10] == H  # stride_c_out_b from internal c_bufs[0]
    assert args0[11] == H  # stride_h_out_b from internal h_bufs[0]
    assert [c[1][0].tag for c in kernel_calls] == list(range(T))
    assert [c[1][5].tag for c in kernel_calls] == list(range(T))

    # Step 1+ uses internal c_bufs with stride H for both c_in and c_out.
    assert kernel_calls[1][1][9] == H
    assert kernel_calls[1][1][10] == H


def test_lstm_run_direction_reverse_order(monkeypatch):
    B, T, I, H = 2, 4, 3, 6
    x = _FakeTensor((B, T, I))
    w_ih_t = _FakeTensor((I, 4 * H))
    w_hh_t = _FakeTensor((H, 4 * H))
    h0 = _FakeTensor((B, H))
    c0 = _FakeTensor((B, H))

    add_calls, kernel_calls, prepared = _patch_lstm_env(monkeypatch)
    out, _, _ = EW._lstm_run_direction(x, w_ih_t, w_hh_t, None, None, h0, c0, H, reverse=True)
    assert out.shape == (B, T, H)
    assert add_calls == [] and prepared == [x.dtype]         # one preparation for every step
    expected_steps = list(range(T - 1, -1, -1))
    assert [c[1][0].tag for c in kernel_calls] == expected_steps
    assert [c[1][5].tag for c in kernel_calls] == expected_steps


@pytest.mark.parametrize("T,want", [(1, [DType.float16]), (3, [DType.float16, DType.float32])])
def test_a_first_state_narrower_than_the_steps_has_its_own_product(monkeypatch, T, want):
    """The input product stores fp32 where the caller's state is fp16: step 0 multiplies the fp16 state, the next ones
    the fp32 state the cell wrote."""
    B, H = 2, 4
    _, kernel_calls, prepared = _patch_lstm_env(monkeypatch)
    monkeypatch.setattr(EW._la, "matmul_wrapper",
                        lambda a, b: _FakeTensor((*a.shape[:-1], b.shape[-1]), DType.float32, a.device))
    EW._lstm_run_direction(_FakeTensor((B, T, 3)), _FakeTensor((3, 4 * H)), _FakeTensor((H, 4 * H)), None, None,
                           _FakeTensor((B, H)), _FakeTensor((B, H)), H, reverse=False)
    assert prepared == want and len(kernel_calls) == T
    assert [c[1][1].dtype for c in kernel_calls] == [DType.float16] + [DType.float32] * (T - 1)


def test_an_initial_state_of_another_batch_is_refused(monkeypatch):
    _patch_lstm_env(monkeypatch)
    with pytest.raises(ValueError, match="initial state h"):
        EW._lstm_run_direction(_FakeTensor((2, 3, 3)), _FakeTensor((3, 16)), _FakeTensor((4, 16)), None, None,
                               _FakeTensor((1, 4)), _FakeTensor((2, 4)), 4, reverse=False)


@pytest.mark.skipif(DeviceAllocator.device_count() == 0, reason="no accelerator on this machine")
@pytest.mark.parametrize("dtype", [DType.float16, DType.bfloat16, DType.float32])
@pytest.mark.parametrize("B", [1, 2, 8, 9, 33])
@pytest.mark.parametrize("T", [1, 7])
@pytest.mark.parametrize("bidirectional", [False, True])
def test_the_repeated_product_gives_the_bits_of_a_product_per_step(monkeypatch, dtype, B, T, bidirectional):
    """`lstm_wrapper` against the same loop asking `mm` at every step: the GEMV (one row), the rows kernel (2 to 8) and
    the GEMM (more), same output, same last states, bit for bit."""
    I, H = 24, 40
    rng = np.random.default_rng(B * 100 + T)
    directions = 1 + bidirectional

    def on(*shape):
        return Tensor.from_numpy(rng.standard_normal(shape).astype(np.float32) * 0.5, device=0).to(dtype)

    x, hx = on(B, T, I), [on(directions, B, H), on(directions, B, H)]
    params = [p for _ in range(directions) for p in (on(4 * H, I), on(4 * H, H), on(4 * H), on(4 * H))]

    def run():
        got = EW.lstm_wrapper(x, hx, params, bidirectional=bidirectional, batch_first=True)
        return [(t.nbx_dtype, t.to(DType.float32).numpy().tobytes()) for t in got]

    once = run()
    monkeypatch.setattr(EW._la, "prepare_recurrent_mm", lambda w, *_a: lambda h: EW._la.matmul_wrapper(h, w))
    assert once == run()
    assert any(once[0][1]), "the output holds values"


@pytest.mark.parametrize("dtype", [DType.float16, DType.bfloat16, DType.float32])
@pytest.mark.parametrize("B", [0, 1, 9])
@pytest.mark.parametrize("bidirectional", [False, True])
def test_a_sequence_of_no_step_is_refused(dtype, B, bidirectional):
    """No step, no last output: the refusal comes before any product, an empty batch's included, on any host."""
    I, H = 24, 40
    directions = 1 + bidirectional

    def zeros(*shape):
        return Tensor.from_numpy(np.zeros(shape, np.float32), device="cpu").to(dtype)

    params = [p for _ in range(directions)
              for p in (zeros(4 * H, I), zeros(4 * H, H), zeros(4 * H), zeros(4 * H))]
    with pytest.raises(ValueError, match="a sequence of length 0 has no last output"):
        EW.lstm_wrapper(zeros(B, 0, I), [zeros(directions, B, H), zeros(directions, B, H)], params,
                        bidirectional=bidirectional, batch_first=True)
