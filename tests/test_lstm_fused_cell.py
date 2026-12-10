"""Card-less unit tests for the fused LSTM cell step and pre-allocated output."""
from __future__ import annotations

from nbxtensor._impl.ops import elementwise_wrappers as EW
from nbxtensor.dtype import DType


class _FakeTensor:
    def __init__(self, shape, dtype=DType.float16, device="cuda:0", stride_override=None, tag=None):
        self.shape = tuple(shape)
        self.dtype = dtype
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
    monkeypatch.setattr(EW._nt, "empty", lambda shape, device=None, dtype=None: _FakeTensor(shape, dtype, device))
    monkeypatch.setattr(EW._nt, "cat", lambda *a, **k: (_ for _ in ()).throw(AssertionError("cat must not be called")))

    kernel_calls = []

    class _FakeKernel:
        def __getitem__(self, grid):
            def _launch(*args, **kwargs):
                kernel_calls.append((grid, args, kwargs))
            return _launch

    monkeypatch.setattr(EW, "lstm_cell_step_kernel", _FakeKernel())
    return add_calls, kernel_calls


def test_lstm_run_direction_steps_uses_fused_kernel_and_preallocated_out(monkeypatch):
    B, T, I, H = 2, 5, 4, 8
    x = _FakeTensor((B, T, I))
    w_ih_t = _FakeTensor((I, 4 * H))
    w_hh_t = _FakeTensor((H, 4 * H))
    b_ih = _FakeTensor((4 * H,))
    b_hh = _FakeTensor((4 * H,))
    h0 = _FakeTensor((B, H))
    # Broadcast / expanded c0 with stride(0) == 0 != H: c_in stride must stay 0 while c_out stride is H.
    c0 = _FakeTensor((B, H), stride_override=(0, 1))

    add_calls, kernel_calls = _patch_lstm_env(monkeypatch)

    out, h_n, c_n = EW._lstm_run_direction_steps(x, w_ih_t, w_hh_t, b_ih, b_hh, h0, c0, H, reverse=False)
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


def test_lstm_run_direction_steps_reverse_order(monkeypatch):
    B, T, I, H = 2, 4, 3, 6
    x = _FakeTensor((B, T, I))
    w_ih_t = _FakeTensor((I, 4 * H))
    w_hh_t = _FakeTensor((H, 4 * H))
    h0 = _FakeTensor((B, H))
    c0 = _FakeTensor((B, H))

    add_calls, kernel_calls = _patch_lstm_env(monkeypatch)
    out, _, _ = EW._lstm_run_direction_steps(x, w_ih_t, w_hh_t, None, None, h0, c0, H, reverse=True)
    assert out.shape == (B, T, H)
    assert add_calls == []
    expected_steps = list(range(T - 1, -1, -1))
    assert [c[1][0].tag for c in kernel_calls] == expected_steps
    assert [c[1][5].tag for c in kernel_calls] == expected_steps
