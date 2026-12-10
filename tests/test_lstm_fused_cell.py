"""Card-less unit tests for the fused LSTM cell step and pre-allocated output."""
from __future__ import annotations


from nbxtensor._impl.ops import elementwise_wrappers as EW
from nbxtensor.dtype import DType


class _FakeTensor:
    def __init__(self, shape, dtype=DType.float16, device="cuda:0"):
        self.shape = tuple(shape)
        self.dtype = dtype
        self.device = device

    def select(self, dim, idx):
        assert dim == 1
        return _FakeTensor((self.shape[0], self.shape[2]), self.dtype, self.device)

    def stride(self, dim=None):
        s = (self.shape[1], 1) if len(self.shape) == 2 else (self.shape[1] * self.shape[2], self.shape[2], 1)
        return s if dim is None else s[dim]


def test_lstm_run_direction_steps_uses_fused_kernel_and_preallocated_out(monkeypatch):
    B, T, I, H = 2, 5, 4, 8
    x = _FakeTensor((B, T, I))
    w_ih_t = _FakeTensor((I, 4 * H))
    w_hh_t = _FakeTensor((H, 4 * H))
    b_ih = _FakeTensor((4 * H,))
    b_hh = _FakeTensor((4 * H,))
    h0 = _FakeTensor((B, H))
    c0 = _FakeTensor((B, H))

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

    out, h_n, c_n = EW._lstm_run_direction_steps(x, w_ih_t, w_hh_t, b_ih, b_hh, h0, c0, H, reverse=False)
    assert out.shape == (B, T, H)
    assert h_n.shape == (B, H)
    assert c_n.shape == (B, H)
    # Biases folded once before the loop: add(b_ih, b_hh) + add(Wx, bias_sum).
    assert len(add_calls) == 2
    assert len(kernel_calls) == T
    assert kernel_calls[0][0] == (B, 1)
    assert kernel_calls[0][2] == {"BLOCK_H": 256}
