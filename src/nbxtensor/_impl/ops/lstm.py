"""Fused LSTM cell step — pure @triton.jit kernel."""

import triton
import nbxtensor._impl.ops._launch_seam  # noqa: F401  this module's launches go through nbxtensor's launcher
import triton.language as tl

from ._common import sigmoid, tanh_fn
from nbxtensor._impl.kernel_identity import kernel_identity
from nbxtensor._impl.ops.ew_tile import tile_independent


@kernel_identity("lstm.cell_step")
@tile_independent
@triton.jit
def lstm_cell_step_kernel(
    wx_ptr, hh_ptr, c_in_ptr, h_out_ptr, c_out_ptr, out_t_ptr,
    H,
    stride_wx_b, stride_hh_b, stride_c_in_b, stride_c_out_b, stride_h_b, stride_out_b,
    BLOCK_H: tl.constexpr,
):
    """Compute one LSTM timestep in fp32 across [i, f, g, o] gates and store h_new, c_new, and out[:, t, :]."""
    b = tl.program_id(0).to(tl.int64)
    h_off = tl.program_id(1).to(tl.int64) * BLOCK_H + tl.arange(0, BLOCK_H)
    mask = h_off < H

    wx_base = b * stride_wx_b
    hh_base = b * stride_hh_b
    c_in_base = b * stride_c_in_b
    c_out_base = b * stride_c_out_b
    h_base = b * stride_h_b
    out_base = b * stride_out_b

    g_i = (tl.load(wx_ptr + wx_base + h_off, mask=mask, other=0.0).to(tl.float32)
           + tl.load(hh_ptr + hh_base + h_off, mask=mask, other=0.0).to(tl.float32))
    g_f = (tl.load(wx_ptr + wx_base + H + h_off, mask=mask, other=0.0).to(tl.float32)
           + tl.load(hh_ptr + hh_base + H + h_off, mask=mask, other=0.0).to(tl.float32))
    g_g = (tl.load(wx_ptr + wx_base + 2 * H + h_off, mask=mask, other=0.0).to(tl.float32)
           + tl.load(hh_ptr + hh_base + 2 * H + h_off, mask=mask, other=0.0).to(tl.float32))
    g_o = (tl.load(wx_ptr + wx_base + 3 * H + h_off, mask=mask, other=0.0).to(tl.float32)
           + tl.load(hh_ptr + hh_base + 3 * H + h_off, mask=mask, other=0.0).to(tl.float32))

    i = sigmoid(g_i)
    f = sigmoid(g_f)
    g = tanh_fn(g_g)
    o = sigmoid(g_o)

    c_in = tl.load(c_in_ptr + c_in_base + h_off, mask=mask, other=0.0).to(tl.float32)
    c_new = f * c_in + i * g
    tanh_c = tanh_fn(c_new)
    h_new = o * tanh_c

    tl.store(c_out_ptr + c_out_base + h_off, c_new, mask=mask)
    tl.store(h_out_ptr + h_base + h_off, h_new, mask=mask)
    tl.store(out_t_ptr + out_base + h_off, h_new, mask=mask)
