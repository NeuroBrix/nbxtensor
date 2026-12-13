"""Prism's op-level tiled conv and fused upsample->conv, on the device (the NBX paths), against the whole computation in
float64 (numpy): every band of `launch_keys.tiled_conv2d_bands` - the halo rounded to whole strides - lands where the
untiled conv puts it, at stride 1 AND 2. Before 2026-09-29 the NBX paths skipped the read-side halo as OUTPUT rows, so a
stride-2 conv's internal bands were misaligned by half an output row. Injection: the halo left unrounded in
launch_keys.tiled_conv2d_bands -> the stride-2 cases, RED. Needs a device; skipped without one."""
from __future__ import annotations

import numpy as np
import pytest

from nbxtensor.backend.runtime import gpu_backend
from nbxtensor.memory.allocator import DeviceAllocator as DA
from nbxtensor.tensor import Tensor
from nbxtensor._impl.ops.fused_upsample_conv import FusionUpsampleProxy, tiled_upsample_conv2d, tiled_conv2d

pytestmark = pytest.mark.skipif(gpu_backend() is None, reason="no device")


def _nbx(a):
    return Tensor.from_numpy(np.ascontiguousarray(a.astype(np.float32)), device=0)


def _conv2d(x, w, b=None, stride=(1, 1), padding=(0, 0)):
    """float64 cross-correlation of x [N, C, H, W] with w [O, C, kh, kw], zero padding, stride (sh, sw)."""
    x, w = x.astype(np.float64), w.astype(np.float64)
    ph, pw = padding
    xp = np.pad(x, ((0, 0), (0, 0), (ph, ph), (pw, pw)))
    win = np.lib.stride_tricks.sliding_window_view(xp, w.shape[2:], axis=(2, 3))[:, :, ::stride[0], ::stride[1]]
    out = np.einsum("nchwij,ocij->nohw", win, w)
    return out if b is None else out + b.astype(np.float64).reshape(1, -1, 1, 1)


@pytest.mark.parametrize("sh,kh,tf", [(1, 3, 3), (2, 3, 3), (2, 5, 4), (1, 1, 2)])
def test_the_tiled_conv_equals_the_whole_conv_on_the_device(sh, kh, tf):
    rng = np.random.default_rng(3)
    x = rng.standard_normal((1, 4, 37, 21)).astype(np.float32)
    w = (rng.standard_normal((6, 4, kh, 3)) * 0.2).astype(np.float32)
    ph = kh // 2
    ref = _conv2d(x, w, stride=(sh, 1), padding=(ph, 1))
    got = tiled_conv2d(_nbx(x), _nbx(w), None, sh, 1, ph, 1, 1, 1, 1, tf).numpy().astype(np.float64)
    assert got.shape == ref.shape
    assert np.abs(got - ref).max() < 1e-3, np.abs(got - ref).max()


@pytest.mark.parametrize("sh", [1, 2])
def test_the_fused_upsample_conv_equals_upsample_then_conv_on_the_device(sh):
    rng = np.random.default_rng(4)
    x = rng.standard_normal((1, 4, 13, 9)).astype(np.float32)
    w = (rng.standard_normal((6, 4, 3, 3)) * 0.2).astype(np.float32)
    up = x.repeat(2, axis=2).repeat(2, axis=3)                   # nearest, scale 2
    ref = _conv2d(up, w, stride=(sh, 1), padding=(1, 1))
    proxy = FusionUpsampleProxy(_nbx(x), 2.0, 2.0, list(up.shape))
    got = tiled_upsample_conv2d(proxy, _nbx(w), None, (sh, 1), (1, 1), (1, 1), False, (0, 0), 1, 4)
    got = got.numpy().astype(np.float64)
    assert got.shape == ref.shape
    assert np.abs(got - ref).max() < 1e-3, np.abs(got - ref).max()


def test_a_biased_tiled_conv_holds_one_band_beside_its_output():
    """The band's bias is added IN PLACE (`_conv_bias_inplace`, as every conv wrapper adds it) and a band's buffers
    are released before the next band allocates: Prism's band price holds the full output and ONE band. HAT-S at
    2048 px on a 16 GB V100 (2026-10-22): the out-of-place bias add and the previous band's buffers stood beside the
    next band, and conv::2's second 1 153 MB band found no room. Injection (seen red, 2026-10-22): the out-of-place
    `add` back -> the peak assertion fails; the bias left out -> the value assertion fails."""
    rng = np.random.default_rng(5)
    x = rng.standard_normal((1, 8, 256, 64)).astype(np.float32)
    w = (rng.standard_normal((16, 8, 3, 3)) * 0.2).astype(np.float32)
    b = rng.standard_normal(16).astype(np.float32)
    ref = _conv2d(x, w, b, padding=(1, 1))
    xn, wn, bn = _nbx(x), _nbx(w), _nbx(b)
    tf = 4
    out_bytes = 16 * 256 * 64 * 4
    band_out = 16 * (256 // tf + 2) * 64 * 4                       # a band's conv output, its halo rows included
    band_in = 8 * (256 // tf + 4) * (64 + 2) * 4                   # a band's padded input
    tiled_conv2d(xn, wn, bn, 1, 1, 1, 1, 1, 1, 1, tf)   # warm: a first launch may sweep its configs
    dev = DA.get_device()
    DA._pool_flush(dev)
    base = DA._cuda_live_bytes.get(dev, 0)
    DA._cuda_peak_bytes[dev] = base
    got_t = tiled_conv2d(xn, wn, bn, 1, 1, 1, 1, 1, 1, 1, tf)
    peak = DA._cuda_peak_bytes.get(dev, 0) - base
    got = got_t.numpy().astype(np.float64)
    assert np.abs(got - ref).max() < 1e-3, np.abs(got - ref).max()
    # one band's work (its input copied then padded, the conv's own buffers, its output) beside the full output:
    # measured 1.09 MB over the output here; the previous band and an out-of-place bias add beside it, 1.63 MB
    assert peak <= out_bytes + 3 * (band_in + band_out), (peak, out_bytes, band_in, band_out)
