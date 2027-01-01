"""The stft and the istft of a length that is not a power of two multiply by a basis matrix, and that basis is the
cosine and the sine to float32's own rounding, with exact zeros where they are zero.

The angle was `float32(k * n) * 2 pi / N`: k * n grows to N * N / 2 and the product lost the bits of its period. At
N = 400 an entry of the basis was wrong by 1e-4 and the relative error of an stft was 2e-5; at every length the sine
of a multiple of pi was not zero, so the bin at the Nyquist frequency carried an imaginary part of either sign and
the phase of a negative real bin came out -pi where the mathematical phase of a negative real number with +0.0 imaginary
part is +pi. A voice rebuilt from that phase lost up to 0.7 dB in its bands.

What each test would do if the code were wrong: an angle taken from k * n fails the basis at N = 400; a sine that is
not an exact +0.0 fails the zeros and turns the phase by 2 pi; a sign or a weight moved in either kernel fails the
round trip and the comparison with numpy.
"""
from __future__ import annotations

import numpy as np
import pytest

from nbxtensor.memory.allocator import DeviceAllocator

pytestmark = pytest.mark.skipif(DeviceAllocator.device_count() == 0, reason="needs a device to run the kernels")

LENGTHS = (15, 20, 400)


def _nbx(a):
    from nbxtensor.tensor import Tensor
    return Tensor.from_numpy(np.ascontiguousarray(a, dtype=np.float32))


def _np(t):
    return np.asarray(t.numpy(), dtype=np.float32)


def _turns(rows, n):
    """k * m mod n for every pair, in integers."""
    return np.outer(np.arange(rows, dtype=np.int64), np.arange(n, dtype=np.int64)) % n


def _positive_zero(a):
    return (a == 0.0) & ~np.signbit(a)


def _signal(n):
    """Noise, then a stretch below zero: frames whose constant bin is a negative real."""
    a = np.random.default_rng(11).standard_normal(16 * n).astype(np.float32)
    a[8 * n:] -= 3.0
    return a


@pytest.mark.parametrize("whole", [False, True])
@pytest.mark.parametrize("n", LENGTHS)
def test_the_forward_basis_is_the_cosine_and_the_sine(n, whole):
    from nbxtensor._impl.ops.spectral_wrappers import _dft_rfft_matrices
    rows = n if whole else n // 2 + 1
    cos, nsin = (_np(m) for m in _dft_rfft_matrices(n, rows, _nbx(np.zeros(1))))
    r = _turns(rows, n)
    assert np.abs(cos - np.cos(2 * np.pi * r / n)).max() < 1e-6
    assert np.abs(nsin + np.sin(2 * np.pi * r / n)).max() < 1e-6
    sine_zero = 2 * r % n == 0
    assert _positive_zero(nsin[sine_zero]).all()
    assert _positive_zero(cos[(4 * r % n == 0) & ~sine_zero]).all()


@pytest.mark.parametrize("n", LENGTHS)
def test_the_inverse_basis_is_the_weighted_cosine_and_sine(n):
    from nbxtensor._impl.ops.spectral_wrappers import _idft_c2r_matrices
    rows = n // 2 + 1
    cos, sin = (_np(m) for m in _idft_c2r_matrices(n, rows, _nbx(np.zeros(1))))
    r = _turns(rows, n)
    weight = np.full((rows, 1), 2.0 / n)
    weight[0] = 1.0 / n
    if n % 2 == 0:
        weight[-1] = 1.0 / n
    assert np.abs(cos - weight * np.cos(2 * np.pi * r / n)).max() < 2e-6 / n
    assert np.abs(sin + weight * np.sin(2 * np.pi * r / n)).max() < 2e-6 / n
    sine_zero = 2 * r % n == 0
    assert _positive_zero(sin[sine_zero]).all()
    assert _positive_zero(cos[(4 * r % n == 0) & ~sine_zero]).all()


def _stft_fp64(a: np.ndarray, n: int, hop: int, window: np.ndarray) -> np.ndarray:
    """Exact float64 centered reflect-padded STFT matching the mathematical DFT definition."""
    pad = n // 2
    padded = np.pad(np.asarray(a, dtype=np.float64), (pad, pad), mode="reflect")
    n_frames = 1 + (padded.size - n) // hop
    frames = np.stack([padded[i * hop:i * hop + n] for i in range(n_frames)], axis=0)
    return np.fft.rfft(frames * np.asarray(window, dtype=np.float64)[None, :], n=n, axis=-1).T


@pytest.mark.parametrize("n", LENGTHS)
def test_an_stft_and_its_phase_are_torchs(n):
    import nbxtensor as nt
    a, window = _signal(n), np.hanning(n + 1)[:-1].astype(np.float32)
    ours = nt.stft(_nbx(a), n, hop_length=n // 4, window=_nbx(window), return_complex=True)
    exact = _stft_fp64(a, n, n // 4, window)
    real, imag = _np(ours.real), _np(ours.imag)
    assert np.linalg.norm(real + 1j * imag - exact) / np.linalg.norm(exact) < 1e-6
    edges = [0, n // 2] if n % 2 == 0 else [0]
    assert (real[edges] < 0).any()                      # the frames the phase used to turn on
    assert (imag[edges] == 0.0).all()
    phase = _np(nt.angle(ours))[edges]
    np.testing.assert_array_equal(phase, np.where(real[edges] < 0, np.float32(np.pi), np.float32(0.0)))
    # one step of float32 at pi: platform atan2 may round to the nearest or previous float32 at pi
    assert np.abs(phase - np.angle(exact[edges]).astype(np.float32)).max() <= np.spacing(np.float32(np.pi))


@pytest.mark.parametrize("n", (20, 400))
def test_an_istft_gives_back_the_signal(n):
    import nbxtensor as nt
    a, window = _signal(n), _nbx(np.hanning(n + 1)[:-1])
    spectrum = nt.stft(_nbx(a), n, hop_length=n // 4, window=window, return_complex=True)
    back = _np(nt.istft(spectrum, n, hop_length=n // 4, window=window, length=a.size))
    assert np.linalg.norm(back - a) / np.linalg.norm(a) < 1e-6


@pytest.mark.parametrize("forward", [True, False])
@pytest.mark.parametrize("n", LENGTHS)
def test_a_complex_transform_is_numpys(n, forward):
    from nbxtensor._impl.ops.spectral_wrappers import _transform
    rng = np.random.default_rng(3)
    xr, xi = (rng.standard_normal((5, n)).astype(np.float32) for _ in range(2))
    real, imag = (_np(t) for t in _transform(_nbx(xr), _nbx(xi), forward))
    x = xr.astype(np.float64) + 1j * xi
    want = np.fft.fft(x) if forward else np.fft.ifft(x) * n
    assert np.linalg.norm(real + 1j * imag - want) / np.linalg.norm(want) < 1e-6
