"""Short-time Fourier transforms by torch's names (`nbxtensor.stft`, `istft`): each one call of the op map."""
from __future__ import annotations

from nbxtensor.functional._door import _op, _refuse

__all__ = ["istft", "stft"]


def stft(input, n_fft, hop_length=None, win_length=None, window=None, center=True, pad_mode="reflect",
         normalized=False, onesided=None, return_complex=None):
    """The complex spectrogram [.., n_fft // 2 + 1, frames] of a real 1-D or 2-D `input` (op `stft`). With `center`,
    `input` is first padded by n_fft // 2 on both sides in `pad_mode`, as torch's. `return_complex` must be True (torch
    requires it to be named for a real input; the real-pair form is `view_as_real` of the answer)."""
    if return_complex is not True:
        raise NotImplementedError(f"nbxtensor.stft: return_complex={return_complex!r}; the library answers complex "
                                  f"(return_complex=True), its real pairs are nbxtensor.view_as_real(...)")
    if center:
        from nbxtensor.functional.creation import pad
        half = int(n_fft) // 2
        x = input if input.ndim == 3 else input.unsqueeze(0) if input.ndim == 2 else input.view(1, 1, -1)
        x = pad(x, (half, half), mode=pad_mode)
        input = x.view(*input.shape[:-1], x.shape[-1])
    return _op("stft")(input, n_fft, hop_length, win_length, window, normalized, onesided, True, False, pad_mode)


def istft(input, n_fft, hop_length=None, win_length=None, window=None, center=True, normalized=False, onesided=None,
          length=None, return_complex=False):
    """The signal whose spectrogram is `input`, by inverse transform of each frame and windowed overlap-add
    (op `istft`)."""
    return _op("istft")(input, n_fft, hop_length, win_length, window, center, normalized, onesided, length,
                        return_complex)
