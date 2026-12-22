"""Fixed filters a sound goes through before a model hears it: a change of sampling rate, a mel spectrogram, a Kaldi log
filterbank.

None is a network: a sound is read once, on the host, before the first launch. All are computed there, in numpy, so
every backend gives the same numbers and no kernel key is asked of a card; the answer is put on the input's device. The
definitions are the public ones torchaudio follows (a windowed sinc evaluated at each output instant, Smith 2002;
Kaldi's `compute-fbank-feats`), written from their formulas. No parameter of a filter has a default: a value nobody
states is refused, never assumed."""
from __future__ import annotations

import math
from typing import Optional, Tuple

import numpy as np

__all__ = ["kaldi_fbank", "mel_spectrogram", "resample"]

_METHODS = ("sinc_interp_hann", "sinc_interp_kaiser")
_WINDOWS = ("povey", "hanning", "hamming", "rectangular")
_CHUNK_BYTES = 1 << 26          # the windows laid side by side for one product: a bound on the host's scratch


def _host_samples(name: str, waveform) -> np.ndarray:
    """The sound's samples as a host fp32 array; an integer sound is refused (its scale is the reader's to state)."""
    from nbxtensor.tensor import Tensor
    if not isinstance(waveform, Tensor):
        raise TypeError(f"nbxtensor.audio.{name}: a Tensor is needed, got {type(waveform).__name__}")
    if not waveform.is_floating_point():
        raise TypeError(f"nbxtensor.audio.{name}: floating point samples are needed, got {waveform.nbx_dtype.name}")
    return waveform.numpy().astype(np.float32, copy=False)


def _back(values: np.ndarray, like):
    from nbxtensor.tensor import Tensor
    return Tensor.from_numpy(np.ascontiguousarray(values, dtype=np.float32), device=like.device)


def _sinc_filters(source: int, target: int, zeros: int, rolloff: float, method: str,
                  beta: Optional[float]) -> Tuple[np.ndarray, int]:
    """(filters [target, 2 * reach + source] fp32, reach): row j weighs the samples around the output instant
    j / target, for two rates without a common divisor. The low pass ends at `rolloff` of the lower Nyquist, and the
    sinc is cut at its `zeros`-th crossing by the window."""
    cutoff = min(source, target) * rolloff
    reach = math.ceil(zeros * source / cutoff)
    instants = np.arange(-reach, reach + source, dtype=np.float64)[None] / source \
        - np.arange(target, dtype=np.float64)[:, None] / target
    t = np.clip(instants * cutoff, -zeros, zeros)
    if method == "sinc_interp_hann":
        window = np.cos(t * math.pi / zeros / 2) ** 2
    else:
        window = np.i0(beta * np.sqrt(1 - (t / zeros) ** 2)) / np.i0(beta)
    return (np.sinc(t) * window * cutoff / source).astype(np.float32), reach


def resample(waveform, source_rate: int, target_rate: int, *, lowpass_filter_width: int, rolloff: float, method: str,
             beta: Optional[float] = None):
    """`waveform` [.., time], sampled at `source_rate`, sampled at `target_rate`: fp32, [.., ceil(time * target_rate /
    source_rate)], on the input's device; the input itself when the rates are equal.

    `lowpass_filter_width`: the zero crossings of the sinc kept on each side; `rolloff`: the cut-off, as a fraction of
    the lower Nyquist, in (0, 1]; `method`: `"sinc_interp_hann"`, or `"sinc_interp_kaiser"` with its `beta`. The
    sound is zero outside its samples."""
    name = "nbxtensor.audio.resample"
    for label, value in (("source_rate", source_rate), ("target_rate", target_rate),
                         ("lowpass_filter_width", lowpass_filter_width)):
        if int(value) != value or value <= 0:
            raise ValueError(f"{name}: {label} is a positive whole number, got {value!r}")
    if not 0.0 < rolloff <= 1.0:
        raise ValueError(f"{name}: rolloff is a fraction of the Nyquist frequency in (0, 1], got {rolloff!r}")
    if method not in _METHODS:
        raise ValueError(f"{name}: method {method!r} is none of {_METHODS}")
    if (beta is None) == (method == "sinc_interp_kaiser"):
        raise ValueError(f"{name}: beta shapes the kaiser window: stated with sinc_interp_kaiser and only with it")
    x = _host_samples("resample", waveform)
    if source_rate == target_rate:
        return waveform
    if x.ndim == 0:
        raise ValueError(f"{name}: a sound has a time dimension, got a scalar")
    common = math.gcd(int(source_rate), int(target_rate))
    source, target = int(source_rate) // common, int(target_rate) // common
    filters, reach = _sinc_filters(source, target, int(lowpass_filter_width), float(rolloff), method, beta)
    length = x.shape[-1]
    # torchaudio's length, its fp32 quotient included: past 2 ** 23 samples it is not the exact ceiling
    wanted = math.ceil(np.float32(target * length / source))
    if not x.size:
        return _back(np.zeros((*x.shape[:-1], wanted)), waveform)
    out = np.stack([_filtered(s, filters, reach, source)[:wanted] for s in x.reshape(-1, length)])
    return _back(out.reshape(*x.shape[:-1], out.shape[1]), waveform)


def _filtered(sound: np.ndarray, filters: np.ndarray, reach: int, step: int) -> np.ndarray:
    """One sound's every output sample: the filters over its windows, one window each `step` samples."""
    padded = np.pad(sound, (reach, reach + step))
    windows = np.lib.stride_tricks.sliding_window_view(padded, filters.shape[1])[::step]
    rows = max(1, _CHUNK_BYTES // (4 * filters.shape[1]))
    return np.concatenate([(np.ascontiguousarray(windows[i:i + rows]) @ filters.T).ravel()
                           for i in range(0, len(windows), rows)])


def _hertz_triangles(n_fft: int, sample_rate: float, n_mels: int, f_min: float, f_max: float) -> np.ndarray:
    """[n_mels, n_fft // 2 + 1]: triangles whose corners are even on the HTK mel scale and whose sides are straight in
    hertz, of height 1."""
    corners = 700.0 * (np.exp(np.linspace(_mel(f_min), _mel(f_max), n_mels + 2) / 1127.0) - 1.0)[:, None]
    at = np.linspace(0, sample_rate // 2, n_fft // 2 + 1)[None]
    rise, fall = (at - corners[:-2]) / np.diff(corners[:-1], axis=0), (corners[2:] - at) / np.diff(corners[1:], axis=0)
    return np.maximum(0.0, np.minimum(rise, fall))


def mel_spectrogram(waveform, *, sample_rate: int, n_fft: int, win_length: int, hop_length: int, n_mels: int,
                    f_min: float, f_max: float):
    """The mel power spectrogram of `waveform` [.., time]: fp32 [.., n_mels, frames], on the input's device, no
    logarithm taken; an even n_fft gives 1 + time // hop_length frames.

    Frames of `n_fft` samples centred on each hop, the sound reflected at its ends, under a periodic Hann window of
    `win_length` centred in the frame; the squared magnitude through HTK mel triangles between `f_min` and `f_max`
    (hertz). A sound no longer than n_fft // 2 has nothing to reflect and is refused."""
    name = "nbxtensor.audio.mel_spectrogram"
    x = _host_samples("mel_spectrogram", waveform)
    for label, value in (("sample_rate", sample_rate), ("n_fft", n_fft), ("win_length", win_length),
                         ("hop_length", hop_length), ("n_mels", n_mels)):
        if int(value) != value or value <= 0:
            raise ValueError(f"{name}: {label} is a positive whole number, got {value!r}")
    if win_length > n_fft:
        raise ValueError(f"{name}: a window of {win_length} samples does not fit a frame of {n_fft}")
    if not 0 <= f_min < f_max <= sample_rate / 2:
        raise ValueError(f"{name}: the band {f_min} to {f_max} Hz does not lie within 0 to {sample_rate / 2} Hz")
    half = n_fft // 2
    if x.ndim == 0 or x.shape[-1] <= half:
        raise ValueError(f"{name}: a sound of shape {tuple(x.shape)} is too short to reflect {half} samples")
    window, left = np.zeros(n_fft), (n_fft - win_length) // 2
    window[left:left + win_length] = np.hanning(win_length + 1)[:-1]
    triangles = _hertz_triangles(n_fft, sample_rate, n_mels, f_min, f_max).T
    out = np.empty((x.size // x.shape[-1], n_mels, 1 + (x.shape[-1] + 2 * half - n_fft) // hop_length), np.float32)
    for row, sound in zip(out, x.reshape(-1, x.shape[-1])):
        row[:] = _mel_frames(np.pad(sound, half, mode="reflect"), window, hop_length, triangles)
    return _back(out.reshape(*x.shape[:-1], *out.shape[1:]), waveform)


def _mel_frames(padded: np.ndarray, window: np.ndarray, hop: int, triangles: np.ndarray) -> np.ndarray:
    frames = np.lib.stride_tricks.sliding_window_view(padded, len(window))[::hop]
    rows = max(1, _CHUNK_BYTES // (8 * len(window)))
    bands = [np.abs(np.fft.rfft(frames[i:i + rows] * window, axis=1)) ** 2 @ triangles
             for i in range(0, len(frames), rows)]
    return np.concatenate(bands).T


def _mel(hertz):
    return 1127.0 * np.log(1.0 + np.asarray(hertz, np.float64) / 700.0)


def _kaldi_triangles(n_fft: int, sample_rate: float, mel_bins: int, low_freq: float, high_freq: float) -> np.ndarray:
    """[mel_bins, n_fft // 2 + 1]: Kaldi's triangles, straight in mel (not in hertz), none at the Nyquist bin."""
    low, high = _mel(low_freq), _mel(high_freq)
    step = (high - low) / (mel_bins + 1)
    left = low + np.arange(mel_bins)[:, None] * step
    at = _mel(np.arange(n_fft // 2) * sample_rate / n_fft)[None]
    rows = np.maximum(0.0, np.minimum((at - left) / step, (left + 2 * step - at) / step))
    return np.pad(rows, ((0, 0), (0, 1)))


def _kaldi_window(window: str, size: int) -> np.ndarray:
    if window == "rectangular":
        return np.ones(size)
    floor = 0.54 if window == "hamming" else 0.5
    cosine = floor - (1 - floor) * np.cos(2 * np.pi * np.arange(size) / (size - 1))
    return cosine ** 0.85 if window == "povey" else cosine


def kaldi_fbank(waveform, *, sample_rate: float, mel_bins: int, frame_length_ms: float, frame_shift_ms: float,
                low_freq: float, high_freq: float, preemphasis: float, window: str, snip_edges: bool,
                remove_dc_offset: bool):
    """The log mel filterbank Kaldi gives of one sound [time]: fp32 [frames, mel_bins], on the input's device.

    `snip_edges`: whole frames only, none hangs over an end; else one frame centred on each shift, the sound reflected
    at its ends. Each frame less its mean (`remove_dc_offset`), pre-emphasised, windowed (`"povey"`, `"hanning"`,
    `"hamming"`, `"rectangular"`), zero-padded to a power of two; its power through triangles between `low_freq` and
    `high_freq` (hertz; 0 or less counts from the Nyquist frequency), floored at fp32's epsilon before the logarithm. No
    dither, no energy column; the samples are taken at the scale given. A sound shorter than one frame is refused."""
    name = "nbxtensor.audio.kaldi_fbank"
    x = _host_samples("kaldi_fbank", waveform).astype(np.float64)
    if x.ndim != 1:
        raise ValueError(f"{name}: one sound [time] is needed, got the shape {tuple(x.shape)}")
    if window not in _WINDOWS:
        raise ValueError(f"{name}: window {window!r} is none of {_WINDOWS}")
    nyquist = sample_rate / 2
    high = high_freq if high_freq > 0 else nyquist + high_freq
    if not 0 <= low_freq < high <= nyquist:
        raise ValueError(f"{name}: the band {low_freq} to {high_freq} Hz does not lie within 0 to {nyquist} Hz")
    if mel_bins <= 3:
        raise ValueError(f"{name}: more than 3 mel bins are needed, got {mel_bins}")
    size, shift = int(sample_rate * frame_length_ms * 0.001), int(sample_rate * frame_shift_ms * 0.001)
    if size < 2 or shift < 1:
        raise ValueError(f"{name}: a frame of {frame_length_ms} ms every {frame_shift_ms} ms at {sample_rate} Hz holds "
                         f"{size} samples and moves by {shift}")
    if len(x) < size:
        raise ValueError(f"{name}: {len(x)} samples are shorter than one frame of {size}")
    count = 1 + (len(x) - size) // shift
    if not snip_edges:
        count, before = (len(x) + shift // 2) // shift, size // 2 - shift // 2
        x = np.concatenate([x[:before][::-1], x, x[::-1]]) if before > 0 else np.concatenate([x[-before:], x[::-1]])
    frames = np.lib.stride_tricks.sliding_window_view(x, size)[::shift][:count]
    if remove_dc_offset:
        frames = frames - frames.mean(axis=1, keepdims=True)
    frames = frames - preemphasis * np.concatenate([frames[:, :1], frames[:, :-1]], axis=1)
    n_fft = 1 << (size - 1).bit_length()
    power = np.abs(np.fft.rfft(frames * _kaldi_window(window, size), n=n_fft, axis=1)) ** 2
    energies = power @ _kaldi_triangles(n_fft, sample_rate, mel_bins, low_freq, high).T
    return _back(np.log(np.maximum(energies, np.finfo(np.float32).eps)), waveform)
