"""`nbxtensor.audio.resample` and `nbxtensor.audio.kaldi_fbank` against their definitions and torchaudio's own numbers.

The definition is written here a second time, in fp64, one output sample at a time (`_by_definition`): the filter table
of the library is 2e-7 from it where torchaudio 2.11.1, whose table is built from fp32 instants, is up to 4e-5 from it.
`GOLDEN` was read from torchaudio 2.11.1, so no test needs it. A filterbank whose triangles are straight in hertz, or
whose floor before the logarithm is not fp32's epsilon, reads a sound with a silence up to 5 away: both are cells."""
import math

import numpy as np
import pytest

import nbxtensor
from nbxtensor import audio

HANN = {"lowpass_filter_width": 6, "rolloff": 0.99, "method": "sinc_interp_hann"}
KALDI = {"sample_rate": 16000, "frame_length_ms": 25.0, "frame_shift_ms": 10.0, "low_freq": 20.0, "high_freq": 0.0,
         "preemphasis": 0.97, "window": "povey", "snip_edges": True, "remove_dc_offset": True}

GOLDEN = {
    'hann 44100 16000':
        [0.0163214, 0.1660326, 0.2940579, 0.3360018, 0.2922789, 0.181318, 0.0487508, -0.0570558, -0.1001573,
        -0.0711575, 0.0094375, 0.1000464, 0.1565852, 0.1534566, 0.0966218, 0.0197668, -0.03792, -0.0611628,
        -0.072907, -0.1135639, -0.190022, -0.2372215, -0.1500119, 0.1060071],
    'hann 24000 16000':
        [0.0061586, 0.0931612, 0.1827464, 0.2550354, 0.3073596, 0.3335417, 0.3329529, 0.3066116, 0.2584477,
        0.1945622, 0.1225039, 0.0505201, -0.0134965, -0.0627308, -0.0924127, -0.1001544, -0.0864426, -0.0543638,
        -0.0093951, 0.0414614, 0.0905144, 0.130526, 0.1557527, 0.1628195],
    'kaiser 16000 24000':
        [0.0016048, 0.0372388, 0.0855872, 0.126151, 0.1620906, 0.1998566, 0.2339667, 0.2617677, 0.2866667,
        0.3076751, 0.3222458, 0.3316587, 0.3365226, 0.3355529, 0.3290844, 0.3180582, 0.3023355, 0.2821586,
        0.2584022, 0.2315823, 0.2021797, 0.1709906, 0.138763, 0.1061635],
    'fbank':
        [[-7.2119646, 2.7082307, 4.1800575, -0.1446143, 1.5192512, 3.0272348, 4.2930579, 5.2692075, 5.8427253,
        5.7627077, 4.4742279, 0.4974741], [-3.0675478, 2.383425, 3.8528717, 0.7995016, -0.0106212, -0.1297717,
        -0.1174823, 0.8226054, 3.7928429, 5.8302526, 6.8306451, 5.7790709]],
}

#: the golden sound raised by 0.1, 6 bins, rectangular window: whole frames; frames reflected at the ends; mean kept
RAISED = {
    'whole': [[4.4731, 4.6994, 4.4128, 5.6772, 6.7893, 7.2668]],
    'reflected': [[4.3084, 4.7677, 4.9679, 5.726, 6.4486, 4.5843],
                  [4.5466, 4.7473, 4.4084, 5.6768, 6.7882, 7.5198],
                  [4.5698, 4.659, 1.107, 3.7216, 6.6787, 7.8234],
                  [4.589, 4.6167, 0.8701, 0.67, 2.0136, 7.8718]],
    'offset': [[4.4751, 4.7015, 4.413, 5.6772, 6.7892, 7.2667]],
}

MEL = {"sample_rate": 16000, "n_fft": 512, "win_length": 400, "hop_length": 160, "n_mels": 8, "f_min": 60.0,
       "f_max": 7000.0}
#: torchaudio.transforms.MelSpectrogram of the golden sound: its first two frames
MEL_FRAMES = [[203.32587, 736.9317, 216.29185, 113.47266, 33.51532, 2.25908, 0.17726, 0.0944],
              [218.10938, 1477.65918, 44.67378, 109.90873, 217.09976, 257.27551, 115.81109, 7.5853]]


def _host(a):
    return nbxtensor.from_numpy(np.asarray(a), device="cpu")


def _golden_sound():
    n = np.arange(640)
    return (0.3 * np.sin(n * 0.21) + 0.2 * np.sin(n * n * 0.003)).astype(np.float32)


def _by_definition(x, source, target, zeros=6, rolloff=0.99):
    cutoff, at = min(source, target) * rolloff, np.arange(len(x)) / source
    out = np.empty(math.ceil(len(x) * target / source))
    for j in range(len(out)):
        t = np.clip((at - j / target) * cutoff, -zeros, zeros)
        out[j] = (x.astype(np.float64) * np.sinc(t) * np.cos(t * np.pi / 2 / zeros) ** 2 * cutoff / source).sum()
    return out


@pytest.mark.parametrize("source,target", [(48000, 16000), (44100, 16000), (24000, 16000), (22050, 16000),
                                           (8000, 16000),
                                           (16000, 24000), (11025, 16000), (16000, 44100)])
@pytest.mark.parametrize("length", [1, 7, 160, 3001])
def test_a_new_rate_is_the_windowed_sinc_at_each_output_instant(source, target, length):
    x = np.random.default_rng(length).uniform(-1, 1, length).astype(np.float32)
    got = audio.resample(_host(x), source, target, **HANN).numpy()
    want = _by_definition(x, source, target)
    assert got.dtype == np.float32 and got.shape == want.shape
    assert np.abs(got - want).max() < 1e-6


@pytest.mark.parametrize("key,options", [
    ("hann 44100 16000", HANN), ("hann 24000 16000", HANN),
    ("kaiser 16000 24000", {"lowpass_filter_width": 16, "rolloff": 0.9, "method": "sinc_interp_kaiser", "beta": 8.5})])
def test_a_new_rate_gives_torchaudio_s_samples(key, options):
    _, source, target = key.split()
    got = audio.resample(_host(_golden_sound()), int(source), int(target), **options).numpy()
    np.testing.assert_allclose(got[:24], GOLDEN[key], atol=2e-5, rtol=0)


def test_every_channel_is_filtered_alone_and_a_chunk_edge_changes_nothing(monkeypatch):
    x = np.random.default_rng(3).uniform(-1, 1, (2, 3, 4000)).astype(np.float32)
    whole = audio.resample(_host(x), 44100, 16000, **HANN).numpy()
    assert whole.shape == (2, 3, 1452)
    np.testing.assert_array_equal(whole[1, 2], audio.resample(_host(x[1, 2]), 44100, 16000, **HANN).numpy())
    monkeypatch.setattr(audio, "_CHUNK_BYTES", 4 * 475 * 2)              # two windows a product
    np.testing.assert_allclose(audio.resample(_host(x), 44100, 16000, **HANN).numpy(), whole, atol=5e-7, rtol=0)


def test_a_sound_past_fp32_s_whole_numbers_has_torchaudio_s_length():
    """torchaudio takes the ceiling of an fp32 quotient: 25 165 825 / 3 = 8 388 608.33 is 8 388 608 there, not ..609."""
    x = np.zeros(25165825, np.float32)
    assert audio.resample(_host(x), 48000, 16000, **HANN).shape == (8388608,)


def test_equal_rates_give_the_sound_itself_and_an_empty_sound_stays_empty():
    x = _host(np.ones(5, np.float32))
    assert audio.resample(x, 16000, 16000, **HANN) is x
    assert audio.resample(_host(np.ones((2, 0), np.float32)), 44100, 16000, **HANN).shape == (2, 0)


@pytest.mark.parametrize("change,says", [
    ({"rolloff": 0.0}, "rolloff"), ({"rolloff": 1.5}, "rolloff"), ({"method": "soxr"}, "method"),
    ({"lowpass_filter_width": 0}, "lowpass_filter_width"), ({"beta": 8.5}, "beta"),
    ({"method": "sinc_interp_kaiser"}, "beta")])
def test_a_value_that_shapes_no_filter_is_refused_by_name(change, says):
    with pytest.raises(ValueError, match=says):
        audio.resample(_host(np.ones(9, np.float32)), 44100, 16000, **{**HANN, **change})


def test_a_missing_value_is_never_assumed():
    with pytest.raises(TypeError, match="rolloff"):
        audio.resample(_host(np.ones(9, np.float32)), 44100, 16000, lowpass_filter_width=6, method="sinc_interp_hann")
    with pytest.raises(TypeError, match="preemphasis"):
        audio.kaldi_fbank(_host(np.ones(900, np.float32)), mel_bins=80,
                          **{k: v for k, v in KALDI.items() if k != "preemphasis"})


def test_whole_number_samples_are_refused():
    """Their scale is the reader's to state: 16-bit samples read as they are would be a sound 32768 times too loud."""
    with pytest.raises(TypeError, match="floating point"):
        audio.resample(_host(np.ones(9, np.int16)), 44100, 16000, **HANN)
    with pytest.raises(TypeError, match="floating point"):
        audio.kaldi_fbank(_host(np.ones(900, np.int16)), mel_bins=80, **KALDI)


def test_the_filterbank_is_kaldi_s_a_silence_included():
    x = _golden_sound()
    x[400:] = 0
    got = audio.kaldi_fbank(_host(x), mel_bins=12, **KALDI).numpy()
    np.testing.assert_allclose(got, GOLDEN["fbank"], atol=3e-4, rtol=0)
    silence = audio.kaldi_fbank(_host(np.zeros(400, np.float32)), mel_bins=80, **KALDI).numpy()
    assert silence.shape == (1, 80) and np.all(silence == np.float32(np.log(np.finfo(np.float32).eps)))


@pytest.mark.parametrize("key,change", [("whole", {}), ("reflected", {"snip_edges": False}),
                                        ("offset", {"remove_dc_offset": False})])
def test_the_ends_and_the_mean_of_a_frame_are_the_caller_s_to_state(key, change):
    """The rectangular window also shows the first sample pre-emphasised by itself: povey and hanning weigh it zero."""
    x = _golden_sound() + np.float32(0.1)
    got = audio.kaldi_fbank(_host(x), mel_bins=6, **{**KALDI, "window": "rectangular", **change}).numpy()
    if key == "reflected":
        assert got.shape == (4, 6)
        # a last shift more than half inside the sound has its frame
        assert audio.kaldi_fbank(_host(x[:620]), mel_bins=6, **{**KALDI, **change}).shape == (4, 6)
    np.testing.assert_allclose(got[:len(RAISED[key])], RAISED[key], atol=5e-4, rtol=0)


def test_a_high_frequency_at_or_below_zero_counts_from_the_nyquist():
    x = _host(_golden_sound())
    a = audio.kaldi_fbank(x, mel_bins=20, **{**KALDI, "high_freq": -400.0}).numpy()
    np.testing.assert_array_equal(a, audio.kaldi_fbank(x, mel_bins=20, **{**KALDI, "high_freq": 7600.0}).numpy())


@pytest.mark.parametrize("change,length,says", [
    ({"window": "blackman"}, 900, "window"), ({"low_freq": 9000.0}, 900, "band"), ({"high_freq": 9000.0}, 900, "band"),
    ({}, 399, "shorter than one frame of 400")])
def test_a_filterbank_nobody_can_compute_is_refused_by_name(change, length, says):
    with pytest.raises(ValueError, match=says):
        audio.kaldi_fbank(_host(np.ones(length, np.float32)), mel_bins=80, **{**KALDI, **change})


def test_the_answer_lies_on_the_input_s_device():
    if nbxtensor.device.count() < 1:
        pytest.skip("needs a device")
    x = _golden_sound()
    on_card = nbxtensor.from_numpy(x)
    for run in (lambda t: audio.resample(t, 24000, 16000, **HANN),
                lambda t: audio.kaldi_fbank(t, mel_bins=12, **KALDI)):
        got = run(on_card)
        assert str(got.device) == str(on_card.device) and str(run(_host(x)).device) == str(_host(x).device)
        np.testing.assert_array_equal(got.numpy(), run(_host(x)).numpy())


def test_the_mel_spectrogram_is_torchaudio_s():
    got = audio.mel_spectrogram(_host(_golden_sound()), **MEL).numpy()
    assert got.dtype == np.float32 and got.shape == (8, 5)
    np.testing.assert_allclose(got[:, :2].T, MEL_FRAMES, rtol=2e-5, atol=2e-5)


@pytest.mark.parametrize("n_fft,frames", [(512, 26), (511, 25)])
def test_every_channel_has_its_own_spectrogram_and_a_chunk_edge_changes_nothing(n_fft, frames, monkeypatch):
    x, mel = np.random.default_rng(5).uniform(-1, 1, (2, 3, 4000)).astype(np.float32), {**MEL, "n_fft": n_fft}
    whole = audio.mel_spectrogram(_host(x), **mel).numpy()
    assert whole.shape == (2, 3, 8, frames)
    np.testing.assert_array_equal(whole[1, 2], audio.mel_spectrogram(_host(x[1, 2]), **mel).numpy())
    monkeypatch.setattr(audio, "_CHUNK_BYTES", 8 * n_fft * 2)             # two frames a product
    np.testing.assert_allclose(audio.mel_spectrogram(_host(x), **mel).numpy(), whole, rtol=1e-6)
    assert audio.mel_spectrogram(_host(np.ones((0, 4000), np.float32)), **mel).shape == (0, 8, frames)


@pytest.mark.parametrize("change,says", [
    ({"n_fft": 0}, "n_fft"), ({"hop_length": 1.5}, "hop_length"), ({"n_mels": 0}, "n_mels"),
    ({"win_length": 513}, "window of 513"), ({"f_max": 60.0}, "band"), ({"f_max": 8001.0}, "band"),
    ({"f_min": -1.0}, "band")])
def test_a_spectrogram_that_cannot_be_is_refused_by_name(change, says):
    with pytest.raises(ValueError, match=says):
        audio.mel_spectrogram(_host(np.ones(900, np.float32)), **{**MEL, **change})


def test_a_sound_too_short_to_reflect_is_refused():
    assert audio.mel_spectrogram(_host(np.ones(257, np.float32)), **MEL).shape == (8, 2)
    with pytest.raises(ValueError, match="too short"):
        audio.mel_spectrogram(_host(np.ones(256, np.float32)), **MEL)
