import nelpy as nel
import numpy as np
import pandas as pd
import pytest
from scipy.signal.windows import dpss

from neuro_py import process
from neuro_py.process import pychronux as px


def test_spike_coherogram_matches_direct_tapered_fourier_sums() -> None:
    fs, length, nfft = 64, 128, 256
    t = np.arange(-1, length + 2) / fs
    bank = dpss(len(t), 2.5, 4).T * np.sqrt(fs)
    f = np.fft.fftfreq(nfft, d=1 / fs)
    mask = (f >= 2) & (f <= 20)
    f = f[mask]
    taper_fft = np.fft.fft(bank, nfft, axis=0)[mask]
    a = np.array([0, 0.26, 0.74, 1.997, 2, 2.95, 3.2])
    b = np.array([0.03, 0.29, 0.78, 1.75, 2.02, 3.05, 3.25, 4])
    coh, phase = process.mtcohgrampt(
        a[::-1], b, fs, [2, 20], movingwin=(2, 1), time_support=[0, 4]
    )
    np.testing.assert_array_equal(coh.index, f)
    assert coh.index.name == "frequency_hz"
    assert coh.columns.name == "time_s"
    assert coh.columns.tolist() == [1, 2, 3]
    for start in range(3):
        transforms = []
        for events in (a, b):
            local = events[(events >= start) & (events < start + 2)] - start
            weights = np.column_stack([np.interp(local, t, taper) for taper in bank.T])
            transform = np.exp(-2j * np.pi * np.outer(f, local - t[0])) @ weights
            transforms.append(transform - len(local) / len(t) * taper_fft)
        j1, j2 = transforms
        cross = np.mean(j1.conj() * j2, axis=1)
        expected = np.abs(cross) ** 2 / (
            np.mean(np.abs(j1) ** 2, axis=1) * np.mean(np.abs(j2) ** 2, axis=1)
        )
        np.testing.assert_allclose(coh[start + 1], expected, atol=1e-13)
        np.testing.assert_allclose(phase[start + 1], np.angle(cross), atol=1e-13)
        pooled = px.mtcoherencept(
            a, b, fs, [2, 20], window_duration=2, time_support=[[start, start + 2]]
        )
        np.testing.assert_allclose(coh[start + 1], pooled["Coherence"])


def test_spike_coherogram_phase_sign_reverses_with_input_order() -> None:
    a = np.arange(0.04, 8, 0.125)
    delay = 0.02
    b = a + delay
    kwargs = dict(movingwin=(2, 1), time_support=[0, 8])
    coh, phase = px.mtcohgrampt(a, b, 128, [4, 16], **kwargs)
    reverse_coh, reverse_phase = px.mtcohgrampt(b, a, 128, [4, 16], **kwargs)
    assert (coh.loc[8.0] > 0.95).all()
    np.testing.assert_allclose(phase.loc[8.0], -2 * np.pi * 8 * delay, atol=0.04)
    np.testing.assert_allclose(coh, reverse_coh)
    np.testing.assert_allclose(
        np.exp(1j * phase), np.exp(-1j * reverse_phase), atol=1e-13
    )


def test_spike_coherogram_respects_native_support_and_silent_windows() -> None:
    t1 = np.array([100.1, 101, 102.99, 103, 106.1, 107.998, 108, 109.5, 110])
    t2 = np.array([100.3, 101.2, 102.6, 104, 108.25, 109.71, 110])
    a = nel.SpikeTrainArray(
        timestamps=t1, support=nel.EpochArray([[100, 104], [106, 111]])
    )
    b = nel.SpikeTrainArray(
        timestamps=t2, support=nel.EpochArray([[101, 105], [106, 110]])
    )
    coh, phase = px.mtcohgrampt(
        a, b, 128, [1, 15], movingwin=(2, 2), time_support=[[99, 103], [106, 111]]
    )
    assert coh.columns.tolist() == [102, 107, 109]
    assert coh.attrs == phase.attrs
    assert coh.attrs["windows_s"] == [[101, 103], [106, 108], [108, 110]]
    assert coh.attrs["n_spikes"] == [[2, 2], [2, 0], [2, 2]]
    assert coh[107].isna().all() and phase[107].isna().all()
    raw_coh, raw_phase = px.mtcohgrampt(
        t1, t2, 128, [1, 15], movingwin=(2, 2), time_support=coh.attrs["windows_s"]
    )
    pd.testing.assert_frame_equal(coh, raw_coh)
    pd.testing.assert_frame_equal(phase, raw_phase)


def test_spike_coherogram_support_and_taper_validation() -> None:
    no_spikes = np.array([])
    events = np.array([0.1, 0.3, 0.6])
    coh, phase = px.mtcohgrampt(
        events, no_spikes, 128, [1, 15], movingwin=(2, 1), time_support=[0, 1]
    )
    assert coh.shape == phase.shape and len(coh.index) > 0 and not len(coh.columns)
    with pytest.raises(ValueError, match="time_support is required"):
        px.mtcohgrampt(events, no_spikes, 128, [1, 15], movingwin=(2, 1))
    with pytest.raises(ValueError, match="at least two tapers"):
        px.mtcohgrampt(events, events, 128, [1, 15], movingwin=(2, 1), n_tapers=1)
