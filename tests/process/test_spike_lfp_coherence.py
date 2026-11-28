import nelpy as nel
import numpy as np
import pandas as pd
import pytest
from numpy.typing import NDArray
from scipy.signal.windows import dpss

from neuro_py import process
from neuro_py.process import pychronux as px


def test_spike_lfp_coherence_matches_pooled_fourier_reference() -> None:
    fs, length, nfft = 128, 256, 256
    freq = [1, 25]
    support = [[0, 4], [7, 9]]
    x = np.random.default_rng(20).normal(size=9 * fs)
    spikes = np.array([0, 0.1, 1.996, 2, 2.27, 4, 6.2])
    t = np.arange(length) / fs
    bank = dpss(length, 2.5, 4).T * np.sqrt(fs)
    f = np.fft.fftfreq(nfft, 1 / fs)
    keep = (f >= freq[0]) & (f <= freq[1])
    f = f[keep]
    h_fft = np.fft.fft(bank, axis=0)[keep]
    j_lfp, j_spikes = [], []
    for start in [0, 2, 7]:
        x_window = x[start * fs : start * fs + length]
        events = spikes[(spikes >= start) & (spikes < start + 2)] - start
        j_lfp.append(np.fft.fft(x_window[:, None] * bank, axis=0)[keep] / fs)
        weights = np.stack([np.interp(events, t, taper) for taper in bank.T], axis=1)
        transform = np.exp(-2j * np.pi * np.outer(f, events)) @ weights
        j_spikes.append(transform - len(events) / length * h_fft)
    lfp_fft, spike_fft = np.concatenate(j_lfp, axis=1), np.concatenate(j_spikes, axis=1)
    cross = np.mean(lfp_fft.conj() * spike_fft, axis=1)
    power_lfp = np.mean(np.abs(lfp_fft) ** 2, axis=1)
    power_spike = np.mean(np.abs(spike_fft) ** 2, axis=1)
    expected = np.abs(cross) ** 2 / (power_lfp * power_spike)
    actual = process.mtcoherencecpt(
        x,
        spikes[::-1],
        fs,
        freq,
        time_support=support,
        window_duration=2,
        return_spectra=True,
    )
    np.testing.assert_array_equal(actual.index, f)
    np.testing.assert_allclose(actual["Coherence"], expected, atol=1e-13)
    np.testing.assert_allclose(actual["Phase"], np.angle(cross), atol=1e-13)
    np.testing.assert_allclose(actual["CSD"], cross, atol=1e-13)
    np.testing.assert_allclose(actual["LFP_power"], power_lfp, atol=1e-13)
    np.testing.assert_allclose(actual["Spike_power"], power_spike, atol=1e-13)
    assert actual.attrs["windows_s"] == [[0, 2], [2, 4], [7, 9]]
    assert (
        actual.attrs["n_spikes"] == 5
    )  # includes the final sample bin, excludes the gaps


def test_spike_lfp_coherence_recovers_peak_and_delay_sign() -> None:
    fs = 128
    t = np.arange(16 * fs) / fs
    # Both tones appear in the LFP, but spikes follow only 8 Hz and lag by 25 ms.
    x = np.cos(2 * np.pi * 8 * t) + np.cos(2 * np.pi * 15 * t)
    spikes = np.arange(0.025, 16, 0.125)
    actual = px.mtcoherencecpt(x, spikes, fs, [4, 20], window_duration=2)
    assert actual.loc[8.0, "Coherence"] > 0.9
    assert actual.loc[15.0, "Coherence"] < 0.2
    observed_angle = float(actual.loc[8.0, "Phase"])
    assert observed_angle == pytest.approx(-2 * np.pi * 8 * 0.025, abs=0.06)


def test_spike_lfp_coherence_uses_common_native_support_and_clock() -> None:
    fs = 128
    origin = 100
    t = np.arange(12 * fs) / fs
    x = np.sin(2 * np.pi * 8 * t)
    events = np.arange(0.07, 12, 0.125)
    lfp = nel.AnalogSignalArray(x, fs=fs, abscissa_vals=t + origin)
    lfp = lfp[nel.EpochArray([[100, 104], [107, 112]])]
    st = nel.SpikeTrainArray(
        timestamps=events + origin,
        support=nel.EpochArray([[101, 103], [108, 111]]),
        fs=30_000,
    )
    allowed = nel.EpochArray([[99, 110]])
    actual = px.mtcoherencecpt(
        lfp, st, fpass=[4, 12], time_support=allowed, window_duration=2
    )
    expected = px.mtcoherencecpt(
        x, events, fs, [4, 12], time_support=[[1, 3], [8, 10]], window_duration=2
    )
    pd.testing.assert_frame_equal(actual, expected, atol=1e-10, rtol=1e-10)
    assert actual.attrs["windows_s"] == [[101, 103], [108, 110]]
    assert actual.attrs["n_spikes"] == expected.attrs["n_spikes"]
    with pytest.raises(ValueError, match="No shared observation"):
        px.mtcoherencecpt(lfp, st, fpass=[4, 12], time_support=[[104, 107]])


@pytest.mark.parametrize("silence", ["spike", "lfp"])
def test_spike_lfp_coherence_is_undefined_for_zero_auto_power(silence: str) -> None:
    fs = 100
    t = np.arange(2 * fs) / fs
    lfp = np.cos(2 * np.pi * 8 * t) if silence == "spike" else np.zeros_like(t)
    spikes = np.array([]) if silence == "spike" else np.array([0.1, 0.3, 1.2])
    out = px.mtcoherencecpt(lfp, spikes, fs, [1, 20], window_duration=2)
    assert out.isna().all().all()


def test_spike_lfp_coherence_drops_windows_that_extend_beyond_continuous_support() -> (
    None
):
    fs = 100
    lfp = np.arange(210)
    bounds = [[0, 1], [1.005, 2.001]]
    spikes: NDArray[np.float64] = np.array([0.25, 1.9])
    # Both intervals offer samples, but the second doesn't contain a full second.
    out = px.mtcoherencecpt(
        lfp, spikes, fs, [1, 20], time_support=bounds, window_duration=1
    )
    assert out.attrs["windows_s"] == [[0, 1]]
    assert out.attrs["n_spikes"] == 1
