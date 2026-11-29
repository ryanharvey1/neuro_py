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


def test_spike_lfp_coherogram_columns_match_standalone_window_estimates() -> None:
    fs = 128
    rng = np.random.default_rng(31)
    lfp = rng.normal(size=6 * fs)
    spikes = np.array([0, 0.6, 1, 1.996, 2, 3.2, 4, 5.4, 6])
    gram = process.mtcohgramcpt(lfp, spikes, fs, [1, 25], movingwin=(2, 1))
    assert gram.columns.name == "time_s"
    assert gram.index.name == "frequency_hz"
    assert gram.columns.tolist() == [1, 2, 3, 4, 5]
    assert gram.attrs["n_spikes"] == [4, 3, 2, 2, 2]
    for start in range(5):
        window = px.mtcoherencecpt(
            lfp[start * fs : (start + 2) * fs],
            spikes - start,
            fs,
            [1, 25],
            window_duration=2,
        )
        np.testing.assert_array_equal(gram.index, window.index)
        np.testing.assert_allclose(gram.loc[:, start + 1], window.Coherence)


@pytest.mark.parametrize("native", [False, True])
@pytest.mark.parametrize("inside", [False, True])
@pytest.mark.parametrize("n_samples", [12, 30])
def test_overlapping_spike_lfp_windows_use_half_open_sample_bounds(
    native: bool, inside: bool, n_samples: int
) -> None:
    fs = 10
    timestamps = np.arange(n_samples) / fs
    signal = np.cos(np.arange(len(timestamps)))
    lfp = (
        nel.AnalogSignalArray(signal, fs=fs, abscissa_vals=timestamps)
        if native
        else signal
    )
    event = np.nextafter(1.2, -np.inf) if inside else 1.2

    gram = px.mtcohgramcpt(lfp, np.array([event]), fs, [0, 5], movingwin=(0.8, 0.1))

    assert gram.attrs["windows_s"][4] == [0.4, 1.2]
    assert gram.attrs["n_spikes"][4] == int(inside)
    assert gram.iloc[:, 4].notna().tolist() == [inside] * len(gram.index)


def test_native_spike_lfp_terminal_boundary_uses_untrimmed_clock() -> None:
    fs = 10
    time = np.arange(12) / fs
    lfp = nel.AnalogSignalArray(np.cos(time), fs=fs, abscissa_vals=time)

    gram = px.mtcohgramcpt(
        lfp,
        np.array([1.2]),
        fs,
        [0, 5],
        movingwin=(0.8, 0.1),
        time_support=[0.2, 1.5],
    )

    assert gram.attrs["windows_s"][-1] == [0.4, 1.2]
    assert gram.attrs["n_spikes"][-1] == 0
    assert gram.iloc[:, -1].isna().all()


def test_spike_lfp_keeps_spike_when_local_time_rounds_to_window_stop() -> None:
    event = np.nextafter(1.0, -np.inf)
    gram = px.mtcohgramcpt(
        np.cos(np.arange(20)), np.array([event]), 10, [0, 5], movingwin=(0.7, 0.1)
    )

    assert gram.attrs["windows_s"][3] == [0.3, 1.0]
    assert gram.attrs["n_spikes"][3] == 1
    assert gram.iloc[:, 3].notna().all()


def test_spike_lfp_coherogram_tracks_a_transient_coupled_epoch() -> None:
    fs = 128
    duration = 48
    t = np.arange(duration * fs) / fs
    rng = np.random.default_rng(23)
    lfp = np.cos(2 * np.pi * 8 * t) + 0.4 * rng.normal(size=len(t))
    # Thin homogeneous candidates. Spike rate averages 45 Hz throughout,
    # but theta phase biases spiking only during the middle 16 seconds.
    candidates = rng.uniform(0, duration, size=4320)
    inside = (candidates >= 16) & (candidates < 32)
    probability = 0.5 + inside * 0.5 * np.cos(2 * np.pi * 8 * candidates)
    events = candidates[rng.random(len(candidates)) < probability]
    gram = px.mtcohgramcpt(lfp, events, fs, [4, 16], (3, 5), movingwin=(4, 1))
    centers = gram.columns.to_numpy()
    theta = gram.loc[8.0]
    outside = (centers <= 14) | (centers >= 34)
    assert theta.loc[18:30].mean() > 0.75
    assert theta[outside].mean() < 0.35


def test_spike_lfp_coherogram_uses_native_support_and_keeps_silent_windows() -> None:
    fs, origin = 64, 128
    t = np.arange(12 * fs) / fs
    lfp = nel.AnalogSignalArray(
        np.cos(2 * np.pi * 8 * t), fs=fs, abscissa_vals=t + origin
    )
    lfp = lfp[nel.EpochArray([[128, 133], [135, 140]])]
    st = nel.SpikeTrainArray(
        timestamps=np.array([129, 129.1, 131, 137.1, 138.999, 139.1]),
        support=nel.EpochArray([[129, 132], [136, 140]]),
        fs=30_000,
    )
    gram = px.mtcohgramcpt(
        lfp,
        st,
        fpass=[4, 12],
        movingwin=(2, 1),
        time_support=[[129, 131], [136, 139]],
    )
    assert gram.columns.tolist() == [130, 137, 138]
    assert gram.attrs["windows_s"] == [[129, 131], [136, 138], [137, 139]]
    assert gram.attrs["n_spikes"] == [2, 1, 2]
    silent = px.mtcohgramcpt(lfp, np.array([]), fpass=[4, 12], movingwin=(2, 1))
    assert len(silent.columns) == 8
    assert silent.isna().all().all()
    assert silent.attrs["n_spikes"] == [0] * 8


def test_spike_lfp_coherogram_handles_incomplete_support_and_rejects_one_taper() -> (
    None
):
    signal = np.arange(210)
    events = np.array([])
    gram = px.mtcohgramcpt(
        signal,
        events,
        100,
        [1, 20],
        movingwin=(1, 0.5),
        time_support=[[1.005, 2.001]],
    )
    assert len(gram.index) > 0 and gram.shape[1] == 0
    assert not gram.attrs["n_spikes"]
    with pytest.raises(ValueError, match="at least two tapers"):
        px.mtcohgramcpt(signal, events, 100, [1, 20], (1, 1), movingwin=(1, 0.5))
