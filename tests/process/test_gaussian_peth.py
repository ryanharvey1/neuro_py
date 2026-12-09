"""Regression tests for exact-time Gaussian peri-event rates."""

import numpy as np
import pandas as pd
import pytest
from nelpy import EpochArray, SpikeTrainArray
from nelpy import utils as nelpy_utils
from numpy.typing import NDArray
from scipy.special import erf

from neuro_py.process.peri_event import crossCorr, peth


def gaussian_sum(
    lags: NDArray[np.float64], spikes: NDArray[np.float64], sigma: float
) -> NDArray[np.float64]:
    """Sum unit-area Gaussian kernels truncated at four standard deviations."""
    offset = (lags[:, None] - spikes) / sigma
    weight = np.where(np.abs(offset) <= 4, np.exp(-0.5 * offset**2), 0)
    return weight.sum(axis=1) / (sigma * np.sqrt(2 * np.pi) * erf(4 / np.sqrt(2)))


def test_gaussian_peth_resolves_two_latencies_in_one_histogram_bin() -> None:
    events = np.array([1.0, 2.0, 3.0, 4.0])
    latencies = np.array([0.092, 0.108])
    spikes = SpikeTrainArray(
        events + latencies[:, None], fs=1000, support=EpochArray([0, 5])
    )

    result = peth(
        spikes, events, window=[-0.21, 0.21], bin_width=0.02, gaussian_sigma=0.02
    )
    hist = peth(spikes, events, window=[-0.2, 0.2], bin_width=0.02)

    assert isinstance(result, pd.DataFrame)
    assert isinstance(hist, pd.DataFrame)
    np.testing.assert_array_equal(result.columns, hist.columns)
    np.testing.assert_allclose(result.index, hist.index, atol=1e-14)
    np.testing.assert_array_equal(hist[0], hist[1])
    lags = result.index.to_numpy()
    expected = np.column_stack(
        [gaussian_sum(lags, np.array([latency]), 0.02) for latency in latencies]
    )
    np.testing.assert_allclose(result, expected, atol=1e-12)
    centroids = (result.to_numpy().T @ lags) / result.sum(axis=0)
    np.testing.assert_allclose(centroids, latencies, atol=2e-6)


def test_gaussian_peth_uses_full_recorded_windows_and_counts_silent_trials() -> None:
    spikes = SpikeTrainArray(
        [[0.24, 0.25, 0.5, 0.75, 0.9, 2.05], []],
        fs=1000,
        support=EpochArray([[0, 1], [2, 4]]),
    )
    events = np.array([3.5, 1.0, 0.5, 2.1, np.nan])

    result = peth(
        spikes, events, window=[-0.25, 0.25], bin_width=0.1, gaussian_sigma=0.1
    )

    assert isinstance(result, pd.DataFrame)
    lags = result.index.to_numpy()
    # 0.5 and 3.5 have complete windows. The second is silent. A spike at
    # the first window's left edge contributes; the spike at its stop does not.
    expected = gaussian_sum(lags, np.array([-0.25, 0.0]), 0.1) / 2
    np.testing.assert_allclose(result[0], expected)
    np.testing.assert_array_equal(result[1], 0)


def test_gaussian_peth_default_lags_match_histogram_and_capture_narrow_peak() -> None:
    events = np.array([0.5])
    spikes = SpikeTrainArray(events, fs=1000, support=EpochArray([0, 1]))
    sigma = 0.0002

    histogram = peth(spikes, events)
    gaussian = peth(spikes, events, gaussian_sigma=sigma)

    assert isinstance(gaussian, pd.DataFrame)
    assert isinstance(histogram, pd.DataFrame)
    assert gaussian.shape == (101, 1)
    pd.testing.assert_index_equal(gaussian.index, histogram.index)
    expected = gaussian_sum(gaussian.index.to_numpy(), np.array([0.0]), sigma)
    np.testing.assert_allclose(gaussian[0], expected)
    assert gaussian.loc[0.0, 0] > 0


def test_gaussian_peth_explicit_window_can_sample_between_narrow_peaks() -> None:
    events = np.array([0.5])
    spikes = SpikeTrainArray(events, fs=1000, support=EpochArray([0, 1]))

    result = peth(spikes, events, window=[-0.1, 0.1], gaussian_sigma=0.0002)

    assert isinstance(result, pd.DataFrame)
    assert result.shape == (100, 1)
    np.testing.assert_allclose(np.min(np.abs(result.index)), 0.001)
    np.testing.assert_array_equal(result[0], 0)


def test_gaussian_peth_requires_positive_implicit_bin_count() -> None:
    with pytest.raises(ValueError, match="n_bins must be positive"):
        peth(np.array([0.5]), np.array([0.5]), n_bins=0, gaussian_sigma=0.01)


def test_gaussian_peth_reuses_spikes_in_overlapping_windows() -> None:
    spikes = SpikeTrainArray([[1]], fs=1000, support=EpochArray([0, 2]))
    events = np.array([1.125, 1.0])

    result = peth(spikes, events, n_bins=3, bin_width=0.125, gaussian_sigma=0.1)

    assert isinstance(result, pd.DataFrame)
    lags = result.index.to_numpy()
    np.testing.assert_allclose(lags, [-0.125, 0.0, 0.125])
    np.testing.assert_allclose(
        result[0], gaussian_sum(lags, np.array([-0.125, 0.0]), 0.1) / 2
    )


def test_gaussian_peth_returns_zeros_for_a_silent_recording() -> None:
    spikes = SpikeTrainArray([[], []], fs=1000, support=EpochArray([0, 1]))

    result = peth(spikes, np.array([0.5]), n_bins=4, bin_width=0.1, gaussian_sigma=0.02)

    assert isinstance(result, pd.DataFrame)
    assert result.shape == (5, 2)
    np.testing.assert_array_equal(result.to_numpy(), 0)


def test_gaussian_peth_includes_spikes_in_the_partial_final_bin() -> None:
    spikes = SpikeTrainArray([[1.16]], fs=1000, support=EpochArray([0, 2]))

    result = peth(
        spikes,
        np.array([1.0]),
        window=[-0.1, 0.17],
        bin_width=0.1,
        gaussian_sigma=0.04,
    )

    assert isinstance(result, pd.DataFrame)
    lags = result.index.to_numpy()
    np.testing.assert_allclose(lags, [-0.05, 0.05])
    np.testing.assert_allclose(result[0], gaussian_sum(lags, np.array([0.16]), 0.04))


def test_gaussian_peth_accepts_recorded_boundary_with_float_roundoff() -> None:
    spikes = SpikeTrainArray([[0.3]], fs=1000, support=EpochArray([0.2, 0.4]))

    result = peth(
        spikes,
        np.array([0.3]),
        window=[-0.1, 0.1],
        bin_width=0.05,
        gaussian_sigma=0.05,
    )

    assert isinstance(result, pd.DataFrame)
    assert result.shape == (4, 1)
    np.testing.assert_allclose(
        result[0], gaussian_sum(result.index.to_numpy(), np.array([0.0]), 0.05)
    )


@pytest.mark.parametrize(
    ("event", "window", "expected_spikes"),
    [(0.1, [0, 0.2], []), (0.4, [-0.1, 0.1], [-0.1])],
)
def test_gaussian_peth_has_half_open_decimal_boundaries(
    event: float, window: list[float], expected_spikes: list[float]
) -> None:
    spikes = SpikeTrainArray([[0.3]], fs=1000, support=EpochArray([0, 1]))

    result = peth(
        spikes, np.array([event]), window=window, bin_width=0.01, gaussian_sigma=0.05
    )

    assert isinstance(result, pd.DataFrame)
    expected = gaussian_sum(result.index.to_numpy(), np.array(expected_spikes), 0.05)
    np.testing.assert_allclose(result[0], expected, atol=1e-12)


@pytest.mark.parametrize("event", [1e9, 1e12])
def test_gaussian_peth_preserves_event_coincident_spikes_on_large_clocks(
    event: float,
) -> None:
    spikes = SpikeTrainArray([[event]], fs=30000, support=EpochArray([0, event + 1]))

    result = peth(
        spikes,
        np.array([event]),
        window=[-3e-5, 7e-5],
        bin_width=2e-5,
        gaussian_sigma=3e-5,
    )

    assert isinstance(result, pd.DataFrame)
    np.testing.assert_allclose(
        result.index, np.array([-2, 0, 2, 4, 6]) * 1e-5, atol=1e-15
    )
    expected = gaussian_sum(result.index.to_numpy(), np.array([0.0]), 3e-5)
    np.testing.assert_allclose(result[0], expected)


@pytest.mark.parametrize(("window", "full_bins"), [([10, 10.01], 1), ([10, 10.03], 3)])
def test_gaussian_peth_preserves_full_bins_for_shifted_windows(
    window: list[float], full_bins: int
) -> None:
    events = np.array([1.0])
    spikes = SpikeTrainArray([[11.005]], fs=1000, support=EpochArray([0, 12]))

    result = peth(spikes, events, window=window, bin_width=0.01, gaussian_sigma=0.02)

    assert isinstance(result, pd.DataFrame)
    assert result.shape == (full_bins, 1)
    lags = window[0] + (np.arange(full_bins) + 0.5) * 0.01
    np.testing.assert_allclose(result.index, lags, rtol=0, atol=1e-14)
    np.testing.assert_allclose(result[0], gaussian_sum(lags, np.array([10.005]), 0.02))


def test_gaussian_peth_rejects_a_window_shorter_than_one_full_bin() -> None:
    spikes = SpikeTrainArray([[11.005]], fs=1000, support=EpochArray([0, 12]))

    with pytest.raises(ValueError, match="bin_width is longer than the event window"):
        peth(
            spikes,
            np.array([1.0]),
            window=[10, 10.009],
            bin_width=0.01,
            gaussian_sigma=0.02,
        )


def test_gaussian_peth_explains_how_to_upgrade_older_nelpy(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delattr(nelpy_utils, "kernel_rate")
    events = np.array([0.5])
    spike_times = np.array([0.5])
    spikes = SpikeTrainArray(spike_times, fs=1000, support=EpochArray([0, 1]))

    with pytest.raises(ImportError, match="kernel_rate.*0baa910.*pip install"):
        peth(spikes, events, gaussian_sigma=0.02)

    result = peth(spikes, events, bin_width=0.01, n_bins=4)
    assert isinstance(result, pd.DataFrame)
    np.testing.assert_array_equal(result[0], crossCorr(events, spike_times, 0.01, 4))


def test_peth_defaults_to_crosscorr() -> None:
    events = np.array([0.5, 1.0])
    spike_times = np.array([0.4, 0.55, 1.05])
    spikes = SpikeTrainArray(spike_times, fs=1000, support=EpochArray([0, 2]))

    result = peth(spikes, events, n_bins=4, bin_width=0.125)

    assert isinstance(result, pd.DataFrame)
    np.testing.assert_array_equal(result.index, np.linspace(-0.25, 0.25, 5))
    np.testing.assert_array_equal(result[0], crossCorr(events, spike_times, 0.125, 4))


def test_gaussian_peth_rejects_inputs_without_an_averaged_spike_rate() -> None:
    events = np.array([0.5])
    spikes = SpikeTrainArray([[0.5]], fs=1000, support=EpochArray([0, 1]))

    with pytest.raises(TypeError, match="1-D real NumPy array"):
        peth(np.array([[0.5]]), events, gaussian_sigma=0.1)
    with pytest.raises(ValueError, match="average=True"):
        peth(spikes, events, average=False, gaussian_sigma=0.1)


def test_gaussian_peth_numpy_counts_silent_windows_without_support() -> None:
    spikes = np.array([0.54])
    events = np.array([np.nan, 1.5, np.inf, 0.5, -np.inf])

    result = peth(
        spikes, events, window=[-0.2, 0.2], bin_width=0.04, gaussian_sigma=0.05
    )

    assert isinstance(result, pd.DataFrame)
    expected = gaussian_sum(result.index.to_numpy(), np.array([0.04]), 0.05) / 2
    np.testing.assert_allclose(result[0], expected, atol=1e-12)


def test_gaussian_peth_numpy_accepts_an_empty_unit() -> None:
    result = peth(np.array([]), np.array([0.5]), n_bins=4, gaussian_sigma=0.05)

    assert isinstance(result, pd.DataFrame)
    assert result.shape == (5, 1)
    np.testing.assert_array_equal(result[0], 0)


def test_gaussian_peth_numpy_support_matches_spike_train_array_across_a_gap() -> None:
    start, stop = 0.0, 1.0
    support = EpochArray([[start, stop], [2, 3]])
    spikes = np.array([1.02, 0.28, 0.05, np.nextafter(start, -np.inf)])
    events = np.array([2.5, 1.0, 0.25])
    spike_array = SpikeTrainArray(spikes, fs=1000, support=support)

    actual = peth(
        spikes,
        events,
        window=[-0.25, 0.25],
        bin_width=0.1,
        gaussian_sigma=0.075,
        support=support,
    )
    expected = peth(
        spike_array,
        events,
        window=[-0.25, 0.25],
        bin_width=0.1,
        gaussian_sigma=0.075,
    )

    assert isinstance(actual, pd.DataFrame)
    assert isinstance(expected, pd.DataFrame)
    pd.testing.assert_frame_equal(actual, expected)
    # The middle event crosses a gap. The late event is recorded and silent.
    expected_rate = (
        gaussian_sum(actual.index.to_numpy(), np.array([-0.2, 0.03]), 0.075) / 2
    )
    np.testing.assert_allclose(actual[0], expected_rate)


def test_gaussian_peth_numpy_validates_spike_times_and_support() -> None:
    events = np.array([0.5])
    with pytest.raises(ValueError, match="NumPy spike times must be finite"):
        peth(np.array([np.nan]), events, gaussian_sigma=0.1)
    with pytest.raises(TypeError, match="support must be a nelpy EpochArray"):
        peth(np.array([0.5]), events, gaussian_sigma=0.1, support=[0, 1])
    with pytest.raises(ValueError, match="support is only accepted"):
        peth(np.array([0.5]), events, support=EpochArray([0, 1]))
    spikes = SpikeTrainArray(events, fs=1000, support=EpochArray([0, 1]))
    with pytest.raises(ValueError, match="support is only accepted"):
        peth(spikes, events, gaussian_sigma=0.1, support=EpochArray([0, 1]))


@pytest.mark.parametrize("sigma", [0, -0.1, np.nan, np.inf])
def test_gaussian_peth_requires_positive_finite_sigma(sigma: float) -> None:
    spikes = SpikeTrainArray([[0.5]], fs=1000, support=EpochArray([0, 1]))

    with pytest.raises(ValueError, match="gaussian_sigma"):
        peth(spikes, np.array([0.5]), gaussian_sigma=sigma)


@pytest.mark.parametrize("window", [[0.1], [0.1, -0.1], [0, np.inf]])
def test_gaussian_peth_requires_an_increasing_finite_window(
    window: list[float],
) -> None:
    spikes = SpikeTrainArray([[0.5]], fs=1000, support=EpochArray([0, 1]))

    with pytest.raises(ValueError, match="window"):
        peth(spikes, np.array([0.5]), window=window, gaussian_sigma=0.1)


def test_gaussian_peth_validates_output_spacing_and_event_shape() -> None:
    spikes = SpikeTrainArray([[0.5]], fs=1000, support=EpochArray([0, 1]))

    with pytest.raises(ValueError, match="bin_width"):
        peth(spikes, np.array([0.5]), bin_width=0, gaussian_sigma=0.1)
    with pytest.raises(ValueError, match="one-dimensional"):
        peth(spikes, np.array([[0.5]]), gaussian_sigma=0.1)


def test_gaussian_peth_rejects_missing_recording_support() -> None:
    spikes = SpikeTrainArray([[0.5]], fs=1000, support=EpochArray([0, 1]))

    with pytest.raises(ValueError, match="No fully recorded event windows"):
        peth(spikes, np.array([0.1, 0.9]), window=[-0.2, 0.2], gaussian_sigma=0.1)
    with pytest.raises(ValueError, match="No fully recorded event windows"):
        peth(SpikeTrainArray(empty=True), np.array([0.5]), gaussian_sigma=0.1)
