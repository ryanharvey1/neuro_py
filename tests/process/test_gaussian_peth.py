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
        spikes, events, window=[-0.2, 0.2], bin_width=0.02, gaussian_sigma=0.02
    )
    hist = peth(spikes, events, window=[-0.2, 0.2], bin_width=0.02)

    assert isinstance(result, pd.DataFrame)
    assert isinstance(hist, pd.DataFrame)
    np.testing.assert_array_equal(result.columns, hist.columns)
    pd.testing.assert_index_equal(result.index, hist.index)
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
        [[0.75, 1.0, 1.35, 1.75], []],
        fs=1000,
        support=EpochArray([[0, 2], [3, 6]]),
    )
    events = np.array([4.5, 1.7, 1.0, 3.1, np.nan])

    result = peth(
        spikes, events, window=[-0.25, 0.25], bin_width=0.1, gaussian_sigma=0.06
    )

    assert isinstance(result, pd.DataFrame)
    assert result.attrs["event_indices"] == [0, 2]
    lags = result.index.to_numpy()
    np.testing.assert_allclose(lags, [-0.2, -0.1, 0.0, 0.1, 0.2], atol=1e-15)
    # The lags reach from -0.2 to 0.2 s, so each event needs recorded support
    # from 0.44 s before it to 0.44 s after it. Events 1.0 and 4.5 qualify, and
    # 4.5 is silent. Event 1.7 has a recorded window but not the extra reach,
    # and 3.1 starts too close to the second segment. Spikes just outside
    # event 1.0's window still contribute.
    expected = gaussian_sum(lags, np.array([-0.25, 0.0, 0.35]), 0.06) / 2
    np.testing.assert_allclose(result[0], expected)
    np.testing.assert_array_equal(result[1], 0)

    eventwise = peth(
        spikes,
        events,
        window=[-0.25, 0.25],
        bin_width=0.1,
        gaussian_sigma=0.06,
        average=False,
    )
    assert isinstance(eventwise, tuple)
    rates, event_lags = eventwise
    assert rates.shape == (lags.size, 2, events.size)
    np.testing.assert_array_equal(event_lags, lags)
    np.testing.assert_array_equal(rates[:, :, 0], 0)
    np.testing.assert_array_equal(rates[:, 1, 2], 0)
    assert np.isnan(rates[:, :, [1, 3, 4]]).all()
    np.testing.assert_allclose(rates[:, 0, 2], 2 * expected)
    np.testing.assert_allclose(np.nanmean(rates, axis=-1), result.to_numpy())


def test_gaussian_peth_reports_the_trial_cohort_at_each_bandwidth() -> None:
    events = np.array([1.0, 0.23])
    spikes = SpikeTrainArray([1.0], fs=1000, support=EpochArray([0, 2]))
    window = [-0.1, 0.1]

    narrow = peth(spikes, events, window=window, bin_width=0.02, gaussian_sigma=0.02)
    wide = peth(spikes, events, window=window, bin_width=0.02, gaussian_sigma=0.04)

    assert isinstance(narrow, pd.DataFrame)
    assert isinstance(wide, pd.DataFrame)
    assert narrow.attrs["event_indices"] == [0, 1]
    assert wide.attrs["event_indices"] == [0]
    # Reuse the wider kernel's cohort when comparing smoothing widths.
    same_events = peth(
        spikes,
        events[wide.attrs["event_indices"]],
        window=window,
        bin_width=0.02,
        gaussian_sigma=0.02,
    )
    assert isinstance(same_events, pd.DataFrame)
    np.testing.assert_allclose(same_events[0], 2 * narrow[0])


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


@pytest.mark.parametrize(
    ("window", "bin_width"),
    [([-0.5, 0.5], 0.01), ([-0.3, 0.3], 0.1), ([-0.25, 0.25], 0.005)],
)
def test_gaussian_peth_explicit_window_lags_match_histogram(
    window: list[float], bin_width: float
) -> None:
    spikes = SpikeTrainArray([[1.0, 1.2]], fs=1000, support=EpochArray([0, 3]))
    events = np.array([1.1, 1.5])

    histogram = peth(spikes, events, window=window, bin_width=bin_width)
    gaussian = peth(
        spikes, events, window=window, bin_width=bin_width, gaussian_sigma=0.02
    )

    assert isinstance(histogram, pd.DataFrame)
    assert isinstance(gaussian, pd.DataFrame)
    pd.testing.assert_index_equal(gaussian.index, histogram.index)
    assert np.min(np.abs(gaussian.index)) < 1e-12


def test_gaussian_peth_asymmetric_window_keeps_histogram_lags_and_endpoints() -> None:
    spikes = SpikeTrainArray([[1.0, 1.2]], fs=1000, support=EpochArray([0, 3]))
    events = np.array([1.1, 1.5])

    histogram = peth(spikes, events, window=[-0.2, 0.5], bin_width=0.01)
    gaussian = peth(
        spikes, events, window=[-0.2, 0.5], bin_width=0.01, gaussian_sigma=0.02
    )

    assert isinstance(histogram, pd.DataFrame)
    assert isinstance(gaussian, pd.DataFrame)
    # Every histogram lag is reused exactly. The Gaussian also keeps the 0.5 s
    # endpoint, which roundoff pushes just past the histogram's window.
    assert histogram.index.isin(gaussian.index).all()
    assert len(gaussian) == 71
    np.testing.assert_allclose(gaussian.index[[0, -1]], [-0.2, 0.5], atol=1e-12)


def test_gaussian_peth_explicit_window_samples_an_event_coincident_spike() -> None:
    events = np.array([0.5])
    spikes = SpikeTrainArray(events, fs=1000, support=EpochArray([0, 1]))
    sigma = 0.0002

    result = peth(spikes, events, window=[-0.1, 0.1], gaussian_sigma=sigma)

    assert isinstance(result, pd.DataFrame)
    assert result.shape == (101, 1)
    lags = result.index.to_numpy()
    np.testing.assert_allclose(result[0], gaussian_sum(lags, np.array([0.0]), sigma))
    assert result[0].iloc[np.argmin(np.abs(lags))] > 0


@pytest.mark.parametrize(
    ("window", "bin_width", "first", "last"),
    [
        ([-0.15, 0.25], 0.04, -3, 6),
        ([100.0, 100.002], 0.001, 100_000, 100_002),
        ([1023.9999999, 1024.00000025], 0.001, 1_024_000, 1_024_000),
    ],
)
def test_gaussian_peth_uses_exact_lags_when_histogram_labels_drift(
    window: list[float], bin_width: float, first: int, last: int
) -> None:
    rate = peth(
        np.array([first * bin_width]),
        np.array([0.0]),
        window=window,
        bin_width=bin_width,
        gaussian_sigma=bin_width,
    )

    assert isinstance(rate, pd.DataFrame)
    lags = np.arange(first, last + 1) * bin_width
    np.testing.assert_array_equal(rate.index, lags)
    np.testing.assert_allclose(rate[0], gaussian_sum(lags, lags[:1], bin_width))


def test_gaussian_peth_narrow_kernel_can_fall_between_samples() -> None:
    events = np.array([0.5])
    spikes = SpikeTrainArray(events + 0.001, fs=1000, support=EpochArray([0, 1]))

    # Samples are 2 ms apart, so a spike 1 ms from the nearest sample is out of
    # reach of a Gaussian that is truncated at 0.8 ms.
    result = peth(spikes, events, window=[-0.1, 0.1], gaussian_sigma=0.0002)

    assert isinstance(result, pd.DataFrame)
    np.testing.assert_array_equal(result[0], 0)


def test_gaussian_peth_requires_positive_implicit_bin_count() -> None:
    with pytest.raises(ValueError, match="n_bins must be positive"):
        peth(np.array([0.5]), np.array([0.5]), n_bins=0, gaussian_sigma=0.01)


def test_gaussian_peth_reuses_spikes_in_overlapping_windows() -> None:
    spikes = SpikeTrainArray([[1]], fs=1000, support=EpochArray([0, 2]))
    events = np.array([1.125, 1.0])

    kwargs = dict(n_bins=3, bin_width=0.125, gaussian_sigma=0.0625)
    result = peth(spikes, events, **kwargs)
    eventwise = peth(spikes, events, average=False, **kwargs)

    assert isinstance(result, pd.DataFrame)
    assert isinstance(eventwise, tuple)
    rates, lags = eventwise
    np.testing.assert_array_equal(lags, [-0.125, 0.0, 0.125])
    np.testing.assert_array_equal(lags, result.index.to_numpy())
    expected = np.column_stack(
        [gaussian_sum(lags, np.array([offset]), 0.0625) for offset in [-0.125, 0.0]]
    )
    # The first event's last lag is exactly at the four-sigma cutoff.
    assert expected[-1, 0] > 0
    np.testing.assert_allclose(rates[:, 0, :], expected)
    np.testing.assert_allclose(result[0], expected.mean(axis=1))


def test_gaussian_peth_returns_zeros_for_a_silent_recording() -> None:
    spikes = SpikeTrainArray([[], []], fs=1000, support=EpochArray([0, 1]))

    result = peth(spikes, np.array([0.5]), n_bins=4, bin_width=0.1, gaussian_sigma=0.02)

    assert isinstance(result, pd.DataFrame)
    assert result.shape == (5, 2)
    np.testing.assert_array_equal(result.to_numpy(), 0)


def test_gaussian_peth_uses_spikes_just_outside_the_window() -> None:
    spikes = SpikeTrainArray([[1.15]], fs=1000, support=EpochArray([0, 2]))

    result = peth(
        spikes,
        np.array([1.0]),
        window=[-0.1, 0.1],
        bin_width=0.1,
        gaussian_sigma=0.04,
    )

    assert isinstance(result, pd.DataFrame)
    lags = result.index.to_numpy()
    np.testing.assert_allclose(lags, [-0.1, 0.0, 0.1], atol=1e-15)
    np.testing.assert_allclose(result[0], gaussian_sum(lags, np.array([0.15]), 0.04))
    assert result[0].iloc[-1] > 0


def test_gaussian_peth_stays_flat_at_window_edges_for_steady_firing() -> None:
    spikes = SpikeTrainArray(
        np.arange(0.0005, 20, 0.001), fs=30000, support=EpochArray([0, 20])
    )
    events = np.array([5.0003, 10.0007, 15.0002])

    result = peth(
        spikes, events, window=[-0.1, 0.1], bin_width=0.01, gaussian_sigma=0.005
    )

    assert isinstance(result, pd.DataFrame)
    # Clipping each trial to its window would roughly halve the edge samples.
    np.testing.assert_allclose(result[0], 1000, rtol=1e-3)


def test_gaussian_peth_matches_a_wider_window_cropped_to_the_same_lags() -> None:
    rng = np.random.default_rng(3)
    spikes = SpikeTrainArray(
        [np.sort(rng.uniform(0, 100, 3000)), np.sort(rng.uniform(0, 100, 500))],
        fs=30000,
        support=EpochArray([0, 100]),
    )
    events = np.sort(rng.uniform(5, 95, 40))

    narrow = peth(
        spikes, events, window=[-0.1, 0.1], bin_width=0.01, gaussian_sigma=0.02
    )
    wide = peth(spikes, events, window=[-0.3, 0.3], bin_width=0.01, gaussian_sigma=0.02)

    assert isinstance(narrow, pd.DataFrame)
    assert isinstance(wide, pd.DataFrame)
    cropped = wide.reindex(narrow.index, method="nearest", tolerance=1e-9)
    np.testing.assert_allclose(narrow, cropped, rtol=1e-10, atol=1e-10)


def test_gaussian_peth_accepts_recorded_boundary_with_float_roundoff() -> None:
    event, spike = 0.3, 0.31
    spikes = SpikeTrainArray([[spike]], fs=1000, support=EpochArray([0.2, 0.4]))

    # The lags and the four-sigma reach together span exactly [0.2, 0.4].
    result = peth(
        spikes,
        np.array([event]),
        window=[-0.05, 0.05],
        bin_width=0.05,
        gaussian_sigma=0.0125,
    )

    assert isinstance(result, pd.DataFrame)
    assert result.shape == (3, 1)
    expected = gaussian_sum(result.index.to_numpy(), np.array([spike - event]), 0.0125)
    np.testing.assert_allclose(result[0], expected)


def test_gaussian_peth_counts_spikes_on_both_window_edges() -> None:
    spikes = SpikeTrainArray([[0.3, 0.5]], fs=1000, support=EpochArray([0, 1]))

    result = peth(
        spikes,
        np.array([0.4]),
        window=[-0.1, 0.1],
        bin_width=0.01,
        gaussian_sigma=0.047,
    )

    assert isinstance(result, pd.DataFrame)
    expected = gaussian_sum(result.index.to_numpy(), np.array([-0.1, 0.1]), 0.047)
    np.testing.assert_allclose(result[0], expected, atol=1e-12)
    np.testing.assert_allclose(result[0], result[0].to_numpy()[::-1], atol=1e-9)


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


def test_gaussian_peth_rejects_incomplete_support_on_large_clocks() -> None:
    clock = 1e12
    tick = np.spacing(clock)
    start, stop = clock + 3 * tick, clock + 1
    recorded_event = clock + 0.5
    spikes = SpikeTrainArray(
        [start, recorded_event, stop - 2 * tick],
        fs=30_000,
        support=EpochArray([start, stop]),
    )
    events = np.array([clock, start + tick, recorded_event, stop - tick])

    rate = peth(spikes, events, n_bins=1, bin_width=0.0001, gaussian_sigma=0.0001)

    assert isinstance(rate, pd.DataFrame)
    # The first event is outside support. The second and fourth are recorded,
    # but their required kernel spans cross one of the support boundaries.
    assert rate.attrs["event_indices"] == [2]
    np.testing.assert_allclose(
        rate[0], gaussian_sum(np.array([0.0]), np.array([0.0]), 0.0001)
    )


@pytest.mark.parametrize(
    ("window", "n_lags"),
    [([0, 0.01], 2), ([0, 0.03], 4), ([10, 10.01], 2), ([10, 10.03], 4)],
)
def test_gaussian_peth_keeps_the_lag_count_for_shifted_windows(
    window: list[float], n_lags: int
) -> None:
    event = 1.0
    spike = event + window[0] + 0.005
    spikes = SpikeTrainArray([[spike]], fs=1000, support=EpochArray([0, 12]))

    result = peth(
        spikes, np.array([event]), window=window, bin_width=0.01, gaussian_sigma=0.02
    )

    assert isinstance(result, pd.DataFrame)
    assert result.shape == (n_lags, 1)
    lags = result.index.to_numpy()
    np.testing.assert_allclose(
        lags, window[0] + np.arange(n_lags) * 0.01, rtol=0, atol=1e-9
    )
    expected = gaussian_sum(lags, np.array([spike - event]), 0.02)
    np.testing.assert_allclose(result[0], expected)


def test_gaussian_peth_samples_zero_in_a_window_narrower_than_bin_width() -> None:
    spikes = SpikeTrainArray([[1.0]], fs=1000, support=EpochArray([0, 2]))

    result = peth(
        spikes,
        np.array([1.0]),
        window=[-0.004, 0.004],
        bin_width=0.01,
        gaussian_sigma=0.002,
    )

    assert isinstance(result, pd.DataFrame)
    np.testing.assert_array_equal(result.index, [0.0])
    np.testing.assert_allclose(
        result[0], gaussian_sum(np.array([0.0]), np.array([0.0]), 0.002)
    )


def test_gaussian_peth_rejects_a_window_without_a_lag_sample() -> None:
    spikes = SpikeTrainArray([[11.005]], fs=1000, support=EpochArray([0, 12]))

    with pytest.raises(ValueError, match="multiple of bin_width"):
        peth(
            spikes,
            np.array([1.0]),
            window=[10.001, 10.009],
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


@pytest.mark.parametrize("average", [True, False])
def test_gaussian_peth_rejects_multidimensional_numpy_input(average: bool) -> None:
    with pytest.raises(TypeError, match="1-D real NumPy array"):
        peth(np.array([[0.5]]), np.array([0.5]), average=average, gaussian_sigma=0.1)


def test_gaussian_peth_eventwise_keeps_an_all_excluded_cohort() -> None:
    result = peth(
        np.array([0.5]),
        np.array([0.0, np.nan]),
        n_bins=1,
        bin_width=0.1,
        support=EpochArray([0, 1]),
        gaussian_sigma=0.1,
        average=False,
    )
    assert isinstance(result, tuple)
    rates, lags = result
    assert rates.shape == (1, 1, 2)
    assert np.isnan(rates).all()
    np.testing.assert_array_equal(lags, [0.0])


def test_gaussian_peth_numpy_counts_silent_windows_without_support() -> None:
    spikes = np.array([0.54])
    events = np.array([np.nan, 1.5, np.inf, 0.5, -np.inf])

    result = peth(
        spikes, events, window=[-0.2, 0.2], bin_width=0.04, gaussian_sigma=0.05
    )

    assert isinstance(result, pd.DataFrame)
    assert result.attrs["event_indices"] == [1, 3]
    expected = gaussian_sum(result.index.to_numpy(), np.array([0.04]), 0.05) / 2
    np.testing.assert_allclose(result[0], expected, atol=1e-12)

    eventwise = peth(
        spikes,
        events,
        window=[-0.2, 0.2],
        bin_width=0.04,
        gaussian_sigma=0.05,
        average=False,
    )
    assert isinstance(eventwise, tuple)
    rates, lags = eventwise
    np.testing.assert_array_equal(lags, result.index)
    assert rates.shape == (lags.size, 1, events.size)
    assert np.isnan(rates[:, 0, [0, 2, 4]]).all()
    np.testing.assert_array_equal(rates[:, 0, 1], 0)
    np.testing.assert_allclose(rates[:, 0, 3], 2 * expected, atol=1e-12)


def test_gaussian_peth_numpy_accepts_an_empty_unit() -> None:
    result = peth(np.array([]), np.array([0.5]), n_bins=4, gaussian_sigma=0.05)

    assert isinstance(result, pd.DataFrame)
    assert result.shape == (5, 1)
    np.testing.assert_array_equal(result[0], 0)


def test_gaussian_peth_numpy_support_matches_spike_train_array_across_a_gap() -> None:
    start, stop = 0.0, 1.0
    support = EpochArray([[start, stop], [2, 3]])
    spikes = np.array([1.02, 0.28, 0.05, np.nextafter(start, -np.inf)])
    events = np.array([2.5, 1.0, 0.5])
    spike_array = SpikeTrainArray(spikes, fs=1000, support=support)

    actual = peth(
        spikes,
        events,
        window=[-0.25, 0.25],
        bin_width=0.1,
        gaussian_sigma=0.05,
        support=support,
    )
    expected = peth(
        spike_array,
        events,
        window=[-0.25, 0.25],
        bin_width=0.1,
        gaussian_sigma=0.05,
    )

    assert isinstance(actual, pd.DataFrame)
    assert isinstance(expected, pd.DataFrame)
    pd.testing.assert_frame_equal(actual, expected)
    # The middle event crosses a gap. The late event is recorded and silent.
    # The spike at 0.05 s is more than four standard deviations from every lag.
    expected_rate = gaussian_sum(actual.index.to_numpy(), np.array([-0.22]), 0.05) / 2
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
    # The window [0.3, 0.7] is recorded, but the four-sigma reach beyond it is not.
    with pytest.raises(ValueError, match="4 standard deviations beyond"):
        peth(spikes, np.array([0.5]), window=[-0.2, 0.2], gaussian_sigma=0.1)
    with pytest.raises(ValueError, match="No fully recorded event windows"):
        peth(SpikeTrainArray(empty=True), np.array([0.5]), gaussian_sigma=0.1)
