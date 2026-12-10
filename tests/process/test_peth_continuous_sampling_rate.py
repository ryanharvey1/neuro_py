"""Lag counts of peth on continuous data with a measured sampling rate.

``peth`` measures the sampling rate as ``1 / median(diff(timestamps))``. That
rate carries the rounding of one timestamp difference, so a window spanning a
whole number of samples must not gain an extra lag from that rounding.
"""

import warnings

import numpy as np
import pytest
from nelpy import AnalogSignalArray

from neuro_py.process.peri_event import event_triggered_average, peth


def _signal(timestamps: np.ndarray, n_signals: int = 2) -> AnalogSignalArray:
    rng = np.random.default_rng(0)
    data = rng.standard_normal((n_signals, timestamps.size))
    return AnalogSignalArray(data=data, timestamps=timestamps)


def _median_rate(timestamps: np.ndarray) -> float:
    return float(1 / np.median(np.diff(timestamps)))


def _peth_lags(asa: AnalogSignalArray, events: np.ndarray, **kwargs) -> np.ndarray:
    result = peth(asa, events, **kwargs)
    if kwargs.get("average", True):
        return result.index.to_numpy()
    return result[1]


# Recordings where 1 / median(diff) lands just above the nominal rate.
WHOLE_SAMPLE_RECORDINGS = [
    (1000, 2.0),
    (1250, 2.0),
    (2000, 2.0),
    (20000, 5.0),
    (20000, 10.0),
    (30000, 2.0),
    (32000, 2.0),
    (40000, 2.0),
]


@pytest.mark.parametrize("average", [True, False])
@pytest.mark.parametrize(
    "window_kwargs",
    [
        {"window": [-0.2, 0.2]},
        {"window": None, "n_bins": 200, "bin_width": 0.002},
        {"window": np.array([-0.2, 0.2], dtype=np.float32)},
    ],
    ids=["window", "n_bins", "float32-window"],
)
@pytest.mark.parametrize("fs, duration", WHOLE_SAMPLE_RECORDINGS)
def test_whole_sample_window_has_no_extra_lag(fs, duration, window_kwargs, average):
    timestamps = np.arange(int(round(duration * fs))) / fs
    asa = _signal(timestamps)
    events = np.array([0.5, 1.0, 1.5])

    lags = _peth_lags(asa, events, average=average, **window_kwargs)

    n_lags = int(round(0.4 * fs))
    window = window_kwargs["window"]
    start = -0.2 if window is None else np.asarray(window, dtype=float)[0]
    # Lags keep their start and spacing; only the extra trailing lag is gone.
    expected = start + np.arange(n_lags, dtype=float) / _median_rate(timestamps)
    np.testing.assert_array_equal(lags, expected)


@pytest.mark.parametrize(
    "fs, origin", [(1250, 3600.0), (1250, 86400.0), (30000, 3600.0), (30000, 86400.0)]
)
def test_large_clock_origin_has_no_extra_lag(fs, origin):
    # Timestamp differences far from zero carry rounding up to ~1e-7 relative.
    timestamps = origin + np.arange(2 * fs) / fs
    asa = _signal(timestamps)

    result = peth(asa, origin + np.array([0.5, 1.0]), window=[-0.2, 0.2])

    assert len(result) == int(round(0.4 * fs))


@pytest.mark.parametrize("average", [True, False])
@pytest.mark.parametrize("origin", [0.0, 1e9])
def test_fractional_span_on_exact_clock_keeps_final_lag(average, origin):
    fs = 32768
    timestamps = origin + np.arange(4096) / fs
    window = [0.0, 400.25 / fs]
    events = timestamps[[1000, 2000]]

    lags = _peth_lags(_signal(timestamps), events, window=window, average=average)

    np.testing.assert_array_equal(lags, np.arange(401) / fs)


@pytest.mark.parametrize("average", [True, False])
@pytest.mark.parametrize(
    "window", [[-0.2, 0.2], np.array([-0.1, 0.3], dtype=np.float32)]
)
def test_quantized_epoch_clock_uses_recording_cadence_for_lag_count(average, window):
    fs = 30000
    origin = 1.7e9
    timestamps = origin + np.arange(2 * fs) / fs
    event_indices = np.array([15000, 30000])
    asa = _signal(timestamps)

    result = peth(asa, timestamps[event_indices], window=window, average=average)
    if average:
        values, lags = result.to_numpy(), result.index.to_numpy()
    else:
        values, lags = result

    cadence = (timestamps.size - 1) / (timestamps[-1] - timestamps[0])
    offsets = round(float(window[0]) * fs) + np.arange(12000)
    expected = asa.data.T[event_indices[None, :] + offsets[:, None]].transpose(0, 2, 1)
    np.testing.assert_array_equal(lags, float(window[0]) + np.arange(12000) / cadence)
    assert lags[-1] < window[1]
    np.testing.assert_array_equal(
        values, expected.mean(axis=2) if average else expected
    )


@pytest.mark.parametrize("average", [True, False])
def test_fractional_span_on_quantized_epoch_clock_keeps_final_lag(average):
    fs = 30000
    timestamps = 1.7e9 + np.arange(2 * fs) / fs
    window = [0.0, 400.25 / fs]
    events = timestamps[[15000, 30000]]

    lags = _peth_lags(_signal(timestamps), events, window=window, average=average)

    cadence = (timestamps.size - 1) / (timestamps[-1] - timestamps[0])
    np.testing.assert_array_equal(lags, np.arange(401) / cadence)
    assert lags[-1] < window[1]


@pytest.mark.parametrize("average", [True, False])
def test_epoch_clock_cadence_excludes_recording_gaps(average):
    fs = 30000
    recorded_samples = np.r_[np.arange(2 * fs), np.arange(15 * fs, 17 * fs)]
    timestamps = 1.7e9 + recorded_samples / fs
    events = timestamps[[15000, 85000]]

    lags = _peth_lags(_signal(timestamps), events, window=[-0.2, 0.2], average=average)

    np.testing.assert_allclose(lags, -0.2 + np.arange(12000) / fs, rtol=0, atol=3e-8)


def test_irregular_recording_has_no_extra_lag():
    fs = 20000
    # A dropped sample makes the recording irregular, so values are interpolated.
    timestamps = np.delete(np.arange(5 * fs) / fs, 2 * fs + 7)
    asa = _signal(timestamps)
    events = np.array([1.0, 2.0, 3.0])

    result = peth(asa, events, window=[-0.2, 0.2])
    expected, lags = event_triggered_average(
        timestamps,
        asa.data.T,
        events,
        sampling_rate=_median_rate(timestamps),
        window=[-0.2, 0.2],
    )

    assert len(result) == 8000
    assert len(lags) == 8001
    np.testing.assert_array_equal(result.index.to_numpy(), lags[:-1])
    np.testing.assert_array_equal(result.to_numpy(), expected[:-1])


@pytest.mark.parametrize("average", [True, False])
def test_values_equal_explicit_rate_without_extra_lag(average):
    fs = 30000
    timestamps = np.arange(2 * fs) / fs
    asa = _signal(timestamps)
    events = np.array([0.5, 0.75, 1.25])

    result = peth(asa, events, window=[-0.2, 0.2], average=average)
    expected, lags = event_triggered_average(
        timestamps,
        asa.data.T,
        events,
        sampling_rate=_median_rate(timestamps),
        window=[-0.2, 0.2],
        return_average=average,
    )

    assert len(lags) == 12001
    if average:
        np.testing.assert_array_equal(result.index.to_numpy(), lags[:-1])
        np.testing.assert_array_equal(result.to_numpy(), expected[:-1])
    else:
        np.testing.assert_array_equal(result[1], lags[:-1])
        np.testing.assert_array_equal(result[0], expected[:-1])


def test_event_window_ending_at_last_sample_is_kept():
    fs = 30000
    timestamps = np.arange(2 * fs) / fs
    asa = _signal(timestamps, n_signals=1)
    # 0.3 samples before the sample whose 12000-lag window ends at the last
    # sample: that window fits, and a 12001-lag window would not.
    last = timestamps.size - 1
    event = (last - 5999.3) / fs

    matrix, lags = peth(asa, np.array([event]), window=[-0.2, 0.2], average=False)

    assert matrix.shape == (12000, 1, 1)
    np.testing.assert_array_equal(matrix[:, 0, 0], asa.data[0, last - 11999 : last + 1])


@pytest.mark.parametrize(
    "timestamps",
    [
        np.arange(2000) / 1000,
        np.arange(2000) / 1000 + np.random.default_rng(1).uniform(-5e-5, 5e-5, 2000),
    ],
    ids=["regular", "jittered"],
)
def test_fractional_span_keeps_ceil_lag_count(timestamps):
    asa = _signal(timestamps)
    events = np.array([0.5, 1.0, 1.5])
    # 400.5 samples at 1 kHz: the half-open window keeps ceil(400.5) lags.
    window = [-0.20025, 0.20025]

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = peth(asa, events, window=window)
        expected, lags = event_triggered_average(
            timestamps,
            asa.data.T,
            events,
            sampling_rate=_median_rate(timestamps),
            window=window,
        )

    np.testing.assert_array_equal(result.index.to_numpy(), lags)
    np.testing.assert_array_equal(result.to_numpy(), expected)
