"""Asymmetric windows in the continuous-data path of ``peth``."""

import numpy as np
import pytest
from nelpy import AnalogSignalArray, SpikeTrainArray

from neuro_py.process import peri_event
from neuro_py.process.peri_event import peth

# Bounds on the sample grid of both rates, so values can be checked exactly.
ASYMMETRIC_WINDOWS = [[-0.1, 0.3], [-0.3, 0.1], [0.2, 0.4], [-0.4, -0.2]]


def _ramp(fs: float, duration: float = 10.0) -> AnalogSignalArray:
    """Two channels whose values are ``t`` and ``1 + 2 t``."""
    timestamps = np.arange(int(duration * fs)) / fs
    return AnalogSignalArray(
        timestamps=timestamps, data=np.vstack([timestamps, 1 + 2 * timestamps]), fs=fs
    )


def _peth_lags_and_values(data, events, window, average):
    """Return lags and values shaped (n_lags, n_signals, n_events or 1)."""
    if average:
        result = peth(data, events, window=window)
        return result.index.to_numpy(), result.to_numpy()[:, :, None]
    values, lags = peth(data, events, window=window, average=False)
    return lags, values


@pytest.mark.parametrize("average", [True, False])
@pytest.mark.parametrize("window", ASYMMETRIC_WINDOWS)
@pytest.mark.parametrize("fs", [1000.0, 1250.0])
def test_asymmetric_window_returns_requested_half_open_lags(fs, window, average):
    events = np.array([2.0, 5.0, 7.0])
    lags, values = _peth_lags_and_values(_ramp(fs), events, window, average)

    # Same lag count as a symmetric window of the same span: [start, stop).
    n_lags = round((window[1] - window[0]) * fs)
    assert len(lags) == n_lags
    assert lags[0] == window[0]
    np.testing.assert_allclose(
        lags, window[0] + np.arange(n_lags) / fs, rtol=0, atol=1e-12
    )

    times = events[None, :] + lags[:, None]
    if average:
        times = times.mean(axis=1, keepdims=True)
    assert values.shape == (n_lags, 2, times.shape[1])
    np.testing.assert_allclose(values[:, 0, :], times, rtol=0, atol=1e-9)
    np.testing.assert_allclose(values[:, 1, :], 1 + 2 * times, rtol=0, atol=1e-9)


@pytest.mark.parametrize("average", [True, False])
def test_asymmetric_float32_window_preserves_dtype(monkeypatch, average):
    window = np.array([-0.1, 0.3], dtype=np.float32)
    event_triggered_average = peri_event.event_triggered_average

    def check_window(*args, **kwargs):
        received = np.asarray(kwargs["window"])
        assert received.dtype == window.dtype
        np.testing.assert_array_equal(received, window)
        return event_triggered_average(*args, **kwargs)

    monkeypatch.setattr(peri_event, "event_triggered_average", check_window)
    lags, _ = _peth_lags_and_values(_ramp(1000.0), np.array([5.0]), window, average)
    assert lags[0] == float(window[0])


@pytest.mark.parametrize("window", ASYMMETRIC_WINDOWS)
def test_asymmetric_window_average_matches_event_wise_mean(window):
    asa = _ramp(1250.0)
    events = np.array([2.0, 5.0, 7.0])

    averaged = peth(asa, events, window=window)
    matrix, lags = peth(asa, events, window=window, average=False)

    np.testing.assert_array_equal(averaged.index.to_numpy(), lags)
    np.testing.assert_allclose(
        averaged.to_numpy(), np.nanmean(matrix, axis=2), rtol=0, atol=1e-12
    )


@pytest.mark.parametrize("average", [True, False])
def test_asymmetric_window_keeps_events_whose_requested_window_fits(average):
    fs = 1000.0
    # [-0.3, 0.3) would start before the recording; [-0.1, 0.3) does not.
    events = np.array([0.15, 5.0])
    window = [-0.1, 0.3]
    lags, values = _peth_lags_and_values(_ramp(fs), events, window, average)

    times = events[None, :] + lags[:, None]
    if average:
        times = times.mean(axis=1, keepdims=True)
    np.testing.assert_allclose(values[:, 0, :], times, rtol=0, atol=1e-9)


@pytest.mark.parametrize("average", [True, False])
def test_asymmetric_binned_window_returns_requested_lags(average):
    spikes = SpikeTrainArray(
        [np.arange(0.005, 10, 0.05), np.arange(0.015, 10, 0.1)], fs=1000
    )
    binned = spikes.bin(ds=0.01)
    events = np.array([2.0, 5.0, 7.0])
    window = [-0.1, 0.3]

    lags, values = _peth_lags_and_values(binned, events, window, average)

    assert len(lags) == 40
    assert lags[0] == window[0]
    np.testing.assert_allclose(lags, -0.1 + np.arange(40) * 0.01, rtol=0, atol=1e-12)
    assert values.shape[:2] == (40, 2)
    assert not np.isnan(values).any()


@pytest.mark.parametrize("average", [True, False])
def test_reversed_continuous_window_raises(average):
    with pytest.raises(ValueError, match="start < stop"):
        peth(_ramp(1000.0), np.array([5.0]), window=[0.3, -0.1], average=average)
