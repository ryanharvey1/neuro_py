"""Regression coverage for sampled support and the regular LFP fast path."""

import numpy as np
import pytest
from nelpy import AnalogSignalArray, EpochArray

from neuro_py.process.peri_event import event_triggered_average, peth


def test_sliced_regular_lfp_matches_nearest_sample_extraction(monkeypatch):
    timestamps = np.arange(601) / 100
    rng = np.random.default_rng(215)
    signal = AnalogSignalArray(
        data=rng.normal(size=(3, len(timestamps))), timestamps=timestamps, fs=100
    )[EpochArray([0, 5])]
    assert signal.abscissa_vals[-1] == signal.support.stop
    events = np.array([3.344, 1.234, 2.819])
    window = [-0.05, 0.05]
    expected, expected_lags = event_triggered_average(
        signal.abscissa_vals, signal.data.T, events, sampling_rate=100, window=window
    )

    def reject_interpolation(*args, **kwargs):
        pytest.fail("Regular sliced LFP must keep the nearest-sample extraction path")

    monkeypatch.setattr(np, "interp", reject_interpolation)
    actual = peth(signal, events, window=window)

    np.testing.assert_allclose(actual.index, expected_lags, atol=1e-14)
    np.testing.assert_array_equal(actual.to_numpy(), expected)
    assert actual.attrs["event_indices"] == [0, 1, 2]


def test_continuous_keeps_sample_at_nelpy_stop():
    timestamps = np.arange(200) / 100
    signal = AnalogSignalArray(
        timestamps=timestamps, data=timestamps, fs=100, support=EpochArray([0, 1.99])
    )
    eventwise, _ = peth(signal, np.array([1.95]), window=[-0.05, 0.05], average=False)
    np.testing.assert_array_equal(eventwise[:, 0, 0], timestamps[-10:])


def test_continuous_keeps_exact_window_at_gap_boundary_with_roundoff():
    timestamps = np.r_[0.1 + np.arange(10) / 10, 2 + np.arange(10) / 10]
    assert 0.7 - 0.6 < timestamps[0]
    signal = AnalogSignalArray(
        timestamps=timestamps,
        data=timestamps,
        fs=10,
        support=EpochArray([[0.1, 1.1], [2, 3]]),
    )
    events = np.array([0.68, 0.7])
    with pytest.warns(UserWarning, match="Excluded 1 of 2"):
        result = peth(signal, events, window=[-0.6, 0.3])
    assert result.attrs["event_indices"] == [1]
    np.testing.assert_allclose(result.iloc[:, 0], timestamps[:9], atol=1e-14)


def test_regular_rounded_sample_indices_must_stay_in_the_same_epoch():
    timestamps = np.arange(9) / 8
    signal = AnalogSignalArray(
        timestamps=timestamps,
        data=timestamps,
        fs=8,
        support=EpochArray([[0, 0.25], [0.375, 1]]),
    )
    # Both lag targets are in the second epoch, but the first rounds to
    # index 2 after separately rounding the event and lag sample offsets.
    events = np.array([0.3125, 0.4375])
    window = [0.0625, 0.1875]
    with pytest.warns(UserWarning, match="Excluded 1 of 2"):
        values, _ = peth(signal, events, window=window, average=False)
    assert np.isnan(values[0, 0, 0])
    assert values[0, 0, 1] == 0.5
    with pytest.warns(UserWarning, match="Excluded 1 of 2"):
        averaged = peth(signal, events, window=window)
    assert averaged.attrs["event_indices"] == [1]
    assert averaged.iloc[0, 0] == 0.5
