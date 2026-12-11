"""PETH eligibility follows the recorded intervals carried by nelpy objects."""

import numpy as np
import pytest
from nelpy import (
    AnalogSignalArray,
    EpochArray,
    EventArray,
    PositionArray,
    SpikeTrainArray,
)

from neuro_py.process.peri_event import peth


@pytest.mark.parametrize("array_type", [SpikeTrainArray, EventArray])
def test_histogram_uses_only_fully_recorded_events(array_type):
    support = EpochArray([[0, 2], [3, 5]])
    spikes = array_type([[1.0, 4.0]], fs=1000, support=support)
    events = np.array([4.0, 2.5, 1.0, 1.75, 4.5, 5.0])

    kwargs = dict(window=[-0.25, 0.25], bin_width=0.25)
    matrix, lags = peth(spikes, events, average=False, **kwargs)
    averaged = peth(spikes, events, **kwargs)

    # The lag at +0.25 uses samples through +0.375, so the event at
    # 1.75 also has an unsupported bin although its lag centers fit.
    assert matrix.shape == (3, 1, events.size)
    assert np.isnan(matrix[:, :, [1, 3, 5]]).all()
    np.testing.assert_array_equal(matrix[:, 0, 0], [0, 4, 0])
    np.testing.assert_array_equal(matrix[:, 0, 2], [0, 4, 0])
    np.testing.assert_array_equal(matrix[:, 0, 4], [0, 0, 0])
    np.testing.assert_array_equal(averaged.index, lags)
    np.testing.assert_allclose(averaged.to_numpy(), np.nanmean(matrix, axis=2))


def test_histogram_checks_the_retained_bins_of_an_asymmetric_window():
    support = EpochArray([[1, 2], [3, 4]])
    spikes = SpikeTrainArray([[1.5, 3.5]], fs=1000, support=support)
    # The trigger and the unused negative bins can be outside support.
    events = np.array([0.75, 2.75])

    matrix, lags = peth(
        spikes, events, window=[0.5, 0.75], bin_width=0.25, average=False
    )

    np.testing.assert_allclose(lags, [0.5, 0.75])
    np.testing.assert_array_equal(matrix[:, 0, :], [[0, 0], [4, 4]])


@pytest.mark.parametrize("array_type", [AnalogSignalArray, PositionArray])
def test_continuous_peth_does_not_interpolate_across_recording_support(array_type):
    support = EpochArray([[0, 2], [3, 5]])
    timestamps = np.r_[np.arange(8) / 4, 3 + np.arange(8) / 4]
    signal = array_type(
        data=np.vstack([np.r_[np.zeros(8), np.full(8, 10)], timestamps]),
        timestamps=timestamps,
        fs=4,
        support=support,
    )
    # 1.625's farthest lag is in support but after the last recorded
    # sample of the first interval, so it cannot safely interpolate.
    events = np.array([4.0, 2.5, 1.0, 1.625, 1.75])
    window = [-0.25, 0.5]

    matrix, lags = peth(signal, events, window=window, average=False)
    averaged = peth(signal, events, window=window)

    np.testing.assert_allclose(lags, [-0.25, 0, 0.25])
    assert np.isnan(matrix[:, :, [1, 3, 4]]).all()
    np.testing.assert_array_equal(matrix[:, 0, 0], [10, 10, 10])
    np.testing.assert_array_equal(matrix[:, 0, 2], [0, 0, 0])
    np.testing.assert_allclose(averaged.to_numpy(), np.nanmean(matrix, axis=2))


@pytest.mark.parametrize("array_type", [SpikeTrainArray, EventArray])
def test_binned_peth_preserves_gap_event_positions(array_type):
    spikes = array_type([[1.125, 4.125]], fs=1000, support=EpochArray([[0, 2], [3, 5]]))
    signal = spikes.bin(ds=0.25)
    events = np.array([1.125, 2.5, 4.125])

    matrix, _ = peth(signal, events, window=[-0.25, 0.5], average=False)
    averaged = peth(signal, events, window=[-0.25, 0.5])

    assert np.isnan(matrix[:, :, 1]).all()
    np.testing.assert_array_equal(matrix[:, 0, 0], [0, 1, 0])
    np.testing.assert_array_equal(matrix[:, 0, 2], [0, 1, 0])
    np.testing.assert_allclose(averaged.to_numpy(), np.nanmean(matrix, axis=2))


def test_all_unsupported_events_yield_missing_rates():
    support = EpochArray([[0, 2], [3, 5]])
    spikes = SpikeTrainArray([[1.0, 4.0]], fs=1000, support=support)
    events = np.array([2.5, 5.0])
    kwargs = dict(window=[-0.25, 0.25], bin_width=0.25)

    matrix, lags = peth(spikes, events, average=False, **kwargs)
    averaged = peth(spikes, events, **kwargs)

    assert matrix.shape == (3, 1, 2)
    assert np.isnan(matrix).all()
    np.testing.assert_array_equal(averaged.index, lags)
    assert np.isnan(averaged.to_numpy()).all()


def test_inferred_continuous_support_is_used_for_a_dropped_sample():
    timestamps = np.delete(np.arange(20) / 4, 8)
    signal = AnalogSignalArray(data=timestamps, timestamps=timestamps, fs=4)
    assert signal.support.n_intervals == 2
    matrix, _ = peth(signal, np.array([2.0, 3.0]), window=[-0.25, 0.5], average=False)
    assert np.isnan(matrix[:, :, 0]).all()
    np.testing.assert_array_equal(matrix[:, 0, 1], [2.75, 3, 3.25])


def test_all_continuous_windows_in_gaps_yield_missing_values():
    timestamps = np.r_[np.arange(8) / 4, 3 + np.arange(8) / 4]
    signal = AnalogSignalArray(
        data=timestamps,
        timestamps=timestamps,
        fs=4,
        support=EpochArray([[0, 2], [3, 5]]),
    )

    with pytest.warns(UserWarning, match="No events found"):
        result = peth(signal, np.array([2.5]), window=[-0.25, 0.5])

    assert result.shape == (3, 1)
    assert np.isnan(result.to_numpy()).all()


def test_touching_support_epochs_cover_windows_across_the_join():
    spikes = SpikeTrainArray(
        [[0.75, 1.25]], fs=1000, support=EpochArray([[0, 1], [1, 2]])
    )
    matrix, _ = peth(
        spikes, np.array([1.0]), window=[-0.25, 0.25], bin_width=0.25, average=False
    )
    np.testing.assert_array_equal(matrix[:, 0, 0], [4, 0, 4])
