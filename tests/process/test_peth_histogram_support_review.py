"""Output metadata, warnings, and event alignment for nelpy histogram PETHs."""

import warnings

import numpy as np
import pytest
from nelpy import EpochArray, EventArray, SpikeTrainArray

from neuro_py.process.peri_event import peth


WINDOW = [-0.25, 0.25]
BIN_WIDTH = 0.25


@pytest.mark.parametrize("array_type", [EventArray, SpikeTrainArray])
def test_partial_support_preserves_event_positions_across_series(array_type):
    spikes = [[1.0, 4.0], [1.25, 3.75]]
    series = array_type(spikes, fs=1000, support=EpochArray([[0, 2], [3, 5]]))
    events = np.array([4.0, 2.5, 1.0, np.nan, 4.5, 5.0])
    indices = [0, 2, 4]

    message = "Excluded 3 of 6 histogram PETH events.*shorter PETH window"
    with pytest.warns(UserWarning, match=message):
        average = peth(series, events, window=WINDOW, bin_width=BIN_WIDTH)
    with pytest.warns(UserWarning, match=message):
        matrix, lags = peth(
            series, events, window=WINDOW, bin_width=BIN_WIDTH, average=False
        )

    assert average.attrs["event_indices"] == indices
    assert matrix.shape == (3, 2, events.size)
    assert np.isnan(matrix[:, :, [1, 3, 5]]).all()
    expected, expected_lags = peth(
        np.asarray(spikes, dtype=object),
        events[indices],
        window=WINDOW,
        bin_width=BIN_WIDTH,
        average=False,
    )
    np.testing.assert_array_equal(lags, expected_lags)
    np.testing.assert_array_equal(matrix[:, :, indices], expected)
    np.testing.assert_allclose(average.to_numpy(), np.mean(expected, axis=2))


def test_all_excluded_histogram_events_are_reported_in_both_modes():
    series = SpikeTrainArray([[1.0]], fs=1000, support=EpochArray([[0, 2]]))
    events = np.array([-0.5, 2.0])
    message = "Excluded 2 of 2 histogram PETH events"

    with pytest.warns(UserWarning, match=message):
        average = peth(series, events, window=WINDOW, bin_width=BIN_WIDTH)
    with pytest.warns(UserWarning, match=message):
        matrix, lags = peth(
            series, events, window=WINDOW, bin_width=BIN_WIDTH, average=False
        )

    assert average.attrs["event_indices"] == []
    np.testing.assert_array_equal(average.index, lags)
    assert np.isnan(average.to_numpy()).all()
    assert matrix.shape == (3, 1, events.size)
    assert np.isnan(matrix).all()


def test_histogram_metadata_includes_fully_recorded_events_in_input_order():
    series = SpikeTrainArray([[1.0, 4.0]], fs=1000, support=EpochArray([[0, 5]]))
    events = np.array([4.0, 1.0])

    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        average = peth(series, events, window=WINDOW, bin_width=BIN_WIDTH)
        empty = peth(series, events[:0], window=WINDOW, bin_width=BIN_WIDTH)

    assert average.attrs["event_indices"] == [0, 1]
    assert empty.attrs["event_indices"] == []
    assert np.isnan(empty.to_numpy()).all()


def test_float32_event_does_not_round_incomplete_bin_into_support():
    # At 10000 s the nearest float32 to 10000.005 is 10000.0048828125.
    # A spike at the event time is recorded, but the final bin is truncated.
    series = SpikeTrainArray(
        [[9999.0, 10000.0]], fs=1000, support=EpochArray([[9998, 10000.0049]])
    )
    events = np.array([10000, 9999], dtype=np.float32)
    kwargs = dict(window=[0.0, 0.0], bin_width=0.01)
    with pytest.warns(UserWarning, match="Excluded 1 of 2"):
        result = peth(series, events, **kwargs)
    with pytest.warns(UserWarning, match="Excluded 1 of 2"):
        matrix, _ = peth(series, events, average=False, **kwargs)

    assert result.attrs["event_indices"] == [1]
    np.testing.assert_array_equal(matrix[0, 0], [np.nan, 100.0])
    assert result.iloc[0, 0] == 100.0
