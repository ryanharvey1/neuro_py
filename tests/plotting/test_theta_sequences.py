from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from matplotlib.figure import Figure

from neuro_py.ensemble import ThetaSequenceConfig, ThetaSequenceDecoder
from neuro_py.ensemble.theta_sequences import _windows
from neuro_py.plotting.theta_sequences import (
    _cycle_time_average,
    _plot_board_sweep_detail,
    _time_windows,
)


def test_time_grid_extends_score_windows_without_rescaling_cycle_length() -> None:
    cycles = np.array([[1.0, 1.1], [2.0, 2.15]])
    config = ThetaSequenceConfig()
    time_ms, left, right = _time_windows(cycles, config)
    np.testing.assert_array_equal(time_ms, np.arange(-180.0, 181.0, 5.0))
    np.testing.assert_allclose((left + right) / 2, cycles[:, :1] + time_ms / 1000)
    for i, (start, stop) in enumerate(cycles):
        native_left, native_right = _windows(start, stop, config)
        inside = (left[i] >= start - 1e-10) & (right[i] <= stop + 1e-10)
        np.testing.assert_allclose(left[i, inside], native_left, rtol=0, atol=1e-12)
        np.testing.assert_allclose(right[i, inside], native_right, rtol=0, atol=1e-12)
    peak = np.flatnonzero(time_ms == 0)[0]
    assert (left[:, peak] < cycles[:, 0]).all() and (
        right[:, peak] > cycles[:, 0]
    ).all()


@pytest.mark.parametrize("dimensions", [1, 2])
def test_triggered_average_preserves_mass_across_neighboring_cycles(
    dimensions: int,
) -> None:
    config = ThetaSequenceConfig()
    t = np.arange(0, 4, 0.01)
    xy = t * 25 if dimensions == 1 else np.column_stack((t * 25, t * 4))
    spikes = [t[20::3], t[40::2], t[55::4]]
    cycles = np.array([[1.0, 1.1], [2.0, 2.12], [3.0, 3.2]])
    decoder = ThetaSequenceDecoder(t, xy, spikes, config=config)
    edges = np.arange(-150.0, 151.0, 5.0)
    _, count, (ahead, lateral, rate, error) = _cycle_time_average(
        decoder, cycles, config, edges, spikes
    )
    assert count == len(cycles)
    assert np.isfinite(error).all() and np.isfinite(rate).all()
    np.testing.assert_allclose(ahead.sum(axis=1), 1)
    if dimensions == 2:
        assert lateral is not None
        np.testing.assert_allclose(lateral.sum(axis=1), 1)
    else:
        assert lateral is None


def test_triggered_average_requires_full_running_context() -> None:
    config = ThetaSequenceConfig()
    t = np.arange(0, 4, 0.01)
    spikes = [t[::2], t[::3]]
    decoder = ThetaSequenceDecoder(t, t * 25, spikes, config=config)
    cycles = np.array([[0.0, 0.12], [1.0, 1.12]])
    edges = np.arange(-150.0, 151.0, 5.0)
    _, count, (ahead, _, rate, _) = _cycle_time_average(
        decoder, cycles, config, edges, spikes
    )
    _, expected_count, (expected_ahead, _, expected_rate, _) = _cycle_time_average(
        decoder, cycles[1:], config, edges, spikes
    )
    assert count == expected_count == 1
    np.testing.assert_array_equal(ahead, expected_ahead)
    np.testing.assert_array_equal(rate, expected_rate)


def test_triggered_rate_can_use_a_separate_population() -> None:
    config = ThetaSequenceConfig()
    t = np.arange(0, 4, 0.01)
    xy = np.column_stack((t * 25, t * 4))
    spikes = [t[::2], t[::3]]
    firing = [np.array([0.991, 1.001, 1.017, 1.175])]
    decoder = ThetaSequenceDecoder(t, xy, spikes, config=config)
    cycles = np.array([[1.0, 1.12]])
    edges = np.arange(-150.0, 151.0, 5.0)
    _, _, all_cells = _cycle_time_average(decoder, cycles, config, edges, spikes)
    _, _, separate = _cycle_time_average(decoder, cycles, config, edges, firing)

    _, left, right = _time_windows(cycles, config)
    expected = [
        np.count_nonzero((firing[0] >= start) & (firing[0] < stop)) / (stop - start)
        for start, stop in zip(left[0], right[0])
    ]
    np.testing.assert_allclose(separate[2], expected)
    assert not np.array_equal(separate[2], all_cells[2])
    for index in (0, 1, 3):
        np.testing.assert_array_equal(separate[index], all_cells[index])


def test_board_detail_shows_three_frames_from_one_scored_trajectory() -> None:
    posterior = np.zeros((3, 4, 3))
    locations = [(0, 0), (2, 1), (3, 2)]
    for frame, (x, y) in enumerate(locations):
        posterior[frame, x, y] = 1
    decoded = SimpleNamespace(
        times=np.array([2.01, 2.04, 2.07]),
        supported=np.ones(3, dtype=bool),
        spike_count=np.ones(3, dtype=int),
        posterior=posterior,
        tracked_position=np.tile([0.0, 0.0], (3, 1)),
    )
    decoder = SimpleNamespace(
        spatial_axes=(np.arange(4) * 3.0, np.arange(3) * 3.0),
        decode_continuous=lambda *args, **kwargs: decoded,
    )
    examples = pd.DataFrame(
        {
            "cycle_id": [10, 11],
            "start": [1.0, 2.0],
            "stop": [1.1, 2.1],
            "sequence_r2": [0.10, 0.50],
        }
    )
    fig = Figure()
    panel = fig.add_gridspec(1, 1)[0, 0].subgridspec(2, 3)
    _plot_board_sweep_detail(fig, panel, decoder, examples, "magma")
    sweep, *frames = [ax for ax in fig.axes if ax.images]
    assert sweep.get_title().endswith("cycle 11")
    assert [ax.get_title() for ax in frames] == ["10 ms", "40 ms", "70 ms"]
    assert frames[0].images[0].norm is frames[-1].images[0].norm
    for ax, (x, y) in zip(frames, locations):
        image = ax.images[0].get_array()
        assert np.unravel_index(image.argmax(), image.shape) == (y, x)
