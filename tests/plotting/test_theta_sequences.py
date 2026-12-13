from pathlib import Path

import matplotlib.pyplot as plt
import nelpy as nel
import numpy as np
import pandas as pd
import pytest
from matplotlib.figure import Figure

from neuro_py.ensemble import ThetaSequenceConfig, ThetaSequenceDecoder
from neuro_py.ensemble.theta_sequences import _windows
from neuro_py.plotting.theta_sequences import (
    _cycle_time_average,
    _project_along_travel,
    _time_windows,
    plot_population_theta_sweeps,
    plot_theta_cycle_source_comparison,
    plot_theta_sequence_cheeseboard,
    plot_theta_sequence_linear,
)


def test_population_plot_displays_raw_counts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    t = np.arange(0, 4, 0.01)
    spikes = [t[::3], t[::4]]
    decoder = ThetaSequenceDecoder(t, np.column_stack((25 * t, 4 * t)), spikes)
    cycles = pd.DataFrame({"start": [1.0], "trigger": [1.05], "stop": [1.1]})
    monkeypatch.setattr(
        "neuro_py.plotting.theta_sequences._board_annotations",
        lambda *_: (np.empty((0, 2)), np.empty((0, 2))),
    )
    fig = plot_population_theta_sweeps(tmp_path, decoder, cycles, epoch_name="task")
    try:
        raw, filtered, raster = fig.axes[:3]
        assert raw.get_shared_x_axes().joined(raw, filtered)
        fig.canvas.draw()
        np.testing.assert_allclose(
            [raw.bbox.x0, raw.bbox.x1], [raster.bbox.x0, raster.bbox.x1]
        )
        heights = [bar.get_height() for bar in raw.patches]
        assert heights and max(heights) > 0
        np.testing.assert_array_equal(heights, np.round(heights))
    finally:
        plt.close(fig)


@pytest.mark.parametrize(
    ("landmarks", "message"),
    [
        ([], "start, trigger and stop"),
        ([(1.0, 1.1, 1.1)], "interior peak"),
        ([(1.0, 1.05, 1.1), (1.2, 1.25, 1.3)], "consecutive cycles"),
        ([(3.95, 4.0, 4.05)], "within one running bout"),
    ],
)
def test_population_plot_requires_valid_consecutive_cycles(
    tmp_path: Path, landmarks: list[tuple[float, float, float]], message: str
) -> None:
    t = np.arange(0, 4, 0.01)
    spikes = [t[::3], t[::4]]
    decoder = ThetaSequenceDecoder(t, np.column_stack((25 * t, 4 * t)), spikes)
    cycles = pd.DataFrame(landmarks, columns=["start", "trigger", "stop"])
    with pytest.raises(ValueError, match=message):
        plot_population_theta_sweeps(tmp_path, decoder, cycles, epoch_name="task")


def test_cycle_source_comparison_shares_scale() -> None:
    t = np.arange(0, 4, 0.01)
    spikes = [t[20::3], t[40::2], t[55::4]]
    decoder = ThetaSequenceDecoder(t, np.column_stack((25 * t, 4 * t)), spikes)
    cycles = pd.DataFrame({"start": [1.0], "stop": [1.1], "scorable": [True]})
    fig = plot_theta_cycle_source_comparison(
        decoder, {"LFP": cycles, "Saved": cycles, "Population": cycles}
    )
    try:
        panels = fig.axes[:3]
        assert [ax.get_title() for ax in panels] == [
            f"{label}\n1 cycles" for label in ("LFP", "Saved", "Population")
        ]
        assert all(
            ax.collections[0].norm is panels[0].collections[0].norm for ax in panels
        )
        assert all(ax.get_ylim() == (-50, 50) for ax in panels)
    finally:
        plt.close(fig)


def test_cycle_source_comparison_keeps_available_sources() -> None:
    t = np.arange(0, 4, 0.01)
    spikes = [t[20::3], t[40::2], t[55::4]]
    decoder = ThetaSequenceDecoder(t, np.column_stack((25 * t, 4 * t)), spikes)
    cycles = pd.DataFrame({"start": [1.0], "stop": [1.1], "scorable": [True]})
    unsupported = cycles.assign(start=0.0, stop=0.1)
    fig = plot_theta_cycle_source_comparison(
        decoder, {"LFP": cycles, "Saved": unsupported, "Population": cycles.iloc[:0]}
    )
    try:
        assert [ax.get_title() for ax in fig.axes[:3]] == [
            "LFP\n1 cycles",
            "Saved\n0 cycles",
            "Population\n0 cycles",
        ]
        assert len(fig.axes) == 4
        assert fig.axes[0].collections
        assert not fig.axes[1].collections
        assert not fig.axes[2].collections
    finally:
        plt.close(fig)

    fig = plot_theta_cycle_source_comparison(decoder, {"Saved": unsupported})
    try:
        assert len(fig.axes) == 1
        assert fig.axes[0].get_title() == "Saved\n0 cycles"
        assert not fig.axes[0].collections
    finally:
        plt.close(fig)


@pytest.mark.parametrize("route", [None, "outbound"])
def test_linear_plot_without_output_path(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, route: str | None
) -> None:
    t = np.arange(0, 4, 0.01)
    spike_times = [t[20::3], t[40::2], t[55::4]]
    cycles = np.array([[1.0, 1.1], [2.0, 2.12]])
    scores = pd.DataFrame({"cycle_id": [0, 1], "scorable": [True, True]})
    lfp_t = np.arange(0, 1, 0.001)
    lfp = np.sin(2 * np.pi * 8 * lfp_t)
    monkeypatch.setattr(
        "neuro_py.plotting.theta_sequences._lfp_excerpt",
        lambda *_: (lfp_t, lfp, lfp),
    )
    fig = plot_theta_sequence_linear(
        tmp_path,
        t,
        t * 25,
        nel.SpikeTrainArray(timestamps=spike_times, fs=20000) if route else spike_times,
        cycles,
        scores,
        theta_channel=0,
        linear_route=None if route is None else [route] * len(t),
        example_interval=(1.0, 2.0),
    )
    assert isinstance(fig, Figure)
    try:
        assert not list(tmp_path.iterdir())
    finally:
        plt.close(fig)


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


def test_cheeseboard_plot_uses_requested_map_smoothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    t = np.arange(0, 4, 0.01)
    xy = np.column_stack((t * 25, t * 4))
    spikes = [t[20::3], t[40::2], t[55::4]]
    cycles = np.array([[1.0, 1.1], [1.1, 1.22]])
    scores = pd.DataFrame(
        {
            "start": cycles[:, 0],
            "stop": cycles[:, 1],
            "cycle_id": [0, 1],
            "scorable": [True, True],
            "eligible": [True, True],
        }
    )
    lfp_t = np.arange(0, 1, 0.001)
    lfp = np.sin(2 * np.pi * 8 * lfp_t)
    monkeypatch.setattr(
        "neuro_py.plotting.theta_sequences._lfp_excerpt",
        lambda *_: (lfp_t, lfp, lfp),
    )
    monkeypatch.setattr(
        "neuro_py.plotting.theta_sequences._board_annotations",
        lambda *_: (np.empty((0, 2)), np.empty((0, 2))),
    )

    averages = []
    for sigma in (None, 6):
        figures = plot_theta_sequence_cheeseboard(
            tmp_path,
            t,
            xy,
            nel.SpikeTrainArray(timestamps=spikes, fs=20000) if sigma else spikes,
            cycles,
            scores,
            theta_channel=0,
            epoch_name="task",
            example_cycle_ids=[0, 1],
            map_sigma_cm=sigma,
        )
        assert figures is not None
        overview, continuous = figures
        try:
            ax = next(
                ax for ax in overview.axes if ax.get_ylabel() == "Ahead / behind (cm)"
            )
            averages.append(ax.collections[0].get_array())
        finally:
            plt.close(overview)
            plt.close(continuous)
    assert not np.allclose(*averages, equal_nan=True)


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
    _, count, (ahead, rate, error) = _cycle_time_average(
        decoder, cycles, config, edges, spikes
    )
    assert count == len(cycles)
    assert np.isfinite(error).all() and np.isfinite(rate).all()
    np.testing.assert_allclose(ahead.sum(axis=1), 1)


def test_trial_average_requires_entire_context_in_one_trial() -> None:
    config = ThetaSequenceConfig()
    t = np.arange(0, 4, 0.01)
    xy = np.column_stack((t * 25, t * 4))
    spikes = [t[20::3], t[40::2], t[55::4]]
    decoder = ThetaSequenceDecoder(t, xy, spikes, config=config)
    cycles = np.array([[1.0, 1.1], [2.0, 2.1], [3.0, 3.1]])
    edges = np.arange(-74, 75, 4, dtype=float)
    time, count, average = _cycle_time_average(
        decoder,
        cycles,
        config,
        edges,
        spikes,
        trial_intervals=[[0.8, 1.3], [1.8, 2.1], [2.1, 2.4]],
    )
    expected_time, expected_count, expected = _cycle_time_average(
        decoder, cycles[:1], config, edges, spikes
    )
    np.testing.assert_array_equal(time, expected_time)
    assert count == expected_count == 1
    for actual, wanted in zip(average, expected):
        np.testing.assert_array_equal(actual, wanted)

    with pytest.raises(ValueError, match="full context inside a trial"):
        _cycle_time_average(
            decoder, cycles, config, edges, spikes, trial_intervals=[[1.0, 1.1]]
        )


def test_triggered_average_requires_full_running_context() -> None:
    config = ThetaSequenceConfig()
    t = np.arange(0, 4, 0.01)
    spikes = [t[::2], t[::3]]
    decoder = ThetaSequenceDecoder(t, t * 25, spikes, config=config)
    cycles = np.array([[0.0, 0.12], [1.0, 1.12]])
    edges = np.arange(-150.0, 151.0, 5.0)
    _, count, (ahead, rate, _) = _cycle_time_average(
        decoder, cycles, config, edges, spikes
    )
    _, expected_count, (expected_ahead, expected_rate, _) = _cycle_time_average(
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
    anchor = nel.SpikeTrainArray(
        timestamps=firing, fs=20000, support=nel.EpochArray([[0, 1.5]])
    )
    _, count, limited = _cycle_time_average(
        decoder, np.vstack((cycles, [1.4, 1.52])), config, edges, anchor
    )
    assert count == 1
    np.testing.assert_array_equal(limited[1], separate[1])

    _, left, right = _time_windows(cycles, config)
    expected = [
        np.count_nonzero((firing[0] >= start) & (firing[0] < stop)) / (stop - start)
        for start, stop in zip(left[0], right[0])
    ]
    np.testing.assert_allclose(separate[1], expected)
    assert not np.array_equal(separate[1], all_cells[1])
    for index in (0, 2):
        np.testing.assert_array_equal(separate[index], all_cells[index])


def test_travel_projection_sums_2d_mass_and_preserves_empty_frames() -> None:
    coordinates = np.array([[-2.0, 1.0], [2.0, 1.0], [-2.0, 5.0], [2.0, 5.0]])
    posterior = np.array([[0.1, 0.2, 0.3, 0.4], [np.nan] * 4, [0.0, 0.0, 0.4, 0.6]])

    position, mass = _project_along_travel(
        posterior, coordinates, np.array([0.0, 1.0]), np.array([0.0, 1.0]), 4.0
    )

    np.testing.assert_array_equal(position, [0.0, 4.0])
    np.testing.assert_allclose(mass, [[0.3, 0.7], [np.nan, np.nan], [0.0, 1.0]])
