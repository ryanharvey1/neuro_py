import warnings
from types import SimpleNamespace

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pytest

from neuro_py.plotting.replay import make_replay, plot_2d_replay
from neuro_py.plotting.theta_sequences import (
    _board_triggered_average,
    _draw_sequence,
    _firing_counts,
)


def test_plot_2d_replay_returns_fig_ax_and_stable_image_count():
    replay = make_replay(nx=20, ny=20, T=6, kind="linear", seed=0)

    fig, ax = plot_2d_replay(
        replay,
        percentile_threshold=0,
        per_frame_alpha_normalization=True,
    )

    assert isinstance(fig, plt.Figure)
    assert isinstance(ax, plt.Axes)
    assert len(ax.images) == replay.shape[2]
    plt.close(fig)


def test_plot_2d_replay_all_zero_input_no_warnings_or_errors():
    replay = np.zeros((10, 10, 4), dtype=float)

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        fig, ax = plot_2d_replay(replay, percentile_threshold=0)

    assert isinstance(fig, plt.Figure)
    assert isinstance(ax, plt.Axes)
    assert len(caught) == 0
    assert len(ax.images) == 0
    plt.close(fig)


def test_make_replay_raises_for_unknown_kind():
    with pytest.raises(ValueError, match="Unknown kind"):
        make_replay(kind="unknown")


def test_plot_2d_replay_accepts_colormap_instance():
    replay = make_replay(nx=20, ny=20, T=3, kind="curved", seed=1)

    fig, ax = plot_2d_replay(replay, cmap=plt.get_cmap("cool"), percentile_threshold=0)

    assert isinstance(fig, plt.Figure)
    assert isinstance(ax, plt.Axes)
    assert len(ax.images) == replay.shape[2]
    plt.close(fig)


def test_theta_replay_overlay_preserves_elapsed_time_and_xy_axes() -> None:
    posterior = np.zeros((3, 5, 4))
    posterior[0, 1, 2] = 1
    posterior[1] = np.nan
    posterior[2, 4, 3] = 1
    path = np.array([[15, 25], [np.nan, np.nan], [45, 35]])
    extent = (0, 50, 0, 40)
    colors = matplotlib.cm.ScalarMappable(
        norm=matplotlib.colors.Normalize(0, 100), cmap="cool"
    )
    fig, ax = plt.subplots()

    _draw_sequence(ax, posterior, path, np.array([10, 15, 20]), extent, colors)

    assert len(ax.images) == 2
    assert tuple(ax.images[0].get_extent()) == extent
    np.testing.assert_allclose(ax.images[0].get_array()[2, 1], colors.to_rgba(10))
    np.testing.assert_allclose(ax.images[1].get_array()[3, 4], colors.to_rgba(20))
    np.testing.assert_array_equal(ax.lines[0].get_xydata(), path)
    plt.close(fig)


def test_theta_anchor_rate_uses_separate_spike_counts() -> None:
    anchors = np.array([0.125, 1.125])
    offset = np.array([0.0, 0.25])
    width = 0.25
    pooled_spikes = np.array([0.0, 0.125, 0.5, 1.0, 1.25])
    counts = _firing_counts(pooled_spikes, anchors[:, None] + offset, width)
    np.testing.assert_array_equal(counts, [[2, 0], [1, 1]])

    posterior = np.zeros((2, 2, 2, 2))
    posterior[..., 0, 0] = 1
    windows = SimpleNamespace(
        posterior=posterior,
        travel_direction=np.broadcast_to([1.0, 0.0], (2, 2, 2)),
        tracked_position=np.zeros((2, 2, 2)),
        supported=np.array([[True, True], [False, True]]),
        spike_count=np.array([[4, 1], [3, 5]]),
    )
    decoder = SimpleNamespace(
        spatial_axes=(np.array([0.0, 4.0]), np.array([0.0, 4.0])),
        decode_windows=lambda *args, **kwargs: windows,
    )
    edges = np.array([-6.0, -2.0, 2.0, 6.0])
    all_cells, _ = _board_triggered_average(decoder, 2, anchors, offset, edges, width)
    anchor_cells, n_cycles = _board_triggered_average(
        decoder, 2, anchors, offset, edges, width, counts
    )
    assert n_cycles == 1
    np.testing.assert_array_equal(anchor_cells[3], [4.0, 0.0])
    for index in (0, 1, 2, 4):
        np.testing.assert_array_equal(anchor_cells[index], all_cells[index])
