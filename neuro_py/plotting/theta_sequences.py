"""Visualize decoded theta sequences on linear tracks and open arenas."""

from collections.abc import Mapping, Sequence
from pathlib import Path

import matplotlib.pyplot as plt
import nelpy as nel
import numpy as np
import pandas as pd
from matplotlib.axes import Axes
from matplotlib.cm import ScalarMappable
from matplotlib.colors import ListedColormap, Normalize, PowerNorm
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import Circle
from numpy.typing import ArrayLike, NDArray
from scipy.io import loadmat
from scipy.signal import butter, sosfiltfilt
from scipy.spatial.distance import cdist

from neuro_py.ensemble import ThetaSequenceConfig, ThetaSequenceDecoder
from neuro_py.ensemble.theta_sequences import (
    _intervals,
    _pooled_firing,
    _regular_theta_trace,
    _spike_arrays,
    _within,
)
from neuro_py.io.loading import load_extracellular_metadata, loadLFP
from neuro_py.lfp import get_theta_channel
from neuro_py.plotting.replay import plot_2d_replay

_Float = NDArray[np.float64]
_THETA_CONTEXT_S = 0.180


class _NoAverageCycles(ValueError):
    """No cycles contribute to a triggered average."""


def _time_windows(
    cycles: _Float, config: ThetaSequenceConfig
) -> tuple[_Float, _Float, _Float]:
    """Extend the fixed-step scoring grid on either side of each saved peak."""
    step, width = config.bin_step_s, config.bin_width_s
    half_steps = round(_THETA_CONTEXT_S / step)
    indices = np.arange(-half_steps, half_steps + 1, dtype=np.float64)
    starts = cycles[:, :1] + step * (indices - width / (2 * step))
    return 1000 * step * indices, starts, starts + width


def _posterior_norm(mass: _Float) -> PowerNorm:
    """Bring out weaker posterior mass with a fixed, labeled display scale."""
    return PowerNorm(gamma=0.72, vmin=0, vmax=0.9 * float(np.nanmax(mass)))


def _format_triggered_axis(ax: Axes, time_ms: _Float) -> None:
    ax.set_xlim(time_ms[0], time_ms[-1])
    ax.axvline(0, color="#ed5a50", lw=0.75, alpha=0.9)


def _comparison_figure() -> tuple[Figure, tuple[Axes, ...], tuple[Axes, ...]]:
    fig = plt.figure(figsize=(12, 7.35), layout="constrained")
    grid = fig.add_gridspec(
        4, 2, width_ratios=(2.1, 1), height_ratios=(1, 1.4, 0.7, 1.8)
    )
    lfp = fig.add_subplot(grid[0, 0])
    firing = fig.add_subplot(grid[0, 1])
    left = (lfp, *(fig.add_subplot(grid[i, 0], sharex=lfp) for i in range(1, 4)))
    right = (
        firing,
        fig.add_subplot(grid[1:3, 1], sharex=firing),
        fig.add_subplot(grid[3, 1], sharex=firing),
    )
    for ax in (*left[:-1], *right[:-1]):
        ax.tick_params(labelbottom=False)
    return fig, left, right


def _plot_running_speed(ax: Axes, time_s: _Float, speed: _Float, cutoff: float) -> None:
    ax.plot(time_s, speed, color="#00758a", lw=1.35)
    ax.axhline(cutoff, color="0.45", lw=0.8, ls="--", label=f"{cutoff:g} cm/s cutoff")
    ax.set(ylabel="Speed (cm/s)", ylim=(0, max(float(np.nanmax(speed)), cutoff) * 1.12))
    ax.legend(loc="upper right", fontsize=8, frameon=False)


def _plot_triggered_average(
    fig: Figure,
    axes: Sequence[Axes],
    time_ms: _Float,
    n_cycles: int,
    edges: _Float,
    average: tuple[_Float, _Float, _Float],
    *,
    distinct_anchor: bool,
    cmap: str,
    trial_only: bool = False,
) -> None:
    """Draw the same travel-aligned summary for either spatial decoder."""
    ahead, rate, error = average
    firing_ax, error_ax, position_ax = axes
    label = (
        "CA1so-triggered average\nDuring trials"
        if trial_only
        else "CA1so-triggered average"
    )
    firing_ax.set_title(f"{label} · {n_cycles:,} cycles", loc="left", fontweight="bold")
    firing_ax.plot(time_ms, rate, color="#1c2332")
    firing_ax.set_ylabel(
        "Reference firing rate\n(Hz per unit)"
        if distinct_anchor
        else "Spikes/s per unit"
    )
    error_ax.plot(time_ms, error, color="#1c2332")
    error_ax.set_ylabel("Mean MAP error (cm)")
    image = position_ax.pcolormesh(
        time_ms,
        (edges[1:] + edges[:-1]) / 2,
        ahead.T,
        shading="nearest",
        cmap=cmap,
        norm=_posterior_norm(ahead),
    )
    position_ax.axhline(0, color="#92e5fa", lw=0.8, ls="--")
    position_ax.set(
        xlabel="Time from CA1so LFP peak (ms)",
        ylabel="Ahead / behind (cm)",
        ylim=(-50, 50),
    )
    for ax in axes:
        _format_triggered_axis(ax, time_ms)
    fig.colorbar(
        image, ax=position_ax, label="Mean posterior mass", pad=0.02, extend="max"
    )


def _choose_linear_example(
    bouts: _Float,
    scores: pd.DataFrame,
) -> tuple[float, float]:
    """Select an illustrative passage by positive signed sequence scores."""
    candidates = []
    for lo, hi in bouts:
        if hi - lo < 1:
            continue
        width = min(hi - lo, 1.55)
        for start in np.arange(lo, hi - width + 1e-6, 0.05):
            rows = scores[scores.start.ge(start) & scores.stop.le(start + width)]
            strength = rows.sequence_r.clip(lower=0).sum()
            candidates.append((strength, width, start))
    _, width, start = max(candidates)
    return start, start + width


def _lfp_excerpt(
    basepath: Path,
    start: float,
    stop: float,
    channel: int,
) -> tuple[_Float, _Float, _Float]:
    """Read and filter only the requested time slice of the interleaved LFP."""
    if get_theta_channel(str(basepath), tag="CA1so", preferred=channel) is None:
        raise ValueError(
            f"LFP channel {channel} must be a good CA1so channel in {basepath}"
        )
    meta = load_extracellular_metadata(str(basepath))
    fs, n = float(meta["srLfp"]), int(meta["nChannels"])
    lo, hi = max(0, int((start - 1.0) * fs)), int((stop + 1.0) * fs)
    result = loadLFP(
        str(basepath),
        n_channels=n,
        frequency=fs,
        precision="<i2",
    )
    if result is None:
        raise FileNotFoundError(f"No LFP or EEG file found in {basepath}")
    mapped, timestamps = result
    signal = np.array(mapped[lo:hi, channel], dtype=float)
    t = timestamps[lo:hi]
    del mapped
    signal -= np.median(signal)
    theta = sosfiltfilt(
        butter(3, (4, 12), fs=fs, btype="bandpass", output="sos"), signal
    )
    take = (t >= start) & (t <= stop)
    return t[take] - start, signal[take], theta[take]


def plot_theta_sequence_linear(
    basepath: str | Path,
    timestamps: _Float,
    position: _Float,
    spike_times: Sequence[_Float] | nel.SpikeTrainArray,
    cycles: _Float,
    scores: pd.DataFrame,
    out: Path | None = None,
    *,
    theta_channel: int,
    linear_route: ArrayLike | None = None,
    epochs: ArrayLike | None = None,
    anchor_spike_times: Sequence[_Float] | nel.SpikeTrainArray | None = None,
    example_interval: tuple[float, float] | None = None,
    export_pdf: bool = False,
    cmap: str = "magma",
) -> Figure | None:
    """Plot a linear-track traversal and a saved-peak-triggered average.

    Parameters
    ----------
    basepath : str or Path
        CellExplorer recording folder containing the LFP.
    timestamps : ndarray
        Position timestamps in seconds on the recording clock.
    position : ndarray
        Linearized track position in cm, shaped (n,) or (n, 1).
    spike_times : nel.SpikeTrainArray or sequence of ndarray
        One array of spike times in seconds per unit on the recording clock.
    cycles : ndarray
        Saved theta intervals in seconds on the recording clock.
    scores : pandas.DataFrame
        Cycle table from `analyze_theta_sequences` with its default 20 ms
        windows stepped by 5 ms from the saved cycle start.
    out : Path, optional
        Output figure path. If omitted, return the figure.
    theta_channel : int
        Zero-based CA1so column of the interleaved LFP.
    linear_route : array_like, optional
        Route labels aligned to position samples. Pass the same labels used
        for the cycle scores.
    epochs : array_like, optional
        Map fitting and decoding intervals. Pass the same intervals used
        for the cycle scores.
    anchor_spike_times : nel.SpikeTrainArray or sequence of ndarray, optional
        Spike times on the recording clock for the firing rate trace.
        Defaults to the decoder's population.
    example_interval : tuple of float, optional
        Start and stop of the continuous example in recording seconds.
        By default, select a passage by its signed ordering scores.
    export_pdf : bool, optional
        Save a PDF alongside the figure.
    cmap : str, optional
        Matplotlib colormap for the triggered mean posterior.

    Returns
    -------
    Figure or None
        The figure when no output path is supplied.
    """
    basepath = Path(basepath)
    t, x = timestamps, position.ravel()
    config = ThetaSequenceConfig()
    decoder = ThetaSequenceDecoder(
        t, x, spike_times, linear_route=linear_route, epochs=epochs, config=config
    )
    unit_spikes = decoder._spikes
    bouts = decoder.running_intervals
    start, stop = (
        _choose_linear_example(bouts, scores)
        if example_interval is None
        else example_interval
    )

    midpoint = (start + stop) / 2
    example = decoder.decode_continuous(start, stop, reference_s=midpoint)
    if not example.supported.any():
        raise ValueError("The example has no supported position map")
    example_time, example_posterior = example.times, example.posterior
    spatial = decoder.spatial_axes[0]
    place_peaks = decoder.place_field_peaks(midpoint)[:, 0]
    boundaries = np.unique(cycles.ravel())
    boundaries = boundaries[(boundaries >= start) & (boundaries <= stop)] - start
    lfp_t, raw, filtered = _lfp_excerpt(basepath, start, stop, theta_channel)
    track = (t >= start) & (t <= stop)

    edges = np.arange(-63.75, 64, 2.5, dtype=np.float64)
    time_ms, n_cycles, average = _cycle_time_average(
        decoder,
        cycles[scores.loc[scores.scorable, "cycle_id"].to_numpy(dtype=int)],
        config,
        edges,
        unit_spikes if anchor_spike_times is None else anchor_spike_times,
    )
    print(
        f"Example {start:.3f}–{stop:.3f} s on the recording clock, "
        f"{len(boundaries)} saved boundaries; triggered average of {n_cycles} cycles",
        flush=True,
    )

    fig, left, right = _comparison_figure()
    lfp_ax, raster, speed_ax, position_ax = left
    lfp_ax.set_title(
        "Continuous example · one traversal", loc="left", fontweight="bold"
    )
    lfp_ax.plot(lfp_t, raw, color="0.66", lw=0.65, label="Raw")
    lfp_ax.plot(lfp_t, filtered, color="#1c2332", lw=1.15, label="4–12 Hz")
    lfp_ax.set_ylabel("LFP (ADC counts)")
    lfp_ax.legend(loc="upper right", ncols=2, fontsize=8, frameon=False)
    for u, spikes in enumerate(unit_spikes):
        selected = spikes[(spikes >= start) & (spikes < stop)]
        raster.scatter(
            selected - start,
            np.full(len(selected), place_peaks[u]),
            marker="|",
            s=25,
            c="#1c2332",
            alpha=0.82,
            linewidths=0.9,
        )
    raster.plot(t[track] - start, x[track], color="#00758a", lw=1.6)
    raster.set_ylabel("Place-field peak (cm)")
    image = position_ax.pcolormesh(
        example_time - start,
        spatial,
        example_posterior.T,
        shading="nearest",
        cmap="inferno",
        vmax=float(np.nanquantile(example_posterior, 0.993)),
    )
    position_ax.plot(
        t[track] - start, x[track], color="#92e5fa", lw=1.25, label="Tracked position"
    )
    position_ax.set(
        xlabel="Time in excerpt (s)",
        ylabel="Decoded position (cm)",
        xlim=(0, stop - start),
    )
    position_ax.legend(loc="upper right", fontsize=8, frameon=True, facecolor="white")
    _plot_running_speed(
        speed_ax,
        t[track] - start,
        decoder.smoothed_speed_cm_s[track],
        config.run_speed_cm_s,
    )
    for trace in left:
        for boundary in boundaries:
            trace.axvline(boundary, color="#ed5a50", lw=0.65, alpha=0.75)
    fig.colorbar(image, ax=position_ax, label="Posterior mass", pad=0.02)

    _plot_triggered_average(
        fig,
        right,
        time_ms,
        n_cycles,
        edges,
        average,
        distinct_anchor=anchor_spike_times is not None,
        cmap=cmap,
    )
    fig.suptitle(f"{basepath.name} · 20 ms windows stepped by 5 ms", fontweight="bold")
    if out is None:
        return fig
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=165)
    if export_pdf:
        fig.savefig(out.with_suffix(".pdf"), dpi=300)
    plt.close(fig)
    return None


def _choose_board_example(scores: pd.DataFrame, bouts: _Float) -> pd.DataFrame:
    """Choose a consecutive run of saved cycles with clear 2D ordering."""
    eligible = scores[scores.eligible & scores.status.ne("fold_boundary")].copy()
    group = (eligible.start - eligible.stop.shift()).abs().gt(1e-6).cumsum()
    best = None
    best_score = -np.inf
    for _, cycles in eligible.groupby(group):
        stops = cycles.stop.to_numpy()
        for first, start in enumerate(cycles.start):
            last = np.searchsorted(stops, start + 1.55, side="right")
            if last - first < 8:
                continue
            stop = stops[last - 1]
            if not ((bouts[:, 0] <= start) & (bouts[:, 1] >= stop)).any():
                continue
            excerpt = cycles.iloc[first:last]
            score = excerpt.sequence_r2.sum()
            if score > best_score:
                best = excerpt
                best_score = score
    if best is None:
        raise ValueError(
            "No supported run of at least eight consecutive saved theta cycles"
        )
    return best


def _board_annotations(basepath: Path, epoch: str) -> tuple[_Float, _Float]:
    annotations = {}
    behavior = basepath / f"{basepath.name}.animal.behavior.mat"
    if behavior.is_file():
        behavior_data = loadmat(behavior, simplify_cells=True).get("behavior", {})
        epochs = behavior_data.get("epochs", [])
        if isinstance(epochs, dict):
            epochs = [epochs]
        annotations = next((row for row in epochs if row.get("name") == epoch), {})
    diameter = np.atleast_2d(np.asarray(annotations.get("diameter", []), dtype=float))
    rewards = np.atleast_2d(np.asarray(annotations.get("rewards", []), dtype=float))
    if rewards.shape[1] < 2:
        rewards = np.empty((0, 2))
    return diameter[:2, :2], rewards[np.isfinite(rewards[:, :2]).all(axis=1), :2]


def _draw_sequence(
    ax: Axes,
    posterior: _Float,
    path: _Float,
    elapsed_ms: _Float,
    extent: tuple[float, float, float, float],
    colors: ScalarMappable,
) -> None:
    if not len(elapsed_ms):
        return
    rgba = colors.to_rgba(elapsed_ms)
    plot_2d_replay(
        np.moveaxis(np.nan_to_num(posterior, nan=0), 0, -1),
        ax=ax,
        cmap=ListedColormap(rgba),
        extent=extent,
        saturation=4,
        per_frame_alpha_normalization=False,
    )
    ax.plot(*path.T, color="#171717", lw=1.05, zorder=4)
    available = np.flatnonzero(np.isfinite(path).all(axis=1))
    if len(available):
        ends = available[[0, -1]] if len(available) > 1 else available
        ax.scatter(*path[ends].T, c=rgba[ends], ec="#171717", lw=0.55, s=12, zorder=5)


def _plot_board_continuous(
    basepath: Path,
    t: _Float,
    xy: _Float,
    spikes: Sequence[_Float],
    episodes: pd.DataFrame,
    decoder: ThetaSequenceDecoder,
    *,
    theta_channel: int | None,
    epoch_name: str,
    population_signal: tuple[_Float, _Float, _Float, _Float] | None = None,
) -> Figure:
    """Show a continuous LFP/raster excerpt with replay-style theta panels."""
    start, stop = episodes.start.iloc[0], episodes.stop.iloc[-1]
    coordinates = np.stack(
        np.meshgrid(*decoder.spatial_axes, indexing="ij"), axis=-1
    ).reshape(-1, 2)
    duration = stop - start
    x, y = decoder.spatial_axes
    dx, dy = x[1] - x[0] if len(x) > 1 else 3, y[1] - y[0] if len(y) > 1 else 3
    extent = (x[0] - dx / 2, x[-1] + dx / 2, y[0] - dy / 2, y[-1] + dy / 2)
    diameter, rewards = _board_annotations(basepath, epoch_name)
    board_center = None
    radius = 0.0
    limits = np.array([[extent[0], extent[2]], [extent[1], extent[3]]])
    if diameter.shape == (2, 2) and np.isfinite(diameter).all():
        board_center = (float(diameter[:, 0].mean()), float(diameter[:, 1].mean()))
        radius = float(np.linalg.norm(diameter[1] - diameter[0]) / 2)
        limits[0] = np.minimum(limits[0], np.array(board_center) - radius)
        limits[1] = np.maximum(limits[1], np.array(board_center) + radius)
    limits += np.array([[-3], [3]])
    track = np.insert(xy, np.flatnonzero(np.diff(t) > 0.1) + 1, np.nan, axis=0)
    max_ms = float(np.ceil(1000 * (episodes.stop - episodes.start).max()))
    colors = ScalarMappable(norm=Normalize(0, max_ms), cmap="cool")
    n_cols = min(5, len(episodes))
    n_rows = (len(episodes) + n_cols - 1) // n_cols
    has_counts = population_signal is not None
    trace_heights = (0.95, 0.95) if has_counts else (0.95,)
    raster_row = len(trace_heights)
    fig = plt.figure(
        figsize=(max(10.2, 2.55 * n_cols), 3.1 + has_counts + 1.85 * n_rows),
        layout="constrained",
    )
    grid = fig.add_gridspec(
        n_rows + raster_row + 2,
        1,
        height_ratios=(*trace_heights, 0.9, *([2.15] * n_rows), 0.85),
    )
    panels = grid[raster_row + 1 : -1, 0].subgridspec(n_rows, n_cols)
    footer = grid[-1, 0].subgridspec(1, 2, width_ratios=(3, 2))
    if population_signal is None:
        signal = fig.add_subplot(grid[0, 0])
        count_ax = None
    else:
        count_ax = fig.add_subplot(grid[0, 0])
        signal = fig.add_subplot(grid[1, 0], sharex=count_ax)
    raster = fig.add_subplot(grid[raster_row, 0], sharex=signal)
    if population_signal is None:
        if theta_channel is None:
            raise ValueError("An LFP channel is required without a population signal")
        lfp_t, raw, theta = _lfp_excerpt(basepath, start, stop, theta_channel)
        signal.plot(lfp_t, raw, color="0.66", lw=0.6, label="Raw LFP")
        signal.plot(lfp_t, theta, color="#1c2332", lw=1.1, label="4–12 Hz")
        signal.set_ylabel("LFP (ADC)")
    elif count_ax is not None:
        count_t, counts, firing_t, filtered = population_signal
        shown = (count_t >= start - 0.005) & (count_t <= stop + 0.005)
        count_ax.bar(count_t[shown] - start, counts[shown], width=0.005, color="0.55")
        count_ax.set_ylabel("Raw spikes\nper 5 ms")
        count_ax.tick_params(labelbottom=False)
        count_ax.spines[["top", "right"]].set_visible(False)
        in_excerpt = (firing_t >= start) & (firing_t <= stop)
        signal.plot(
            firing_t[in_excerpt] - start,
            filtered[in_excerpt],
            color="#1c2332",
            lw=1.4,
            label="Theta-band pooled firing",
        )
        for j, peak in enumerate(episodes.trigger):
            count_ax.axvline(peak - start, color="#b23b64", lw=0.9)
            signal.axvline(
                peak - start,
                color="#b23b64",
                lw=0.9,
                label="Peak trigger" if j == 0 else None,
            )
        signal.axvline(0, color="0.73", lw=0.65, label="Trough boundary")
        signal.axvline(duration, color="0.73", lw=0.65)
        for boundary in (*episodes.start, stop):
            count_ax.axvline(boundary - start, color="0.73", lw=0.65)
        signal.set_ylabel("Theta component\n(spikes/s)")
    signal.legend(loc="upper right", fontsize=8, ncols=2, frameon=False)
    signal.tick_params(labelbottom=False)
    active = [unit[(unit >= start) & (unit < stop)] - start for unit in spikes]
    rows = [unit for unit in active if len(unit)]
    raster.eventplot(rows, color="#242b37", linewidths=1.1, linelengths=2.4)
    raster.set(
        xlim=(0, duration),
        ylim=(-2, len(rows) + 6),
        xlabel="Time in excerpt (s)",
        ylabel="CA1 units",
    )
    for ax in (signal, raster):
        ax.spines[["top", "right"]].set_visible(False)
    for j, (lo, hi) in enumerate(episodes[["start", "stop"]].to_numpy()):
        for ax in (signal, raster):
            ax.axvline(lo - start, color="0.73", lw=0.65, zorder=0)
        raster.text(
            (lo + hi) / 2 - start, len(rows) + 1, str(j + 1), ha="center", fontsize=9
        )
        ax = fig.add_subplot(panels[j // n_cols, j % n_cols])
        if board_center is not None:
            ax.add_patch(
                Circle(board_center, radius, fc="0.91", ec="0.55", lw=0.6, zorder=0)
            )
        ax.plot(*track.T, color="0.68", lw=0.35, alpha=0.36, zorder=1, rasterized=True)
        ax.set(xlim=limits[:, 0], ylim=limits[:, 1], aspect="equal")
        ax.set_axis_off()
        decoded = decoder.decode_continuous(lo, hi, reference_s=(lo + hi) / 2)
        path = (
            decoded.posterior.reshape(len(decoded.times), len(coordinates))
            @ coordinates
        )
        _draw_sequence(
            ax,
            decoded.posterior,
            path,
            (decoded.times - lo) * 1000,
            extent,
            colors,
        )
        ax.scatter(
            *rewards.T,
            marker="*",
            color="#ffc800",
            edgecolor="#946c00",
            lw=0.38,
            s=45,
            zorder=6,
        )
        midpoint = np.array([np.interp((lo + hi) / 2, t, coord) for coord in xy.T])
        ax.scatter(*midpoint, fc="white", ec="0.32", lw=0.7, s=20, zorder=7)
        ax.set_title(f"{j + 1}  ·  {(hi - lo) * 1000:.0f} ms", fontsize=10, loc="left")

    legend = [
        Line2D([], [], lw=1.05, color="#171717", label="Posterior mean path"),
        Line2D(
            [],
            [],
            marker="o",
            mfc="white",
            mec="0.32",
            ms=4.5,
            label="Tracked midpoint",
            color="none",
            linestyle="none",
        ),
    ]
    if len(rewards):
        legend.append(
            Line2D(
                [],
                [],
                marker="*",
                mfc="#ffc800",
                mec="#946c00",
                ms=8,
                label="Reward site",
                color="none",
                linestyle="none",
            )
        )
    key = fig.add_subplot(footer[0, 0])
    key.set_axis_off()
    key.legend(handles=legend, loc="upper left", ncols=len(legend), frameon=False)
    scale = fig.add_subplot(footer[0, 1])
    scale.set_axis_off()
    colorbar = fig.colorbar(
        colors,
        cax=scale.inset_axes((0.03, 0.7, 0.91, 0.17)),
        orientation="horizontal",
        ticks=[0, 40, 80, max_ms],
        label="Elapsed time within theta cycle (ms)",
    )
    plt.setp(colorbar.outline, visible=False)
    colorbar.ax.tick_params(labelsize=9, length=2)
    fig.suptitle(f"{basepath.name} · Consecutive theta cycles", fontweight="bold")
    return fig


def plot_population_theta_sweeps(
    basepath: str | Path,
    decoder: ThetaSequenceDecoder,
    cycles: pd.DataFrame,
    *,
    epoch_name: str,
) -> Figure:
    """Plot the firing trace and time-colored 2D posteriors for population cycles.

    Parameters
    ----------
    basepath : str or Path
        Recording folder for the arena and reward annotations.
    decoder : ThetaSequenceDecoder
        Fitted 2D decoder using the same inputs and settings as the cycle analysis.
        Its spike trains must also be the population used to define the cycles.
    cycles : pandas.DataFrame
        Consecutive trough-to-trough rows from one running bout.
    epoch_name : str
        Task name for the arena annotations.

    Returns
    -------
    Figure
        Figure with the filtered rate, raster and decoded sweep panels.
    """
    if decoder._xy.shape[1] != 2:
        raise ValueError("Population sweep examples require a 2D decoder")
    columns = ["start", "trigger", "stop"]
    if cycles.empty or not set(columns).issubset(cycles.columns):
        raise ValueError(
            "Supply consecutive cycles with start, trigger and stop columns"
        )
    landmarks = cycles[columns].to_numpy(dtype=float)
    if (
        not np.isfinite(landmarks).all()
        or not (np.diff(landmarks, axis=1) > 0).all()
        or not np.allclose(landmarks[1:, 0], landmarks[:-1, 2], rtol=0, atol=1e-6)
    ):
        raise ValueError("Supply consecutive cycles with an interior peak in each")
    t = decoder._t
    start, stop = landmarks[0, 0], landmarks[-1, 2]
    bout = next(
        ((a, b) for a, b in decoder._bouts if t[a] <= start and stop <= t[b]),
        None,
    )
    if bout is None:
        raise ValueError("Population sweep examples must lie within one running bout")
    lo, hi = bout
    times, counts = _pooled_firing(decoder._spikes, t[lo], t[hi])
    if len(times) < 3:
        raise ValueError("The running bout is too short to plot a theta-band trace")
    dt = float(np.median(np.diff(times)))
    grid, _, filtered = _regular_theta_trace(times, counts, dt, decoder._config)
    if not len(grid):
        raise ValueError("The running bout is too short to plot a theta-band trace")
    return _plot_board_continuous(
        Path(basepath),
        t,
        decoder._xy,
        decoder._spikes,
        cycles,
        decoder,
        theta_channel=None,
        epoch_name=epoch_name,
        population_signal=(times, counts, grid, filtered / 0.005),
    )


def plot_theta_cycle_source_comparison(
    decoder: ThetaSequenceDecoder,
    sources: Mapping[str, pd.DataFrame],
    *,
    cmap: str = "magma",
) -> Figure:
    """Compare cycle-start-triggered travel-aligned posterior averages.

    Parameters
    ----------
    decoder : ThetaSequenceDecoder
        Fitted decoder shared across cycle sources.
    sources : mapping of str to pandas.DataFrame
        Panel titles and corresponding cycle tables from the analysis. A source
        without supported cycles is shown as an empty panel.
    cmap : str, optional
        Colormap shared by all panels.

    Returns
    -------
    Figure
        Posterior averages on shared axes and a common color scale.
    """
    if not sources:
        raise ValueError("Supply at least one cycle source")
    edges = np.arange(-74, 75, 4, dtype=np.float64)
    time_ms, _, _ = _time_windows(np.empty((0, 2), dtype=np.float64), decoder._config)
    panels: list[tuple[str, int, _Float | None]] = []
    for label, table in sources.items():
        cycles = table.loc[table.scorable, ["start", "stop"]].to_numpy(dtype=float)
        try:
            _, count, (mass, _, _) = _cycle_time_average(
                decoder, cycles, decoder._config, edges, decoder._spikes
            )
        except _NoAverageCycles:
            panels.append((label, 0, None))
        else:
            panels.append((label, count, mass))
    populated = [mass for _, _, mass in panels if mass is not None]
    norm = _posterior_norm(np.stack(populated)) if populated else None
    fig, axes = plt.subplots(
        1,
        len(panels),
        squeeze=False,
        sharex=True,
        sharey=True,
        figsize=(4.1 * len(panels), 3.25),
        layout="constrained",
    )
    for ax, (label, count, mass) in zip(axes[0], panels):
        if mass is not None:
            ax.pcolormesh(
                time_ms,
                (edges[:-1] + edges[1:]) / 2,
                mass.T,
                shading="nearest",
                cmap=cmap,
                norm=norm,
            )
        ax.axhline(0, color="#92e5fa", lw=0.8, ls="--")
        _format_triggered_axis(ax, time_ms)
        ax.set(title=f"{label}\n{count:,} cycles", ylim=(-50, 50))
    axes[0, 0].set_ylabel("Ahead / behind (cm)")
    fig.supxlabel("Time from cycle start (ms)")
    if norm is not None:
        fig.colorbar(
            ScalarMappable(norm=norm, cmap=cmap),
            ax=list(axes[0]),
            label="Mean posterior mass",
            extend="max",
        )
    return fig


def _cycle_time_average(
    decoder: ThetaSequenceDecoder,
    cycles: _Float,
    config: ThetaSequenceConfig,
    edges: _Float,
    firing_units: Sequence[_Float] | nel.SpikeTrainArray,
    *,
    trial_intervals: ArrayLike | None = None,
) -> tuple[_Float, int, tuple[_Float, _Float, _Float]]:
    """Average continuous decode windows around cycle starts in travel coordinates."""
    if not len(cycles):
        raise _NoAverageCycles("No scorable theta cycles to average")
    if not decoder.spatial_axes:
        raise _NoAverageCycles("No fitted spatial maps")
    time_ms, starts, stops = _time_windows(cycles, config)
    if isinstance(firing_units, nel.SpikeTrainArray):
        support = _intervals(firing_units.support, "anchor support")
        observed = _within(starts[:, 0], stops[:, -1], support)
        if not observed.any():
            raise _NoAverageCycles("No complete windows in the anchor recording")
        cycles, starts, stops = cycles[observed], starts[observed], stops[observed]
        firing_units = _spike_arrays(firing_units)
    if trial_intervals is not None:
        trials = _intervals(trial_intervals, "trial_intervals")
        context_start = np.minimum(cycles[:, 0], starts[:, 0])
        context_stop = np.maximum(cycles[:, 1], stops[:, -1])
        inside = _within(context_start, context_stop, trials)
        if not inside.any():
            raise _NoAverageCycles(
                "No scorable cycles with full context inside a trial"
            )
        cycles, starts, stops = cycles[inside], starts[inside], stops[inside]
    n_time, n_grid = len(time_ms), len(edges) - 1
    dimensions = len(decoder.spatial_axes)
    ahead = np.zeros((n_time, n_grid))
    rate = np.zeros(n_time)
    error = np.zeros(n_time)
    count = np.zeros(n_time)
    frame = np.arange(n_time)[:, None]
    scale = edges[1] - edges[0]
    grid = np.stack(np.meshgrid(*decoder.spatial_axes, indexing="ij"), axis=-1).reshape(
        -1, dimensions
    )
    pooled = np.sort(np.concatenate(firing_units))
    n_cycles = 0
    for i in range(0, len(cycles), 12):
        batch = slice(i, i + 12)
        lower, upper = starts[batch], stops[batch]
        decoded = decoder.decode_windows(
            lower, upper, reference_s=cycles[batch].mean(axis=1)[:, None]
        )
        heading = decoded.travel_direction[:, n_time // 2]
        keep = decoded.supported.all(axis=1) & np.isfinite(heading).all(axis=1)
        posterior = decoded.posterior.reshape(len(lower), n_time, -1)[keep]
        occupancy = (posterior > 0).any(axis=(0, 1))
        coords = grid[occupancy]
        firing = np.searchsorted(pooled, upper[keep]) - np.searchsorted(
            pooled, lower[keep]
        )
        rates = firing / ((upper[keep] - lower[keep]) * len(firing_units))
        rate += rates.sum(axis=0)
        occupied = decoded.spike_count[keep] > 0
        n_cycles += int(keep.sum())
        for p, tracked, good, direction in zip(
            posterior[:, :, occupancy],
            decoded.tracked_position[keep],
            occupied,
            heading[keep],
        ):
            x = coords @ direction - (tracked @ direction)[:, None]
            xx = np.floor(
                (np.where(good[:, None], x, edges[0]) - edges[0]) / scale
            ).astype(int)
            in_x = good[:, None] & (xx >= 0) & (xx < n_grid)
            ahead += np.bincount(
                (frame * n_grid + xx)[in_x], p[in_x], minlength=ahead.size
            ).reshape(ahead.shape)
            if good.any():
                count[good] += 1
                error[good] += np.linalg.norm(
                    coords[p[good].argmax(axis=1)] - tracked[good], axis=1
                )
    if not n_cycles:
        raise _NoAverageCycles(
            "No theta cycles with complete running support around the cycle start"
        )
    norm = np.where(count > 0, count, np.nan)
    return (
        time_ms,
        n_cycles,
        (
            ahead / norm[:, None],
            rate / n_cycles,
            error / norm,
        ),
    )


def _project_along_travel(
    posterior: _Float,
    coordinates: _Float,
    direction: _Float,
    origin: _Float,
    bin_cm: float,
) -> tuple[_Float, _Float]:
    """Sum 2D posterior mass onto a fixed direction without losing silent frames."""
    distance = (coordinates - origin) @ direction
    spatial_bins = np.floor(distance / bin_cm + 0.5).astype(np.int64)
    first, last = int(spatial_bins.min()), int(spatial_bins.max())
    centers = np.arange(first, last + 1, dtype=np.float64) * bin_cm
    mass = np.full((len(posterior), len(centers)), np.nan)
    for i in np.flatnonzero(np.isfinite(posterior[:, 0])):
        mass[i] = np.bincount(
            spatial_bins - first, weights=posterior[i], minlength=len(centers)
        )
    return centers, mass


def _plot_board_traversal(
    fig: Figure,
    axes: Sequence[Axes],
    basepath: Path,
    t: _Float,
    xy: _Float,
    spikes: Sequence[_Float],
    cycles: _Float,
    decoder: ThetaSequenceDecoder,
    example_interval: tuple[float, float],
    theta_channel: int,
    run_speed_cm_s: float,
) -> None:
    """Show the continuous 2D decode projected onto one travel axis."""
    lo, hi = example_interval
    ref = (lo + hi) / 2
    bouts = decoder.running_intervals
    covering = bouts[(bouts[:, 0] <= lo) & (hi <= bouts[:, 1])]
    if not len(covering):
        raise ValueError("The cheeseboard example must lie within one running bout")
    bout_start, bout_stop = covering[0]
    width = max(hi - lo, min(1.55, bout_stop - bout_start))
    start = max(bout_start, min(ref - width / 2, bout_stop - width))
    stop = start + width
    decoded = decoder.decode_continuous(start, stop, reference_s=ref)
    supported = np.flatnonzero(decoded.supported)
    if not len(supported) or not (decoded.spike_count[supported] > 0).any():
        raise ValueError("The cheeseboard example has no decoded windows with spikes")
    direction = decoded.travel_direction[supported[0]]
    if not np.isfinite(direction).all():
        raise ValueError("The cheeseboard example has no travel direction")
    origin = np.array([np.interp(start, t, coord) for coord in xy.T], dtype=np.float64)
    grid = np.stack(np.meshgrid(*decoder.spatial_axes, indexing="ij"), axis=-1).reshape(
        -1, 2
    )
    centers, mass = _project_along_travel(
        decoded.posterior.reshape(len(decoded.times), len(grid)),
        grid,
        direction,
        origin,
        4.0,
    )

    lfp_ax, raster, speed_ax, position_ax = axes
    lfp_t, raw, filtered = _lfp_excerpt(basepath, start, stop, theta_channel)
    lfp_ax.set_title(
        "Continuous example · projected along travel", loc="left", fontweight="bold"
    )
    lfp_ax.plot(lfp_t, raw, color="0.66", lw=0.65, label="Raw")
    lfp_ax.plot(lfp_t, filtered, color="#1c2332", lw=1.15, label="4–12 Hz")
    lfp_ax.set_ylabel("LFP (ADC counts)")
    lfp_ax.legend(loc="upper right", ncols=2, fontsize=8, frameon=False)

    track = (t >= start) & (t <= stop)
    route = xy[track & np.isfinite(xy).all(axis=1)]
    distance = cdist(grid, route).min(axis=1)
    corridor = (distance <= 12).reshape(
        tuple(len(axis) for axis in decoder.spatial_axes)
    )
    field_peaks = decoder.place_field_peaks(ref, spatial_mask=corridor)
    if not np.isfinite(field_peaks).any():
        field_peaks = decoder.place_field_peaks(ref)
    peaks = (field_peaks - origin) @ direction
    spike_rows = [
        spikes[i][(spikes[i] >= start) & (spikes[i] < stop)] - start
        for i in np.argsort(peaks, kind="stable")
    ]
    active = [row for row in spike_rows if len(row)]
    raster.eventplot(active, color="#1c2332", linewidths=1.1, linelengths=2.4)
    raster.set(ylabel="Active CA1 units", ylim=(-2, len(active) + 1))

    image = position_ax.pcolormesh(
        decoded.times - start,
        centers,
        mass.T,
        cmap="inferno",
        shading="nearest",
        vmax=float(np.nanquantile(mass, 0.993)),
    )
    position_ax.plot(
        t[track] - start,
        (xy[track] - origin) @ direction,
        color="#92e5fa",
        lw=1.25,
        label="Tracked position",
    )
    position_ax.set(
        xlabel="Time in excerpt (s)",
        ylabel="Position along travel (cm)",
        xlim=(0, width),
    )
    position_ax.legend(loc="upper right", fontsize=8, frameon=True, facecolor="white")
    boundaries = np.unique(cycles.ravel())
    _plot_running_speed(
        speed_ax, t[track] - start, decoder.smoothed_speed_cm_s[track], run_speed_cm_s
    )
    for ax in axes:
        for peak in boundaries[(boundaries >= start) & (boundaries <= stop)]:
            ax.axvline(peak - start, color="#ed5a50", lw=0.65, alpha=0.75)
    fig.colorbar(image, ax=position_ax, label="Posterior mass", pad=0.02)


def plot_theta_sequence_cheeseboard(
    basepath: str | Path,
    timestamps: _Float,
    position: _Float,
    spike_times: Sequence[_Float] | nel.SpikeTrainArray,
    cycles: _Float,
    scores: pd.DataFrame,
    out: Path | None = None,
    *,
    theta_channel: int,
    epoch_name: str,
    anchor_spike_times: Sequence[_Float] | nel.SpikeTrainArray | None = None,
    example_cycle_ids: Sequence[int] | None = None,
    trial_intervals: ArrayLike | None = None,
    map_sigma_cm: float | None = None,
    export_pdf: bool = False,
    cmap: str = "magma",
) -> tuple[Figure, Figure] | None:
    """Plot a travel-projected overview and replay-style 2D views on a cheeseboard.

    Parameters
    ----------
    basepath : str or Path
        CellExplorer recording folder containing the LFP and behavior.
    timestamps : ndarray
        Position timestamps in seconds on the recording clock.
    position : ndarray
        Tracked coordinates in cm, shaped (n, 2).
    spike_times : nel.SpikeTrainArray or sequence of ndarray
        One array of spike times in seconds per unit on the recording clock.
    cycles : ndarray
        Saved theta intervals in seconds on the recording clock.
    scores : pandas.DataFrame
        Cycle table from `analyze_theta_sequences` with its default 20 ms
        windows stepped by 5 ms from the saved cycle start.
    out : Path, optional
        Output directory. If omitted, return the overview and individual sweeps.
    theta_channel : int
        Zero-based CA1so column of the interleaved LFP.
    epoch_name : str
        Task name used to find board and reward annotations.
    anchor_spike_times : nel.SpikeTrainArray or sequence of ndarray, optional
        Spike times on the recording clock for the firing rate trace.
        Defaults to the decoder's population.
    example_cycle_ids : sequence of int, optional
        Consecutive saved cycle IDs for the continuous example. The default
        selects an excerpt by 2D ordering score.
    trial_intervals : array_like, shape (n_trials, 2), optional
        Sorted, nonoverlapping trial start and stop times on the recording
        clock. To contribute to the triggered average, a saved cycle and its
        full plotted context must fit within one trial. The decoder still
        fits all eligible running data. Continuous examples are selected as
        usual. If omitted, average all scorable cycles with supported context.
    map_sigma_cm : float, optional
        Gaussian standard deviation for the spatial rate maps, in centimeters.
        Pass the same value used to compute the cycle scores. Defaults to 3 cm.
    export_pdf : bool, optional
        Save PDFs alongside the PNG figures.
    cmap : str, optional
        Matplotlib colormap for the triggered mean posterior.

    Returns
    -------
    tuple of Figure or None
        Overview followed by individual sweeps when no output directory is supplied.
    """
    basepath = Path(basepath)
    t, xy = timestamps, position
    if xy.ndim != 2 or xy.shape[1] != 2:
        raise ValueError("Cheeseboard plotting requires two position coordinates")
    config = ThetaSequenceConfig(map_sigma_cm=map_sigma_cm)
    decoder = ThetaSequenceDecoder(t, xy, spike_times, config=config)
    spikes = decoder._spikes
    bouts = decoder.running_intervals
    if example_cycle_ids is None:
        example = _choose_board_example(scores, bouts)
    else:
        example = scores.loc[scores.cycle_id.isin(example_cycle_ids)].sort_values(
            "start"
        )
        if (
            example.empty
            or len(example) != len(example_cycle_ids)
            or not example.eligible.all()
            or not np.allclose(
                example.start.iloc[1:], example.stop.iloc[:-1], rtol=0, atol=1e-6
            )
        ):
            raise ValueError(
                "example_cycle_ids must identify consecutive running theta cycles"
            )
    times = example[["start", "stop"]].to_numpy()
    edges = np.arange(-74, 75, 4, dtype=np.float64)
    time_ms, n_cycles, average = _cycle_time_average(
        decoder,
        cycles[scores.loc[scores.scorable, "cycle_id"].to_numpy(dtype=int)],
        config,
        edges,
        spikes if anchor_spike_times is None else anchor_spike_times,
        trial_intervals=trial_intervals,
    )
    continuous = _plot_board_continuous(
        basepath,
        t,
        xy,
        spikes,
        example,
        decoder,
        theta_channel=theta_channel,
        epoch_name=epoch_name,
    )
    print(
        f"Continuous example: {times[0, 0]:.3f} to {times[-1, -1]:.3f} s on the recording clock, {len(times)} cycles",
        flush=True,
    )

    print(f"Triggered average: {n_cycles} cycles", flush=True)
    fig, left, right = _comparison_figure()
    _plot_board_traversal(
        fig,
        left,
        basepath,
        t,
        xy,
        spikes,
        cycles,
        decoder,
        (float(times[0, 0]), float(times[-1, -1])),
        theta_channel,
        config.run_speed_cm_s,
    )
    _plot_triggered_average(
        fig,
        right,
        time_ms,
        n_cycles,
        edges,
        average,
        distinct_anchor=anchor_spike_times is not None,
        cmap=cmap,
        trial_only=trial_intervals is not None,
    )
    fig.suptitle(f"{basepath.name} · 20 ms windows stepped by 5 ms", fontweight="bold")
    if out is None:
        return fig, continuous
    out.mkdir(parents=True, exist_ok=True)
    continuous.savefig(out / "continuous_2d.png", dpi=160)
    fig.savefig(out / "theta_triggered_2d.png", dpi=165)
    if export_pdf:
        continuous.savefig(out / "continuous_2d.pdf", dpi=300)
        fig.savefig(out / "theta_triggered_2d.pdf", dpi=300)
    plt.close(continuous)
    plt.close(fig)
    return None
