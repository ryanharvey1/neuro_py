"""Visualize decoded theta sequences on linear tracks and open arenas."""

from collections.abc import Sequence
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.axes import Axes
from matplotlib.cm import ScalarMappable
from matplotlib.colors import ListedColormap, Normalize
from matplotlib.lines import Line2D
from matplotlib.patches import Circle
from numpy.typing import NDArray
from scipy.io import loadmat
from scipy.signal import butter, sosfiltfilt

from neuro_py.ensemble import ThetaSequenceConfig, ThetaSequenceDecoder
from neuro_py.io.loading import load_extracellular_metadata, loadLFP
from neuro_py.lfp import get_theta_channel
from neuro_py.plotting.replay import plot_2d_replay

_Float = NDArray[np.float64]
_Int = NDArray[np.int64]


def _firing_counts(pooled_spikes: _Float, centers: _Float, width: float) -> _Int:
    """Count pooled spikes in half-open windows around each center."""
    return np.searchsorted(pooled_spikes, centers + width / 2) - np.searchsorted(
        pooled_spikes, centers - width / 2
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
    spike_times: Sequence[_Float],
    cycles: _Float,
    scores: pd.DataFrame,
    out: Path,
    *,
    theta_channel: int,
    anchor_spike_times: Sequence[_Float] | None = None,
    example_interval: tuple[float, float] | None = None,
    export_pdf: bool = False,
) -> None:
    """Save a linear-track traversal and a population-triggered average.

    Parameters
    ----------
    basepath : str or Path
        CellExplorer recording folder containing the LFP.
    timestamps : ndarray
        Position timestamps in seconds on the recording clock.
    position : ndarray
        Linearized track position in cm, shaped (n,) or (n, 1).
    spike_times : sequence of ndarray
        One array of spike times in seconds per unit on the recording clock.
    cycles : ndarray
        Saved theta intervals in seconds on the recording clock.
    scores : pandas.DataFrame
        Cycle table from `analyze_theta_sequences` with a 5 ms step.
    out : Path
        Output figure path.
    theta_channel : int
        Zero-based CA1so column of the interleaved LFP.
    anchor_spike_times : sequence of ndarray, optional
        Spike times on the recording clock for the firing phase and rate
        trace. Defaults to the decoder's population.
    example_interval : tuple of float, optional
        Start and stop of the continuous example in recording seconds.
        By default, select a passage by its signed ordering scores.
    export_pdf : bool, optional
        Save a PDF alongside the figure.
    """
    basepath = Path(basepath)
    t, x, unit_spikes = timestamps, position.ravel(), spike_times
    config = ThetaSequenceConfig(bin_step_s=0.005)
    width, step = config.bin_width_s, config.bin_step_s
    decoder = ThetaSequenceDecoder(t, x, unit_spikes, config=config)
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

    # Estimate one population firing phase from the usable saved cycles.
    track_low, track_high = np.nanmin(x), np.nanmax(x)
    track_margin = (track_high - track_low) / 6
    candidates = scores[
        scores.eligible
        & scores.duration.between(0.1, 0.2)
        & scores.tracked_x_cm.between(
            track_low + track_margin, track_high - track_margin
        )
    ]
    firing = decoder.population_triggers(
        cycles[candidates.cycle_id.to_numpy(dtype=int)],
        calibration_cycles=cycles,
        spike_times=anchor_spike_times,
    )
    firing_units = unit_spikes if anchor_spike_times is None else anchor_spike_times
    pooled_anchor = (
        None
        if anchor_spike_times is None
        else np.sort(np.concatenate(anchor_spike_times))
    )

    offset = step * np.arange(-36, 37)
    edges = np.arange(-63.75, 64, 2.5)
    total = np.zeros((len(offset), len(edges) - 1))
    count = np.zeros(len(offset), dtype=int)
    spike_rate = np.zeros(len(offset))
    error = np.zeros(len(offset))
    triggers = 0
    for anchor in firing.times[np.isfinite(firing.times)]:
        times = anchor + offset
        lower, upper = times[0] - width / 2, times[-1] + width / 2
        if not ((bouts[:, 0] <= lower) & (bouts[:, 1] >= upper)).any():
            continue
        decoded = decoder.decode_windows(
            times - width / 2, times + width / 2, reference_s=anchor
        )
        if not decoded.supported.all():
            continue
        p, spikes = decoded.posterior, decoded.spike_count
        position = decoded.tracked_position[:, 0]
        sign = decoded.travel_direction[0, 0]
        firing_counts = (
            spikes
            if pooled_anchor is None
            else _firing_counts(pooled_anchor, times, width)
        )
        spike_rate += firing_counts / (width * len(firing_units))
        triggers += 1
        for j in np.flatnonzero(spikes):
            along = sign * (spatial - position[j])
            total[j] += np.histogram(along, bins=edges, weights=p[j])[0]
            error[j] += abs(along[p[j].argmax()])
            count[j] += 1
    if not triggers:
        raise ValueError("No theta triggers with complete running support")
    average = total / np.where(count > 0, count, np.nan)[:, None]
    print(
        f"Example {start:.3f}–{stop:.3f} s on the recording clock, "
        f"{len(boundaries)} saved boundaries; average of {triggers} triggers; "
        f"population peak at {firing.phase_fraction:.2f} of saved cycle",
        flush=True,
    )

    fig, ax = plt.subplots(
        3,
        2,
        figsize=(12, 6.7),
        layout="constrained",
        sharex="col",
        gridspec_kw={"width_ratios": (2.1, 1), "height_ratios": (1, 1.4, 1.8)},
    )
    ax[0, 0].set_title(
        "Continuous example · one traversal", loc="left", fontweight="bold"
    )
    ax[0, 0].plot(lfp_t, raw, color="0.66", lw=0.65, label="Raw")
    ax[0, 0].plot(lfp_t, filtered, color="#1c2332", lw=1.15, label="4–12 Hz")
    ax[0, 0].set_ylabel("LFP (ADC counts)")
    ax[0, 0].legend(loc="upper right", ncols=2, fontsize=8, frameon=False)
    for u, spikes in enumerate(unit_spikes):
        selected = spikes[(spikes >= start) & (spikes < stop)]
        ax[1, 0].scatter(
            selected - start,
            np.full(len(selected), place_peaks[u]),
            s=3,
            c="#1c2332",
            alpha=0.65,
            linewidths=0,
        )
    ax[1, 0].plot(t[track] - start, x[track], color="#00758a", lw=1.6)
    ax[1, 0].set_ylabel("Place-field peak (cm)")
    image = ax[2, 0].pcolormesh(
        example_time - start,
        spatial,
        example_posterior.T,
        shading="nearest",
        cmap="inferno",
        vmax=np.nanquantile(example_posterior, 0.993),
    )
    ax[2, 0].plot(
        t[track] - start, x[track], color="#92e5fa", lw=1.25, label="Tracked position"
    )
    ax[2, 0].set(
        xlabel="Time in excerpt (s)",
        ylabel="Decoded position (cm)",
        xlim=(0, stop - start),
    )
    ax[2, 0].legend(loc="upper right", fontsize=8, frameon=True, facecolor="white")
    for trace in ax[:, 0]:
        for boundary in boundaries:
            trace.axvline(boundary, color="#ed5a50", lw=0.65, alpha=0.75)
    fig.colorbar(image, ax=ax[2, 0], label="Posterior mass", pad=0.02)

    milliseconds = offset * 1000
    ax[0, 1].set_title(
        f"Theta-triggered average · {triggers} cycles", loc="left", fontweight="bold"
    )
    ax[0, 1].plot(milliseconds, spike_rate / triggers, color="#1c2332")
    ax[0, 1].set_ylabel(
        "Spikes/s per unit"
        if pooled_anchor is None
        else "Anchor firing rate\n(Hz per unit)"
    )
    ax[1, 1].plot(
        milliseconds, error / np.where(count > 0, count, np.nan), color="#1c2332"
    )
    ax[1, 1].set_ylabel("Mean MAP error (cm)")
    rel = (edges[1:] + edges[:-1]) / 2
    image = ax[2, 1].pcolormesh(
        milliseconds,
        rel,
        average.T,
        shading="nearest",
        cmap="inferno",
        vmax=np.nanmax(average),
    )
    ax[2, 1].axhline(0, color="#92e5fa", lw=0.8, ls="--")
    ax[2, 1].set(
        xlabel="Time from population firing phase (ms)",
        ylabel="Ahead / behind (cm)",
        xlim=(-180, 180),
        ylim=(-50, 50),
    )
    for trace in ax[:, 1]:
        trace.axvline(0, color="#ed5a50", lw=1, alpha=0.85)
    fig.colorbar(image, ax=ax[2, 1], label="Mean posterior mass", pad=0.02)
    fig.suptitle(f"{basepath.name} · 20 ms windows stepped by 5 ms", fontweight="bold")
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=165)
    if export_pdf:
        fig.savefig(out.with_suffix(".pdf"), dpi=300)
    plt.close(fig)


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
        saturation=2,
        per_frame_alpha_normalization=False,
    )
    ax.plot(*path.T, color="#171717", lw=1.05, zorder=4)
    available = np.flatnonzero(np.isfinite(path).all(axis=1))
    if len(available):
        ends = available[[0, -1]] if len(available) > 1 else available
        ax.scatter(*path[ends].T, c=rgba[ends], ec="#171717", lw=0.55, s=12, zorder=5)


def _plot_board_continuous(
    out: Path,
    basepath: Path,
    t: _Float,
    xy: _Float,
    spikes: Sequence[_Float],
    episodes: pd.DataFrame,
    decoder: ThetaSequenceDecoder,
    *,
    theta_channel: int,
    epoch_name: str,
    export_pdf: bool = False,
) -> None:
    """Show a continuous LFP/raster excerpt with replay-style theta panels."""
    start, stop = episodes.start.iloc[0], episodes.stop.iloc[-1]
    decoded = decoder.decode_continuous(start, stop, reference_s=(start + stop) / 2)
    sample = decoded.times
    posterior = decoded.posterior.reshape(len(sample), -1)
    coordinates = np.stack(
        np.meshgrid(*decoder.spatial_axes, indexing="ij"), axis=-1
    ).reshape(-1, 2)
    path = posterior @ coordinates
    lfp_t, raw, theta = _lfp_excerpt(basepath, start, stop, theta_channel)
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
    fig = plt.figure(
        figsize=(max(10.2, 2.55 * n_cols), 3.1 + 1.85 * n_rows), layout="constrained"
    )
    grid = fig.add_gridspec(
        n_rows + 3,
        1,
        height_ratios=(0.95, 0.9, *([2.15] * n_rows), 0.85),
    )
    panels = grid[2:-1, 0].subgridspec(n_rows, n_cols)
    footer = grid[-1, 0].subgridspec(1, 2, width_ratios=(3, 2))
    signal = fig.add_subplot(grid[0, 0])
    raster = fig.add_subplot(grid[1, 0], sharex=signal)
    signal.plot(lfp_t, raw, color="0.66", lw=0.6, label="Raw LFP")
    signal.plot(lfp_t, theta, color="#1c2332", lw=1.1, label="4–12 Hz")
    signal.set_ylabel("LFP (ADC)")
    signal.legend(loc="upper right", fontsize=8, ncols=2, frameon=False)
    signal.tick_params(labelbottom=False)
    active = [unit[(unit >= start) & (unit < stop)] - start for unit in spikes]
    rows = [unit for unit in active if len(unit)]
    raster.eventplot(rows, color="#242b37", linewidths=0.9, linelengths=1.8)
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
        take = (sample >= lo) & (sample < hi)
        _draw_sequence(
            ax,
            decoded.posterior[take],
            path[take],
            (sample[take] - lo) * 1000,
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
    fig.savefig(out, dpi=160)
    if export_pdf:
        fig.savefig(out.with_suffix(".pdf"), dpi=300)
    plt.close(fig)


def _board_triggered_average(
    decoder: ThetaSequenceDecoder,
    n_firing_units: int,
    anchors: _Float,
    offset: _Float,
    edges: _Float,
    width: float,
    firing_counts: _Int | None = None,
) -> tuple[tuple[_Float, _Float, _Float, _Float, _Float], int]:
    """Average posteriors after translating and rotating each trigger to travel."""
    n_time, n_grid = len(offset), len(edges) - 1
    ahead = np.zeros((n_time, n_grid))
    lateral = np.zeros_like(ahead)
    joint = np.zeros((n_time, n_grid, n_grid))
    rate = np.zeros(n_time)
    error = np.zeros(n_time)
    count = np.zeros(n_time)
    phase = np.arange(n_time)[:, None]
    scale = edges[1] - edges[0]
    grid = np.stack(np.meshgrid(*decoder.spatial_axes, indexing="ij"), axis=-1).reshape(
        -1, 2
    )
    n_cycles = 0
    for left in range(0, len(anchors), 12):
        batch_slice = slice(left, left + 12)
        batch = anchors[batch_slice]
        times = batch[:, None] + offset
        decoded = decoder.decode_windows(
            times - width / 2, times + width / 2, reference_s=batch[:, None]
        )
        heading = decoded.travel_direction[:, 0]
        keep = decoded.supported.all(axis=1) & np.isfinite(heading).all(axis=1)
        posterior = decoded.posterior.reshape(len(batch), n_time, -1)[keep]
        occupancy = (posterior > 0).any(axis=(0, 1))
        coords = grid[occupancy]
        activity = decoded.spike_count[keep]
        firing_activity = (
            activity if firing_counts is None else firing_counts[batch_slice][keep]
        )
        rate += firing_activity.sum(axis=0) / (width * n_firing_units)
        n_cycles += int(keep.sum())
        for p, tracked, frame_spikes, direction in zip(
            posterior[:, :, occupancy],
            decoded.tracked_position[keep],
            activity,
            heading[keep],
        ):
            side = np.array([-direction[1], direction[0]])
            x = coords @ direction - (tracked @ direction)[:, None]
            y = coords @ side - (tracked @ side)[:, None]
            xx = np.floor((x - edges[0]) / scale).astype(int)
            yy = np.floor((y - edges[0]) / scale).astype(int)
            valid = frame_spikes[:, None] > 0
            in_x = valid & (xx >= 0) & (xx < n_grid)
            in_y = valid & (yy >= 0) & (yy < n_grid)
            in_both = in_x & in_y
            ahead += np.bincount(
                (phase * n_grid + xx)[in_x], p[in_x], minlength=ahead.size
            ).reshape(ahead.shape)
            lateral += np.bincount(
                (phase * n_grid + yy)[in_y], p[in_y], minlength=lateral.size
            ).reshape(lateral.shape)
            flat = (phase * n_grid + xx) * n_grid + yy
            joint += np.bincount(
                flat[in_both], p[in_both], minlength=joint.size
            ).reshape(joint.shape)
            good = valid[:, 0]
            if good.any():
                count[good] += 1
                error[good] += np.linalg.norm(
                    coords[p[good].argmax(axis=1)] - tracked[good], axis=1
                )
    if not n_cycles:
        raise ValueError("No theta triggers with decodable running support")
    norm = np.where(count > 0, count, np.nan)
    return (
        ahead / norm[:, None],
        lateral / norm[:, None],
        joint / norm[:, None, None],
        rate / n_cycles,
        error / norm,
    ), n_cycles


def _plot_board_triggered(
    out: Path,
    name: str,
    n_cycles: int,
    offset: _Float,
    edges: _Float,
    average: tuple[_Float, _Float, _Float, _Float, _Float],
    *,
    distinct_anchor: bool = False,
    export_pdf: bool = False,
) -> None:
    """Show the two spatial marginals and full 2D snapshots on the same clock."""
    ahead, lateral, joint, rate, error = average
    t = offset * 1000
    fig = plt.figure(figsize=(13.4, 8.0), layout="constrained")
    block = fig.add_gridspec(1, 2, width_ratios=(1, 1.6))
    temporal = block[0, 0].subgridspec(4, 1, height_ratios=(0.7, 0.7, 1.4, 1.4))
    spatial = block[0, 1].subgridspec(3, 3)
    traces = [fig.add_subplot(temporal[0])]
    traces.extend(fig.add_subplot(temporal[i], sharex=traces[0]) for i in range(1, 4))
    traces[0].plot(t, rate, color="#1c2332")
    traces[1].plot(t, error, color="#1c2332")
    traces[0].set_ylabel(
        "Anchor firing rate\n(Hz per unit)"
        if distinct_anchor
        else "Firing rate\n(Hz per unit)"
    )
    traces[1].set_ylabel("MAP error (cm)")
    vmax = np.nanmax([ahead, lateral])
    marginal_images = []
    for ax, profile, ylabel in zip(
        traces[2:], (ahead, lateral), ("Behind / ahead (cm)", "Right / left (cm)")
    ):
        centers = (edges[:-1] + edges[1:]) / 2
        marginal_images.append(
            ax.pcolormesh(
                t,
                centers,
                profile.T,
                cmap="inferno",
                shading="nearest",
                vmin=0,
                vmax=vmax,
            )
        )
        ax.axhline(0, color="#91e6f3", lw=0.9, ls="--")
        ax.set(ylim=(-44, 44), ylabel=ylabel)
    for ax in traces:
        ax.axvline(0, color="#ed5a50", lw=0.75, alpha=0.9)
        ax.set_xlim(-180, 180)
    for ax in traces[:-1]:
        ax.tick_params(labelbottom=False)
    traces[-1].set_xlabel("Time from population firing phase (ms)")
    fig.colorbar(
        marginal_images[-1],
        ax=traces[2:],
        label="Mean mass per 4 cm bin",
        location="bottom",
        shrink=0.73,
        pad=0.08,
    )

    indices = np.searchsorted(np.rint(t), np.arange(-80, 81, 20))
    vmax = np.nanmax(joint[indices])
    maps = []
    joint_images = []
    for j, k in enumerate(indices):
        ax = fig.add_subplot(spatial[j // 3, j % 3])
        maps.append(ax)
        joint_images.append(
            ax.pcolormesh(
                edges,
                edges,
                joint[k].T,
                cmap="inferno",
                shading="flat",
                vmin=0,
                vmax=vmax,
            )
        )
        ax.axhline(0, color="0.7", lw=0.45, alpha=0.4)
        ax.axvline(0, color="0.7", lw=0.45, alpha=0.4)
        ax.scatter(0, 0, marker="+", s=33, color="#91e6f3", linewidth=1)
        ax.set(xlim=(-42, 42), ylim=(-42, 42), aspect="equal", title=f"{t[k]:+.0f} ms")
        if j % 3 == 0:
            ax.set_ylabel("Right / left (cm)")
        else:
            ax.tick_params(labelleft=False)
        if j // 3 == 2:
            ax.set_xlabel("Behind / ahead (cm)")
        else:
            ax.tick_params(labelbottom=False)
    fig.colorbar(
        joint_images[-1],
        ax=maps,
        label="Mean mass per 4 × 4 cm bin",
        shrink=0.69,
        pad=0.02,
    )
    fig.suptitle(
        f"{name} · Theta-triggered 2D average · {n_cycles:,} cycles", fontweight="bold"
    )
    fig.savefig(out, dpi=160)
    if export_pdf:
        fig.savefig(out.with_suffix(".pdf"), dpi=300)
    plt.close(fig)


def plot_theta_sequence_cheeseboard(
    basepath: str | Path,
    timestamps: _Float,
    position: _Float,
    spike_times: Sequence[_Float],
    cycles: _Float,
    scores: pd.DataFrame,
    out: Path,
    *,
    theta_channel: int,
    epoch_name: str,
    anchor_spike_times: Sequence[_Float] | None = None,
    example_cycle_ids: Sequence[int] | None = None,
    export_pdf: bool = False,
) -> None:
    """Save replay-style and population-triggered views on a cheeseboard.

    Parameters
    ----------
    basepath : str or Path
        CellExplorer recording folder containing the LFP and behavior.
    timestamps : ndarray
        Position timestamps in seconds on the recording clock.
    position : ndarray
        Tracked coordinates in cm, shaped (n, 2).
    spike_times : sequence of ndarray
        One array of spike times in seconds per unit on the recording clock.
    cycles : ndarray
        Saved theta intervals in seconds on the recording clock.
    scores : pandas.DataFrame
        Cycle table from `analyze_theta_sequences` with a 5 ms step.
    out : Path
        Directory for the continuous and triggered figures.
    theta_channel : int
        Zero-based CA1so column of the interleaved LFP.
    epoch_name : str
        Task name used to find board and reward annotations.
    anchor_spike_times : sequence of ndarray, optional
        Spike times on the recording clock for the firing phase and rate
        trace. Defaults to the decoder's population.
    example_cycle_ids : sequence of int, optional
        Consecutive saved cycle IDs for the continuous example. The default
        selects an excerpt by 2D ordering score.
    export_pdf : bool, optional
        Save PDFs alongside the PNG figures.
    """
    basepath = Path(basepath)
    t, xy, spikes = timestamps, position, spike_times
    if xy.ndim != 2 or xy.shape[1] != 2:
        raise ValueError("Cheeseboard plotting requires two position coordinates")
    config = ThetaSequenceConfig(bin_step_s=0.005)
    decoder = ThetaSequenceDecoder(t, xy, spikes, config=config)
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
    out.mkdir(parents=True, exist_ok=True)
    _plot_board_continuous(
        out / "continuous_2d.png",
        basepath,
        t,
        xy,
        spikes,
        example,
        decoder,
        theta_channel=theta_channel,
        epoch_name=epoch_name,
        export_pdf=export_pdf,
    )
    print(
        f"Continuous example: {times[0, 0]:.3f} to {times[-1, -1]:.3f} s on the recording clock, {len(times)} cycles",
        flush=True,
    )

    candidates = scores[scores.eligible & scores.duration.between(0.1, 0.2)]
    firing = decoder.population_triggers(
        cycles[candidates.cycle_id.to_numpy(dtype=int)],
        calibration_cycles=cycles,
        spike_times=anchor_spike_times,
    )
    offset = np.arange(-36, 37, dtype=np.float64) * config.bin_step_s
    window = offset[-1] + config.bin_width_s / 2
    anchors = firing.times[np.isfinite(firing.times)]
    bouts_id = np.searchsorted(bouts[:, 0], anchors - window, side="right") - 1
    supported = (bouts_id >= 0) & (anchors + window <= bouts[bouts_id, 1])
    anchors = anchors[supported]
    if not len(anchors):
        raise ValueError("No theta triggers with complete running support")
    edges = np.arange(-74, 75, 4, dtype=np.float64)
    firing_units = spikes if anchor_spike_times is None else anchor_spike_times
    firing_counts = None
    if anchor_spike_times is not None:
        pooled_anchor = np.sort(np.concatenate(anchor_spike_times))
        firing_counts = _firing_counts(
            pooled_anchor, anchors[:, None] + offset, config.bin_width_s
        )
    average, n_cycles = _board_triggered_average(
        decoder,
        len(firing_units),
        anchors,
        offset,
        edges,
        config.bin_width_s,
        firing_counts,
    )
    print(
        f"Triggered average: {n_cycles} cycles, firing peak at {firing.phase_fraction:.2f} of saved cycle",
        flush=True,
    )
    _plot_board_triggered(
        out / "theta_triggered_2d.png",
        basepath.name,
        n_cycles,
        offset,
        edges,
        average,
        distinct_anchor=anchor_spike_times is not None,
        export_pdf=export_pdf,
    )
