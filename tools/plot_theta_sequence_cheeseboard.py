"""Plot continuous 2D sweeps and theta-triggered posteriors on the cheeseboard."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.axes import Axes
from matplotlib.cm import ScalarMappable
from matplotlib.colors import ListedColormap, Normalize
from matplotlib.lines import Line2D
from matplotlib.patches import Circle
from scipy.io import loadmat
from threadpoolctl import threadpool_limits

from neuro_py.ensemble import (
    ThetaSequenceConfig,
    ThetaSequenceDecoder,
    analyze_theta_sequences,
)
from neuro_py.plotting.replay import plot_2d_replay
from tools.benchmark_theta_sequences import ThetaTask, load_task_inputs
from tools.plot_theta_sequence_reference import lfp_excerpt


def example_cycles(scores: pd.DataFrame, bouts: np.ndarray) -> pd.DataFrame:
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


def _board_annotations(basepath: Path, epoch: str) -> tuple[np.ndarray, np.ndarray]:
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
    posterior: np.ndarray,
    path: np.ndarray,
    elapsed_ms: np.ndarray,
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


def plot_continuous(
    out: Path,
    task: ThetaTask,
    episodes: pd.DataFrame,
    decoder: ThetaSequenceDecoder,
    *,
    export_pdf: bool = False,
) -> None:
    """Show a continuous LFP/raster excerpt with replay-style theta panels."""
    t, xy, spikes, metadata = task.time, task.position, task.spikes, task.metadata
    start, stop = episodes.start.iloc[0], episodes.stop.iloc[-1]
    decoded = decoder.decode_continuous(start, stop, reference_s=(start + stop) / 2)
    sample = decoded.times
    posterior = decoded.posterior.reshape(len(sample), -1)
    coordinates = np.stack(
        np.meshgrid(*decoder.spatial_axes, indexing="ij"), axis=-1
    ).reshape(-1, 2)
    path = posterior @ coordinates
    offset = metadata["epoch_start_s"]
    lfp_t, raw, theta = lfp_excerpt(
        task.basepath, start + offset, stop + offset, int(metadata["theta_channel"]) - 1
    )
    duration = stop - start
    x, y = decoder.spatial_axes
    dx, dy = x[1] - x[0] if len(x) > 1 else 3, y[1] - y[0] if len(y) > 1 else 3
    extent = (x[0] - dx / 2, x[-1] + dx / 2, y[0] - dy / 2, y[-1] + dy / 2)
    diameter, rewards = _board_annotations(task.basepath, metadata["epoch"])
    circle = diameter.shape == (2, 2) and np.isfinite(diameter).all()
    limits = np.array([[extent[0], extent[2]], [extent[1], extent[3]]])
    if circle:
        center = diameter.mean(axis=0)
        radius = np.linalg.norm(diameter[1] - diameter[0]) / 2
        limits[0] = np.minimum(limits[0], center - radius)
        limits[1] = np.maximum(limits[1], center + radius)
    limits += np.array([[-3], [3]])
    track = np.insert(xy, np.flatnonzero(np.diff(t) > 0.1) + 1, np.nan, axis=0)
    max_ms = float(np.ceil(1000 * (episodes.stop - episodes.start).max()))
    colors = ScalarMappable(norm=Normalize(0, max_ms), cmap="cool")
    n_cols = 5
    n_rows = (len(episodes) + n_cols - 1) // n_cols
    fig = plt.figure(figsize=(12.75, 2.6 + 1.85 * n_rows), layout="constrained")
    grid = fig.add_gridspec(
        n_rows + 3,
        n_cols,
        height_ratios=(0.95, 0.9, *([2.15] * n_rows), 0.45),
    )
    signal = fig.add_subplot(grid[0, :])
    raster = fig.add_subplot(grid[1, :], sharex=signal)
    signal.plot(lfp_t, raw, color="0.66", lw=0.6, label="Raw LFP")
    signal.plot(lfp_t, theta, color="#1c2332", lw=1.1, label="4–12 Hz")
    signal.set_ylabel("LFP (ADC counts)")
    signal.legend(loc="upper right", fontsize=8, ncols=2, frameon=False)
    signal.tick_params(labelbottom=False)
    active = [unit[(unit >= start) & (unit < stop)] - start for unit in spikes]
    rows = [unit for unit in active if len(unit)]
    raster.eventplot(rows, color="#242b37", linewidths=0.65, linelengths=0.8)
    raster.set(
        xlim=(0, duration),
        ylim=(-2, len(rows) + 6),
        xlabel="Time in excerpt (s)",
        ylabel="Active CA1 units",
    )
    for ax in (signal, raster):
        ax.spines[["top", "right"]].set_visible(False)
    for j, episode in enumerate(episodes.itertuples()):
        lo, hi = episode.start, episode.stop
        for ax in (signal, raster):
            ax.axvline(lo - start, color="0.73", lw=0.65, zorder=0)
        raster.text(
            (lo + hi) / 2 - start, len(rows) + 1, str(j + 1), ha="center", fontsize=9
        )
        ax = fig.add_subplot(grid[2 + j // n_cols, j % n_cols])
        if circle:
            ax.add_patch(Circle(center, radius, fc="0.91", ec="0.55", lw=0.6, zorder=0))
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

    style = {"color": "none", "linestyle": "none"}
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
            **style,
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
                **style,
            )
        )
    key = fig.add_subplot(grid[-1, :3])
    key.set_axis_off()
    key.legend(handles=legend, loc="upper left", ncols=len(legend), frameon=False)
    scale = fig.add_subplot(grid[-1, 3:])
    scale.set_axis_off()
    colorbar = fig.colorbar(
        colors,
        cax=scale.inset_axes([0.06, 0.65, 0.85, 0.28]),
        orientation="horizontal",
        ticks=[0, 40, 80, max_ms],
        label="Elapsed time within theta cycle (ms)",
    )
    colorbar.outline.set_visible(False)
    colorbar.ax.tick_params(labelsize=9, length=2)
    fig.suptitle(f"{metadata['session']} · Consecutive theta cycles", fontweight="bold")
    fig.savefig(out, dpi=160)
    if export_pdf:
        fig.savefig(out.with_suffix(".pdf"), dpi=300)
    plt.close(fig)


def triggered_average(
    decoder: ThetaSequenceDecoder,
    n_units: int,
    anchors: np.ndarray,
    offset: np.ndarray,
    edges: np.ndarray,
    width: float,
) -> tuple[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray], int]:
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
        batch = anchors[left : left + 12]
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
        rate += activity.sum(axis=0) / (width * n_units)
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


def plot_triggered(
    out: Path,
    name: str,
    n_cycles: int,
    offset: np.ndarray,
    edges: np.ndarray,
    average: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray],
    *,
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
    traces[0].set_ylabel("Firing rate\n(Hz per unit)")
    traces[1].set_ylabel("MAP error (cm)")
    vmax = np.nanmax([ahead, lateral])
    for ax, profile, ylabel in zip(
        traces[2:], (ahead, lateral), ("Behind / ahead (cm)", "Right / left (cm)")
    ):
        centers = (edges[:-1] + edges[1:]) / 2
        image = ax.pcolormesh(
            t, centers, profile.T, cmap="inferno", shading="nearest", vmin=0, vmax=vmax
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
        image,
        ax=traces[2:],
        label="Mean mass per 4 cm bin",
        location="bottom",
        shrink=0.73,
        pad=0.08,
    )

    indices = np.searchsorted(np.rint(t), np.arange(-80, 81, 20))
    vmax = np.nanmax(joint[indices])
    maps = []
    for j, k in enumerate(indices):
        ax = fig.add_subplot(spatial[j // 3, j % 3])
        maps.append(ax)
        image = ax.pcolormesh(
            edges, edges, joint[k].T, cmap="inferno", shading="flat", vmin=0, vmax=vmax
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
        image, ax=maps, label="Mean mass per 4 × 4 cm bin", shrink=0.69, pad=0.02
    )
    fig.suptitle(
        f"{name} · Theta-triggered 2D average · {n_cycles:,} cycles", fontweight="bold"
    )
    fig.savefig(out, dpi=160)
    if export_pdf:
        fig.savefig(out.with_suffix(".pdf"), dpi=300)
    plt.close(fig)


def plot_cheeseboard(
    task: ThetaTask,
    scores: pd.DataFrame,
    out: Path,
    *,
    export_pdf: bool = False,
) -> None:
    """Render the continuous and triggered cheeseboard views."""
    t, xy, spikes, cycles = task.time, task.position, task.spikes, task.cycles
    if xy.ndim != 2 or xy.shape[1] != 2:
        raise ValueError("Cheeseboard plotting requires two position coordinates")
    config = ThetaSequenceConfig(bin_step_s=0.005)
    decoder = ThetaSequenceDecoder(t, xy, spikes, config=config)
    bouts = decoder.running_intervals
    example = example_cycles(scores, bouts)
    times = example[["start", "stop"]].to_numpy()
    out.mkdir(parents=True, exist_ok=True)
    plot_continuous(
        out / "continuous_2d.png",
        task,
        example,
        decoder,
        export_pdf=export_pdf,
    )
    print(
        f"Continuous example: {times[0, 0]:.3f} to {times[-1, -1]:.3f} s from task onset, {len(times)} cycles",
        flush=True,
    )

    candidates = scores[scores.eligible & scores.duration.between(0.1, 0.2)]
    firing = decoder.population_triggers(
        cycles[candidates.cycle_id.to_numpy(dtype=int)]
    )
    offset = config.bin_step_s * np.arange(-36, 37)
    window = offset[-1] + config.bin_width_s / 2
    anchors = firing.times[np.isfinite(firing.times)]
    bouts_id = np.searchsorted(bouts[:, 0], anchors - window, side="right") - 1
    supported = (bouts_id >= 0) & (anchors + window <= bouts[bouts_id, 1])
    anchors = anchors[supported]
    if not len(anchors):
        raise ValueError("No theta triggers with complete running support")
    edges = np.arange(-74, 75, 4)
    average, n_cycles = triggered_average(
        decoder, len(spikes), anchors, offset, edges, config.bin_width_s
    )
    print(
        f"Triggered average: {n_cycles} cycles, firing peak at {firing.phase_fraction:.2f} of saved cycle",
        flush=True,
    )
    plot_triggered(
        out / "theta_triggered_2d.png",
        task.metadata["session"],
        n_cycles,
        offset,
        edges,
        average,
        export_pdf=export_pdf,
    )


def main() -> None:
    """Render both figures from a cheeseboard recording folder."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("basepath", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--epoch")
    args = parser.parse_args()
    task = load_task_inputs(args.basepath, "cheeseboard", epoch_name=args.epoch)
    out = args.out or Path("results", "theta_sequences", args.basepath.name)
    with threadpool_limits(limits=1, user_api="blas"):
        result = analyze_theta_sequences(
            task.time,
            task.position,
            task.spikes,
            cycles=task.cycles,
            config=ThetaSequenceConfig(bin_step_s=0.005),
        )
        plot_cheeseboard(task, result.cycles, out, export_pdf=True)


if __name__ == "__main__":
    main()
