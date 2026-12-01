"""Compare theta binning and centers on one CellExplorer task epoch at a time."""

import argparse
import json
from dataclasses import dataclass, replace
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from neuro_py.ensemble import (
    ThetaSequenceConfig,
    ThetaSequenceResult,
    analyze_theta_sequences,
)
from neuro_py.io.loading import (
    load_animal_behavior,
    load_epoch,
    load_spikes,
    load_theta_cycles,
)
from neuro_py.lfp import get_theta_channel


@dataclass
class ThetaTask:
    """Recorded inputs for one task epoch, in seconds on the recording clock."""

    basepath: Path
    time: np.ndarray
    position: np.ndarray
    spikes: list[np.ndarray]
    cycles: np.ndarray
    anchor_spike_times: list[np.ndarray]
    theta_channel: int
    metadata: dict


def load_task_inputs(
    basepath: Path,
    environment: str,
    *,
    epoch_name: str | None = None,
    occurrence: int | None = None,
    linear_coordinate: str | None = None,
) -> ThetaTask:
    """Load positions, CA1 spikes, and saved theta cycles from a recording."""
    epochs = load_epoch(str(basepath))
    tasks = epochs[epochs.environment == environment]
    if epoch_name is not None:
        tasks = tasks[tasks.name == epoch_name]
    if tasks.empty or (
        occurrence is not None and not -len(tasks) <= occurrence < len(tasks)
    ):
        context = (
            environment if epoch_name is None else f"{environment} task {epoch_name!r}"
        )
        raise ValueError(f"Could not select {context} epoch {occurrence} in {basepath}")
    if occurrence is None:
        occurrence = int(np.argmax((tasks.stopTime - tasks.startTime).to_numpy()))
    epoch = tasks.iloc[occurrence]
    start, stop = float(epoch.startTime), float(epoch.stopTime)
    behavior = load_animal_behavior(str(basepath))
    behavior = behavior[behavior.time.between(start, stop, inclusive="left")]
    behavior = behavior.sort_values("time").drop_duplicates("time")
    t = behavior.time.to_numpy()
    dimensions = ("x", "y")
    if environment == "linear":
        if linear_coordinate is not None:
            dimensions = (linear_coordinate,)
        elif "linearized" in behavior and behavior.linearized.nunique() >= 3:
            dimensions = ("linearized",)
        else:
            present = [
                axis
                for axis in dimensions
                if axis in behavior and behavior[axis].notna().any()
            ]
            if len(present) == 1:
                dimensions = tuple(present)
            else:
                xy = behavior[present].to_numpy()
                good = np.isfinite(xy).all(axis=1)
                center = np.median(xy[good], axis=0)
                _, _, basis = np.linalg.svd(xy[good] - center, full_matrices=False)
                projected = (xy - center) @ basis[0]
                orthogonal = (xy[good] - center) @ basis[1]
                if np.std(orthogonal) > 0.15 * np.std(projected[good]):
                    raise ValueError(
                        "Track geometry needs a supplied linearized coordinate"
                    )
                behavior = behavior.assign(track_pca=projected)
                dimensions = ("track_pca",)
    pos = behavior[list(dimensions)].to_numpy()
    spikes, cell_metrics = load_spikes(str(basepath), brainRegion="CA1")
    if spikes is None or cell_metrics is None:
        raise ValueError(f"No CA1 units in {basepath.name}")
    units = [np.asarray(unit, dtype=float) for unit in spikes.data]
    units = [unit[(unit >= start) & (unit < stop)] for unit in units]
    selected = [unit for unit in units if len(unit)]
    if not selected:
        raise ValueError(f"No CA1 units fired during the task in {basepath}")
    pyramidal = cell_metrics.putativeCellType.str.contains("pyr", case=False, na=False)
    anchor_spike_times = [
        unit for unit, is_pyr in zip(units, pyramidal) if is_pyr and len(unit)
    ]
    if not anchor_spike_times:
        raise ValueError(
            f"No active CA1 pyramidal units to set the theta reference in {basepath}"
        )
    theta = load_theta_cycles(str(basepath))
    theta = theta[(theta.start >= start) & (theta.stop <= stop)]
    if theta.empty:
        raise ValueError(
            f"No saved theta cycles for task {epoch['name']!r} in {basepath}"
        )
    saved_channels = theta.theta_channel.unique()
    if len(saved_channels) != 1:
        raise ValueError(f"Expected one saved theta channel in {basepath}")
    theta_channel = get_theta_channel(
        str(basepath), tag="CA1so", preferred=int(saved_channels[0]) - 1
    )
    if theta_channel is None:
        raise ValueError(
            f"Saved theta cycles must come from a good CA1so channel in {basepath}"
        )
    metadata = {
        "session": basepath.name,
        "epoch": str(epoch["name"]),
        "epoch_start_s": start,
        "epoch_stop_s": stop,
        "coordinate_columns": dimensions,
        "ca1_units": len(units),
        "active_ca1_units": len(selected),
        "theta_channel": str(theta.theta_channel.iloc[0]),
    }
    return ThetaTask(
        basepath,
        t,
        pos,
        selected,
        theta[["start", "stop"]].to_numpy(),
        anchor_spike_times,
        theta_channel,
        metadata,
    )


def extract(
    basepath: Path,
    environment: str,
    occurrence: int,
    out: Path,
    linear_coordinate: str | None = None,
) -> None:
    """Export task-relative inputs for the archived benchmark command."""
    task = load_task_inputs(
        basepath,
        environment,
        occurrence=occurrence,
        linear_coordinate=linear_coordinate,
    )
    start = task.metadata["epoch_start_s"]
    np.savez_compressed(
        out,
        time=task.time - start,
        position=task.position,
        spike_times=np.concatenate(task.spikes) - start,
        unit_sizes=[len(unit) for unit in task.spikes],
        cycles=task.cycles - start,
        metadata=json.dumps(task.metadata),
    )
    print(json.dumps(task.metadata), flush=True)


def median(series: pd.Series) -> float:
    """Convert a pandas median to a JSON scalar."""
    return float(series.median())


def same_support_scores(nonoverlap: pd.DataFrame, overlap: pd.DataFrame) -> pd.Series:
    """Recompute overlapping scores on the support used by the 20 ms step."""
    last_stop = nonoverlap.groupby("cycle_id").stop.max()
    common = overlap[overlap.stop <= overlap.cycle_id.map(last_stop) + 1e-9]
    common = common.dropna(subset=["posterior_spread_cm"])
    axes = [name for name in ("position_x_cm", "position_y_cm") if name in common]
    ids = common.cycle_id
    time = common.time - common.groupby("cycle_id").time.transform("mean")
    centered = common[axes] - common.groupby("cycle_id")[axes].transform("mean")
    covariance = centered.mul(time, axis=0).groupby(ids).sum()
    var_time = time.pow(2).groupby(ids).sum()
    var_position = (
        (centered.pow(2).sum(axis=1) + common.posterior_spread_cm.pow(2))
        .groupby(ids)
        .sum()
    )
    score = covariance.pow(2).sum(axis=1) / (var_time * var_position)
    return score.where(ids.value_counts() >= 3)


def summary(table: pd.DataFrame, n_eligible: int) -> dict:
    """Summarize the same cycle population for both reference points."""
    centers = table.dropna(
        subset=["center_error_cm", "tracked_late_ahead_cm", "decoded_late_ahead_cm"]
    )
    tested = table.order_p_value.dropna()
    return {
        "eligible": n_eligible,
        "scorable": len(table),
        "tested": len(tested),
        "p_le_0_05": int((tested <= 0.05).sum()),
        "median_r2": median(table.sequence_r2),
        "median_displacement_cm": median(table.displacement_cm),
        "median_tracked_displacement_cm": median(table.tracked_displacement_cm),
        "median_spike_window_coverage": median(table.coverage),
        "paired_centers_and_endpoints": len(centers),
        "median_center_error_cm": median(centers.center_error_cm),
        "median_center_ahead_bias_cm": median(centers.center_ahead_bias_cm),
        "median_tracked_early_ahead_cm": median(centers.tracked_early_ahead_cm),
        "median_decoded_early_ahead_cm": median(centers.decoded_early_ahead_cm),
        "median_tracked_late_ahead_cm": median(centers.tracked_late_ahead_cm),
        "median_decoded_late_ahead_cm": median(centers.decoded_late_ahead_cm),
        "endpoint_sign_changes": int(
            (
                (centers.tracked_late_ahead_cm > 0)
                != (centers.decoded_late_ahead_cm > 0)
            ).sum()
        ),
    }


def make_summary_plot(paired: pd.DataFrame, out: Path, label: str) -> None:
    """Plot paired strength, endpoint estimates, and center errors."""
    fig, axes = plt.subplots(1, 3, figsize=(10.8, 3.4), layout="constrained")
    a, b, c = axes
    a.scatter(
        paired.sequence_r2_20, paired.sequence_r2_5, s=8, alpha=0.18, edgecolor="none"
    )
    lim = max(paired.sequence_r2_20.max(), paired.sequence_r2_5.max()) * 1.03
    a.plot([0, lim], [0, lim], color="0.4", ls="--", lw=0.8)
    a.set(
        xlabel="20 ms step · sequence R²",
        ylabel="5 ms step · sequence R²",
        xlim=(0, lim),
        ylim=(0, lim),
    )
    x = paired.tracked_late_ahead_cm_20
    y = paired.decoded_late_ahead_cm_20
    limits = [min(x.min(), y.min()), max(x.max(), y.max())]
    b.scatter(x, y, s=8, alpha=0.18, edgecolor="none", color="#bf5a24")
    b.plot(limits, limits, color="0.4", ls="--", lw=0.8)
    b.axhline(0, color="0.75", lw=0.7)
    b.axvline(0, color="0.75", lw=0.7)
    b.set(
        xlabel="Late reach from tracking (cm)",
        ylabel="Late reach from decoded center (cm)",
    )
    errors = np.sort(paired.center_error_cm_20.dropna())
    c.step(errors, np.arange(1, len(errors) + 1) / len(errors), color="#74529a")
    c.axvline(np.median(errors), color="#74529a", ls=":", lw=1)
    c.set(xlabel="Distance between centers (cm)", ylabel="Fraction of paired cycles")
    fig.suptitle(label, x=0.01, ha="left", fontweight="bold")
    fig.savefig(out, dpi=165)
    plt.close(fig)


def make_example_plot(
    results: dict[int, ThetaSequenceResult],
    ids: list[int],
    out: Path,
    label: str,
    t: np.ndarray,
    xy: np.ndarray,
) -> None:
    """Show both window steps and both origins on matched example cycles."""
    fig, axes = plt.subplots(
        len(ids),
        2,
        figsize=(9, 2.9 * len(ids)),
        squeeze=False,
        layout="constrained",
    )
    cmap = plt.get_cmap("viridis")
    for j, cycle_id in enumerate(ids):
        post_max = max(np.nanmax(r.posteriors[cycle_id]) for r in results.values())
        for k, (step, result) in enumerate(results.items()):
            ax = axes[j, k]
            row = result.cycles.iloc[cycle_id]
            frames = result.bins[result.bins.cycle_id == cycle_id]
            post = result.posteriors[cycle_id]
            fraction = frames.cycle_fraction.to_numpy()
            track = t >= row.start
            track &= t <= row.stop
            if xy.ndim == 1:
                xs = result.spatial_axes[0]
                tx = (frames.time.to_numpy() - row.start) * 1000
                ax.pcolormesh(
                    tx,
                    xs,
                    post.T,
                    shading="nearest",
                    vmin=0,
                    vmax=post_max,
                    cmap="Greys",
                )
                ax.plot(
                    (t[track] - row.start) * 1000,
                    xy[track],
                    color="#e55628",
                    label="Tracked path",
                )
                ax.axhline(row.tracked_x_cm, color="#e55628", ls="--", lw=0.8)
                ax.axhline(
                    row.decoded_x_cm,
                    color="#0c9095",
                    ls="--",
                    lw=1.1,
                    label="Decoded center",
                )
                offsets = np.nansum(post, axis=0)
                support = xs[offsets > 0.01 * offsets.max()]
                if support.size:
                    low = min(support.min(), row.tracked_x_cm, row.decoded_x_cm)
                    high = max(support.max(), row.tracked_x_cm, row.decoded_x_cm)
                    ax.set_ylim(low - 5, high + 5)
                ax.set(
                    xlabel="Time from cycle start (ms)",
                    ylabel="Track position (cm)",
                    xlim=(0, row.duration * 1000),
                )
            else:
                xs, ys = result.spatial_axes
                for i in range(len(frames)):
                    if not np.isfinite(post[i]).any():
                        continue
                    mask = post[i] >= max(0.02 * post_max, 0.15 * np.nanmax(post[i]))
                    px, py = np.where(mask)
                    ax.scatter(
                        xs[px],
                        ys[py],
                        s=4 + 37 * post[i][mask] / post_max,
                        color=cmap(fraction[i]),
                        alpha=0.25,
                        edgecolors="none",
                    )
                ax.plot(
                    frames.position_x_cm,
                    frames.position_y_cm,
                    color="0.35",
                    lw=0.7,
                    label="Posterior mean",
                )
                ax.scatter(
                    frames.position_x_cm,
                    frames.position_y_cm,
                    c=fraction,
                    cmap=cmap,
                    vmin=0,
                    vmax=1,
                    s=12,
                    zorder=3,
                )
                ax.plot(
                    xy[track, 0],
                    xy[track, 1],
                    color="#e55628",
                    lw=2,
                    label="Tracked path",
                )
                ax.scatter(
                    row.tracked_x_cm,
                    row.tracked_y_cm,
                    marker="x",
                    color="#e55628",
                    zorder=4,
                )
                ax.scatter(
                    row.decoded_x_cm,
                    row.decoded_y_cm,
                    marker="+",
                    color="#0c9095",
                    s=60,
                    zorder=4,
                    label="Decoded center",
                )
                ax.set(xlabel="Arena x (cm)", ylabel="Arena y (cm)", aspect="equal")
            ax.set_title(
                f"Cycle {cycle_id} · {step} ms step\n"
                f"R² {row.sequence_r2:.2f} · p {row.order_p_value:.3f}",
                fontsize=10,
            )
            if j == 0 and k == 0:
                ax.legend(loc="best", fontsize=8, frameon=False)
        if xy.ndim > 1:
            limits_x = [ax.get_xlim() for ax in axes[j]]
            for ax in axes[j]:
                ax.set_xlim(min(v[0] for v in limits_x), max(v[1] for v in limits_x))
        limits_y = [ax.get_ylim() for ax in axes[j]]
        for ax in axes[j]:
            ax.set_ylim(min(v[0] for v in limits_y), max(v[1] for v in limits_y))
    fig.suptitle(label, x=0.01, ha="left", fontweight="bold")
    if xy.ndim > 1:
        view = plt.cm.ScalarMappable(cmap=cmap)
        bar = fig.colorbar(
            view, ax=axes, location="right", fraction=0.035, pad=0.025, shrink=0.78
        )
        bar.set_label("Fraction of theta cycle")
    fig.savefig(out, dpi=165)
    plt.close(fig)


def benchmark(cache: Path, out: Path, n_tests: int, n_shuffles: int) -> None:
    """Run a paired comparison and retain example posteriors for inspection."""
    with np.load(cache) as data:
        t, xy, cycles = data["time"], data["position"], data["cycles"]
        spikes = np.split(data["spike_times"], np.cumsum(data["unit_sizes"])[:-1])
        metadata = json.loads(str(data["metadata"]))
    if xy.shape[1] == 1:
        xy = xy[:, 0]
    config = ThetaSequenceConfig(n_shuffles=n_shuffles, seed=29)
    rng = np.random.default_rng(67)

    def run(step: int, tests: list[int], examples: list[int]) -> ThetaSequenceResult:
        return analyze_theta_sequences(
            t,
            xy,
            spikes,
            cycles=cycles,
            config=replace(config, bin_step_s=step / 1000),
            phase_reference="Saved CellExplorer theta boundaries",
            posterior_cycles=examples,
            shuffle_cycles=tests,
        )

    a = run(20, [], [])
    b = run(5, [], [])
    eligible = a.cycles.eligible.sum()
    paired = a.cycles[a.cycles.scorable].merge(
        b.cycles[b.cycles.scorable],
        on="cycle_id",
        suffixes=("_20", "_5"),
    )
    ids = paired.cycle_id.to_numpy()
    tests = sorted(rng.choice(ids, size=min(n_tests, len(ids)), replace=False).tolist())
    print(
        f"{metadata['session']}: {len(ids)} paired / {eligible} eligible; testing {len(tests)} cycles",
        flush=True,
    )
    a = run(20, tests, [])
    b = run(5, tests, [])
    paired = a.cycles[a.cycles.scorable].merge(
        b.cycles[b.cycles.scorable],
        on="cycle_id",
        suffixes=("_20", "_5"),
    )
    tested = paired.dropna(subset=["order_p_value_20", "order_p_value_5"])
    p20, p5 = tested.order_p_value_20 <= 0.05, tested.order_p_value_5 <= 0.05
    candidates = tested.dropna(
        subset=["center_error_cm_20", "center_error_cm_5"]
    ).copy()
    candidates["score_change"] = candidates.sequence_r2_5 - candidates.sequence_r2_20
    candidates["shared_strength"] = candidates[["sequence_r2_20", "sequence_r2_5"]].min(
        axis=1
    )
    examples = []
    only_5 = candidates[
        (candidates.order_p_value_20 > 0.05) & (candidates.order_p_value_5 <= 0.05)
    ]
    only_20 = candidates[
        (candidates.order_p_value_20 <= 0.05) & (candidates.order_p_value_5 > 0.05)
    ]
    for rank in (
        candidates.nlargest(1, "shared_strength"),
        (only_5 if len(only_5) else candidates).nlargest(1, "score_change"),
        (only_20 if len(only_20) else candidates).nsmallest(1, "score_change"),
    ):
        examples.extend(i for i in rank.cycle_id if i not in examples)
    population = (
        f"{metadata['active_ca1_units']} active CA1 units"
        if "active_ca1_units" in metadata
        else f"{metadata['units_with_50_task_spikes']} CA1 pyramidal units"
    )
    label = f"{metadata['session']}  |  {population}"
    out.mkdir(parents=True, exist_ok=True)
    a.cycles.to_csv(out / "20ms_step_cycles.csv", index=False)
    b.cycles.to_csv(out / "5ms_step_cycles.csv", index=False)
    both = set(paired.cycle_id)
    same_support = same_support_scores(a.bins, b.bins)
    support_change = same_support - paired.set_index("cycle_id").sequence_r2_20
    report = {
        **metadata,
        "input_cycles": len(cycles),
        "shuffle_replicates": n_shuffles,
        "examples": examples,
        "common_scorable": len(paired),
        "all_scorable_20ms": int(a.cycles.scorable.sum()),
        "all_scorable_5ms": int(b.cycles.scorable.sum()),
        "20ms_step": summary(a.cycles[a.cycles.cycle_id.isin(both)], int(eligible)),
        "5ms_step": summary(b.cycles[b.cycles.cycle_id.isin(both)], int(eligible)),
        "median_paired_r2_change": median(paired.sequence_r2_5 - paired.sequence_r2_20),
        "median_paired_r2_change_on_same_support": median(support_change),
        "significant_both": int((p20 & p5).sum()),
        "significant_20ms_only": int((p20 & ~p5).sum()),
        "significant_5ms_only": int((p5 & ~p20).sum()),
    }
    (out / "summary.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)
    make_summary_plot(paired, out / "paired_comparison.png", label)
    if examples:
        windows = {step: run(step, examples, examples) for step in (20, 5)}
        make_example_plot(windows, examples, out / "example_cycles.png", label, t, xy)


def average_cycle_posterior(
    cache: Path,
    cycle_csv: Path,
    edges: np.ndarray,
    *,
    compare_significance: bool = False,
) -> list[tuple[str, np.ndarray, np.ndarray | None, np.ndarray]]:
    """Align and average six-bin posteriors from all eligible running cycles."""
    with np.load(cache) as data:
        t, xy, cycles = data["time"], data["position"], data["cycles"]
        spikes = np.split(data["spike_times"], np.cumsum(data["unit_sizes"])[:-1])
        metadata = json.loads(str(data["metadata"]))
    selection = pd.read_csv(
        cycle_csv,
        usecols=["cycle_id", "eligible", "order_p_value", "ahead_change_cm"],
    ).set_index("cycle_id")
    if compare_significance:
        ids = selection.index[selection.order_p_value.notna()].to_list()
        significant = selection[selection.order_p_value <= 0.05]
        passed = set(significant.index)
        n_ahead = int((significant.ahead_change_cm > 0).sum())
        print(
            f"{metadata['session']}: {n_ahead}/{len(passed)} passed cycles have positive ahead change",
            flush=True,
        )
        labels = ("All tested cycles", "Nominal p ≤ 0.05")
    else:
        ids = selection.index[selection.eligible].to_list()
        passed = set()
        labels = (metadata["session"],)
    result = analyze_theta_sequences(
        t,
        xy,
        spikes,
        cycles=cycles,
        posterior_cycles=ids,
        config=ThetaSequenceConfig(bins_per_cycle=6),
    )
    cycle_table = result.cycles.set_index("cycle_id")
    times = result.bins.groupby("cycle_id").time.agg(list)
    spatial_axes = result.spatial_axes
    coordinates = np.stack(np.meshgrid(*spatial_axes, indexing="ij"), axis=-1)
    coordinates = coordinates.reshape(-1, xy.shape[1])
    n_groups = len(labels)
    ahead = np.zeros((n_groups, 6, len(edges) - 1))
    arena = np.zeros((*ahead.shape, len(edges) - 1)) if xy.shape[1] == 2 else None
    counts = np.zeros((n_groups, 6), dtype=int)
    used_cycles = np.zeros(n_groups, dtype=int)
    changes: list[list[float]] = [[] for _ in labels]
    names = ["direction_x", "direction_y"][: xy.shape[1]]
    for cycle_id, posterior in result.posteriors.items():
        direction = cycle_table.loc[cycle_id, names].to_numpy(dtype=float)
        if not np.isfinite(direction).all():
            continue
        centers = np.column_stack(
            [np.interp(times[cycle_id], t, axis) for axis in xy.T]
        )
        rows = posterior.reshape(6, -1)
        valid = np.isfinite(rows[:, 0]) & np.isfinite(centers).all(axis=1)
        groups = [0, 1] if cycle_id in passed else [0]
        used_cycles[groups] += int(valid.any())
        means = np.full(6, np.nan)
        for phase in np.flatnonzero(valid):
            displacement = coordinates - centers[phase]
            along = displacement @ direction
            weights = rows[phase]
            ahead[groups, phase] += np.histogram(along, bins=edges, weights=weights)[0]
            means[phase] = weights @ along
            if arena is not None:
                left = displacement @ np.array([-direction[1], direction[0]])
                arena[groups, phase] += np.histogram2d(
                    along, left, bins=(edges, edges), weights=weights
                )[0]
            counts[groups, phase] += 1
        if valid[0] and valid[-1]:
            for group in groups:
                changes[group].append(float(means[-1] - means[0]))
    averaged = []
    normalizer = np.where(counts > 0, counts, np.nan)
    ahead /= normalizer[..., None]
    if arena is not None:
        arena /= normalizer[..., None, None]
    for group, name in enumerate(labels):
        label = f"{name} · {used_cycles[group]:,} contributing cycles"
        change = np.mean(changes[group]) if changes[group] else np.nan
        print(
            f"{metadata['session']}: {name.replace('≤', '<=')}, "
            f"{used_cycles[group]:,} contributing cycles; per bin {counts[group].tolist()}; "
            f"mean bin 1 to 6 change {change:.2f} cm ({len(changes[group])} cycles with both bins)",
            flush=True,
        )
        averaged.append(
            (
                label,
                ahead[group],
                None if arena is None else arena[group],
                counts[group],
            )
        )
    return averaged


def plot_cycle_averages(root: Path, *, compare_significance: bool = False) -> None:
    """Write traditional ahead–behind and full 2D six-bin averages."""
    cache_dir = root / "data" / "theta_sequence_benchmark"
    output = root / "results" / "theta_sequence_benchmark"
    edges = np.arange(-66, 67, 4)
    results = [
        average_cycle_posterior(
            cache_dir / f"{name}_inputs.npz",
            output / name / "20ms_step_cycles.csv",
            edges,
            compare_significance=compare_significance,
        )
        for name in ("linear", "cheeseboard")
    ]
    names = ("Linear track", "Cheeseboard")
    if compare_significance:
        panels = [
            (name, result) for name, groups in zip(names, results) for result in groups
        ]
        n_rows, height = 2, 7.6
        prefix = "six_bin_significance"
    else:
        panels = [(name, groups[0]) for name, groups in zip(names, results)]
        n_rows, height = 1, 4.5
        prefix = "six_bin_theta"
    phase_edges = np.arange(0.5, 7)
    vmax = max(np.nanmax(result[1]) for _, result in panels)
    fig, axes = plt.subplots(
        n_rows, 2, figsize=(10.6, height), layout="constrained", sharey=True
    )
    for ax, (title, (label, scaled, _, counts)) in zip(axes.ravel(), panels):
        image = ax.pcolormesh(
            phase_edges,
            edges,
            scaled.T,
            cmap="magma",
            shading="flat",
            vmin=0,
            vmax=vmax,
        )
        ax.axhline(0, color="white", lw=0.9, ls="--", alpha=0.8)
        ax.set_xticks(np.arange(1, 7), [f"{i}\n{n:,}" for i, n in enumerate(counts, 1)])
        ax.set(xlabel="Theta bin / contributing cycles", title=f"{title}\n{label}")
    for ax in axes.reshape(-1, 2)[:, 0]:
        ax.set_ylabel("Distance along travel (cm)")
    colorbar = fig.colorbar(image, ax=axes, pad=0.03, shrink=0.86)
    colorbar.set_label("Mean posterior mass per 4 cm bin")
    title = (
        "Six-bin averages by shuffle-test result"
        if compare_significance
        else "Mean theta cycle aligned to tracked position"
    )
    fig.suptitle(title, fontweight="bold")
    fig.savefig(output / f"{prefix}_average.png", dpi=165)
    plt.close(fig)

    label, _, arena, counts = results[1][-1]
    if arena is None:
        raise ValueError("The cheeseboard cache must contain 2D trajectories")
    fig, axes = plt.subplots(
        2, 3, figsize=(9.4, 6.3), layout="constrained", sharex=True, sharey=True
    )
    vmax = np.nanmax(arena)
    for phase, ax in enumerate(axes.ravel()):
        image = ax.pcolormesh(
            edges,
            edges,
            arena[phase].T,
            shading="flat",
            cmap="magma",
            vmin=0,
            vmax=vmax,
        )
        ax.axhline(0, color="white", lw=0.55, ls="--", alpha=0.4)
        ax.axvline(0, color="white", lw=0.55, ls="--", alpha=0.4)
        ax.scatter(0, 0, marker="+", color="#8ce6f0", s=35, linewidth=1.1)
        ax.set(
            xlim=(-44, 44),
            ylim=(-44, 44),
            aspect="equal",
            title=f"Bin {phase + 1} · {counts[phase]:,} cycles",
        )
    for ax in axes[:, 0]:
        ax.set_ylabel("Left / right (cm)")
    for ax in axes[-1]:
        ax.set_xlabel("Behind / ahead (cm)")
    colorbar = fig.colorbar(image, ax=axes, pad=0.025, shrink=0.8)
    colorbar.set_label("Mean posterior mass per 4 × 4 cm bin")
    fig.suptitle(f"Cheeseboard · full 2D theta cycle\n{label}", fontweight="bold")
    filename = (
        "six_bin_significant_cheeseboard_2d.png"
        if compare_significance
        else "six_bin_cheeseboard_2d.png"
    )
    fig.savefig(output / filename, dpi=165)
    plt.close(fig)


def main() -> None:
    """Run extraction or the paired benchmark."""
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    read = sub.add_parser("extract")
    read.add_argument("basepath", type=Path)
    read.add_argument("environment", choices=["linear", "cheeseboard"])
    read.add_argument("out", type=Path)
    read.add_argument("--occurrence", type=int, default=0)
    read.add_argument("--linear-coordinate")
    run = sub.add_parser("run")
    run.add_argument("cache", type=Path)
    run.add_argument("out", type=Path)
    run.add_argument("--test-cycles", type=int, default=256)
    run.add_argument("--shuffles", type=int, default=199)
    average = sub.add_parser("average")
    average.add_argument("--root", type=Path, default=Path.cwd())
    average.add_argument("--compare-significance", action="store_true")
    args = parser.parse_args()
    if args.command == "extract":
        args.out.parent.mkdir(parents=True, exist_ok=True)
        extract(
            args.basepath,
            args.environment,
            args.occurrence,
            args.out,
            args.linear_coordinate,
        )
    elif args.command == "run":
        with threadpool_limits(limits=1, user_api="blas"):
            benchmark(args.cache, args.out, args.test_cycles, args.shuffles)
    else:
        with threadpool_limits(limits=1, user_api="blas"):
            plot_cycle_averages(
                args.root, compare_significance=args.compare_significance
            )


if __name__ == "__main__":
    main()
