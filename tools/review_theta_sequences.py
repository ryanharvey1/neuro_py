"""Generate blinded, paired review plots from real theta cycles in a task cache."""

import argparse
import json
from dataclasses import replace
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from neuro_py.ensemble import (
    ThetaSequenceConfig,
    ThetaSequenceDecoder,
    analyze_theta_sequences,
)


def choose_cycles(
    a: pd.DataFrame, b: pd.DataFrame, rng: np.random.Generator
) -> pd.DataFrame:
    """Sample four score strata without using automated classifications as labels."""
    paired = a.loc[a.scorable, ["cycle_id", "start", "stop", "sequence_r2"]].merge(
        b.loc[b.scorable, ["cycle_id", "sequence_r2"]],
        on="cycle_id",
        suffixes=("_20", "_5"),
    )
    q20 = paired.sequence_r2_20.rank(pct=True)
    q5 = paired.sequence_r2_5.rank(pct=True)
    strata = {
        "high on both": (q20 >= 0.8) & (q5 >= 0.8),
        "20 ms step higher": (q20 >= 0.65) & (q20 - q5 >= 0.25),
        "5 ms step higher": (q5 >= 0.65) & (q5 - q20 >= 0.25),
        "low on both": (q20 <= 0.4) & (q5 <= 0.4),
    }
    chosen = []
    for label, mask in strata.items():
        ids = np.flatnonzero(mask)
        if not len(ids):
            raise ValueError(f"Empty review stratum: {label}")
        chosen.append({**paired.iloc[rng.choice(ids)].to_dict(), "stratum": label})
    return (
        pd.DataFrame(chosen).iloc[rng.permutation(len(chosen))].reset_index(drop=True)
    )


def review_sheet(cache: Path, output: Path, name: str | None, seed: int) -> None:
    """Render A/B comparisons and write the key as a separate CSV."""
    with np.load(cache) as data:
        t, xy, cycles = data["time"], data["position"], data["cycles"]
        spikes = np.split(data["spike_times"], np.cumsum(data["unit_sizes"])[:-1])
        metadata = json.loads(str(data["metadata"]))
    name = name or metadata["session"]
    config = ThetaSequenceConfig()
    scores = [
        analyze_theta_sequences(
            t, xy, spikes, cycles=cycles, config=replace(config, bin_step_s=step)
        ).cycles
        for step in (0.020, 0.005)
    ]
    rng = np.random.default_rng(seed)
    selected = choose_cycles(*scores, rng=rng)
    decoder = ThetaSequenceDecoder(t, xy, spikes, config=config)
    grid = np.stack(np.meshgrid(*decoder.spatial_axes, indexing="ij"), axis=-1)
    grid = grid.reshape(-1, xy.shape[1])
    cmap = plt.get_cmap("viridis")
    fig, axes = plt.subplots(
        len(selected), 2, figsize=(9.6, 10.8), layout="constrained"
    )
    for index, row in enumerate(selected.itertuples()):
        start, stop = row.start, row.stop
        tracked = (t >= start) & (t <= stop)
        order = rng.permutation([20, 5])
        selected.loc[index, ["panel_A_step_ms", "panel_B_step_ms"]] = order
        decoded = [
            decoder.decode_continuous(
                start, stop, step_s=step / 1000, reference_s=(start + stop) / 2
            )
            for step in order
        ]
        v_max = max(np.nanmax(d.posterior) for d in decoded)
        significant_mass = np.logical_or.reduce(
            [
                np.nan_to_num(d.posterior.reshape(len(d.times), -1)).max(axis=0)
                >= v_max * 0.08
                for d in decoded
            ]
        )
        tocrop = np.concatenate((grid[significant_mass], xy[tracked]))
        lower, upper = tocrop.min(axis=0) - 4, tocrop.max(axis=0) + 4
        for ax, panel, result in zip(axes[index], ("A", "B"), decoded):
            phase = (result.times - start) / (stop - start)
            posterior = result.posterior.reshape(len(phase), -1)
            if xy.shape[1] == 1:
                ax.pcolormesh(
                    phase,
                    grid[:, 0],
                    posterior.T,
                    vmin=0,
                    vmax=v_max,
                    cmap="magma",
                    shading="nearest",
                )
                ax.plot(
                    (t[tracked] - start) / (stop - start),
                    xy[tracked, 0],
                    color="#43e3fc",
                    lw=1.4,
                )
                ax.set(
                    xlim=(0, 1),
                    ylim=(lower[0], upper[0]),
                    xlabel="Fraction of theta cycle",
                    ylabel="Track position (cm)",
                )
            else:
                for fraction, p in zip(phase, posterior):
                    if np.isfinite(p[0]):
                        shown = p >= max(0.20 * p.max(), 0.045 * v_max)
                        ax.scatter(
                            *grid[shown].T,
                            s=5 + 36 * p[shown] / v_max,
                            color=cmap(fraction),
                            alpha=0.26,
                            linewidths=0,
                        )
                mean_path = posterior @ grid
                ax.plot(*mean_path.T, lw=0.7, color="0.3")
                ax.scatter(
                    *mean_path.T, c=phase, vmin=0, vmax=1, cmap=cmap, s=16, linewidths=0
                )
                ax.plot(*xy[tracked].T, lw=2, color="#a9214c")
                ax.set(
                    xlim=(lower[0], upper[0]),
                    ylim=(lower[1], upper[1]),
                    aspect="equal",
                    xlabel="Arena x (cm)",
                    ylabel="Arena y (cm)",
                )
            ax.set_title(
                f"Case {index + 1}  |  {panel}", fontsize=11, fontweight="bold"
            )
    if xy.shape[1] == 2:
        scale = plt.cm.ScalarMappable(cmap=cmap)
        fig.colorbar(scale, ax=axes, shrink=0.55, label="Fraction of theta cycle")
    fig.suptitle(f"{name}  |  Visual theta sweep review", fontweight="bold")
    output.mkdir(parents=True, exist_ok=True)
    fig.savefig(output / "review.png", dpi=155)
    plt.close(fig)
    selected.insert(0, "case", np.arange(1, len(selected) + 1))
    selected.to_csv(output / "reveal.csv", index=False)
    print(
        f"{name}: rendered {len(selected)} cases from {len(spikes)} CA1 units",
        flush=True,
    )


def main() -> None:
    """Generate a review sheet without displaying any automated scores."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--name")
    parser.add_argument("--seed", type=int, default=93)
    args = parser.parse_args()
    with threadpool_limits(limits=1, user_api="blas"):
        review_sheet(args.cache, args.output, args.name, args.seed)


if __name__ == "__main__":
    main()
