"""Create continuous and theta-triggered linear-track benchmark figures."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.signal import butter, sosfiltfilt
from threadpoolctl import threadpool_limits

from neuro_py.ensemble import (
    ThetaSequenceConfig,
    ThetaSequenceDecoder,
    analyze_theta_sequences,
)
from neuro_py.io.loading import load_extracellular_metadata, loadLFP
from tools.benchmark_theta_sequences import ThetaTask, load_task_inputs


def choose_example(
    bouts: np.ndarray,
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


def lfp_excerpt(
    basepath: Path,
    start: float,
    stop: float,
    channel: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Read and filter only the requested time slice of the interleaved LFP."""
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


def plot_reference(
    task: ThetaTask,
    scores: pd.DataFrame,
    out: Path,
    *,
    export_pdf: bool = False,
) -> None:
    """Plot an absolute-position example and a spike-phase-triggered average."""
    t, xy, unit_spikes = task.time, task.position, task.spikes
    cycles, metadata = task.cycles, task.metadata
    config = ThetaSequenceConfig(bin_step_s=0.005)
    width, step = config.bin_width_s, config.bin_step_s
    x = xy[:, 0]
    decoder = ThetaSequenceDecoder(t, xy, unit_spikes, config=config)
    bouts = decoder.running_intervals
    start, stop = choose_example(bouts, scores)

    midpoint = (start + stop) / 2
    example = decoder.decode_continuous(start, stop, reference_s=midpoint)
    if not example.supported.any():
        raise ValueError("The example has no supported position map")
    example_time, example_posterior = example.times, example.posterior
    spatial = decoder.spatial_axes[0]
    place_peaks = decoder.place_field_peaks(midpoint)[:, 0]
    boundaries = np.unique(cycles.ravel())
    boundaries = boundaries[(boundaries >= start) & (boundaries <= stop)] - start
    source_offset = metadata["epoch_start_s"]
    lfp_t, raw, filtered = lfp_excerpt(
        task.basepath,
        start + source_offset,
        stop + source_offset,
        int(metadata["theta_channel"]) - 1,
    )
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
        cycles[candidates.cycle_id.to_numpy(dtype=int)]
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
        spike_rate += spikes / (width * len(unit_spikes))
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
        f"Example {start:.3f}–{stop:.3f} s from task onset, "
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
    ax[0, 1].set_ylabel("Spikes/s per unit")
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
    fig.suptitle(
        f"{metadata['session']} · 20 ms windows stepped by 5 ms", fontweight="bold"
    )
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=165)
    if export_pdf:
        fig.savefig(out.with_suffix(".pdf"), dpi=300)
    plt.close(fig)


def main() -> None:
    """Render the linear-track comparison plot from a recording folder."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("basepath", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--epoch")
    args = parser.parse_args()
    task = load_task_inputs(args.basepath, "linear", epoch_name=args.epoch)
    out = args.out or Path(
        "results", "theta_sequences", args.basepath.name, "reference_style.png"
    )
    with threadpool_limits(limits=1, user_api="blas"):
        result = analyze_theta_sequences(
            task.time,
            task.position,
            task.spikes,
            cycles=task.cycles,
            config=ThetaSequenceConfig(bin_step_s=0.005),
        )
        plot_reference(task, result.cycles, out, export_pdf=True)


if __name__ == "__main__":
    main()
