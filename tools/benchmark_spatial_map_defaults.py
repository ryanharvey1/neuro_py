"""Compare SpatialMap defaults with three contiguous held-out time blocks.

Run from an installed checkout with
`python tools/benchmark_spatial_map_defaults.py`. Optionally supply an NPZ
containing t (seconds), p (dimensions by samples), fs (Hz), and sorted
spike times in seconds under u0, u1, ... . Use a single behavioral epoch.
"""

import argparse
from pathlib import Path

import nelpy as nel
import numpy as np
from numpy.typing import NDArray

from neuro_py.tuning.maps import SpatialMap


def _example() -> tuple[
    NDArray[np.float64], NDArray[np.float64], float, list[NDArray[np.float64]]
]:
    """Generate a repeatable 2D walk with four Gaussian place fields."""
    rng = np.random.default_rng(219)
    fs = 40.0
    t = np.arange(240 * int(fs)) / fs
    heading = np.cumsum(rng.normal(0, 0.2, len(t)))
    walk = np.cumsum([np.cos(heading), np.sin(heading)], axis=1)
    p = 96 - np.abs(walk % 192 - 96)
    spikes = []
    for x, y in [(20, 30), (70, 30), (20, 65), (70, 65)]:
        rate = 0.2 + 18 * np.exp(-((p[0] - x) ** 2 + (p[1] - y) ** 2) / (2 * 9**2))
        spikes.append(np.repeat(t, rng.poisson(rate / fs)))
    return t, p, fs, spikes


def _compare(path: Path | None) -> None:
    if path is None:
        t, p, fs, spikes = _example()
    else:
        with np.load(path) as data:
            t, p, fs = data["t"], data["p"], float(data["fs"])
            spikes = [data[f"u{i}"] for i in range(len(data.files)) if f"u{i}" in data]

    bounds = np.column_stack(
        (np.floor(np.nanmin(p, axis=1)), np.ceil(np.nanmax(p, axis=1)))
    )
    st = nel.SpikeTrainArray(spikes, fs=20000)
    blocks = np.array_split(np.arange(len(t)), 3)
    gain = 0.0
    total = 0.0
    for held in blocks:
        train = np.setdiff1d(np.arange(len(t)), held)
        train_pos = nel.AnalogSignalArray(p[:, train], timestamps=t[train], fs=fs)
        test_pos = nel.AnalogSignalArray(p[:, held], timestamps=t[held], fs=fs)
        # SpatialMap restricts events to position support and running epochs.
        old = SpatialMap(
            train_pos,
            st,
            dim_minmax=bounds.tolist(),
            tuning_curve_sigma=3,
            min_duration=0.05,
            smooth_before_division=False,
        )
        new = SpatialMap(train_pos, st, dim_minmax=bounds.tolist())
        test = SpatialMap(
            test_pos,
            st,
            dim_minmax=bounds.tolist(),
            tuning_curve_sigma=0,
            min_duration=0,
            interpolate_dwell=True,
        )
        counts = test.ratemap * test.occupancy
        # Common scoring floor only. Neither fitted map is modified.
        a = np.maximum(old.ratemap, 0.01)
        b = np.maximum(new.ratemap, 0.01)
        gain += float(
            np.sum(counts * np.log2(b / a) - (b - a) * test.occupancy / np.log(2))
        )
        total += float(counts.sum())
    if not total:
        raise ValueError("No held-out running spikes")
    print(
        f"New minus previous held-out log likelihood = {gain / total:+.4f} bits/spike"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("epoch", type=Path, nargs="?")
    _compare(parser.parse_args().epoch)
