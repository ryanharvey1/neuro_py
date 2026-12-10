"""Benchmark averaged Gaussian PETH on seeded spike trains.

Run from an installed checkout with:

    NUMBA_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 python tools/benchmark_gaussian_peth.py

Both methods report the rate at the same 20 ms lags over the same event
window. The histogram method uses 21 fine bins per output lag (about 1 ms
each) over the window plus the Gaussian's four-sigma reach on each side,
smooths with a 20 ms Gaussian, and samples at the output lags. Like the
direct estimate, it therefore has no dip at the window edges.
"""

from functools import partial
from statistics import median
from time import perf_counter
from typing import Callable

import numpy as np
import pandas as pd
from nelpy import EpochArray, SpikeTrainArray
from numpy.typing import NDArray
from scipy.ndimage import gaussian_filter1d

from neuro_py.process.peri_event import peth

SIGMA = 0.02
OUTPUT_SPACING = 0.02
FINE_BINS_PER_OUTPUT_BIN = 21
WINDOW = (-0.2, 0.2)


def _fine_histogram_rate(
    spikes: SpikeTrainArray, events: NDArray[np.float64]
) -> pd.DataFrame:
    fine_width = OUTPUT_SPACING / FINE_BINS_PER_OUTPUT_BIN
    # Extend the fine histogram by whole output lags covering the Gaussian's
    # four-sigma reach. Smoothing then sees the same spikes as the direct
    # estimate at every retained lag, and the fine centers stay on those lags.
    pad_lags = int(np.ceil(4 * SIGMA / OUTPUT_SPACING))
    half_window = WINDOW[1] + pad_lags * OUTPUT_SPACING
    result = peth(
        spikes, events, window=[-half_window, half_window], bin_width=fine_width
    )
    assert isinstance(result, pd.DataFrame)
    smoothed = gaussian_filter1d(
        result.to_numpy(), SIGMA / fine_width, axis=0, mode="constant"
    )
    n_lags = round((WINDOW[1] - WINDOW[0]) / OUTPUT_SPACING) + 1
    first = pad_lags * FINE_BINS_PER_OUTPUT_BIN
    centers = slice(
        first, first + n_lags * FINE_BINS_PER_OUTPUT_BIN, FINE_BINS_PER_OUTPUT_BIN
    )
    return pd.DataFrame(
        smoothed[centers], index=result.index[centers], columns=result.columns
    )


def _median_ms(method: Callable[[], object]) -> float:
    method()  # Warm imports and JIT compilation before measuring.
    timings = []
    for _ in range(25):
        start = perf_counter()
        result = method()
        timings.append(1e3 * (perf_counter() - start))
        del result
    return median(timings)


def main() -> None:
    """Report runtime and agreement for two seeded recording sizes."""
    duration = 600
    events = np.arange(1, duration, dtype=float)
    for units in (4, 40):
        rng = np.random.default_rng(7)
        spikes = SpikeTrainArray(
            [
                np.sort(rng.uniform(0, duration, rng.poisson(20 * duration)))
                for _ in range(units)
            ],
            support=EpochArray([0, duration]),
            fs=30000,
        )
        direct_method = partial(
            peth,
            spikes,
            events,
            window=list(WINDOW),
            bin_width=OUTPUT_SPACING,
            gaussian_sigma=SIGMA,
        )
        binned_method = partial(_fine_histogram_rate, spikes, events)
        direct, binned = direct_method(), binned_method()
        assert isinstance(direct, pd.DataFrame)
        np.testing.assert_allclose(direct.index, binned.index, atol=1e-12)
        np.testing.assert_array_equal(direct.columns, binned.columns)
        error_hz = np.max(np.abs(direct.to_numpy() - binned.to_numpy()))
        print(f"{units} units, {events.size} events, {len(direct)} lag samples")
        print(f"  Fine histogram + smoothing   {_median_ms(binned_method):6.2f} ms")
        print(f"  Direct Gaussian PETH        {_median_ms(direct_method):6.2f} ms")
        print(f"  Maximum absolute difference {error_hz:6.3f} Hz")


if __name__ == "__main__":
    main()
