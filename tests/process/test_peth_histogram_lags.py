"""Lags of the histogram (crossCorr) PETH and PSTH for point-process data."""

import numpy as np
import pytest
from numba import njit

from neuro_py.process.peri_event import compute_psth, peth, peth_matrix

# Far enough apart that no window reaches a neighboring event.
EVENTS = np.array([100.0, 200.0, 300.0])
# Each way to compute a histogram PETH.
MODES = ["average", "event-wise", "compute_psth"]


def _spikes_at(offsets: list[float]) -> np.ndarray:
    """Return one spike train with a spike at each offset from every event."""
    spikes = (EVENTS[:, None] + np.asarray(offsets)[None, :]).ravel()
    return np.array([np.sort(spikes)], dtype=object)


def _lags_and_rates(
    data: np.ndarray, mode: str, **kwargs
) -> tuple[np.ndarray, np.ndarray]:
    """Return the lags and the event-averaged rates of the first spike train."""
    if mode == "event-wise":
        matrix, lags = peth(data, EVENTS, average=False, **kwargs)
        return lags, matrix[:, 0, :].mean(axis=1)
    if mode == "average":
        result = peth(data, EVENTS, **kwargs)
    else:
        result = compute_psth(data, EVENTS, **kwargs)
    return result.index.to_numpy(dtype=float), result[0].to_numpy(dtype=float)


def _assert_spikes_in_bins(
    lags: np.ndarray, rates: np.ndarray, offsets: list[float], bin_width: float
) -> None:
    """Check that one spike per event at each offset fills the bin labeled with it."""
    filled = np.flatnonzero(rates)
    np.testing.assert_allclose(lags[filled], offsets, rtol=0, atol=1e-9)
    np.testing.assert_allclose(rates[filled], 1 / bin_width)


@njit
def _numba_arange(start: float, stop: float, step: float) -> np.ndarray:
    return np.arange(start, stop, step)


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize(("n_bins", "bin_width"), [(21, 0.01), (3, 0.1)])
def test_default_window_with_odd_n_bins_uses_crosscorr_centers(
    mode: str, n_bins: int, bin_width: float
) -> None:
    half = (n_bins - 1) // 2
    expected = np.arange(-half, half + 1) * bin_width
    offsets = [expected[0], expected[-1]]

    lags, rates = _lags_and_rates(
        _spikes_at(offsets), mode, n_bins=n_bins, bin_width=bin_width
    )

    np.testing.assert_allclose(lags, expected, rtol=0, atol=1e-12)
    _assert_spikes_in_bins(lags, rates, offsets, bin_width)


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize(
    ("half_width", "bin_width", "count"),
    [(0.21, 0.02, 10), (0.5, 0.03, 16), (0.5, 0.07, 7)],
)
def test_symmetric_window_off_the_bin_grid_uses_crosscorr_centers(
    mode: str, half_width: float, bin_width: float, count: int
) -> None:
    # crossCorr centers its bins on multiples of bin_width, not on the bounds.
    expected = np.arange(-count, count + 1) * bin_width
    offsets = [expected[0], expected[-1]]

    lags, rates = _lags_and_rates(
        _spikes_at(offsets),
        mode,
        window=[-half_width, half_width],
        bin_width=bin_width,
    )

    np.testing.assert_allclose(lags, expected, rtol=0, atol=1e-12)
    _assert_spikes_in_bins(lags, rates, offsets, bin_width)


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize(
    ("window", "bin_width", "first", "last"),
    [
        ([0, 0.03], 0.01, 0, 3),
        ([10, 10.03], 0.01, 1000, 1003),
        ([-0.1, 0.3], 0.01, -10, 30),
        ([-0.2, 0.4], 0.1, -2, 4),
        ([0.005, 0.034], 0.01, 1, 3),
        ([-0.25, 0.1], 0.03, -8, 3),
    ],
)
def test_asymmetric_window_keeps_every_lag_on_the_grid(
    mode: str, window: list[float], bin_width: float, first: int, last: int
) -> None:
    # Endpoints on the grid are kept even when np.arange rounds them outward.
    expected = np.arange(first, last + 1) * bin_width
    offsets = [expected[0], expected[-1]]

    lags, rates = _lags_and_rates(
        _spikes_at(offsets), mode, window=window, bin_width=bin_width
    )

    np.testing.assert_allclose(lags, expected, rtol=0, atol=1e-9)
    _assert_spikes_in_bins(lags, rates, offsets, bin_width)


@pytest.mark.parametrize(
    ("half_width", "bin_width"), [(0.5, 0.01), (1, 0.002), (2.5, 0.05), (0.3, 0.1)]
)
def test_symmetric_window_on_the_grid_keeps_previous_lags(
    half_width: float, bin_width: float
) -> None:
    # Users may align on these lags, so they must not change by even one ulp.
    data = _spikes_at([0.0])
    window = [-half_width, half_width]

    averaged = peth(data, EVENTS, window=window, bin_width=bin_width)
    psth = compute_psth(data, EVENTS, window=window, bin_width=bin_width)
    _, lags = peth(data, EVENTS, window=window, bin_width=bin_width, average=False)

    stop = half_width + bin_width / 2
    previous = np.arange(-half_width, stop, bin_width)
    np.testing.assert_array_equal(averaged.index.to_numpy(), previous)
    np.testing.assert_array_equal(psth.index.to_numpy(), previous)
    np.testing.assert_array_equal(lags, _numba_arange(-half_width, stop, bin_width))


@pytest.mark.parametrize(("n_bins", "bin_width"), [(100, 0.002), (20, 0.01)])
def test_default_window_with_even_n_bins_keeps_previous_lags(
    n_bins: int, bin_width: float
) -> None:
    data = _spikes_at([0.0])

    averaged = peth(data, EVENTS, n_bins=n_bins, bin_width=bin_width)
    psth = compute_psth(data, EVENTS, n_bins=n_bins, bin_width=bin_width)
    _, lags = peth(data, EVENTS, n_bins=n_bins, bin_width=bin_width, average=False)

    half = (n_bins * bin_width) / 2
    previous = np.linspace(-half, half, n_bins + 1)
    np.testing.assert_array_equal(averaged.index.to_numpy(), previous)
    np.testing.assert_array_equal(psth.index.to_numpy(), previous)
    full_bins = n_bins + 1
    previous = (
        _numba_arange(0, bin_width * full_bins, bin_width)
        - (bin_width * full_bins) / 2
        + bin_width / 2
    )
    np.testing.assert_array_equal(lags, previous)


@pytest.mark.parametrize("mode", MODES)
def test_float32_bin_width_keeps_window_endpoints(mode: str) -> None:
    # float32(0.1) exceeds 0.1, so 5 bins reach just past 0.5.
    lags, _ = _lags_and_rates(
        _spikes_at([0.0]), mode, window=[-0.5, 0.5], bin_width=np.float32(0.1)
    )

    np.testing.assert_allclose(lags, np.arange(-5, 6) * 0.1, rtol=0, atol=1e-6)


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize(
    ("window", "bin_width", "first", "last"),
    [
        (np.array([-10, 10], dtype=np.float32), 0.01, -1000, 1000),
        ([-10.0, 10.0], np.float32(0.01), -1000, 1000),
        (np.array([-10, 10], dtype=np.float32), np.float32(0.01), -1000, 1000),
        (np.array([49.99, 49.998], dtype=np.float32), 0.01, 4999, 4999),
        (np.array([0.001, 10.0], dtype=np.float32), 0.01, 1, 1000),
        (None, np.float32(0.01), -10, 10),
    ],
)
def test_float32_lags_stay_at_crosscorr_centers(mode, window, bin_width, first, last):
    expected = np.arange(first, last + 1) * float(bin_width)
    offsets = sorted({expected[0], expected[-1]})
    lags, rates = _lags_and_rates(
        _spikes_at(offsets), mode, window=window, bin_width=bin_width, n_bins=21
    )

    np.testing.assert_array_equal(lags, expected)
    _assert_spikes_in_bins(lags, rates, offsets, float(bin_width))


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize(
    ("window", "message"),
    [
        ([0.001, 0.009], "multiple of bin_width"),
        ([0.4, 0.2], "increasing order"),
        ([np.nan, 0.5], "increasing order"),
    ],
)
def test_window_without_lags_raises(
    mode: str, window: list[float], message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        _lags_and_rates(_spikes_at([0.0]), mode, window=window, bin_width=0.01)


def test_peth_matrix_keeps_lags_inside_an_asymmetric_window() -> None:
    spikes = np.sort(EVENTS + 0.3)

    matrix, lags = peth_matrix(spikes, EVENTS, bin_width=0.1, window=(-0.2, 0.4))

    np.testing.assert_allclose(lags, np.arange(-2, 5) * 0.1, rtol=0, atol=1e-12)
    assert matrix.shape == (7, 3)
    filled = np.flatnonzero(matrix[:, 0])
    np.testing.assert_allclose(lags[filled], [0.3], rtol=0, atol=1e-12)
