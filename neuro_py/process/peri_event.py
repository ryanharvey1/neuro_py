from math import isfinite
import warnings
from typing import TYPE_CHECKING, Any, List, Optional, Sequence, Tuple, Union, cast

import bottleneck as bn
import numpy as np
import pandas as pd
from nelpy import EpochArray
from nelpy import utils as nelpy_utils
from nelpy.core import (
    AnalogSignalArray,
    BinnedSpikeTrainArray,
    PositionArray,
    SpikeTrainArray,
)
from nelpy.core._eventarray import BinnedEventArray, EventArray
from numba import jit
from numpy.typing import NDArray
from scipy import stats
from scipy.linalg import toeplitz
from scipy.ndimage import gaussian_filter1d
from scipy.special import erf

from neuro_py.process.intervals import in_intervals, split_epoch_by_width

if TYPE_CHECKING:
    # prange has range semantics; its annotations differ across Numba versions.
    from builtins import range as prange
else:
    from numba import prange


@jit(nopython=True)
def crossCorr(
    t1: NDArray[Any],
    t2: NDArray[Any],
    binsize: float,
    nbins: int,
) -> NDArray[Any]:
    """
    Compute a cross-correlogram using independent event-wise histograms.

    This is the standard definition of a cross-correlogram: each reference event (t1)
    independently computes a histogram of all target timestamps (t2) relative to it.
    Each t2 sample can contribute to every t1 event (no "consumption").

    Efficient O(nt1 * (log(nt2) + nt2)) implementation using binary search for
    initial positioning, then single-pass binning per event.

    Parameters
    ----------
    t1 : np.ndarray
        Reference events (can be unsorted, any order).
    t2 : np.ndarray
        Target timestamps (must be sorted in ascending order).
    binsize : float
        Bin width in seconds.
    nbins : int
        Number of bins (will be adjusted to be odd).

    Returns
    -------
    np.ndarray
        Normalized cross-correlogram (rate in Hz).
        Shape (nbins,) where nbins is adjusted to be odd.

    Notes
    -----
    True cross-correlogram: each t2 sample contributes to every t1 event.
    Order of t1 does not affect the result.
    Suitable for spike-to-event analysis (e.g., spikes relative to ripples).

    Examples
    --------
    >>> t1 = np.array([1.0, 2.0])
    >>> t2 = np.sort(np.array([1.1, 1.3, 2.1, 2.3]))
    >>> result = crossCorr(t1, t2, binsize=0.2, nbins=4)
    >>> result.shape
    (5,)
    """
    # Ensure nbins is odd
    nbins = int(nbins)
    if np.floor(nbins / 2) * 2 == nbins:
        nbins = nbins + 1

    nt1 = len(t1)
    nt2 = len(t2)

    w = (nbins / 2) * binsize
    C = np.zeros(nbins)

    left = 0
    previous = -np.inf
    for i1 in range(nt1):
        lbound = t1[i1] - w
        ubound = lbound + nbins * binsize

        # Advancing windows can reuse the previous lower bound. Never
        # advance past shared spikes, and restart for out-of-order events.
        if not lbound >= previous:
            left = 0
        previous = lbound
        right = nt2
        while left < right:
            mid = (left + right) // 2
            if t2[mid] < lbound:
                left = mid + 1
            else:
                right = mid

        # Single pass through t2 samples in this event's window
        # Bin each sample directly using its offset from lbound
        k = left
        while k < nt2 and t2[k] < ubound:
            bin_j = int((t2[k] - lbound) / binsize)
            if 0 <= bin_j < nbins:
                C[bin_j] += 1
            k += 1

    # Normalize by number of events and bin width
    C = C / (nt1 * binsize)

    return C


@jit(nopython=True)
def _spacing(x: float) -> float:
    """Return the roundoff unit of `x` at its own precision, as a float64."""
    # A separate function, because Numba 0.68 cannot compile np.spacing on
    # both float32 and float64 values in one function.
    return np.float64(np.spacing(abs(x)))


@jit(nopython=True)
def _lag_steps(bound: float, bin_width: float) -> float:
    """Express a bound in bins, snapping an endpoint within input roundoff."""
    width = np.float64(bin_width)
    steps = np.float64(bound) / width
    # An endpoint's uncertainty depends on that bound and on the error in
    # bin_width accumulated over its distance from zero.
    tolerance = (
        _spacing(bound) / width
        + abs(steps) * (_spacing(bin_width) / width)
        + _spacing(steps)
    )
    nearest = round(steps)
    if abs(steps - nearest) <= min(0.25, tolerance):
        return float(nearest)
    return steps


@jit(nopython=True)
def _lower_lag_precision(value: float) -> bool:
    """Whether a scalar has coarser spacing than its float64 representation."""
    return _spacing(value) > _spacing(np.float64(value))


@jit(nopython=True)
def _crosscorr_lag_grid(
    window_start: float, window_stop: float, bin_width: float
) -> Tuple[int, int, int, bool]:
    """Return the half-bin count, slice bounds, and whether to keep legacy labels."""
    if not (np.isfinite(bin_width) and bin_width > 0):
        raise ValueError("bin_width must be positive and finite")
    if not (
        np.isfinite(window_start)
        and np.isfinite(window_stop)
        and window_start <= window_stop
    ):
        raise ValueError("window must contain two finite bounds in increasing order")

    start = _lag_steps(window_start, bin_width)
    stop = _lag_steps(window_stop, bin_width)
    first = int(np.ceil(start))
    last = int(np.floor(stop))
    if first > last:
        raise ValueError("window must contain at least one multiple of bin_width")
    count = max(abs(first), abs(last))

    # Keep legacy labels for on-grid float64 windows. Lower-precision inputs
    # need explicit bin centers: arange can round its step near a large start.
    legacy = max(abs(start), abs(stop)) == count and not (
        _lower_lag_precision(window_start)
        or _lower_lag_precision(window_stop)
        or _lower_lag_precision(bin_width)
    )
    return count, first + count, last + count + 1, legacy


def _peth_lags(
    window: Union[Sequence[float], NDArray[Any], None],
    bin_width: float,
    n_bins: int,
) -> Tuple[NDArray[Any], slice]:
    """
    Return crossCorr's bin centers and the slice of them inside `window`.

    Parameters
    ----------
    window : sequence of float, optional
        Window bounds ``[start, stop]`` in seconds. If None, the window is
        symmetric and holds `n_bins` bins, made odd as crossCorr does.
    bin_width : float
        Bin width in seconds.
    n_bins : int
        Number of bins, used only when `window` is None.

    Returns
    -------
    lags : np.ndarray
        All ``len(lags)`` bin centers that crossCorr computes, in seconds.
        Pass ``len(lags)`` to crossCorr as `nbins`.
    inside : slice
        The lags inside `window`, including endpoints moved by roundoff.
    """
    if window is None:
        full_bins = n_bins + int(n_bins % 2 == 0)
        if isinstance(bin_width, np.float32):
            half_count = full_bins // 2
            return np.arange(-half_count, half_count + 1) * float(bin_width), slice(
                None
            )
        half_lag = (full_bins - 1) * bin_width / 2
        return np.linspace(-half_lag, half_lag, full_bins), slice(None)

    if len(window) != 2:
        raise ValueError("window must contain two finite bounds in increasing order")
    count, first, last, legacy = _crosscorr_lag_grid(window[0], window[1], bin_width)
    if legacy:
        half_width = np.max(np.abs(window))
        lags = np.arange(-half_width, half_width + bin_width / 2, bin_width)
    else:
        lags = np.arange(-count, count + 1) * float(bin_width)
    return lags, slice(first, last)


def compute_psth(
    data: NDArray[Any],
    event: NDArray[Any],
    bin_width: float = 0.002,
    n_bins: int = 100,
    window: Union[list[float], None] = None,
) -> pd.DataFrame:
    """
    Compute the Peri-Stimulus Time Histogram (PSTH) for discrete-time events.

    This function calculates the PSTH for a given set of discrete-time events
    (e.g. spike times) aligned to specific reference events. The PSTH provides
    time-resolved **rates (Hz)** in response to the events over a defined time window.

    Parameters
    ----------
    data : np.ndarray
        An array of discrete-time events (e.g. spike times) for multiple trials,
        with each trial in a separate row.
    event : np.ndarray
        An array of reference event times to which the data are aligned.
    bin_width : float, optional
        Width of each time bin in seconds (default is 0.002 seconds).
    n_bins : int, optional
        Number of bins to create for the histogram (default is 100). An even
        n_bins gets one more bin so that a bin is centered on zero.
    window : list, optional
        Time window around each event to consider for the PSTH. If None, a
        symmetric window is created based on `n_bins` and `bin_width`.
        The bins are centered on the multiples of `bin_width` inside the window.

    Returns
    -------
    pd.DataFrame
        A DataFrame containing the PSTH, indexed by time bins and columns
        representing each trial's PSTH.

    Notes
    -----
    The histogram is symmetric around 0, so an asymmetric window is computed
    over the symmetric window that covers it and then trimmed.
    Each trial's times must be sorted in ascending order. This function
    relies on `crossCorr`, which uses binary search and assumes sorted input.

    Examples
    -------
    >>> spikes = np.array([[0.1, 0.15, 0.2], [0.1, 0.12, 0.13]])
    >>> event = np.array([0.1, 0.3])
    >>> psth = compute_psth(spikes, event)
    """
    # crossCorr centers its bins on multiples of bin_width; keep those inside
    # the window.
    lags, inside = _peth_lags(window, bin_width, n_bins)
    ccg = pd.DataFrame(index=lags[inside], columns=np.arange(len(data)))
    # Now we can iterate over trials
    for i, s in enumerate(data):
        # Ensure spike times are float64 for numba compatibility
        s = np.asarray(s, dtype=np.float64)
        ccg[i] = crossCorr(event, s, bin_width, len(lags))[inside]

    return ccg


def joint_peth(
    peth_1: NDArray[Any], peth_2: NDArray[Any], smooth_std: float = 2
) -> Tuple[NDArray[Any], NDArray[Any], NDArray[Any]]:
    """
    Produce a joint histogram for the co-occurrence of two sets of signals around events.

    This analysis tests for interactions. For example, the interaction of
    ripples and spindles around the occurrence of delta waves. It is a good way
    to control whether the relationships between two variables is entirely explained
    by a third variable (the events serving as basis for the PETHs).

    Parameters
    ----------
    peth_1 : np.ndarray
        The first peri-event time histogram (PETH) signal, shape (n_events, n_time).
    peth_2 : np.ndarray
        The second peri-event time histogram (PETH) signal, shape (n_events, n_time).
    smooth_std : float, optional
        The standard deviation of the Gaussian smoothing kernel (default is 2).

    Returns
    -------
    joint : np.ndarray
        The joint histogram of the two PETH signals (n_time, n_time).
    expected : np.ndarray
        The expected histogram of the two PETH signals (n_time, n_time).
    difference : np.ndarray
        The difference between the joint and expected histograms of the two PETH signals (n_time, n_time).

    Examples
    -------
    >>> from neuro_py.process.peri_event import joint_peth, peth_matrix, joint_peth
    >>> from neuro_py.spikes.spike_tools import get_spindices
    >>> from neuro_py.io import loading

    >>> # load ripples, delta waves, and PFC pyramidal cell spikes from basepath

    >>> basepath = "Z:/Data/HMC1/day8"

    >>> ripples = loading.load_ripples_events(basepath, return_epoch_array=True)
    >>> delta_waves = loading.load_events(basepath, epoch_name="deltaWaves")
    >>> st,cm = loading.load_spikes(basepath,brainRegion="PFC",putativeCellType="Pyr")

    >>> # flatten spikes (nelpy has .flatten(), but get_spindices is much faster)
    >>> spikes = get_spindices(st.data)

    >>> # create peri-event time histograms (PETHs) for the three signals
    >>> window=[-1,1]
    >>> labels = ["spikes", "ripple", "delta"]
    >>> peth_1,ts = peth_matrix(spikes.spike_times.values, delta_waves.starts, bin_width=0.02, n_bins=101)
    >>> peth_2,ts = peth_matrix(ripples.starts, delta_waves.starts, bin_width=0.02, n_bins=101)

    >>> # calculate the joint, expected, and difference histograms
    >>> joint, expected, difference = joint_peth(peth_1.T, peth_2.T, smooth_std=2)

    Notes
    -----
    Rows must refer to the same events in the same order. If a row contains a
    nonfinite value in either input, that event is excluded from both inputs.
    Both histograms are normalized by the number of retained event pairs.

    Note: sometimes the difference between "joint" and "expected" may be dominated due to
    brain state effects (e.g. if both ripples are spindles are more common around delta
    waves taking place in early SWS and have decreased rates around delta waves in late
    SWS, then all the values of "joint" would be larger than the value of "expected".
    In such a case, to investigate the timing effects in particular and ignore such
    global changes (correlations across the rows of "PETH1" and "PETH2"), consider
    normalizing the rows of the PETHs before calling joint_peth.

    See Sirota et al. (2003)

    Adapted from JointPETH.m, Copyright (C) 2018-2022 by Ralitsa Todorova
    """
    from scipy.ndimage import gaussian_filter

    # make inputs np.ndarrays
    peth_1 = np.array(peth_1)
    peth_2 = np.array(peth_2)
    if peth_1.ndim != 2 or peth_2.ndim != 2:
        raise ValueError("PETH inputs must have shape (n_events, n_time)")
    if peth_1.shape[0] != peth_2.shape[0]:
        raise ValueError("PETH inputs must have the same number of events")

    valid = np.isfinite(peth_1).all(axis=1) & np.isfinite(peth_2).all(axis=1)
    n_events = int(np.count_nonzero(valid))
    if n_events == 0:
        raise ValueError("joint_peth requires at least one finite event pair")
    if n_events != peth_1.shape[0]:
        peth_1 = peth_1[valid]
        peth_2 = peth_2[valid]

    # calculate the joint histogram
    joint = peth_1.T @ peth_2

    # smooth the 2d joint histogram
    joint = gaussian_filter(joint, smooth_std)

    # calculate the expected histogram
    expected = np.tile(np.nanmean(peth_1, axis=0), [peth_1.shape[0], 1]).T @ np.tile(
        np.nanmean(peth_2, axis=0), [peth_2.shape[0], 1]
    )

    # smooth the 2d expected histogram
    expected = gaussian_filter(expected, smooth_std)

    # normalize the joint and expected histograms
    joint = joint / n_events
    expected = expected / n_events

    # square root the joint and expected histograms so result is Hz
    joint = np.sqrt(joint)
    expected = np.sqrt(expected)

    # calculate the difference between the joint and expected histograms
    difference = joint - expected

    return joint, expected, difference


def deconvolve_peth(
    signal: NDArray[Any],
    events: NDArray[Any],
    bin_width: float = 0.002,
    n_bins: int = 100,
) -> Tuple[NDArray[Any], NDArray[Any]]:
    """
    Perform deconvolution of a peri-event time histogram (PETH) signal.

    This function calculates the deconvolved signal based on the input signal and events.

    Parameters
    ----------
    signal : np.ndarray
        An array representing the discrete events.
    events : np.ndarray
        An array representing the discrete events.
    bin_width : float, optional
        The width of a time bin in seconds (default is 0.002 seconds).
    n_bins : int, optional
        The number of bins to use in the PETH (default is 100 bins).

    Returns
    -------
    deconvolved : np.ndarray
        An array representing the deconvolved signal.
    times : np.ndarray
        An array representing the time points corresponding to the bins.

    Notes
    -----
    Based on DeconvolvePETH.m from https://github.com/ayalab1/neurocode/blob/master/spikes/DeconvolvePETH.m
    """

    # calculate time lags for peth
    times = np.linspace(-(n_bins * bin_width) / 2, (n_bins * bin_width) / 2, n_bins + 1)

    # Calculate the autocorrelogram of the signal and the PETH of the events and the signal
    autocorrelogram = crossCorr(signal, signal, bin_width, n_bins * 2)
    raw_peth = crossCorr(events, signal, bin_width, n_bins * 2)

    # If raw_peth all zeros, return zeros
    if not raw_peth.any():
        return np.zeros(len(times)), times

    # Subtract the mean value from the raw_peth
    const = np.mean(raw_peth)
    raw_peth = raw_peth - const

    # Calculate the Toeplitz matrix using the autocorrelogram and
    #   the cross-correlation of the autocorrelogram
    T0 = toeplitz(
        autocorrelogram,
        np.hstack([autocorrelogram[0], np.zeros(len(autocorrelogram) - 1)]),
    )
    T = T0[n_bins:, : n_bins + 1]

    # Calculate the deconvolved signal by solving a linear equation
    deconvolved = np.linalg.solve(
        T, raw_peth[int(n_bins / 2) : int(n_bins / 2 * 3 + 1)].T + const / len(events)
    )

    return deconvolved, times


@jit(nopython=True)
def get_raster_points(
    data: NDArray[Any],
    time_ref: NDArray[Any],
    bin_width: float = 0.002,
    n_bins: int = 100,
    window: Optional[Tuple[float, float]] = None,
) -> Tuple[NDArray[Any], NDArray[Any], NDArray[Any]]:
    """
    Generate points for a raster plot centered around each reference time in the `time_ref` array.

    Parameters
    ----------
    data : ndarray
        A 1D array of time values.
    time_ref : ndarray
        A 1D array of reference times.
    bin_width : float, optional
        The width of each bin in the raster plot, in seconds. Default is 0.002 seconds.
    n_bins : int, optional
        The number of bins in the raster plot. Default is 100.
    window : tuple, optional
        A tuple containing the start and end times of the window to be plotted around each reference time.
        If not provided, the window will be centered around each reference time and have a width of `n_bins * bin_width` seconds.

    Returns
    -------
    x : ndarray
        A 1D array of x values representing the time offsets of each data point relative to the corresponding reference time.
    y : ndarray
        A 1D array of y values representing the reference times.
    times : ndarray
        A 1D array of time values corresponding to the bins in the raster plot.
    """
    if window is not None:
        times = np.arange(window[0], window[1] + bin_width / 2, bin_width)
    else:
        times = np.linspace(
            -(n_bins * bin_width) / 2, (n_bins * bin_width) / 2, n_bins + 1
        )

    x = np.empty(0)
    y = np.empty(0)
    for i, r in enumerate(time_ref):
        idx = (data > r + times.min()) & (data < r + times.max())
        cur_data = data[idx]
        x = np.concatenate((x, cur_data - r))
        y = np.concatenate((y, np.ones_like(cur_data) * i))

    return x, y, times


@jit(nopython=True, parallel=True)
def peth_matrix(
    data: NDArray[Any],
    time_ref: NDArray[Any],
    bin_width: float = 0.002,
    n_bins: int = 100,
    window: Union[Tuple[float, float], None] = None,
) -> Tuple[NDArray[Any], NDArray[Any]]:
    """
    Generate a peri-event time histogram (PETH) matrix.

    Parameters
    ----------
    data : ndarray
        A 1D array of time values.
    time_ref : ndarray
        A 1D array of reference times.
    bin_width : float, optional
        The width of each bin in the PETH matrix, in seconds. Default is 0.002 seconds.
    n_bins : int, optional
        The number of bins in the PETH matrix. Default is 100.
    window : tuple, optional
        A tuple containing the start and end times of the window to be plotted around each reference time.
        The bins are centered on the multiples of `bin_width` inside this window.
        If not provided, the window will be centered around each reference time and have a width of `n_bins * bin_width` seconds.
        Use a tuple to avoid numba reflected-list warnings.

    Returns
    -------
    H : ndarray
        A 2D array representing the PETH matrix with rates in Hz.
        Shape is (n_time_bins, n_events).
    t : ndarray
        A 1D array of the bin centers, which are multiples of `bin_width`.

    """
    if window is not None:
        # crossCorr's bins are symmetric about zero, so compute the symmetric
        # histogram that covers the window and keep the bins inside it.
        count, first, last, legacy = _crosscorr_lag_grid(
            window[0], window[1], bin_width
        )
        if legacy:
            half_width = max(abs(window[0]), abs(window[1]))
            times = np.arange(-half_width, half_width + bin_width / 2, bin_width)
        else:
            times = np.arange(-count, count + 1) * np.float64(bin_width)
        n_bins = 2 * count + 1
    else:
        # Ensure n_bins is odd before computing times (crossCorr expects odd)
        n_bins = int(n_bins)
        if np.floor(n_bins / 2) * 2 == n_bins:
            n_bins = n_bins + 1

        if _lower_lag_precision(bin_width):
            half_count = n_bins // 2
            times = np.arange(-half_count, half_count + 1) * np.float64(bin_width)
        else:
            # Match legacy labels without risking one value too many.
            times = (
                np.arange(n_bins) * np.float64(bin_width)
                - (bin_width * n_bins) / 2
                + bin_width / 2
            )
        first, last = 0, n_bins

    H = np.zeros((last - first, len(time_ref)))

    for event_i in prange(len(time_ref)):  # numba loop
        H[:, event_i] = crossCorr(
            time_ref[event_i : event_i + 1], data, bin_width, n_bins
        )[first:last]

    return H, times[first:last]


@jit(nopython=True)
def _sync_find_windows(
    sample_times: NDArray[Any],
    event_times: NDArray[Any],
    start_offset: float,
    stop_offset: float,
) -> Tuple[NDArray[Any], NDArray[Any], NDArray[Any], int]:
    """
    Numba-compiled function to find time windows for each event.

    Returns arrays of starts, stops, events_with_hits, and total_hits count.
    """
    n_samples = len(sample_times)
    n_events = len(event_times)

    # Pre-allocate maximum possible size
    starts = np.empty(n_events, dtype=np.int64)
    stops = np.empty(n_events, dtype=np.int64)
    events_with_hits = np.empty(n_events, dtype=np.int64)

    n_hits = 0
    total_hits = 0
    left_idx = 0
    right_idx = 0

    for event_i in range(n_events):
        event_t = event_times[event_i]
        start_t = event_t + start_offset
        stop_t = event_t + stop_offset

        # Advance left pointer
        while left_idx < n_samples and sample_times[left_idx] < start_t:
            left_idx += 1

        # Ensure right_idx is at least left_idx
        if right_idx < left_idx:
            right_idx = left_idx

        # Advance right pointer
        while right_idx < n_samples and sample_times[right_idx] <= stop_t:
            right_idx += 1

        # Record if we found any samples in this window
        if right_idx > left_idx:
            starts[n_hits] = left_idx
            stops[n_hits] = right_idx
            events_with_hits[n_hits] = event_i
            total_hits += right_idx - left_idx
            n_hits += 1

    # Trim arrays to actual size
    starts = starts[:n_hits]
    stops = stops[:n_hits]
    events_with_hits = events_with_hits[:n_hits]

    return starts, stops, events_with_hits, total_hits


@jit(nopython=True)
def _sync_fill_indices(
    starts: NDArray[Any],
    stops: NDArray[Any],
    events_with_hits: NDArray[Any],
    total_hits: int,
) -> Tuple[NDArray[Any], NDArray[Any]]:
    """
    Numba-compiled function to fill Is and Ie index arrays.
    """
    Is = np.empty(total_hits, dtype=np.int64)
    Ie = np.empty(total_hits, dtype=np.int64)

    write_pos = 0
    for i in range(len(starts)):
        start_idx = starts[i]
        stop_idx = stops[i]
        event_i = events_with_hits[i]
        run_len = stop_idx - start_idx

        # Fill this segment
        for j in range(run_len):
            Is[write_pos + j] = start_idx + j
            Ie[write_pos + j] = event_i

        write_pos += run_len

    return Is, Ie


def sync(
    samples: NDArray[Any],
    sync_times: NDArray[Any],
    durations: Tuple[float, float] = (-0.5, 0.5),
    fast: bool = True,
) -> Tuple[NDArray[Any], NDArray[Any], NDArray[Any]]:
    """
    Synchronize sample timestamps to reference events.

    Parameters
    ----------
    samples : np.ndarray
        Sample array with timestamps in the first column. Can be shape (n_samples,)
        or (n_samples, n_features). Assumed to be sorted by default.
    sync_times : np.ndarray
        1D array of synchronizing event times. Assumed to be sorted by default.
    durations : tuple of float, optional
        Time window around each event as (start, stop), in seconds.
        Defaults to (-0.5, 0.5).
    fast : bool, optional
        If True, assumes `samples` and `sync_times` are already sorted and skips sorting.
        If False, sorts the inputs (slower but handles unsorted data).
        Defaults to True.

    Returns
    -------
    synchronized : np.ndarray
        Samples that fall within event windows, with first column replaced by
        time relative to event.
    Ie : np.ndarray
        Event indices for each synchronized sample, referencing the original
        `sync_times` order (0-based indices).
    Is : np.ndarray
        Sample indices for each synchronized sample, referencing the original
        `samples` order (0-based indices).

    Notes
    -----
    By default, this function assumes both `samples` and `sync_times` are sorted
    in ascending order for maximum performance. If your data is unsorted, set
    `fast=False` to enable automatic sorting (with index remapping).

    Similar to get_raster_points but returns the synchronized samples in a
    single array and also returns the indices of the events and samples that
    correspond to each synchronized sample. Also is much faster than get_raster_points.


    References
    ----------
    - Original MATLAB implementation: Sync.m from FMAToolbox

    Examples
    --------
    Basic usage with 1D timestamps:

    >>> samples = np.array([0.9, 1.1, 2.0, 2.1, 3.0])
    >>> sync_times = np.array([1.0, 2.0])
    >>> synchronized, Ie, Is = sync(samples, sync_times, durations=(-0.15, 0.15))
    >>> synchronized[:, 0]
    array([-0.1,  0.1,  0. ,  0.1])
    >>> Ie
    array([0, 0, 1, 1])
    >>> Is
    array([0, 1, 2, 3])

    Usage with unsorted samples and extra columns:

    >>> samples = np.array([[2.0, 20.0], [0.9, 9.0], [1.1, 11.0], [2.1, 21.0]])
    >>> sync_times = np.array([2.0, 1.0])
    >>> synchronized, Ie, Is = sync(samples, sync_times, durations=(-0.15, 0.15), fast=False)
    >>> synchronized[:, 0]
    array([-0.1,  0.1,  0. ,  0.1])
    >>> Ie  # indices into original sync_times
    array([1, 1, 0, 0])
    >>> Is  # indices into original samples
    array([1, 2, 0, 3])

    Real-world example with spike times and ripple events:

    >>> basepath = "U:/data/hpc_ctx_project/HP17/hp17_day48_20250603"
    >>> st, cm = npy.io.load_spikes(basepath, brainRegion="CA1")
    >>> ripples = npy.io.load_ripples_events(basepath, return_epoch_array=True)
    >>> sleep_states = npy.io.load_SleepState_states(basepath, return_epoch_array=True)
    >>> nrem = sleep_states.get("NREMstate")
    >>> synchronized, Ie, Is = npy.process.sync(
    ...     st.data[1], ripples[nrem].starts, durations=(-0.5, 0.5)
    ... )

    >>> plt.figure(figsize=(6, 4))
    >>> plt.scatter(synchronized[:, 0], Ie, s=4, alpha=0.2, marker="|", color="k")
    >>> plt.axvline(0, color="r", ls="--", lw=2)
    >>> plt.xlabel("Time from event (s)")
    >>> plt.ylabel("Event #")
    >>> plt.title("Event-aligned raster")
    >>> plt.xlim(-0.5, 0.5)
    >>> plt.ylim(0, np.max(Ie) + 1)
    >>> plt.show()
    """
    samples = np.asarray(samples)
    sync_times = np.asarray(sync_times)

    if samples.ndim == 1:
        samples = samples.reshape(-1, 1)
    if samples.ndim != 2 or samples.shape[1] < 1:
        raise ValueError(
            "'samples' must be a 1D array or a 2D array with timestamps in column 0"
        )
    if sync_times.ndim == 2 and sync_times.shape[1] == 1:
        sync_times = sync_times[:, 0]
    elif sync_times.ndim != 1:
        raise ValueError("'sync_times' must be a 1D array or a 2D column vector")
    if len(durations) != 2 or durations[0] > durations[1]:
        raise ValueError("'durations' must be (start, stop) with start <= stop")

    if len(sync_times) == 0 or samples.shape[0] == 0:
        return (
            np.empty((0, samples.shape[1])),
            np.array([], dtype=int),
            np.array([], dtype=int),
        )

    sort_samples = None
    sort_sync = None

    work_samples = samples
    work_sync = sync_times

    if not fast:
        sort_samples = np.argsort(samples[:, 0], kind="mergesort")
        work_samples = samples[sort_samples]

        sort_sync = np.argsort(sync_times, kind="mergesort")
        work_sync = sync_times[sort_sync]

    sample_times = work_samples[:, 0]

    # Use numba-compiled functions for the core sweep and index filling
    starts, stops, events_with_hits, total_hits = _sync_find_windows(
        sample_times, work_sync, durations[0], durations[1]
    )

    if len(starts) == 0:
        return (
            np.empty((0, samples.shape[1])),
            np.array([], dtype=int),
            np.array([], dtype=int),
        )

    Is, Ie = _sync_fill_indices(starts, stops, events_with_hits, total_hits)

    # Ensure synchronized has floating dtype so relative times are preserved
    # If samples were integer, subtraction would silently truncate to integers
    synchronized = work_samples[Is].astype(np.float64, copy=True)
    synchronized[:, 0] = synchronized[:, 0] - work_sync[Ie]

    if sort_samples is not None:
        Is = sort_samples[Is]
    if sort_sync is not None:
        Ie = sort_sync[Ie]

    return synchronized, Ie, Is


def event_triggered_average_irregular_sample(
    timestamps: NDArray[Any],
    data: NDArray[Any],
    time_ref: NDArray[Any],
    bin_width: float = 0.002,
    n_bins: int = 100,
    window: Union[Tuple[float, float], None] = None,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Compute the average and standard deviation of data values within a window around
    each reference time, specifically for irregularly sampled data.

    Parameters
    ----------
    timestamps : np.ndarray
        A 1D array of times associated with data.
    data : np.ndarray
        A 1D array of data values.
    time_ref : np.ndarray
        A 1D array of reference times.
    bin_width : float, optional
        The width of each bin in the window, in seconds. Default is 0.002 seconds.
    n_bins : int, optional
        The number of bins in the window. Default is 100.
    window : Union[tuple, None], optional
        A tuple containing the start and end times of the window to be plotted around each reference time.
        If not provided, the window will be centered around each reference time and have a
        width of `n_bins * bin_width` seconds.

    Returns
    -------
    Tuple[pd.DataFrame, pd.DataFrame]
        Two DataFrames: the first containing the average values, the second the
        standard deviation of data values within the window around each reference time.
    """

    if window is not None:
        times = np.arange(window[0], window[1] + bin_width, bin_width)
    else:
        times = np.linspace(
            -(n_bins * bin_width) / 2, (n_bins * bin_width) / 2, n_bins + 1
        )
    x = []
    y = []
    for i, r in enumerate(time_ref):
        idx = (timestamps > r + times.min()) & (timestamps < r + times.max())
        x.append((timestamps - r)[idx])
        y.append(data[idx])

    temp_df = pd.DataFrame()
    if len(x) == 0:
        return temp_df, temp_df
    temp_df["time"] = np.hstack(x)
    temp_df["data"] = np.hstack(y)
    temp_df = temp_df.sort_values(by="time", ascending=True)

    average_val = np.zeros(len(times) - 1)
    std_val = np.zeros(len(times) - 1)
    for i in range(len(times) - 1):
        average_val[i] = temp_df[
            temp_df.time.between(times[i], times[i + 1])
        ].data.mean()
        std_val[i] = temp_df[temp_df.time.between(times[i], times[i + 1])].data.std()

    avg = pd.DataFrame(index=times[:-1] + bin_width / 2)
    avg[0] = average_val

    std = pd.DataFrame(index=times[:-1] + bin_width / 2)
    std[0] = std_val

    return avg, std


def _event_sampling_info(
    timestamps: NDArray[np.float64],
    sampling_rate: float | None,
    timestamp_precision: float,
    intervals: NDArray[np.float64] | None = None,
) -> tuple[float, bool, float]:
    """Detect a regular grid within the precision of the source timestamps."""
    inferred = sampling_rate is None
    if inferred:
        # A long baseline avoids subtractive rounding in adjacent timestamps
        # at a large clock origin, which can otherwise add an output lag bin.
        sampling_rate = float((timestamps.size - 1) / (timestamps[-1] - timestamps[0]))
    if not np.isfinite(sampling_rate) or sampling_rate <= 0:
        return sampling_rate, False, 0.0
    # Adjacent differences include quantization from both source timestamps.
    # Preserve float32 precision information before conversion to float64.
    # Callers validate increasing timestamps, so the largest magnitude is at an
    # endpoint; avoid an extra full-recording scan on the regular fast path.
    rounding = 2 * timestamp_precision * max(abs(timestamps[0]), abs(timestamps[-1]))
    # Poor timestamp precision must not make a missing sample look regular.
    tolerance = min(max(1e-12, rounding), 0.25 / sampling_rate)
    if intervals is None:
        intervals = np.diff(timestamps)
    period = 1 / sampling_rate
    # Comparing the extrema to the scalar period is equivalent to allclose
    # for finite intervals and avoids whole-recording temporary arrays.
    max_error = max(abs(np.min(intervals) - period), abs(np.max(intervals) - period))
    regular = max_error <= tolerance + 1e-6 * period
    rate_tolerance = (
        sampling_rate * rounding / (timestamps[-1] - timestamps[0])
        if inferred and regular
        else 0.0
    )
    return sampling_rate, bool(regular), float(rate_tolerance)


def _event_time_lags(
    window: Sequence[float], sampling_rate: float, sampling_rate_tolerance: float = 0.0
) -> NDArray[np.float64]:
    """Construct a half-open output grid without floating-point extra bins."""
    bounds = np.asarray(window, dtype=float)
    if (
        bounds.shape != (2,)
        or not np.all(np.isfinite(bounds))
        or bounds[0] >= bounds[1]
    ):
        raise ValueError("window must contain finite [start, stop] with start < stop")
    if not np.isfinite(sampling_rate) or sampling_rate <= 0:
        raise ValueError("sampling_rate must be finite and positive")
    span = (bounds[1] - bounds[0]) * sampling_rate
    count = _half_open_lag_count(
        span, (bounds[1] - bounds[0]) * sampling_rate_tolerance
    )
    return bounds[0] + np.arange(count, dtype=float) / sampling_rate


def _half_open_lag_count(span: float, tolerance: float = 0.0) -> int:
    nearest = np.rint(span)
    tolerance = max(1e-9, 8 * np.finfo(float).eps * abs(span), tolerance)
    if nearest >= 1 and abs(span - nearest) <= tolerance:
        return int(nearest)
    return int(np.ceil(span))


@jit(nopython=True, cache=True)
def _cadence_matches(
    intervals: NDArray[Any], period: float, gap: float, tolerance: float
) -> tuple[bool, bool]:
    """Check interval length and accumulated phase within each recorded stretch."""
    phase = 0.0
    minimum = 0.0
    maximum = 0.0
    first_step = 0.0
    constant = True
    for step in intervals:
        if step >= gap:
            phase = 0.0
            minimum = 0.0
            maximum = 0.0
            continue
        if step <= 0 or abs(step - period) > tolerance:
            return False, False
        phase += step - period
        minimum = min(minimum, phase)
        maximum = max(maximum, phase)
        if maximum - minimum > tolerance:
            return False, False
        if first_step == 0.0:
            first_step = step
        constant = constant and step == first_step
    return first_step > 0, constant


def _recorded_cadence(
    timestamps: NDArray[Any], intervals: NDArray[Any], rate: float, resolution: float
) -> tuple[float, float, float, bool]:
    """Return the verified cadence, rate uncertainty, sample drift, and fit failure.

    Fit the longest recorded stretch and check its cadence across every stretch.
    """
    smallest, largest = float(np.min(intervals)), float(np.max(intervals))
    if smallest == largest:
        return rate, 0.0, 0.0, False
    if resolution * rate >= 0.5:
        return rate, 0.0, 0.0, True

    gap = 1.5 / rate
    first, last = 0, intervals.size
    if largest >= gap:
        breaks = np.flatnonzero(intervals >= gap)
        starts = np.r_[0, breaks + 1]
        stops = np.r_[breaks, last]
        longest = int(np.argmax(stops - starts))
        first, last = int(starts[longest]), int(stops[longest])
    elif largest - smallest > 2 * resolution:
        return rate, 0.0, 0.0, True

    steps = last - first
    if not steps:
        return rate, 0.0, 0.0, True
    duration = float(timestamps[last]) - float(timestamps[first])
    if duration <= 0:
        return rate, 0.0, 0.0, True
    cadence = steps / duration
    matches, constant = _cadence_matches(intervals, 1 / cadence, gap, 2 * resolution)
    if not matches:
        return rate, 0.0, 0.0, True
    if constant:
        return 1 / smallest, 0.0, abs(rate * duration - steps), False
    return cadence, cadence * resolution / duration, abs(rate * duration - steps), False


def _continuous_peth_grid(
    window: list[float], timestamps: NDArray[Any]
) -> tuple[list[float], float, bool]:
    """Resolve the lag grid and whether clock precision necessitates interpolation."""
    intervals = np.diff(timestamps)
    sampling_rate = float(1 / np.median(intervals))
    requested = np.asarray(window)
    bounds = requested.astype(float, copy=False)
    if (
        bounds.shape != (2,)
        or not np.all(np.isfinite(bounds))
        or bounds[0] >= bounds[1]
        or not np.isfinite(sampling_rate)
        or sampling_rate <= 0
    ):
        # Leave validation and its error messages to event_triggered_average.
        return window, sampling_rate, False

    first, last = timestamps[0], timestamps[-1]
    duration = float(last) - float(first)
    resolution = float(np.spacing(max(abs(first), abs(last))))
    span = float(bounds[1] - bounds[0])
    window_dtype = requested.dtype if requested.dtype.kind == "f" else float
    # Large offset bounds can represent a genuine fraction of a sample.
    # Only absorb rounding at the scale of the window span.
    window_rounding = 2 * float(np.finfo(window_dtype).eps) * span
    measured_count = span * sampling_rate
    if (
        abs(measured_count - np.rint(measured_count)) <= 1e-9
        and sampling_rate
        * (max(duration, span) * sampling_rate * resolution + window_rounding)
        < 0.5
    ):
        # The lag builder already handles arithmetic roundoff.
        return window, sampling_rate, False

    cadence, rate_uncertainty, sample_drift, failed_fit = _recorded_cadence(
        timestamps, intervals, sampling_rate, resolution
    )
    count = span * cadence
    uncertainty = span * rate_uncertainty + window_rounding * cadence
    tolerance = uncertainty if uncertainty < 0.5 else 0.0
    n_lags = _half_open_lag_count(count, tolerance)
    whole = uncertainty < 0.5 and abs(count - n_lags) <= max(
        1e-9, 8 * np.finfo(float).eps * count, tolerance
    )
    if sample_drift >= 0.5 or (
        uncertainty < 0.5
        and not whole
        and n_lags != _half_open_lag_count(measured_count)
    ):
        # Use the verified cadence if the median shifts samples or drops an
        # endpoint of a genuinely fractional window.
        sampling_rate = cadence
    # Large-clock rounding can mask real cadence changes in the relative
    # tolerance used by event_triggered_average to detect regular samples.
    interpolate = failed_fit and resolution * sampling_rate > 1e-6
    if whole and bounds[0] + (n_lags - 1) / sampling_rate >= bounds[1]:
        # A median rate can drift enough to put the inferred final lag outside
        # the requested window, even when the fit spans very short stretches.
        if bounds[0] + (n_lags - 1) / cadence < bounds[1]:
            sampling_rate = cadence
        else:
            whole = False
    if whole:
        # Choose a stop between the final intended lag and the following one.
        window = [
            float(bounds[0]),
            float(bounds[0] + (n_lags - 0.5) / sampling_rate),
        ]
    return window, sampling_rate, interpolate


_EVENT_MAX_CHUNK_VALUES = 500_000


def _extract_regular_events(
    signal: NDArray[Any],
    event_samples: NDArray[Any],
    lag_samples: NDArray[Any],
    return_average: bool = False,
    dtype: np.dtype[Any] = np.dtype(float),
    clock_tolerance: float = 0.0,
    event_epochs: NDArray[np.intp] | None = None,
    sample_bounds: NDArray[np.intp] | None = None,
) -> tuple[NDArray[Any], NDArray[np.intp]]:
    """Extract bounded event batches and return the indices of extracted events."""
    n_lags, n_channels = len(lag_samples), signal.shape[1]
    accumulator_dtype = np.result_type(dtype, float)
    accumulator_shape = (n_lags, n_channels) if return_average else (0, 0)
    total = np.zeros(accumulator_shape, dtype=accumulator_dtype)
    counts = np.zeros(accumulator_shape, dtype=np.int64)
    if return_average:
        result = np.full((n_lags, n_channels), np.nan, dtype=dtype)
    else:
        # Store each event contiguously while preserving the public axis order.
        result = np.full(
            (len(event_samples), n_lags, n_channels), np.nan, dtype=dtype
        ).transpose(1, 2, 0)
    targets = event_samples + lag_samples[0]
    # Preserve the original nearest-event-sample convention, including ties.
    # Window alignment depends on its requested start, not half its length.
    starts = np.rint(event_samples) + np.rint(lag_samples[0])
    tolerance = np.maximum(
        clock_tolerance, 8 * np.finfo(float).eps * np.maximum(1.0, np.abs(targets))
    )
    keep = (
        np.isfinite(starts)
        & (targets >= -tolerance)
        & (targets + n_lags - 1 <= signal.shape[0] - 1 + tolerance)
        & (starts >= 0)
        & (starts + n_lags - 1 <= signal.shape[0] - 1)
    )
    if event_epochs is not None and sample_bounds is not None:
        # Rounding the event and lag separately can shift a boundary by a
        # sample. Check the actual indices before reading the signal.
        bounds = sample_bounds[event_epochs]
        keep &= (event_epochs >= 0) & (starts >= bounds[:, 0])
        keep &= starts + n_lags - 1 <= bounds[:, 1]
    valid = np.flatnonzero(keep)
    if n_channels == 0 or valid.size == 0:
        return result, valid
    base = starts[valid].astype(np.intp)
    offsets = np.arange(n_lags)
    batch_size = max(1, _EVENT_MAX_CHUNK_VALUES // max(1, n_lags * n_channels))
    for first in range(0, len(valid), batch_size):
        last = first + batch_size
        indices = base[first:last, None] + offsets[None, :]
        values = np.asarray(signal[indices], dtype=dtype)
        if return_average:
            total += np.nansum(values, axis=0, dtype=accumulator_dtype)
            counts += np.sum(~np.isnan(values), axis=0)
        else:
            result[:, :, valid[first:last]] = values.transpose(1, 2, 0)
    if return_average:
        np.divide(total, counts, out=result, where=counts > 0)
    return result, valid


def _support_intervals(support: EpochArray) -> NDArray[np.float64]:
    data = support.data
    if data is None:
        return np.empty((0, 2))
    intervals = np.asarray(data, dtype=float).reshape(-1, 2)
    if len(intervals) > 1:
        return np.asarray(support.merge().data, dtype=float).reshape(-1, 2)
    return intervals


def _window_epochs(
    events: NDArray[Any],
    start: float,
    stop: float,
    intervals: NDArray[np.float64],
    tolerance: float = 0.0,
) -> NDArray[np.intp]:
    """Find the single interval covering each window, or return -1 for a gap."""
    if len(intervals) == 0:
        return np.full(events.shape, -1, dtype=np.intp)
    # Add lag offsets in the same precision as crossCorr. With float32
    # event times, even a millisecond bin can round back inside support.
    events = np.asarray(events, dtype=np.float64)
    finite = np.isfinite(events)
    times = np.where(finite, events, 0)
    # Allow arithmetic roundoff in the translated bounds as well as any
    # uncertainty from constructing a continuous lag grid.
    slack = tolerance + np.finfo(float).eps * (
        np.abs(times) + max(abs(start), abs(stop))
    )
    left = times + start + slack
    right = times + stop - slack
    if len(intervals) == 1:
        first, last = intervals[0]
        eligible = finite & (left >= first) & (right <= last)
        return np.where(eligible, 0, -1)

    epochs = np.searchsorted(intervals[:, 0], left, side="right") - 1
    eligible = finite & (epochs >= 0) & (right <= intervals[epochs, 1])
    return np.where(eligible, epochs, -1)


def _sampled_support(
    timestamps: NDArray[np.float64], support: EpochArray
) -> NDArray[np.intp] | None:
    """Return inclusive observed sample indices per epoch, or None for a full span."""
    intervals = _support_intervals(support)
    if (
        len(intervals) == 1
        and intervals[0, 0] <= timestamps[0]
        and timestamps[-1] <= intervals[0, 1]
    ):
        return None
    left = np.searchsorted(timestamps, intervals[:, 0], side="left")
    stop = np.searchsorted(timestamps, intervals[:, 1], side="right")
    present = left < stop
    return np.column_stack((left[present], stop[present] - 1))


def event_triggered_average(
    timestamps: NDArray[Any],
    signal: NDArray[Any],
    events: Union[NDArray[Any], List[NDArray[Any]]],
    sampling_rate: Union[float, None] = None,
    window: list[float] = [-0.5, 0.5],
    return_average: bool = True,
    return_pandas: bool = False,
    irregular_sampling: bool = False,
) -> Union[pd.DataFrame, Tuple[Union[NDArray[Any], pd.DataFrame], NDArray[Any]]]:
    """
    Calculates the event-triggered averages of signals in a time window
    relative to the event times of corresponding events for multiple signals.

    Parameters
    ----------
    timestamps : np.ndarray
        A 1D array of timestamps corresponding to the signal samples.
    signal : np.ndarray
        A 2D array of shape (n_samples, n_signals) containing the signal values.
    events : Union[np.ndarray, List[np.ndarray]]
        One or more 1D arrays of event times.
    sampling_rate : Union[float, None], optional
        The sampling rate of the signal. If not provided, it will be calculated
        based on the timestamps.
    window : List[float], optional
        A list containing two elements: the start and stop times relative to an event
        for the half-open interval [start, stop). Default is [-0.5, 0.5].
        Output lags are ``start + arange(n_bins) / sampling_rate``.
    return_average : bool, optional
        Whether to return the average of the event-triggered average. Defaults to True.
        If False, returns the full event-triggered average matrix (n_samples x n_signals x n_events).
    return_pandas : bool, optional
        If True, return the result as a Pandas DataFrame. Default is False.
    irregular_sampling : bool, optional
        If True, indicates that the signal is irregularly sampled and interpolation should be used. Default is False.

    Returns
    -------
    Union[np.ndarray, pd.DataFrame]
        If `return_average` is True, returns the event-triggered averages of the signals
        (n_samples, n_signals) or a Pandas DataFrame if `return_pandas` is True.
        If `return_average` is False, returns the full event-triggered average matrix
        (n_samples, n_signals, n_events).
    np.ndarray
        An array of time lags corresponding to the event-triggered averages.

    Notes
    -----
    - The function filters out events that do not fit within the valid range of the signal
    considering the specified window size.
    - If the `sampling_rate` is not provided, it is calculated based on the timestamps.
    - Regular recordings use nearest-sample extraction: event times and the
      window start offset are rounded to sample indices. Output lags describe
      the requested grid. Set ``irregular_sampling=True`` to interpolate at the
      exact requested times, including on a regular recording. Irregular
      recordings are always interpolated. Missing eventwise windows retain
      NaNs. For compatibility, this helper returns a zero average when no
      events are in range. Use peth with a nelpy object for a NaN average
      when no windows are supported.

    Examples
    --------
    >>> peth_avg, time_lags = event_triggered_average(
    ...    timestamps, signal, events, window=[-0.5, 0.5]
    ... )
    >>> # Get individual event responses
    >>> peth_matrix, time_lags = event_triggered_average(
    ...    timestamps, signal, events, window=[-0.5, 0.5], return_average=False
    ... )
    """
    return _event_triggered_average(
        timestamps,
        signal,
        events,
        sampling_rate,
        window,
        return_average,
        return_pandas,
        irregular_sampling,
        recording_support=None,
    )


def _event_triggered_average(
    timestamps: NDArray[Any],
    signal: NDArray[Any],
    events: NDArray[Any] | list[NDArray[Any]],
    sampling_rate: float | None,
    window: list[float],
    return_average: bool,
    return_pandas: bool,
    irregular_sampling: bool,
    recording_support: EpochArray | None,
) -> pd.DataFrame | tuple[NDArray[Any] | pd.DataFrame, NDArray[Any]]:
    timestamps = np.asarray(timestamps)
    timestamp_precision = float(
        np.finfo(timestamps.dtype).eps
        if timestamps.dtype.kind == "f"
        else np.finfo(float).eps
    )
    timestamps = timestamps.astype(float, copy=False)
    signal = np.asarray(signal)
    events = np.atleast_1d(np.asarray(events, dtype=float))
    if timestamps.ndim != 1 or timestamps.size < 2:
        raise ValueError(
            "timestamps must be a one-dimensional array with at least two samples"
        )
    intervals = np.diff(timestamps)
    if not np.all(np.isfinite(timestamps)) or np.any(intervals <= 0):
        raise ValueError("timestamps must be finite and strictly increasing")
    if signal.ndim == 1:
        signal = signal[:, None]
    if signal.ndim != 2 or signal.shape[0] != timestamps.size:
        raise ValueError("signal must have one row per timestamp")
    if events.ndim != 1:
        raise ValueError("events must be one-dimensional")
    inferred_rate, regular, rate_tolerance = _event_sampling_info(
        timestamps, sampling_rate, timestamp_precision, intervals
    )
    if sampling_rate is None:
        sampling_rate = (
            inferred_rate
            if regular
            else float(1 / stats.mode(intervals, keepdims=True)[0][0])
        )
    time_lags = _event_time_lags(window, sampling_rate, rate_tolerance)
    clock_size = max(abs(timestamps[0]), abs(timestamps[-1]))
    tolerance = 8 * np.finfo(float).eps * max(1.0, clock_size)
    valid_mask = (
        np.isfinite(events)
        & (events + time_lags[0] >= timestamps[0] - tolerance)
        & (events + time_lags[-1] <= timestamps[-1] + tolerance)
    )
    sample_bounds = None
    event_epochs = None
    if recording_support is not None:
        sample_bounds = _sampled_support(timestamps, recording_support)
    if sample_bounds is not None:
        start_lag, final_lag = float(time_lags[0]), float(time_lags[-1])
        clock_step = max(
            float(np.spacing(clock_size)), timestamp_precision * clock_size
        )
        lag_slack = clock_step * sampling_rate * max(abs(start_lag), abs(final_lag))
        edge_tolerance = min(0.25 / sampling_rate, tolerance + lag_slack)
        event_epochs = _window_epochs(
            events, start_lag, final_lag, timestamps[sample_bounds], edge_tolerance
        )
        valid_mask = event_epochs >= 0
    if not np.any(valid_mask):
        if recording_support is not None and events.size:
            warnings.warn(
                f"No events found within recording support. Excluded {events.size} "
                f"of {events.size} PETH events with nonfinite times or incomplete windows.",
                stacklevel=3,
            )
        else:
            warnings.warn("No events found within the valid signal range")
        if not return_average:
            return np.full(
                (len(time_lags), signal.shape[1], len(events)), np.nan
            ), time_lags
        result = np.full(
            (len(time_lags), signal.shape[1]),
            0.0 if recording_support is None else np.nan,
        )
        if return_pandas:
            frame = pd.DataFrame(result, index=time_lags)
            if recording_support is not None:
                frame.attrs["event_indices"] = []
            return frame
        return result, time_lags

    if regular and not irregular_sampling:
        result_matrix, event_indices = _extract_regular_events(
            signal,
            (events - timestamps[0]) * sampling_rate,
            time_lags * sampling_rate,
            return_average=return_average,
            # Relative sample coordinates retain the rounding of the absolute
            # timestamps. The rounded array indices still must be in range.
            clock_tolerance=min(
                0.25,
                timestamp_precision * clock_size * sampling_rate,
            ),
            event_epochs=event_epochs,
            sample_bounds=sample_bounds,
        )
    else:
        result_matrix = np.full((len(time_lags), signal.shape[1], len(events)), np.nan)
        event_indices = np.flatnonzero(valid_mask)
        for event_i in event_indices:
            if event_epochs is None or sample_bounds is None:
                first, last = 0, len(timestamps) - 1
            else:
                first, last = sample_bounds[event_epochs[event_i]]
            targets = np.clip(
                events[event_i] + time_lags, timestamps[first], timestamps[last]
            )
            start = max(
                first, int(np.searchsorted(timestamps, targets[0], side="right")) - 1
            )
            stop = min(
                last + 1,
                int(np.searchsorted(timestamps, targets[-1], side="left")) + 1,
            )
            for channel in range(signal.shape[1]):
                result_matrix[:, channel, event_i] = np.interp(
                    targets, timestamps[start:stop], signal[start:stop, channel]
                )
    if recording_support is not None and event_indices.size < events.size:
        warnings.warn(
            f"Excluded {events.size - event_indices.size} of {events.size} PETH events "
            "with nonfinite times or incomplete recording windows.",
            stacklevel=3,
        )
    if not return_average:
        return result_matrix, time_lags
    result_avg = (
        result_matrix
        if regular and not irregular_sampling
        else bn.nanmean(result_matrix, axis=2)
    )
    if return_pandas:
        frame = pd.DataFrame(
            result_avg, index=time_lags, columns=np.arange(signal.shape[1])
        )
        if recording_support is not None:
            frame.attrs["event_indices"] = event_indices.tolist()
        return frame
    return result_avg, time_lags


def event_triggered_average_fast(
    signal: NDArray[Any],
    events: NDArray[Any],
    sampling_rate: int,
    window: Union[list[float], Tuple[float, float]] = [-0.5, 0.5],
    return_average: bool = True,
    return_pandas: bool = False,
) -> Union[pd.DataFrame, Tuple[NDArray[Any], NDArray[Any]]]:
    """
    Calculate the event-triggered average of a signal.

    Parameters
    ----------
    signal : np.ndarray
        A 2D array of signal data with shape (channels, timepoints).

    events : np.ndarray
        A 1D array of event times.

    sampling_rate : int
        The sampling rate of the signal in Hz.

    window : Union[list, Tuple[float, float]], optional
        A list or tuple specifying the time window (in seconds) to average the signal
        around each event as a half-open interval [start, stop).
        Defaults to [-0.5, 0.5]. Lags have spacing ``1 / sampling_rate``.

    return_average : bool, optional
        Whether to return the average of the event-triggered average. Defaults to True.
        If False, returns the full event-triggered average matrix (channels x timepoints x events).

    return_pandas : bool, optional
        If True, returns the average as a Pandas DataFrame. Defaults to False.

    Returns
    -------
    Union[np.ndarray, pd.DataFrame]
        If `return_average` is True, returns the event-triggered average of the signal
        (channels x timepoints) or a Pandas DataFrame if `return_pandas` is True.
        If `return_average` is False, returns the full event-triggered average matrix (channels x timebins x events).

    np.ndarray
        An array of time lags corresponding to the event-triggered averages.

    Notes
    -----
    - The function filters out events that do not fit within the valid range of the signal
    considering the specified window size.
    - Assumes the signal starts at time 0.
    - Event times and the window start offset are rounded to sample indices,
      preserving nearest-sample extraction on regular recordings. Output lags
      describe the requested grid. Use ``event_triggered_average`` with
      ``irregular_sampling=True`` when exact-time interpolation is needed.
      Output uses floating-point storage so invalid event windows remain NaN.
      Float32/float64 and complex input dtypes are retained; integer inputs use float64.
    """

    signal = np.asarray(signal)
    events = np.atleast_1d(np.asarray(events, dtype=float))
    if signal.ndim != 2 or signal.shape[1] == 0:
        raise ValueError(
            "signal must have shape (channels, timepoints) with nonempty timepoints"
        )
    if events.ndim != 1:
        raise ValueError("events must be one-dimensional")
    time_lags = _event_time_lags(window, sampling_rate)
    # Floating storage is essential: invalid events must remain missing even
    # when the source recording uses an integer dtype.
    samples, _ = _extract_regular_events(
        signal.T,
        events * sampling_rate,
        time_lags * sampling_rate,
        return_average=return_average,
        dtype=(
            signal.dtype
            if np.issubdtype(signal.dtype, np.inexact) and signal.dtype.itemsize >= 4
            else np.dtype(float)
        ),
    )
    if not return_average:
        return samples.transpose(1, 0, 2), time_lags
    result = samples.T
    if return_pandas:
        return pd.DataFrame(
            result.T, index=time_lags, columns=np.arange(signal.shape[0])
        )
    return result, time_lags


# The Gaussian PETH truncates its kernel at this many standard deviations, as
# nelpy.utils.kernel_rate does by default. Each included event must also be
# recorded this far beyond its first and last lags.
_GAUSSIAN_TRUNCATE = 4.0


def _gaussian_peth_lags(
    window: Sequence[float] | None, bin_width: float, n_bins: int
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Return the evaluation grid and its output labels."""
    if window is None:
        if n_bins <= 0:
            raise ValueError("n_bins must be positive")
        # Use the same symmetric, zero-centered layout as crossCorr.
        full_bins = n_bins + int(n_bins % 2 == 0)
        half_lag = (full_bins - 1) * bin_width / 2
        lags = np.linspace(-half_lag, half_lag, full_bins, dtype=np.float64)
        return lags, lags

    if len(window) != 2:
        raise ValueError("window must contain two increasing, finite bounds")
    bounds = np.asarray(window, dtype=np.float64)
    if not np.all(np.isfinite(bounds)) or bounds[0] >= bounds[1]:
        raise ValueError("window must contain two increasing, finite bounds")

    # Find the requested integer indices without constructing a grid from
    # minus the largest absolute lag to plus the largest absolute lag.
    steps = bounds / bin_width
    nearest = np.rint(steps)
    nearest_lags = nearest * bin_width
    alignment_tolerance = (
        np.spacing(np.abs(bounds))
        + np.abs(nearest) * np.spacing(bin_width)
        + np.spacing(np.abs(nearest_lags))
    ) / 2
    on_grid = np.abs(bounds - nearest_lags) <= alignment_tolerance
    start, stop = np.where(on_grid, nearest, steps)
    first, last = int(np.ceil(start)), int(np.floor(stop))
    if first > last:
        raise ValueError("window must contain at least one multiple of bin_width")
    indices = np.arange(first, last + 1)
    lags = np.asarray(indices * bin_width, dtype=np.float64)

    # Match legacy histogram labels where its symmetric grid is aligned and
    # the drift from its arange step is negligible relative to one sample.
    outer = np.argmax(np.abs(bounds))
    if not on_grid[outer]:
        return lags, lags
    legacy_start = -abs(bounds[outer])
    legacy_step = (legacy_start + bin_width) - legacy_start
    labels = np.asarray(
        legacy_start + (indices + abs(int(nearest[outer]))) * legacy_step,
        dtype=np.float64,
    )
    label_tolerance = np.sqrt(np.finfo(np.float64).eps) * bin_width
    if np.any(np.abs(labels - lags) > label_tolerance):
        return lags, lags
    return lags, labels


@jit(nopython=True, cache=True)
def _gaussian_eventwise_unit(
    spikes: NDArray[np.float64],
    times: NDArray[np.float64],
    included_events: NDArray[np.intp],
    first: NDArray[np.intp],
    last: NDArray[np.intp],
    centers: NDArray[np.float64],
    origin: float,
    sigma: float,
    scale: float,
    rates: NDArray[np.float64],
) -> None:
    """Accumulate the truncated Gaussian over each spike's affected lags."""
    reach = _GAUSSIAN_TRUNCATE * sigma
    for event in range(times.size):
        trace = rates[included_events[event]]
        for spike_index in range(first[event], last[event]):
            offset = (spikes[spike_index] - times[event]) - origin
            start = np.searchsorted(centers, offset - reach)
            stop = np.searchsorted(centers, offset + reach, side="right")
            for lag in range(start, stop):
                z = (centers[lag] - offset) / sigma
                trace[lag] += np.exp(-0.5 * z * z) * scale


def _gaussian_spike_peth(
    data: SpikeTrainArray | NDArray[np.float64],
    events: NDArray[Any],
    window: Sequence[float] | None,
    bin_width: float,
    n_bins: int,
    sigma: float,
    support: EpochArray | None,
    *,
    average: bool,
) -> pd.DataFrame | tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Evaluate exact-time Gaussian rates over fully recorded peri-event spans."""
    if np.ndim(sigma) != 0 or not np.isfinite(sigma) or sigma <= 0:
        raise ValueError("gaussian_sigma must be positive and finite")
    if np.ndim(bin_width) != 0 or not np.isfinite(bin_width) or bin_width <= 0:
        raise ValueError("bin_width must be positive and finite")
    lags, labels = _gaussian_peth_lags(window, bin_width, n_bins)

    kernel_rate = getattr(nelpy_utils, "kernel_rate", None)
    if kernel_rate is None:
        raise ImportError(
            "Gaussian PETH requires nelpy with kernel_rate (commit 0baa910 or newer). "
            "Upgrade with: python -m pip install --upgrade --force-reinstall --no-deps "
            "'nelpy @ git+https://github.com/nelpy/nelpy.git'"
        )

    times = np.atleast_1d(np.asarray(events, dtype=float))
    if times.ndim != 1:
        raise ValueError("events must be one-dimensional")
    if isinstance(data, np.ndarray) and support is not None:
        # Let nelpy restrict raw timestamps to the actual recording intervals.
        data = SpikeTrainArray([data], fs=1 / bin_width, support=support)

    # Each sample sums the kernels of every spike within reach of its lag,
    # including spikes outside the window, so a steady rate stays flat up to
    # the window edges. Use only events recorded across that whole span.
    reach = _GAUSSIAN_TRUNCATE * sigma
    span_start, span_stop = lags[0] - reach, lags[-1] + reach
    included_events = np.flatnonzero(np.isfinite(times))
    n_events = times.size
    times = times[included_events]
    if isinstance(data, SpikeTrainArray):
        if data.support.isempty:
            raise ValueError("No fully recorded event windows")
        intervals = data.support.merge().data
        # Find the interval containing the middle of the required span.
        # Relative bounds preserve small offsets on a large recording clock.
        midpoint = times + (lags[0] + (lags[-1] - lags[0]) / 2)
        epochs = np.searchsorted(intervals[:, 0], midpoint, side="right") - 1
        recorded = intervals[epochs]
        recording_lags = recorded - times[:, None]
        required = np.array([span_start, span_stop])
        # Allow half an ULP for each timestamp and the required lag.
        roundoff = (
            np.spacing(np.abs(times[:, None]))
            + np.spacing(np.abs(times[:, None] + required))
            + np.spacing(np.abs(required))
        ) / 2
        valid = (
            (epochs >= 0)
            & (midpoint < recorded[:, 1])
            & (recording_lags[:, 0] <= span_start + roundoff[:, 0])
            & (recording_lags[:, 1] >= span_stop - roundoff[:, 1])
        )
        times = times[valid]
        included_events = included_events[valid]
        spike_trains, fs = data.data, data.fs
    else:
        spike_trains, fs = [np.sort(data)], 1 / bin_width
    if average and times.size == 0:
        raise ValueError(
            "No fully recorded event windows. Each event must be recorded from "
            f"{span_start:g} s to {span_stop:g} s around it, which is "
            f"{_GAUSSIAN_TRUNCATE:g} standard deviations beyond the first and last lags."
        )

    # Gather half a sample beyond the reach so that kernel_rate's truncation,
    # not roundoff here, decides which spikes contribute. Pad the evaluation
    # grid by whole samples so that its bin centers land on the output lags.
    margin = bin_width / 2
    pad = int(np.ceil((reach + margin) / bin_width))
    n_samples = lags.size + 2 * pad
    origin = lags[0] - (pad + 0.5) * bin_width
    gather_start, gather_stop = span_start - margin, span_stop + margin
    search_starts = np.nextafter(times + gather_start, -np.inf)
    search_stops = np.nextafter(times + gather_stop, np.inf)
    if not average:
        # Keep each event trace contiguous during accumulation. The transpose
        # exposes the public time-by-unit-by-event layout without copying.
        rates = np.zeros((len(spike_trains), n_events, lags.size), dtype=float)
        if times.size != n_events:
            excluded = np.ones(n_events, dtype=bool)
            excluded[included_events] = False
            rates[:, excluded, :] = np.nan
        if times.size:
            # Use kernel_rate's padded bin centers so both paths make the same
            # floating-point decision at the inclusive truncation boundary.
            # Construct only the retained part of its linspace grid.
            step = (n_samples * bin_width) / n_samples
            centers = np.asarray(
                np.arange(pad, pad + lags.size) * step + bin_width / 2,
                dtype=np.float64,
            )
            scale = 1 / (
                sigma * np.sqrt(2 * np.pi) * erf(_GAUSSIAN_TRUNCATE / np.sqrt(2))
            )
            for unit_index, unit in enumerate(spike_trains):
                spikes = np.asarray(unit, dtype=float)
                if spikes.size == 0:
                    continue
                first = np.searchsorted(spikes, search_starts)
                last = np.searchsorted(spikes, search_stops, side="right")
                _gaussian_eventwise_unit(
                    spikes,
                    times,
                    included_events,
                    first,
                    last,
                    centers,
                    origin,
                    sigma,
                    scale,
                    rates[unit_index],
                )
        return rates.transpose(2, 0, 1), labels

    event_indices = np.arange(times.size)
    aligned = []
    for unit in spike_trains:
        spikes = np.asarray(unit, dtype=float)
        first = np.searchsorted(spikes, search_starts)
        last = np.searchsorted(spikes, search_stops, side="right")
        spike_index, event_index = _sync_fill_indices(
            first, last, event_indices, int(np.sum(last - first))
        )
        offsets = spikes[spike_index] - times[event_index]
        offsets = offsets[(offsets >= gather_start) & (offsets <= gather_stop)]
        aligned.append(np.sort(offsets - origin))

    # A sum of kernels is linear, so pool aligned spikes before evaluating the
    # rate. The denominator includes every recorded event, even silent ones.
    # The extra half sample keeps roundoff from dropping the last full bin.
    pooled = SpikeTrainArray(
        aligned, support=EpochArray([0, (n_samples + 0.5) * bin_width]), fs=fs
    )
    rate = kernel_rate(
        pooled,
        ds=bin_width,
        sigma=sigma,
        truncate=_GAUSSIAN_TRUNCATE,
        edge_correction=False,
    )
    values = rate.data[:, pad : pad + lags.size] / times.size
    result = pd.DataFrame(values.T, index=labels)
    result.attrs["event_indices"] = included_events.tolist()
    return result


def peth(
    data,
    events: NDArray[Any],
    window: Union[list[float], None] = None,
    bin_width: float = 0.002,
    n_bins: int = 100,
    average: bool = True,
    *,
    gaussian_sigma: float | None = None,
    support: EpochArray | None = None,
) -> Union[pd.DataFrame, Tuple[NDArray[Any], NDArray[Any]]]:
    """
    Compute peri-event time histogram (PETH) for nelpy data objects or numpy arrays.

    This is a high-level function that handles multiple data types and automatically
    computes the appropriate PETH based on the input data type. For point process data
    (spikes/events), it computes firing rates (Hz). For continuous data (analog signals),
    it computes event-triggered averages.

    Parameters
    ----------
    data : nelpy object or np.ndarray
        Data can be:
        - AnalogSignalArray: continuous signals
        - PositionArray: 2D/3D position data (x, y, [z] coordinates)
        - SpikeTrainArray: spike trains
        - BinnedSpikeTrainArray: binned spike trains
        - EventArray: event times
        - BinnedEventArray: binned events
        - np.ndarray: array of spike times (object array) or continuous signal
    events : np.ndarray
        1D array of event times to align data to.
    window : list, optional
        Time window around events [start, end] in seconds.
        If None, uses symmetric window based on n_bins and bin_width.
        For point process data, the bins are centered on the multiples of
        `bin_width` inside the window.
    bin_width : float, optional
        Width of time bins in seconds (default 0.002).
    n_bins : int, optional
        Number of bins (default 100). Ignored if window is specified.
        For point process data, an even n_bins gets one more bin so that a
        bin is centered on zero.
    average : bool, optional
        If True (default), returns averaged PETH across all events as DataFrame.
        If False, returns event-wise PETH matrix and time bins array.
    gaussian_sigma : float, optional
        Positive standard deviation of a Gaussian kernel in seconds. Available
        for ``SpikeTrainArray`` inputs and one-dimensional real-valued
        NumPy arrays of spike times for a single unit. Evaluates the rate at
        multiples of ``bin_width`` within ``window``, including endpoints
        on the grid. When the outer bound is a multiple of ``bin_width``,
        the output uses the histogram labels at those lags if their rounding
        drift is negligible. The Gaussian grid retains endpoint samples even
        when histogram mode drops them. Off-grid windows use the exact lag grid
        and can have different labels from the histogram. With ``window``
        omitted, an even ``n_bins`` gives the same ``n_bins + 1`` lags
        as the histogram and an odd ``n_bins`` gives ``n_bins`` lags.
        Each sample uses every spike within four standard deviations of its
        lag, including spikes outside ``window``. The default, None, uses the
        histogram for point-process data.
    support : EpochArray, optional
        Recording intervals in seconds for NumPy spike times when using
        ``gaussian_sigma``. If omitted, every event is assumed to be recorded
        across its lags and the kernel's reach beyond them, including events
        with no spikes. SpikeTrainArray inputs use their own recording support.

    Returns
    -------
    pd.DataFrame or Tuple[np.ndarray, np.ndarray]
        If average=True:
            DataFrame with time bins as index and each series/signal as columns.
            Values are rates (Hz) for point process data or averaged
            signal values for continuous data.
            For nelpy inputs and Gaussian mode, ``result.attrs["event_indices"]`` gives the
            zero-based positions of the events used in the average, in input
            order. This includes fully recorded silent events and excludes
            nonfinite events and events without full recording support.
        If average=False:
            Tuple of (peth_matrix, time_bins) where:
            - peth_matrix: 3D array with shape (n_time_bins, n_signals, n_events)
            - time_bins: 1D array of time bin centers

            Point-process matrices contain rates in Hz. The event axis follows
            the input order. For nelpy inputs and Gaussian mode, nonfinite
            events and events without full recording support have NaN slices.
            Fully recorded silent spike windows have zero rates.

    Examples
    --------
    >>> from nelpy import EpochArray
    >>> # Use the actual recording intervals, including periods without spikes.
    >>> # recording_intervals contains one [start, stop] pair in seconds per segment.
    >>> st, _ = loading.load_spikes(basepath, support=EpochArray(recording_intervals))
    >>> ripples = loading.load_ripples_events(basepath, return_epoch_array=True)
    >>> peth_df = peth(st, ripples.starts, window=[-0.5, 0.5], bin_width=0.01)

    >>> # Evaluate a Gaussian with 20 ms width every 10 ms, at the same lags
    >>> rate_df = peth(st, ripples.starts, window=[-0.5, 0.5], bin_width=0.01,
    ...                gaussian_sigma=0.02)
    >>> rate_df.index.equals(peth_df.index)
    True

    >>> # Get event-wise matrix for detailed analysis
    >>> peth_matrix, time_bins = peth(st, ripples.starts, window=[-0.5, 0.5],
    ...                               bin_width=0.01, average=False)
    >>> # peth_matrix.shape: (n_time_bins, n_units, n_events)
    >>> # Can now analyze individual events
    >>> strong_events = peth_matrix.sum(axis=(0,1)) > threshold

    >>> # With AnalogSignalArray
    >>> import numpy as np
    >>> from nelpy import AnalogSignalArray
    >>> timestamps = np.linspace(0, 5, 100)
    >>> signal = np.vstack([
    ...     np.sin(2 * np.pi * timestamps),
    ...     np.cos(2 * np.pi * timestamps),
    ... ])
    >>> lfp = AnalogSignalArray(timestamps=timestamps, data=signal)
    >>> events = np.array([1.0, 2.0, 3.0])
    >>> peth_df = peth(lfp, events, window=[-0.2, 0.2])

    >>> # Get event-wise continuous data
    >>> lfp_matrix, time_lags = peth(lfp, events, window=[-0.2, 0.2], average=False)

    >>> # With PositionArray
    >>> from nelpy import PositionArray
    >>> x_pos = np.sin(2 * np.pi * timestamps)
    >>> y_pos = np.cos(2 * np.pi * timestamps)
    >>> position = PositionArray(timestamps=timestamps, data=np.vstack([x_pos, y_pos]))
    >>> peth_df = peth(position, events, window=[-0.5, 0.5])

    >>> # With numpy array
    >>> spikes = np.array([spike_train_1, spike_train_2], dtype=object)
    >>> peth_df = peth(spikes, events, window=[-0.5, 0.5])

    >>> # Gaussian rate for one unit, with recording support supplied separately
    >>> rate_df = peth(np.asarray(spike_train_1), events, window=[-0.5, 0.5],
    ...                gaussian_sigma=0.02, support=EpochArray(recording_intervals))

    Notes
    -----
    - The default point-process path uses crossCorr to compute firing rates.
    - Gaussian rates use kernels truncated at four standard deviations.
      The averaged path pools the aligned spikes for ``nelpy.utils.kernel_rate``.
      Each sample sums the kernels of every spike within reach of its lag,
      including spikes just outside ``window``, so a stationary rate stays flat
      at the window edges without edge correction. Recording support must
      cover the lags plus four standard deviations on each side. With
      ``average=True``, events that fail this check are omitted and a ValueError
      is raised if none qualify. Supply the actual recording intervals so silent
      stretches before the first spike and after the last spike count as recorded. A
      narrow kernel can fall between output samples. Reduce ``bin_width`` when
      more samples are needed to resolve the shape of the rate curve.
    - For continuous data (analog signals), uses event_triggered_average
        - For continuous data, output resolution follows the signal sampling rate;
            `bin_width` is ignored unless you resample beforehand
        - For continuous data, lags cover the half-open window [start, stop) as
            ``start + arange(n) / sampling_rate``, for symmetric and asymmetric
            windows alike
        - For numpy/object arrays of spike times, each spike train must be sorted in
            ascending order (crossCorr assumes sorted targets)
    - Returns rates in Hz for point process data
    - Histogram and continuous PETHs for nelpy objects use their recording
      support. The complete selected bins (histogram) or requested sample lags
      (continuous) must fit in one recorded interval. Continuous interpolation
      stays within that interval. Unsupported events are omitted from averages
      and retain their input positions as NaN in eventwise results. An average
      with no supported events contains NaN. Requiring a complete window keeps
      the same support-eligible events at each lag. For a spike train restricted
      to NREM, a window with bin centers at -1 to +1 s and 10 ms bins requires
      recording support from -1.005 to +1.005 s relative to the event. Selecting
      NREM event times alone uses the spike train's original recording support.
      Histogram and continuous PETHs warn when events are excluded. Nelpy can
      infer support from the first and last spike, or split continuous support
      at dropped samples. Supply the actual recording intervals when creating
      the nelpy object if that inference does not describe the recording.
    - Handles both regular and irregularly sampled continuous data
    - Continuous PETHs normally use the median timestamp interval. When
        timestamp precision obscures the sample grid, the elapsed span of a
        recorded stretch establishes the cadence if it also fits the other
        timestamps. This preserves whole-sample counts and fractional window
        endpoints on large absolute clocks.

    See Also
    --------
    compute_psth : Lower-level PSTH computation for numpy arrays
    event_triggered_average : Event-triggered averaging for continuous signals
    crossCorr : Cross-correlogram computation
    """

    support_error = "support is only accepted for NumPy spike times with gaussian_sigma"
    if gaussian_sigma is not None:
        if isinstance(data, SpikeTrainArray):
            if support is not None:
                raise ValueError(support_error)
        elif (
            isinstance(data, np.ndarray) and data.ndim == 1 and data.dtype.kind in "fiu"
        ):
            data = np.asarray(data, dtype=float)
            if not np.all(np.isfinite(data)):
                raise ValueError("NumPy spike times must be finite")
            if support is not None and not isinstance(support, EpochArray):
                raise TypeError("support must be a nelpy EpochArray")
        else:
            raise TypeError(
                "gaussian_sigma requires a SpikeTrainArray or a 1-D real NumPy array"
            )
        return _gaussian_spike_peth(
            data,
            events,
            window,
            bin_width,
            n_bins,
            gaussian_sigma,
            support,
            average=average,
        )
    if support is not None:
        raise ValueError(support_error)

    # Determine data type and extract spike/signal data
    is_continuous = False
    timestamps: NDArray[Any] | None = None
    signal: NDArray[Any] | None = None
    spike_data: NDArray[Any] | None = None
    t: NDArray[Any] | None = None
    recording_support: EpochArray | None = None

    if isinstance(
        data,
        (AnalogSignalArray, PositionArray, BinnedSpikeTrainArray, BinnedEventArray),
    ):
        # Continuous signal data (includes position and binned spike/event data)
        is_continuous = True

        # Use bin_centers for binned data, abscissa_vals for others
        if isinstance(data, (BinnedSpikeTrainArray, BinnedEventArray)):
            timestamps = data.bin_centers
        else:
            timestamps = data.abscissa_vals

        recording_support = data.support
        signal = data.data.T  # transpose to (n_samples, n_signals)
        # Use n_signals if available (AnalogSignalArray/PositionArray), otherwise n_series (BinnedSpikeTrainArray)
        n_series = getattr(
            data, "n_series", getattr(data, "n_signals", data.data.shape[0])
        )

    elif isinstance(data, (SpikeTrainArray, EventArray)):
        # Point process data - extract spike times
        is_continuous = False
        recording_support = data.support
        spike_data = data.data
        n_series = len(spike_data)

    elif isinstance(data, np.ndarray):
        # Numpy array - determine if continuous or point process
        if data.dtype == object:
            # Object array - assume point process
            is_continuous = False
            spike_data = data
            n_series = len(spike_data)
        else:
            # Regular array - could be continuous or point process
            # If 2D, assume continuous; if 1D, assume point process
            if data.ndim == 2:
                # Continuous data
                is_continuous = True
                # Need timestamps - if not provided, we can't use event_triggered_average
                # Fall back to treating as point process
                raise ValueError(
                    "For continuous numpy arrays, please use AnalogSignalArray or provide "
                    "timestamps separately via event_triggered_average function."
                )
            else:
                # 1D array - single point process
                is_continuous = False
                spike_data = np.array([data], dtype=object)
                n_series = 1
    else:
        raise TypeError(
            f"Unsupported data type: {type(data)}. "
            "Must be AnalogSignalArray, PositionArray, SpikeTrainArray, BinnedSpikeTrainArray, "
            "EventArray, BinnedEventArray, or np.ndarray"
        )

    # Compute PETH based on data type
    if is_continuous:
        # Continuous data - use event_triggered_average
        if timestamps is None or signal is None:
            raise ValueError("Continuous data requires timestamps and signal values.")
        if window is None:
            half_span = (n_bins * bin_width) / 2
            window = [-half_span, half_span]

        window, sampling_rate, interpolate = _continuous_peth_grid(window, timestamps)

        return cast(
            pd.DataFrame | tuple[NDArray[Any], NDArray[Any]],
            _event_triggered_average(
                timestamps,
                signal,
                events,
                sampling_rate=sampling_rate,
                window=window,
                return_average=average,
                return_pandas=average,
                irregular_sampling=interpolate,
                recording_support=recording_support,
            ),
        )

    else:
        # Point process data
        if spike_data is None:
            raise ValueError("Point-process data requires spike timestamps.")
        lag_grid = None
        if average or recording_support is not None:
            lag_grid = _peth_lags(window, bin_width, n_bins)
        eligible = None
        n_events = len(events)
        if recording_support is not None and lag_grid is not None:
            lags, inside = lag_grid
            events = np.asarray(events)
            if events.ndim != 1:
                raise ValueError("events must be one-dimensional")
            first, stop, _ = inside.indices(len(lags))
            # crossCorr's actual bin edges bound the recorded exposure.
            start_edge = (first - len(lags) / 2) * float(bin_width)
            stop_edge = (stop - len(lags) / 2) * float(bin_width)
            intervals = _support_intervals(recording_support)
            # A single recording span and fully interior events are common.
            # Check their extremes before building an event-by-event mask.
            first_event = float(events.min()) if n_events else np.inf
            last_event = float(events.max()) if n_events else -np.inf
            if not (
                len(intervals) == 1
                and isfinite(first_event)
                and isfinite(last_event)
                and first_event + start_edge >= intervals[0, 0]
                and last_event + stop_edge <= intervals[0, 1]
            ):
                recorded = _window_epochs(events, start_edge, stop_edge, intervals) >= 0
                if not np.all(recorded):
                    eligible = np.flatnonzero(recorded)
                    events = events[eligible]
                    warnings.warn(
                        f"Excluded {n_events - events.size} of {n_events} histogram "
                        "PETH events with nonfinite timestamps or incomplete recording "
                        "support. Check the event times and recording support, or use a "
                        "shorter PETH window.",
                        UserWarning,
                        stacklevel=2,
                    )
        if average:
            # Use crossCorr to average only the supported events.
            assert lag_grid is not None
            lags, inside = lag_grid
            times = lags[inside]
            rates = np.empty((len(times), n_series))
            if recording_support is not None and len(events) == 0:
                rates.fill(np.nan)
            else:
                for i, s in enumerate(spike_data):
                    # Ensure spike times are float64
                    if len(s) > 0:
                        s = np.asarray(s, dtype=np.float64)
                    else:
                        s = np.array([], dtype=np.float64)
                    rates[:, i] = crossCorr(events, s, bin_width, len(lags))[inside]
            averaged = pd.DataFrame(rates, index=times)
            if recording_support is not None:
                averaged.attrs["event_indices"] = (
                    list(range(n_events)) if eligible is None else eligible.tolist()
                )
            return averaged
        else:
            # Use peth_matrix for event-wise PETH; it keeps the bins inside
            # the window. Build matrix for each spike train:
            # (n_time_bins, n_signals, n_events)
            aligned = None
            window_arg = None if window is None else (window[0], window[1])

            for i, s in enumerate(spike_data):
                # Ensure spike times are float64
                if len(s) > 0:
                    s = np.asarray(s, dtype=np.float64)
                else:
                    s = np.array([], dtype=np.float64)

                # peth_matrix returns (n_time_bins, n_events)
                H, t = peth_matrix(
                    s, events, bin_width=bin_width, n_bins=n_bins, window=window_arg
                )
                # Fill one output as we go instead of retaining every unit's
                # histogram and then copying them all into a second array.
                if aligned is None:
                    if n_series == 1 and eligible is None:
                        return H[:, None, :], t
                    aligned = np.empty((len(t), n_series, n_events))
                    if eligible is not None:
                        aligned.fill(np.nan)
                if eligible is None:
                    aligned[:, i, :] = H
                else:
                    aligned[:, i, eligible] = H

            if aligned is None or t is None:
                raise ValueError("Point-process data requires at least one series.")
            return aligned, t


def count_in_interval(
    data: NDArray[Any],
    event_starts: NDArray[Any],
    event_stops: NDArray[Any],
    par_type: str = "counts",
) -> NDArray[Any]:
    """
    Count discrete-time events in specified intervals and return a matrix where each
    column represents counts for each discrete-time event series over given epochs.

    Parameters
    ----------
    data : np.ndarray
        A jagged array where each element contains discrete-time events times for
        a series (e.g. spike times for a neuron). (n series x variable length event times).

    event_starts : np.ndarray
        A 1D array containing the start times of events.

    event_stops : np.ndarray
        A 1D array containing the stop times of events.

    par_type : str, optional
        The type of count calculation to perform:
        - 'counts': returns raw counts of spikes in the intervals.
        - 'binary': returns a binary matrix indicating presence (1) or absence (0) of spikes.
        - 'rate': returns the firing rate calculated as counts divided by the interval duration.
        Defaults to 'binary'.

    Returns
    -------
    np.ndarray
        A 2D array (n series x n epochs) where each column shows the counts
        (or binary values or rates) per series for each epoch.

    Examples
    --------
    >>> import numpy as np
    >>> # Create spike trains for 3 units with different spike times
    >>> unit_1_spikes = np.array([0.1, 0.3, 0.5, 1.2, 1.8])
    >>> unit_2_spikes = np.array([0.2, 0.8, 1.5])
    >>> unit_3_spikes = np.array([0.05, 0.4, 0.9, 1.1])
    >>> st = np.array([unit_1_spikes, unit_2_spikes, unit_3_spikes], dtype=object)
    >>> # Define two events with their start and stop times
    >>> event_starts = np.array([0.0, 1.0])
    >>> event_stops = np.array([0.7, 2.0])
    >>> # Count spikes in each interval
    >>> counts = count_in_interval(st, event_starts, event_stops, par_type='counts')
    >>> print(counts)
    [[3. 2.]
     [1. 1.]
     [2. 1.]]
    >>> # Get binary presence/absence
    >>> binary = count_in_interval(st, event_starts, event_stops, par_type='binary')
    >>> print(binary)
    [[1. 1.]
     [1. 1.]
     [1. 1.]]
    >>> # Calculate firing rates
    >>> rates = count_in_interval(st, event_starts, event_stops, par_type='firing_rate')
    >>> print(rates)
    [[4.28571429 2.   ]
     [1.42857143 1.   ]
     [2.85714286 1.   ]]
    """
    # convert to numpy array
    event_starts, event_stops = np.array(event_starts), np.array(event_stops)

    # initialize matrix
    unit_mat = np.zeros((len(data), (len(event_starts))))

    # loop over units and bin spikes into epochs
    for i, s in enumerate(data):
        idx1 = np.searchsorted(s, event_starts, "right")
        idx2 = np.searchsorted(s, event_stops, "left")
        unit_mat[i, :] = idx2 - idx1

    par_type_funcs = {
        "counts": lambda x: x,
        "binary": lambda x: (x > 0) * 1,
        "firing_rate": lambda x: x / (event_stops - event_starts),
    }
    calc_func = par_type_funcs[par_type]
    unit_mat = calc_func(unit_mat)

    return unit_mat


# the function name "get_participation" is depreciated, but kept for backwards compatibility
get_participation = count_in_interval


def get_rank_order(
    st: SpikeTrainArray,  # Assuming 'nelpy.array' is a custom type
    epochs: EpochArray,
    method: str = "peak_fr",  # 'first_spike' or 'peak_fr'
    ref: str = "cells",  # 'cells' or 'epoch'
    padding: float = 0.05,
    dt: float = 0.001,
    sigma: float = 0.01,
    min_units: int = 5,
) -> Tuple[NDArray[Any], NDArray[Any]]:
    """
    Calculate the rank order of spike trains within specified epochs.

    Parameters
    ----------
    st : np.ndarray or nelpy.array
        Spike train data. Can be a nelpy array containing spike times.

    epochs : nelpy.EpochArray
        An object containing the epochs (windows) in which to calculate the rank order.

    method : str, optional
        Method to calculate rank order. Choices are 'first_spike' or 'peak_fr'.
        Defaults to 'peak_fr'.

    ref : str, optional
        Reference frame for rank order. Choices are 'cells' or 'epoch'.
        Defaults to 'cells'.

    padding : float, optional
        Padding (in seconds) to apply to the epochs. Defaults to 0.05 seconds.

    dt : float, optional
        Bin width (in seconds) for finding relative time in the epoch reference.
        Defaults to 0.001 seconds.

    sigma : float, optional
        Smoothing sigma (in seconds) for the 'peak_fr' method. Defaults to 0.01 seconds.

    min_units : int, optional
        Minimum number of active units required to compute the rank order. Defaults to 5.

    Returns
    -------
    median_rank : np.ndarray
        The median rank order across all epochs, normalized between 0 and 1.

    rank_order : np.ndarray
        A 2D array of rank orders, where each column corresponds to an epoch,
        and each row corresponds to a cell, normalized between 0 and 1.

    Examples
    --------
    >>> st, _ = loading.load_spikes(basepath, putativeCellType='Pyr')
    >>> forward_replay = nel.EpochArray(np.array([starts, stops]).T)
    >>> median_rank, rank_order = get_rank_order(st, forward_replay)
    """
    # filter out specific warnings
    warnings.filterwarnings(
        "ignore", message="ignoring events outside of eventarray support"
    )
    warnings.filterwarnings("ignore", message="Mean of empty slice")

    if method not in ["first_spike", "peak_fr"]:
        raise Exception("method " + method + " not implemented")
    if ref not in ["cells", "epoch"]:
        raise Exception("ref " + ref + " not implemented")

    def get_min_ts(st_temp):
        min_ts = []
        for ts in st_temp.data:
            # nan if no spikes
            if len(ts) == 0:
                min_ts.append(np.nan)
            else:
                min_ts.append(np.nanmin(ts))
        return min_ts

    def rank_order_first_spike(st_epoch, epochs, dt, min_units, ref):
        # set up empty matrix for rank order
        rank_order = np.ones([st_epoch.data.shape[0], epochs.n_intervals]) * np.nan

        unit_id = np.arange(st_epoch.data.shape[0])
        st_epoch._abscissa.support = epochs

        # iter over every event
        for event_i, st_temp in enumerate(st_epoch):
            if ref == "cells":
                # get firing order
                idx = np.array(st_temp.get_event_firing_order()) - 1
                # reorder unit ids by order and remove non-active
                units = unit_id[idx][st_temp.n_events[idx] > 0]
                # how many are left?
                nUnits = len(units)

                if nUnits < min_units:
                    rank_order[:, event_i] = np.nan
                else:
                    # arange 1 to n units in order of units
                    rank_order[units, event_i] = np.arange(nUnits)
                    # normalize by n units
                    rank_order[units, event_i] = rank_order[units, event_i] / nUnits
            elif ref == "epoch":
                # find first spike time for each cell
                min_ts = get_min_ts(st_temp)
                # make time stamps for interpolation
                epoch_ts = np.arange(epochs[event_i].start, epochs[event_i].stop, dt)
                # make normalized range 0-1
                norm_range = np.linspace(0, 1, len(epoch_ts))
                # get spike order relative to normalized range
                if len(min_ts) < min_units:
                    rank_order[:, event_i] = np.nan
                else:
                    rank_order[:, event_i] = np.interp(min_ts, epoch_ts, norm_range)
        return rank_order

    def rank_order_fr(st, epochs, dt, sigma, min_units, ref):
        # set up empty matrix for rank order
        rank_order = np.zeros([st.data.shape[0], epochs.n_intervals]) * np.nan

        unit_id = np.arange(st.data.shape[0])

        edges = split_epoch_by_width(epochs.data, dt)

        z_t = count_in_interval(st.data, edges[:, 0], edges[:, 1], par_type="counts")
        interval_result = in_intervals(edges[:, 0], epochs.data, return_interval=True)
        if isinstance(interval_result, tuple):
            interval_id = interval_result[1]
        else:
            interval_id = interval_result

        # iter over epochs
        for event_i, epochs_temp in enumerate(epochs):
            # smooth spike train in order to estimate peak
            # z_t_temp.smooth(sigma=sigma, inplace=True)
            z_t_temp = z_t[:, interval_id == event_i]
            # smooth spike train in order to estimate peak
            z_t_temp = gaussian_filter1d(z_t_temp, sigma / dt, axis=1)
            if ref == "cells":
                # find loc of each peak and get sorted idx of active units
                idx = np.argsort(np.argmax(z_t_temp, axis=1))
                # reorder unit ids by order and remove non-active
                units = unit_id[idx][np.sum(z_t_temp[idx, :] > 0, axis=1) > 0]

                nUnits = len(units)

                if nUnits < min_units:
                    rank_order[:, event_i] = np.nan
                else:
                    # arange 1 to n units in order of units
                    rank_order[units, event_i] = np.arange(nUnits)
                    # normalize by n units
                    rank_order[units, event_i] = rank_order[units, event_i] / nUnits
            elif ref == "epoch":
                # iterate over each cell
                for cell_i, unit in enumerate(z_t_temp):
                    # if the cell is not active apply nan
                    if not np.any(unit > 0):
                        rank_order[cell_i, event_i] = np.nan
                    else:
                        # calculate normalized rank order (0-1)
                        rank_order[cell_i, event_i] = np.argmax(unit) / len(unit)
        return rank_order

    # expand epochs by padding amount
    epochs = epochs.expand(padding)

    # check if no active cells
    if st.n_active == 0:
        return np.tile(np.nan, st.data.shape), np.tile(
            np.nan, (st.data.shape[0], epochs.n_intervals)
        )

    # check if there are any spikes in the epoch
    st_epoch = count_in_interval(
        st.data, epochs.starts, epochs.stops, par_type="counts"
    )

    # if no spikes in epoch, break out
    if (st_epoch == 0).all():
        return np.tile(np.nan, st.data.shape), np.tile(
            np.nan, (st.data.shape[0], epochs.n_intervals)
        )

    # set up empty matrix for rank order
    if method == "peak_fr":
        rank_order = rank_order_fr(st, epochs, dt, sigma, min_units, ref)
    elif method == "first_spike":
        rank_order = rank_order_first_spike(st[epochs], epochs, dt, min_units, ref)
    else:
        raise Exception("method " + method + " not implemented")

    return np.nanmedian(rank_order, axis=1), rank_order


def count_events(
    events: NDArray[Any], time_ref: NDArray[Any], time_range: Tuple[float, float]
) -> NDArray[Any]:
    """
    Count the number of events that occur within a given time range after each reference event.

    Parameters
    ----------
    events : np.ndarray
        A 1D array of event times.
    time_ref : np.ndarray
        A 1D array of reference times.
    time_range : tuple of (float, float)
        A tuple containing the start and end times of the time range.

    Returns
    -------
    counts : np.ndarray
        A 1D array of event counts, one for each reference time (same length as time_ref).
    """
    # Initialize an array to store the event counts
    counts = np.zeros_like(time_ref)

    # Iterate over the reference times
    for i, r in enumerate(time_ref):
        # Check if any events occur within the time range
        idx = (events > r + time_range[0]) & (events < r + time_range[1])
        # Increment the event count if any events are found
        counts[i] = len(events[idx])

    return counts


@jit(nopython=True)
def relative_times(
    t: NDArray[Any], intervals: NDArray[Any], values: NDArray[Any] = np.array([0, 1])
) -> Tuple[NDArray[Any], NDArray[Any]]:
    """
    Calculate relative times and interval IDs for a set of time points.

    Parameters
    ----------
    t : np.ndarray
        An array of time points.
    intervals : np.ndarray
        An array of time intervals, represented as pairs of start and end times.
    values : np.ndarray, optional
        An array of values to assign to interval bounds. The default is [0,1].

    Returns
    -------
    rt : np.ndarray
        An array of relative times, one for each time point (same len as t).
    intervalID : np.ndarray
        An array of interval IDs, one for each time point (same len as t).

    Examples
    --------
    >>> t = np.array([0, 1, 2, 3, 4, 5, 6, 7, 8, 9])
    >>> intervals = np.array([[1, 3], [4, 6], [7, 9]])
    >>> relative_times(t, intervals)
        (array([nan, 0. , 0.5, 1. , 0. , 0.5, 1. , 0. , 0.5, 1. ]),
        array([nan,  0.,  0.,  0.,  1.,  1.,  1.,  2.,  2.,  2.]))

    >>> t = np.array([0, 1, 2, 3, 4, 5, 6, 7, 8, 9])
    >>> intervals = np.array([[1, 3], [4, 6], [7, 9]])
    >>> values = np.array([0, 2*np.pi])
    >>> relative_times(t, intervals, values)
        (array([       nan, 0.        , 3.14159265, 6.28318531, 0.        ,
                3.14159265, 6.28318531, 0.        , 3.14159265, 6.28318531]),
        array([nan,  0.,  0.,  0.,  1.,  1.,  1.,  2.,  2.,  2.]))

    Notes
    -----
    Intervals are defined as pairs of start and end times. The relative time is the time
    within the interval, normalized to the interval duration. The interval ID is the index
    of the interval in the intervals array. The values array can be used to assign a value
    to each interval.

    By Ryan H, based on RelativeTimes.m by Ralitsa Todorova

    """

    rt = np.zeros(len(t), dtype=np.float64) * np.nan
    intervalID = np.zeros(len(t), dtype=np.float64) * np.nan

    start_times = intervals[:, 0]
    end_times = intervals[:, 1]
    values_diff = values[1] - values[0]
    intervals_diff = end_times - start_times
    intervals_scale = values_diff / intervals_diff

    for i in range(len(t)):
        idx = np.searchsorted(start_times, t[i])
        if idx > 0 and t[i] <= end_times[idx - 1]:
            interval_i = idx - 1
        elif idx < len(start_times) and t[i] == start_times[idx]:
            interval_i = idx
        else:
            continue

        scale = intervals_scale[interval_i]
        rt[i] = ((t[i] - start_times[interval_i]) * scale) + values[0]
        intervalID[i] = interval_i

    return rt, intervalID


def nearest_event_delay(
    ts_1: NDArray[Any], ts_2: NDArray[Any]
) -> Tuple[NDArray[Any], NDArray[Any], NDArray[Any]]:
    """
    Return for each timestamp in ts_1 the nearest timestamp in ts_2 and the delay between the two.

    Parameters
    ----------
    ts_1 : np.ndarray
        1D array of timestamps.
    ts_2 : np.ndarray
        1D array of timestamps (must be monotonically increasing).

    Returns
    -------
    nearest_ts : np.ndarray
        Nearest timestamps in ts_2 for each timestamp in ts_1.
    delays : np.ndarray
        Delays between ts_1 and nearest_ts.
    nearest_index : np.ndarray
        Index of nearest_ts in ts_2.

    Raises
    ------
    ValueError
        If ts_1 or ts_2 are empty or not monotonically increasing.

    Notes
    -----
    Both ts_1 and ts_2 must be monotonically increasing arrays of timestamps.
    """
    ts_1, ts_2 = np.array(ts_1), np.array(ts_2)

    if not np.all(np.diff(ts_2) > 0):
        raise ValueError("ts_2 must be monotonically increasing")

    if not np.all(np.diff(ts_1) > 0):
        raise ValueError("ts_1 must be monotonically increasing")
    # check if empty
    if len(ts_1) == 0:
        raise ValueError("ts_1 is empty")
    if len(ts_2) == 0:
        raise ValueError("ts_2 is empty")

    # Use searchsorted to find the indices where elements of ts_1 should be inserted
    nearest_indices = np.searchsorted(ts_2, ts_1, side="left")

    # Calculate indices for the elements before and after the insertion points
    before = np.maximum(nearest_indices - 1, 0)
    after = np.minimum(nearest_indices, len(ts_2) - 1)

    # Determine the nearest timestamp for each element in ts_1
    nearest_ts = np.where(
        np.abs(ts_1 - ts_2[before]) < np.abs(ts_1 - ts_2[after]),
        ts_2[before],
        ts_2[after],
    )

    # Calculate delays between ts_1 and nearest_ts
    delays = ts_1 - nearest_ts

    # Find the nearest_index using the absolute difference
    absolute_diff_before = np.abs(ts_1 - ts_2[before])
    absolute_diff_after = np.abs(ts_1 - ts_2[after])
    nearest_index = np.where(absolute_diff_before < absolute_diff_after, before, after)

    return nearest_ts, delays, nearest_index


def event_spiking_threshold(
    spikes: SpikeTrainArray,
    events: NDArray[Any],
    window: Sequence[float] = (-0.5, 0.5),
    event_size: float = 0.1,
    spiking_thres: float = 0,
    binsize: float = 0.01,
    sigma: float = 0.02,
    min_units: int = 6,
    show_fig: bool = False,
) -> NDArray[Any]:
    """
    event_spiking_threshold: filter events based on spiking threshold

    Parameters
    ----------
    spikes : nel.SpikeTrainArray
        Spike train array of neurons.
    events : np.ndarray
        Event times in seconds.
    window : list of float, optional
        Time window (in seconds) to compute event-triggered average, by default [-0.5, 0.5].
    event_size : float, optional
        Time window (in seconds) around event to measure firing response, by default 0.1.
    spiking_thres : float, optional
        Spiking threshold in z-score units, by default 0.
    binsize : float, optional
        Bin size (in seconds) for time-binning the spike trains, by default 0.01.
    sigma : float, optional
        Standard deviation (in seconds) for Gaussian smoothing of spike counts, by default 0.02.
    min_units : int, optional
        Minimum number of units required to compute event-triggered average, by default 6.
    show_fig : bool, optional
        If True, plots the figure of event-triggered spiking activity, by default False.

    Returns
    -------
    np.ndarray
        Boolean array indicating valid events that meet the spiking threshold.

    Examples
    -------
    >>> basepath = "U:/data/hpc_ctx_project/HP04/day_32_20240430"
    >>> ripples = loading.load_ripples_events(basepath, return_epoch_array=False)
    >>> st, cell_metrics = loading.load_spikes(
            basepath,
            brainRegion="CA1",
            support=nel.EpochArray([0, loading.load_epoch(basepath).iloc[-1].stopTime])
        )
    >>> idx = event_spiking_threshold(st, ripples.peaks.values, show_fig=True)
    >>> print(f"Number of valid ripples: {idx.sum()} out of {len(ripples)}")
    Number of valid ripples: 9244 out of 12655

    """

    # check if there are enough units to compute a confident event triggered average
    if spikes.n_active < min_units:
        return np.ones(len(events), dtype=bool)

    # bin spikes
    bst = spikes.bin(ds=binsize).smooth(sigma=sigma)
    # sum over all neurons and zscore
    bst = bst.data.sum(axis=0)
    bst = (bst - bst.mean()) / bst.std()
    # get event triggered average
    avg_signal, time_lags = event_triggered_average_fast(
        bst[np.newaxis, :],
        events,
        sampling_rate=int(1 / binsize),
        window=list(window),
        return_average=False,
    )
    # get the event response within the event size
    idx = (time_lags >= -event_size) & (time_lags <= event_size)
    event_response = avg_signal[0, idx, :].mean(axis=0)

    # get events that are above threshold
    valid_events = event_response > spiking_thres

    if show_fig:
        import matplotlib.pyplot as plt
        import seaborn as sns

        sorted_idx = np.argsort(event_response)

        fig, ax = plt.subplots(1, 2, figsize=(10, 5), sharey=True)
        ax[0].imshow(
            avg_signal[0, :, sorted_idx],
            aspect="auto",
            extent=[time_lags[0], time_lags[-1], 0, len(event_response)],
            vmin=-2,
            vmax=2,
            origin="lower",
            interpolation="nearest",
        )
        ax[0].axhline(
            np.where(event_response[sorted_idx] > spiking_thres)[0][0],
            color="r",
            linestyle="--",
        )
        ax[1].plot(event_response[sorted_idx], np.arange(len(event_response)))
        ax[1].axvline(spiking_thres, color="r", linestyle="--")
        ax[0].set_xlabel("Time from event (s)")
        ax[0].set_ylabel("Event index")
        ax[1].set_xlabel("Average response")
        ax[1].set_ylabel("Event index")
        sns.despine()

    return valid_events
