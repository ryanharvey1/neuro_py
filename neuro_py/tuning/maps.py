import copy
import logging
import multiprocessing
import os
import warnings
from typing import Any, List, Optional, Sequence, Union

import nelpy as nel
import numpy as np
from joblib import Parallel, delayed
from numpy.typing import NDArray
from scipy.io import savemat
from scipy.ndimage import gaussian_filter
from scipy.spatial.distance import pdist
from scipy.stats import binned_statistic_dd
from typing_extensions import override

from neuro_py.stats.stats import get_significant_events
from neuro_py.tuning import fields


_DEFAULT_MIN_DURATION_S = 0.05


def _dwell_cutoff(min_duration: float) -> float:
    # A sampling rate inferred from timestamps can put an equal dwell time
    # just below the cutoff due to floating-point roundoff.
    return min_duration * (1 - 1e-9)


def _mask_low_dwell(
    ratemap: NDArray[Any], occupancy: NDArray[Any], min_duration: float
) -> None:
    ratemap[:, occupancy < _dwell_cutoff(min_duration)] = 0


def _occupancy_mask(occupancy: NDArray[Any], min_duration: float) -> NDArray[np.bool_]:
    return (occupancy > 0) & (occupancy >= _dwell_cutoff(min_duration))


def _flat_spatial_bins(
    positions: NDArray[np.float64],
    bin_edges: List[NDArray[Any]],
    shape: tuple[int, ...],
) -> NDArray[np.intp]:
    """Find flat bin indices, using -1 for out-of-bounds positions."""
    indices = []
    in_bounds = np.ones(positions.shape[0], dtype=bool)
    for values, edges in zip(positions.T, bin_edges):
        index = np.searchsorted(edges, values, side="right") - 1
        index[values == edges[-1]] = len(edges) - 2
        indices.append(index)
        in_bounds &= (index >= 0) & (index < len(edges) - 1)
    flat = np.ravel_multi_index(indices, shape, mode="clip")
    flat[~in_bounds] = -1
    return flat


def _interpolated_spike_counts(
    units: Sequence[NDArray[Any]] | NDArray[Any],
    pos: Union[nel.AnalogSignalArray, nel.PositionArray],
    bin_edges: List[NDArray[Any]],
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Bin dwell times and spikes along the same piecewise-linear path."""
    shape = tuple(len(edges) - 1 for edges in bin_edges)
    occupancy = np.zeros(shape)
    counts = np.zeros((len(units), *shape))
    if pos.isempty or occupancy.size == 0:
        return occupancy, counts

    valid = np.isfinite(pos.data).all(axis=0)
    times = pos.abscissa_vals[valid]
    coordinates = pos.data[:, valid].T.astype(np.float64, copy=False)
    epoch_starts, epoch_stops = pos.support.merge().data.T
    starts = np.searchsorted(times, epoch_starts)
    # Nelpy can retain the position sample at an epoch's right endpoint.
    stops = np.searchsorted(times, epoch_stops, side="right")
    # Both dwell time and spikes require two samples within the same epoch.
    epochs = stops - starts >= 2
    starts, stops = starts[epochs], stops[epochs]
    if not starts.size:
        return occupancy, counts

    pairs = np.arange(times.size - 1)
    epoch = np.searchsorted(starts, pairs, side="right") - 1
    inside_epoch = (epoch >= 0) & (pairs + 1 < stops[epoch])
    segments = np.flatnonzero(inside_epoch & (np.diff(times) > 0))
    if not segments.size:
        return occupancy, counts
    begin = coordinates[segments]
    end = coordinates[segments + 1]
    delta = end - begin

    # Split each segment at its bin-edge crossings, measured as fractions of
    # the segment's elapsed time. Binning subsegment midpoints assigns each
    # subsegment's entire duration to the bin it traverses.
    segment_ids = np.arange(segments.size)
    ids = [segment_ids, segment_ids]
    fractions = [np.zeros(segments.size), np.ones(segments.size)]
    fraction_tol = 4 * np.finfo(np.float64).eps
    for axis, edges in enumerate(bin_edges):
        low = np.minimum(begin[:, axis], end[:, axis])
        high = np.maximum(begin[:, axis], end[:, axis])
        first_edge = np.searchsorted(edges, low, side="right")
        last_edge = np.searchsorted(edges, high, side="left")
        n_crossings = np.maximum(last_edge - first_edge, 0)
        crossed = np.repeat(segment_ids, n_crossings)
        offsets = np.cumsum(n_crossings) - n_crossings
        edge_ids = first_edge[crossed] + np.arange(crossed.size) - offsets[crossed]
        crossing = (edges[edge_ids] - begin[crossed, axis]) / delta[crossed, axis]
        interior = (crossing > fraction_tol) & (crossing < 1 - fraction_tol)
        ids.append(crossed[interior])
        fractions.append(crossing[interior])

    ids_flat = np.concatenate(ids)
    fractions_flat = np.concatenate(fractions)
    order = np.lexsort((fractions_flat, ids_flat))
    ids_flat, fractions_flat = ids_flat[order], fractions_flat[order]
    # Separate axes can yield slightly different fractions for the same
    # corner crossing. Merge them to avoid assigning dwell to a sliver bin.
    distinct = np.r_[
        True,
        (ids_flat[1:] != ids_flat[:-1]) | (np.diff(fractions_flat) > fraction_tol),
    ]
    ids_flat, fractions_flat = ids_flat[distinct], fractions_flat[distinct]
    within_segment = ids_flat[1:] == ids_flat[:-1]
    subsegments = ids_flat[:-1][within_segment]
    left = fractions_flat[:-1][within_segment]
    right = fractions_flat[1:][within_segment]
    midpoints = left + (right - left) / 2
    bins = _flat_spatial_bins(
        begin[subsegments] + delta[subsegments] * midpoints[:, None], bin_edges, shape
    )
    first_times = times[segments[subsegments]]
    last_times = times[segments[subsegments] + 1]
    elapsed = last_times - first_times
    in_bounds = bins >= 0
    occupancy = (
        np.bincount(
            bins[in_bounds],
            weights=((right - left) * elapsed)[in_bounds],
            minlength=occupancy.size,
        )
        .astype(np.float64, copy=False)
        .reshape(shape)
    )

    if any(len(unit) for unit in units):
        # Use the dwell partition for spikes too. At an exact crossing a
        # spike belongs to the following interval, or to the preceding one
        # at the end of the observed path.
        subsegment_starts = first_times + left * elapsed
        subsegment_stops = np.where(
            right == 1, last_times, first_times + right * elapsed
        )
        for unit, spikes in enumerate(units):
            interval = np.searchsorted(subsegment_starts, spikes, side="right") - 1
            on_path = (interval >= 0) & (spikes <= subsegment_stops[interval])
            spike_bins = bins[interval[on_path]]
            counts[unit] = np.bincount(
                spike_bins[spike_bins >= 0], minlength=occupancy.size
            ).reshape(shape)

    return occupancy, counts


def _spike_counts_to_rates(
    counts: NDArray[np.float64],
    occupancy: NDArray[np.float64],
    bin_edges: List[NDArray[Any]],
    sigma: NDArray[Any] | None,
    mode: str,
) -> None:
    denominator = occupancy
    if occupancy.size and sigma is not None and np.any(sigma > 0):
        # A spike can interpolate into a bin with no sampled dwell. Skip
        # such counts so they do not spread into bins with measured dwell.
        counts[:, occupancy == 0] = 0
        bin_widths = [(edges[-1] - edges[0]) / (len(edges) - 1) for edges in bin_edges]
        sigma_bins = tuple(sigma / bin_widths)
        denominator = gaussian_filter(occupancy, sigma=sigma_bins, mode=mode)
        gaussian_filter(counts, sigma=(0, *sigma_bins), mode=mode, output=counts)
    # In-place division leaves raw counts where the denominator is zero.
    counts[:, denominator == 0] = 0
    np.divide(counts, denominator, where=denominator != 0, out=counts)


class NDimensionalBinner:
    """
    Base class for N-dimensional binning of data (point process or continuous)
    over arbitrary dimensions.

    This class provides low-level functionality to create N-dimensional tuning curves
    by binning spike train or continuous data along multiple spatial or behavioral dimensions.
    """

    def __init__(self):
        pass

    def create_nd_tuning_curve(
        self,
        st_data: Union[
            nel.SpikeTrainArray,
            nel.AnalogSignalArray,
            Sequence[NDArray[Any]],
            NDArray[Any],
        ],
        pos_data: Union[nel.AnalogSignalArray, nel.PositionArray],
        bin_edges: List[NDArray[Any]],
        min_duration: float = _DEFAULT_MIN_DURATION_S,
        minbgrate: Union[int, float] = 0,
        tuning_curve_sigma: Optional[
            Union[int, float, List[Union[int, float]], NDArray[Any]]
        ] = None,
        smooth_mode: str = "reflect",
        smooth_before_division: bool = False,
        interpolate_dwell: bool = False,
        mask_after_smoothing: bool = False,
    ) -> tuple[Any, NDArray[Any], NDArray[Any]]:
        """
        Create an N-dimensional tuning curve from spike and position data.

        Parameters
        ----------
        st_data : object
            A SpikeTrainArray or AnalogSignalArray. With interpolated dwell,
            a list, tuple or array of per-unit spike times in seconds also works.
        pos_data : object
            Position data (nelpy.AnalogSignalArray or nelpy.PositionArray).
        bin_edges : List[np.ndarray]
            List of bin edges for each dimension.
        min_duration : float, optional
            Minimum unsmoothed occupancy per bin, in seconds. Default is 0.05.
        minbgrate : Union[int, float], optional
            Minimum background firing rate. Default is 0.
        tuning_curve_sigma : Optional[Union[int, float, List[Union[int, float]], np.ndarray]], optional
            Sigma for smoothing. Can be a single value (used for all dimensions)
            or an array/list with sigma values for each dimension. Default is None (no smoothing).
        smooth_mode : str, optional
            Smoothing mode. Default is "reflect".
        smooth_before_division : bool, optional
            For spike trains, smooth spike counts and occupancy separately before
            dividing to obtain firing rates. Default is False.
        interpolate_dwell : bool, optional
            For spike trains, allocate dwell time and spikes along the same
            linear path between position samples. By default, estimate occupancy
            by binning the position samples. The returned occupancy and minimum
            duration use unsmoothed dwell time for either estimate.
        mask_after_smoothing : bool, optional
            Zero final rates in bins with zero dwell or less than
            `min_duration` of unsmoothed occupancy. Default is False.

        Notes
        -----
        max_gap is not used here; position continuity should be enforced by
        the caller (for example, SpatialMap narrows run_epochs using its
        own `max_gap` attribute).

        Returns
        -------
        tuple
            A tuple containing (tuning_curve, occupancy, ratemap)
        """
        # Determine number of dimensions
        n_dims = len(bin_edges)

        if n_dims != pos_data.n_signals:
            raise ValueError(
                f"Number of bin_edges ({n_dims}) must match position dimensions ({pos_data.n_signals})"
            )

        sigma_array = None
        if tuning_curve_sigma is not None:
            sigma_array = np.asarray(tuning_curve_sigma)
            if sigma_array.ndim != 0 and len(sigma_array) != n_dims:
                raise ValueError(
                    f"Length of tuning_curve_sigma array ({len(sigma_array)}) must match "
                    f"number of dimensions ({n_dims})"
                )

        smooth_spikes = False
        # Per-unit spike-time sequences (list, tuple or array) always take
        # the spike-map path, which requires interpolated dwell.
        if isinstance(st_data, nel.AnalogSignalArray) or (
            isinstance(st_data, nel.SpikeTrainArray)
            and not (smooth_before_division or interpolate_dwell)
        ):
            occupancy = self._compute_occupancy_nd(pos_data, bin_edges)
            ratemap = self._compute_ratemap_nd(st_data, pos_data, occupancy, bin_edges)
        else:
            occupancy, ratemap = self._compute_spike_map(
                st_data,
                pos_data,
                bin_edges,
                interpolate_dwell,
                sigma_array if smooth_before_division else None,
                smooth_mode,
            )
            smooth_spikes = smooth_before_division

        # Apply minimum background firing rate (before minimum duration check)
        ratemap[ratemap < minbgrate] = minbgrate

        # Apply minimum background occupancy (after minimum background firing rate)
        _mask_low_dwell(ratemap, occupancy, min_duration)

        # Create appropriate tuning curve object based on dimensions
        if n_dims == 1:
            tc = nel.TuningCurve1D(
                ratemap=ratemap,
                extmin=bin_edges[0][0],
                extmax=bin_edges[0][-1],
            )
        elif n_dims == 2:
            tc = nel.TuningCurve2D(
                ratemap=ratemap,
                ext_xmin=bin_edges[0][0],
                ext_ymin=bin_edges[1][0],
                ext_xmax=bin_edges[0][-1],
                ext_ymax=bin_edges[1][-1],
                ext_ny=len(bin_edges[1]) - 1,
                ext_nx=len(bin_edges[0]) - 1,
            )
        else:
            # For N-dimensional (N > 2), use nelpy's TuningCurveND class
            # Calculate extents for each dimension
            ext_min = [bin_edges[i][0] for i in range(n_dims)]
            ext_max = [bin_edges[i][-1] for i in range(n_dims)]
            tc = nel.TuningCurveND(ratemap=ratemap, ext_min=ext_min, ext_max=ext_max)

        tc._occupancy = occupancy

        # Apply smoothing if requested
        if (
            not smooth_spikes
            and sigma_array is not None
            and np.any(sigma_array > 0)
            and hasattr(tc, "smooth")
        ):
            sigma = sigma_array.item() if sigma_array.ndim == 0 else sigma_array
            tc.smooth(sigma=sigma, inplace=True, mode=smooth_mode)

        if mask_after_smoothing:
            invalid = ~_occupancy_mask(occupancy, min_duration)
            tc.ratemap[:, invalid] = 0
            # Nelpy may replace the array during in-place smoothing.
            if ratemap is not tc.ratemap:
                ratemap[:, invalid] = 0
        return tc, occupancy, ratemap

    def _compute_occupancy_nd(
        self,
        pos_data: Union[nel.AnalogSignalArray, nel.PositionArray],
        bin_edges: List[NDArray[Any]],
    ) -> NDArray[Any]:
        """
        Compute N-dimensional occupancy.

        Parameters
        ----------
        pos_data : object
            Position data.
        bin_edges : List[np.ndarray]
            Bin edges for each dimension.

        Returns
        -------
        np.ndarray
            N-dimensional occupancy array.
        """
        n_dims = len(bin_edges)

        if n_dims == 1:
            occupancy, _ = np.histogram(pos_data.data[0, :], bins=bin_edges[0])
        elif n_dims == 2:
            occupancy, _, _ = np.histogram2d(
                pos_data.data[0, :],
                pos_data.data[1, :],
                bins=(bin_edges[0], bin_edges[1]),
            )
        else:
            # For N-dimensional histograms
            occupancy, _ = np.histogramdd(
                pos_data.data.T,  # Transpose to get (n_samples, n_dims)
                bins=bin_edges,
            )

        return occupancy / pos_data.fs

    def _compute_spike_map(
        self,
        st_data: nel.SpikeTrainArray | Sequence[NDArray[Any]] | NDArray[Any],
        pos_data: Union[nel.AnalogSignalArray, nel.PositionArray],
        bin_edges: List[NDArray[Any]],
        interpolate_dwell: bool,
        sigma: NDArray[Any] | None,
        mode: str,
    ) -> tuple[NDArray[Any], NDArray[Any]]:
        if interpolate_dwell:
            occupancy, ratemap = _interpolated_spike_counts(
                st_data.data if isinstance(st_data, nel.SpikeTrainArray) else st_data,
                pos_data,
                bin_edges,
            )
            _spike_counts_to_rates(ratemap, occupancy, bin_edges, sigma, mode)
        elif not isinstance(st_data, nel.SpikeTrainArray):
            raise ValueError("Spike-time sequences require interpolate_dwell=True")
        else:
            occupancy = self._compute_occupancy_nd(pos_data, bin_edges)
            ratemap = self._compute_ratemap_nd(
                st_data, pos_data, occupancy, bin_edges, sigma, mode
            )
        return occupancy, ratemap

    def _compute_ratemap_nd(
        self,
        st_data: Union[nel.SpikeTrainArray, nel.AnalogSignalArray],
        pos_data: Union[nel.AnalogSignalArray, nel.PositionArray],
        occupancy: NDArray[Any],
        bin_edges: List[NDArray[Any]],
        sigma: NDArray[Any] | None = None,
        mode: str = "reflect",
    ) -> NDArray[Any]:
        """
        Compute N-dimensional ratemap.

        Parameters
        ----------
        st_data : Union[nel.SpikeTrainArray, nel.AnalogSignalArray]
            Spike train data.
        pos_data : Union[nel.AnalogSignalArray, nel.PositionArray]
            Position data.
        occupancy : np.ndarray
            Occupancy array.
        bin_edges : List[np.ndarray]
            Bin edges for each dimension.
        sigma : np.ndarray or None, optional
            Gaussian widths in position units for smoothing before division.
        mode : str, optional
            Boundary mode for Gaussian smoothing.

        Notes
        -----
        This implementation assumes the caller has ensured continuity of
        position timestamps (for example by intersecting run epochs with
        contiguous position segments). Interpolation is performed with
        numpy.interp(..., left=np.nan, right=np.nan).

        Returns
        -------
        np.ndarray
            N-dimensional ratemap.
        """
        n_dims = len(bin_edges)

        # Initialize ratemap with proper shape
        ratemap_shape = [st_data.data.shape[0]] + list(occupancy.shape)
        ratemap = np.zeros(ratemap_shape)

        if st_data.isempty:
            return ratemap

        # Remove NaNs from position data for interpolation
        mask = ~np.isnan(pos_data.data).any(axis=0)
        pos_clean = pos_data.data[:, mask]
        ts_clean = pos_data.abscissa_vals[mask]

        # Handle point process data (spike trains)
        if isinstance(st_data, nel.core._eventarray.SpikeTrainArray):
            for i in range(st_data.data.shape[0]):
                # Interpolate spike positions
                spike_positions = []
                for dim in range(n_dims):
                    spike_pos_dim = np.interp(
                        st_data.data[i],
                        ts_clean,
                        pos_clean[dim],
                        left=np.nan,
                        right=np.nan,
                    )
                    spike_positions.append(spike_pos_dim)

                # Bin spikes
                if n_dims == 1:
                    counts, _ = np.histogram(spike_positions[0], bins=bin_edges[0])
                    ratemap[i] = counts
                elif n_dims == 2:
                    counts, _, _ = np.histogram2d(
                        spike_positions[0],
                        spike_positions[1],
                        bins=(bin_edges[0], bin_edges[1]),
                    )
                    ratemap[i] = counts
                else:
                    counts, _ = np.histogramdd(
                        np.array(spike_positions).T, bins=bin_edges
                    )
                    ratemap[i] = counts

        # Handle continuous data (analog signals)
        elif isinstance(st_data, nel.core._analogsignalarray.AnalogSignalArray):
            # Interpolate position at signal timestamps
            signal_positions = []
            for dim in range(n_dims):
                pos_interp = np.interp(
                    st_data.abscissa_vals,
                    ts_clean,
                    pos_clean[dim],
                    left=np.nan,
                    right=np.nan,
                )
                signal_positions.append(pos_interp)

            # Use scipy's binned_statistic_dd for efficient N-D binning.
            # Build positions array with shape (n_timepoints, n_dims)
            positions = np.vstack(signal_positions).T

            # Mask out invalid (NaN) positions
            valid_mask = ~np.isnan(positions).any(axis=1)

            if np.any(valid_mask):
                pos_valid = positions[valid_mask]
                for uu in range(st_data.data.shape[0]):
                    vals = st_data.data[uu, valid_mask]
                    # Use mean for analog signals: average value per spatial bin
                    ratemap[uu], _, _ = binned_statistic_dd(
                        pos_valid, vals, statistic="mean", bins=bin_edges
                    )

        # Normalize by occupancy only for spike-train (counts -> rates).
        # Analog signals were binned as means already and should not be divided.
        if isinstance(st_data, nel.core._eventarray.SpikeTrainArray):
            _spike_counts_to_rates(ratemap, occupancy, bin_edges, sigma, mode)

        # Remove NaNs and infs
        bad_idx = np.isnan(ratemap) | np.isinf(ratemap)
        ratemap[bad_idx] = 0

        return ratemap


class SpatialMap(NDimensionalBinner):
    """
    SpatialMap: make a spatial map tuning curve
        maps timestamps or continuous signals onto positions

    Parameters
    ----------
    pos : object
        Position data (nelpy.AnalogSignal or nel.PositionArray).
    st : object
        Spike train data (nelpy.SpikeTrain or nelpy.AnalogSignal).
    speed : Optional[object]
        Speed data (nelpy.AnalogSignal), recommended input: from non-epoched data.
    dim : Optional[int]
        Dimension of the map (1 or 2) *deprecated*.
    dir_epoch : Optional[object]
        Epochs of the running direction, for linear data (nelpy.Epoch) *deprecated*.
    speed_thres : Union[int, float], optional
        Speed threshold for running. Default is 4.
    s_binsize : Union[int, float, List[Union[int, float]], np.ndarray], optional
        Bin size for the spatial map. Can be a single value (used for all dimensions)
        or an array/list with bin sizes for each dimension. Default is 3.
    x_minmax : Optional[List[Union[int, float]]], optional
        Min and max x values for the spatial map.
    y_minmax : Optional[List[Union[int, float]]], optional
        Min and max y values for the spatial map.
    dim_minmax : Optional[List[List[Union[int, float]]]], optional
        Min and max values for each dimension. Should be a list of [min, max] pairs,
        one for each dimension. If provided, takes precedence over x_minmax and y_minmax.
        Example: [[0, 100], [-50, 50], [0, 200]] for 3D data.
    tuning_curve_sigma : float, array_like or None, optional
        Gaussian width in position units, either one value or one per axis.
        None selects 5 for spike trains and 3 for continuous signals.
        Use zero to disable smoothing.
    smooth_mode : str, optional
        Mode for smoothing curve (str) reflect, constant, nearest, mirror, wrap. Default is "reflect".
    min_duration : float or None, optional
        Minimum unsmoothed occupancy per bin in seconds. None selects zero
        for spike trains and 0.05 for continuous signals.
    minbgrate : Union[int, float], optional
        Minimum firing rate for tuning curve; will set to this if lower. Default is 0.
    n_shuff : int, optional
        Number of position shuffles for spatial information. Default is 500.
    parallel_shuff : bool, optional
        Parallelize shuffling. Default is True.
    place_field_thres : Union[int, float], optional
        Percent of continuous region of peak firing rate. Default is 0.2.
    place_field_min_size : Optional[Union[int, float]]
        Minimum size of place field (cm). None imposes no minimum size.
    place_field_max_size : Optional[Union[int, float]]
        Maximum size of place field (cm).
    place_field_min_peak : Union[int, float], optional
        Minimum peak rate of place field. Default is 3.
    place_field_sigma : Union[int, float], optional
        Extra smoothing sigma to apply before field detection. Default is 2.
    max_gap : float, optional
        Maximum gap size (in seconds) to interpolate over. Default is 0.1.
    smooth_before_division : bool or None, optional
        Spike trains default to smoothing counts and occupancy separately
        before division. Set False to smooth firing rates after division.
        Continuous signals always use smoothed bin means.
    interpolate_dwell : bool, optional
        For spike trains, estimate dwell time and place spikes along the same
        linear path between position samples in each running epoch. Default
        is False, which estimates occupancy by binning position samples.
        The reported occupancy and `min_duration` use unsmoothed dwell time
        in both cases.
    mask_after_smoothing : bool, optional
        If True, zero bins outside `occupancy_mask` after smoothing and
        applying the background floor, even if smoothing is disabled.
        Default is False, preserving the existing order of operations.

    Attributes
    ----------
    tc : nelpy.TuningCurve
        Tuning curves.
    occupancy_mask : np.ndarray
        Boolean array shaped like occupancy. True where unsmoothed dwell is
        positive and meets `min_duration`. Shared by all units.
    smoothed_occupancy : np.ndarray
        Dwell in seconds filtered with the configured spatial kernel.
    st_run : nelpy.SpikeTrain
        Spike train restricted to running epochs.
    bst_run : nelpy.binnedSpikeTrain
        Binned spike train restricted to running epochs.
    speed : Optional[nnelpy.AnalogSignal]
        Speed data.
    run_epochs : nelpy.EpochArray
        Running epochs.
    _min_allowed_gap : float
        Computed minimum allowed value for `max_gap` (seconds). This is
        calculated as (1/pos.fs) * (1 + tol) and is used when a user
        supplies a `max_gap` smaller than the sampling interval; in that
        case `self.max_gap` will be clamped to this value.

    Notes
    -----
    Spike maps can estimate rates in unvisited bins from nearby samples.
    Inspect `occupancy_mask` for direct observations and `smoothed_occupancy`
    for local support. A positive `min_duration` applies to raw dwell even
    when smoothing before division. To reproduce the former spike defaults,
    set ``tuning_curve_sigma=3, min_duration=0.05, smooth_before_division=False``.

    Smoothing rates can spread activity into unvisited bins. Smoothing
    counts and dwell separately gives more weight to well-sampled bins.
    In simulations with Gaussian place fields, this improved rate and peak
    recovery but sometimes increased spatial information error. Interpolating
    dwell helped most when tracking was sparse relative to movement speed.
    These simulations did not evaluate decoding.

    The optional final mask leaves the smoothing inputs unchanged. It can
    truncate fields and takes precedence over `minbgrate` in invalid bins.
    To hide those bins only in a plot, use
    ``np.where(spatial_map.occupancy_mask, spatial_map.ratemap, np.nan)``.

    Place field detector (.find_fields()) is sensitive to many parameters.
    For 2D, it is highly recommended to have good environmental sampling.
    In brief testing with 300cm linear track, optimal 1D parameters were:
        place_field_min_size=15
        place_field_max_size=None
        place_field_min_peak=3
        place_field_sigma=None
        place_field_thres=.33

    TODO
    ----
    Place field detector currently collects field width and peak rate for peak place field.
    In the future, these should be stored for all sub fields.

    Examples
    --------
    >>> import nelpy as nel
    >>> from neuro_py.tuning.maps import SpatialMap
    >>> # Create synthetic position and spike data
    >>> pos = nel.AnalogSignalArray(data=np.random.rand(2, 1000)*20, timestamps=np.linspace(0, 100, 1000))
    >>> st = nel.SpikeTrainArray(time=np.sort(np.random.rand(10, 1000), axis=1), fs=1000.0)
    >>> # Create a spatial map with 3 cm bins
    >>> spatial_map = SpatialMap(pos=pos, st=st, s_binsize=3)
    >>> print(spatial_map)
    <TuningCurve2D at 0x21ea37a9110> with shape (10, 7, 7)
    """

    # Older serialized maps use these defaults on remapping.
    smooth_before_division: bool = False
    interpolate_dwell: bool = False
    mask_after_smoothing: bool = False

    def __init__(
        self,
        pos: Union[nel.AnalogSignalArray, nel.PositionArray],
        st: Union[nel.SpikeTrainArray, nel.AnalogSignalArray],
        speed: Optional[nel.AnalogSignalArray] = None,
        dim: Optional[int] = None,  # deprecated
        dir_epoch: Optional[nel.EpochArray] = None,  # deprecated
        speed_thres: Union[int, float] = 4,
        s_binsize: Union[int, float, List[Union[int, float]], NDArray[Any]] = 3,
        tuning_curve_sigma: Union[
            int, float, List[Union[int, float]], NDArray[Any], None
        ] = None,
        x_minmax: Optional[List[Union[int, float]]] = None,
        y_minmax: Optional[List[Union[int, float]]] = None,
        dim_minmax: Optional[List[List[Union[int, float]]]] = None,
        smooth_mode: str = "reflect",
        min_duration: float | None = None,
        minbgrate: Union[int, float] = 0,
        n_shuff: int = 500,
        parallel_shuff: bool = True,
        place_field_thres: Union[int, float] = 0.2,
        place_field_min_size: Optional[Union[int, float]] = None,
        place_field_max_size: Optional[Union[int, float]] = None,
        place_field_min_peak: Union[int, float] = 3,
        place_field_sigma: Union[int, float] = 2,
        max_gap: float = 0.1,
        smooth_before_division: bool | None = None,
        interpolate_dwell: bool = False,
        mask_after_smoothing: bool = False,
    ) -> None:
        # Initialize the parent class
        super().__init__()

        # The predictive defaults were evaluated on spike trains. Continuous
        # maps retain their original smoothing width and dwell threshold.
        is_spike_train = isinstance(st, nel.core._eventarray.SpikeTrainArray)
        if tuning_curve_sigma is None:
            tuning_curve_sigma = 5 if is_spike_train else 3
        if min_duration is None:
            min_duration = 0.0 if is_spike_train else _DEFAULT_MIN_DURATION_S
        if smooth_before_division is None:
            smooth_before_division = is_spike_train

        self.pos = pos
        self.st = st
        self.speed = speed
        self.dir_epoch = dir_epoch
        self.speed_thres = speed_thres
        self.smooth_mode = smooth_mode
        self.smooth_before_division = smooth_before_division
        self.interpolate_dwell = interpolate_dwell
        self.mask_after_smoothing = mask_after_smoothing
        self.min_duration = min_duration
        self.minbgrate = minbgrate
        self.n_shuff = n_shuff
        self.parallel_shuff = parallel_shuff
        self.place_field_thres = place_field_thres
        self.place_field_min_size = place_field_min_size
        self.place_field_max_size = place_field_max_size
        self.place_field_min_peak = place_field_min_peak
        self.place_field_sigma = place_field_sigma
        self.max_gap = max_gap
        self.x_minmax = x_minmax
        self.y_minmax = y_minmax

        # Verify inputs: make sure pos and st are nelpy objects
        if not isinstance(
            pos, (nel.core._analogsignalarray.AnalogSignalArray, nel.core.PositionArray)
        ):
            raise TypeError("pos must be nelpy.AnalogSignal or nelpy.PositionArray")
        if not isinstance(
            st,
            (
                nel.core._eventarray.SpikeTrainArray,
                nel.core._analogsignalarray.AnalogSignalArray,
            ),
        ):
            raise TypeError(
                "st must be nelpy.SpikeTrainArray or nelpy.AnalogSignalArray"
            )

        # check data is not empty
        if pos.isempty or st.isempty:
            raise ValueError("pos and st must not be empty")

        missing_axes = np.isnan(pos.data).all(axis=1)
        if missing_axes.all():
            raise ValueError("Position data cannot contain all NaN values")
        if missing_axes.any():
            raise ValueError("Each position dimension needs a non-NaN sample")

        # Handle s_binsize input: normalize to array format
        self.dim = pos.n_signals
        if np.isscalar(s_binsize):
            # Single value: use for all dimensions
            self.s_binsize_array = np.full(self.dim, s_binsize)
        else:
            # Array/list: convert to numpy array
            self.s_binsize_array = np.asarray(s_binsize)
            if len(self.s_binsize_array) != self.dim:
                raise ValueError(
                    f"Length of s_binsize array ({len(self.s_binsize_array)}) must match "
                    f"number of position dimensions ({self.dim})"
                )

        if not np.all(np.isfinite(self.s_binsize_array) & (self.s_binsize_array > 0)):
            raise ValueError("s_binsize must be finite and positive")

        # Keep original s_binsize for backward compatibility in some methods
        if np.isscalar(s_binsize):
            self.s_binsize: Any = s_binsize
        else:
            # For backward compatibility, use the first dimension's bin size
            self.s_binsize = self.s_binsize_array[0]

        # Handle dim_minmax input: normalize min/max values for each dimension
        if dim_minmax is not None:
            # Convert to numpy array for easier handling
            self.dim_minmax_array = np.asarray(dim_minmax)
            if self.dim_minmax_array.shape != (self.dim, 2):
                raise ValueError(
                    f"dim_minmax must be a list of [min, max] pairs with shape ({self.dim}, 2), "
                    f"got shape {self.dim_minmax_array.shape}"
                )
            # Override x_minmax and y_minmax if provided
            if self.dim >= 1:
                self.x_minmax = list(self.dim_minmax_array[0])
            if self.dim >= 2:
                self.y_minmax = list(self.dim_minmax_array[1])
        else:
            # Create dim_minmax_array from existing x_minmax, y_minmax, or auto-determine
            self.dim_minmax_array = np.zeros((self.dim, 2))
            for dim_idx in range(self.dim):
                if dim_idx == 0 and self.x_minmax is not None:
                    self.dim_minmax_array[dim_idx] = self.x_minmax
                elif dim_idx == 1 and self.y_minmax is not None:
                    self.dim_minmax_array[dim_idx] = self.y_minmax
                else:
                    # Auto-determine min/max for this dimension
                    self.dim_minmax_array[dim_idx, 0] = np.floor(
                        np.nanmin(pos.data[dim_idx, :])
                    )
                    self.dim_minmax_array[dim_idx, 1] = np.ceil(
                        np.nanmax(pos.data[dim_idx, :])
                    )

        # Equal automatic bounds retain the empty map for constant positions.
        if not np.isfinite(self.dim_minmax_array).all() or np.any(
            self.dim_minmax_array[:, 0] > self.dim_minmax_array[:, 1]
        ):
            raise ValueError("Position bounds must be finite and ordered")

        # Handle tuning_curve_sigma input: normalize to array format
        if np.isscalar(tuning_curve_sigma):
            # Single value: use for all dimensions
            self.tuning_curve_sigma_array = np.full(self.dim, tuning_curve_sigma)
        else:
            # Array/list: convert to numpy array
            self.tuning_curve_sigma_array = np.asarray(tuning_curve_sigma)
            if len(self.tuning_curve_sigma_array) != self.dim:
                raise ValueError(
                    f"Length of tuning_curve_sigma array ({len(self.tuning_curve_sigma_array)}) must match "
                    f"number of position dimensions ({self.dim})"
                )

        if not np.all(
            np.isfinite(self.tuning_curve_sigma_array)
            & (self.tuning_curve_sigma_array >= 0)
        ):
            raise ValueError("tuning_curve_sigma must be finite and nonnegative")

        # Keep original tuning_curve_sigma for backward compatibility in some methods
        if np.isscalar(tuning_curve_sigma):
            self.tuning_curve_sigma: Any = tuning_curve_sigma
        else:
            # For backward compatibility, use the first dimension's sigma
            self.tuning_curve_sigma = self.tuning_curve_sigma_array[0]

        # Ensure max_gap is not smaller than the position sampling interval
        # (max_gap is in seconds; pos.fs is samples per second).
        # Use a small tolerance when computing the minimum allowed gap so
        # floating point rounding of pos timestamps doesn't cause spurious
        # failures. If the user provided a smaller max_gap, clamp it up and
        # warn rather than raising an exception to preserve backward
        # compatibility and avoid breaking existing tests.
        tol_for_min_gap = 1e-3
        min_gap = 1.0 / pos.fs
        min_allowed = min_gap * (1.0 + tol_for_min_gap)
        # expose the computed minimum allowed gap on the instance
        self._min_allowed_gap = float(min_allowed)
        if self.max_gap < min_allowed:
            logging.warning(
                "Provided max_gap (%s) is smaller than the position sampling interval (%s); "
                "clamping max_gap to %s",
                self.max_gap,
                min_gap,
                min_allowed,
            )
            # Mutate the value used internally so subsequent non-gap interval logic is safe
            self.max_gap = float(min_allowed)

        # get speed and running epochs (highly recommended you calculate
        #   speed before hand on non epoched data)
        if speed_thres > 0:
            if self.speed is None:
                self.speed = nel.utils.ddt_asa(
                    self.pos, smooth=True, sigma=0.1, norm=True
                )

            self.run_epochs = nel.utils.get_run_epochs(
                self.speed, v1=self.speed_thres, v2=self.speed_thres
            ).merge()
        else:
            self.run_epochs = self.pos.support.copy()

        # Narrow run_epochs to only the continuous (non-gap) segments of the
        # position trace so that later interpolation can safely use
        # np.interp without masking across large dropouts. We build epochs
        # from contiguous position timestamps (gaps <= max_gap) and then
        # intersect those with the existing run_epochs.
        # mask out NaN samples across any dimension
        mask = ~np.isnan(self.pos.data).any(axis=0)
        ts = self.pos.abscissa_vals[mask]
        if ts.size > 0:
            tol = 1e-3
            thresh = self.max_gap * (1.0 + tol)

            # find large gaps in the (clean) timestamp vector
            diffs = np.diff(ts)
            gap_idx = np.where(diffs > thresh)[0]

            # segment start/end indices in ts
            seg_starts_idx = np.concatenate(([0], gap_idx + 1))
            seg_ends_idx = np.concatenate((gap_idx, [len(ts) - 1]))

            starts = ts[seg_starts_idx]
            ends = ts[seg_ends_idx]

            self.run_epochs = self.run_epochs & nel.EpochArray(
                np.vstack((starts, ends)).T
            )

        # calculate maps, 1d, 2d, or N-dimensional
        self.dim = pos.n_signals
        if pos.n_signals == 2:
            self.tc, self.st_run = self.map_2d()
        elif pos.n_signals == 1:
            self.tc, self.st_run = self.map_1d()
        elif pos.n_signals > 2:
            self.tc, self.st_run = self.map_nd()
        else:
            raise ValueError("pos dims must be >= 1")

        # Nelpy metrics replace zeros in their occupancy array with epsilon.
        # Preserve measured dwell so those bins stay unvisited at a zero cutoff.
        self._raw_occupancy = self.tc._occupancy.copy()

    def map_1d(
        self,
        pos: Optional[Union[nel.AnalogSignalArray, nel.PositionArray]] = None,
        use_base_class: bool = False,
    ) -> tuple[Any, Any]:
        """Maps 1D data for the spatial tuning curve.

        Parameters
        ----------
        pos : Optional[Union[nel.AnalogSignalArray, nel.PositionArray]]
            Position data.
        use_base_class : bool, optional
            Whether to use the new NDimensionalBinner base class functionality.
            Default is False to maintain backward compatibility.

        Returns
        -------
        tuple
            A tuple containing the tuning curve and restricted spike train.
        """
        # dir_epoch is deprecated input
        if self.dir_epoch is not None:
            # warn user
            logging.warning(
                "dir_epoch is deprecated and will be removed. Epoch data by direction prior to calling SpatialMap"
            )
            self.st = self.st[self.dir_epoch]
            self.pos = self.pos[self.dir_epoch]

        # restrict spike trains to those epochs during which the animal was running
        st_run = self.st[self.run_epochs]

        # log warning if st_run is empty following restriction
        if st_run.isempty:
            logging.warning(
                "No spike trains during running epochs"
            )  # This will log it but not raise a warning
            warnings.warn("No spike trains during running epochs", UserWarning)

        # take pos as input for case of shuffling
        if pos is not None:
            pos_run = pos[self.run_epochs]
        else:
            pos_run = self.pos[self.run_epochs]

        # Use dimension-specific min/max values (dimension 0 for 1D)
        x_min, x_max = self.dim_minmax_array[0]

        # Use dimension-specific bin size for x-axis (dimension 0)
        x_binsize = self.s_binsize_array[0]
        self.x_edges = np.arange(x_min, x_max + x_binsize, x_binsize)

        # Use new base class method if requested
        if use_base_class:
            bin_edges = [self.x_edges]
            tc, occupancy, ratemap = self.create_nd_tuning_curve(
                st_data=st_run,
                pos_data=pos_run,
                bin_edges=bin_edges,
                min_duration=self.min_duration,
                minbgrate=self.minbgrate,
                tuning_curve_sigma=self.tuning_curve_sigma_array,
                smooth_mode=self.smooth_mode,
                smooth_before_division=self.smooth_before_division,
                interpolate_dwell=self.interpolate_dwell,
                mask_after_smoothing=self.mask_after_smoothing,
            )
            return tc, st_run

        smooth_spikes = False
        if (self.smooth_before_division or self.interpolate_dwell) and isinstance(
            st_run, nel.core._eventarray.SpikeTrainArray
        ):
            occupancy, ratemap = self._compute_spike_map(
                st_run,
                pos_run,
                [self.x_edges],
                self.interpolate_dwell,
                self.tuning_curve_sigma_array if self.smooth_before_division else None,
                self.smooth_mode,
            )
            smooth_spikes = self.smooth_before_division
        else:
            occupancy = self.compute_occupancy_1d(pos_run)
            ratemap = self.compute_ratemap_1d(st_run, pos_run, occupancy)

        # enforce minimum background firing rate
        # background firing rate of xx Hz
        ratemap[ratemap < self.minbgrate] = self.minbgrate

        # enforce minimum background occupancy
        _mask_low_dwell(ratemap, occupancy, self.min_duration)

        # Nelpy reconstructs equally spaced bins from these endpoints. Use the
        # histogram extent, which may extend beyond a non-divisible x_max.
        tc = nel.TuningCurve1D(
            ratemap=ratemap,
            extmin=self.x_edges[0],
            extmax=self.x_edges[-1],
        )

        tc._occupancy = occupancy

        if self.tuning_curve_sigma is not None and not smooth_spikes:
            if self.tuning_curve_sigma > 0:
                tc.smooth(
                    sigma=self.tuning_curve_sigma, inplace=True, mode=self.smooth_mode
                )

        if self.mask_after_smoothing:
            tc.ratemap[:, ~_occupancy_mask(occupancy, self.min_duration)] = 0
        return tc, st_run

    def compute_occupancy_1d(
        self, pos_run: Union[nel.AnalogSignalArray, nel.PositionArray]
    ) -> NDArray[Any]:
        """Computes the occupancy for 1D position data.

        Parameters
        ----------
        pos_run : object
            Restricted position data for running.

        Returns
        -------
        np.ndarray
            Occupancy values per bin.
        """
        occupancy, _ = np.histogram(pos_run.data[0, :], bins=self.x_edges)
        return occupancy / pos_run.fs

    def compute_ratemap_1d(
        self,
        st_run: Union[nel.SpikeTrainArray, nel.AnalogSignalArray],
        pos_run: Union[nel.AnalogSignalArray, nel.PositionArray],
        occupancy: NDArray[Any],
    ) -> NDArray[Any]:
        """Computes the ratemap for 1D data.

        Parameters
        ----------
        st_run : object
            Spike train data restricted to running epochs.
        pos_run : object
            Position data restricted to running epochs.
        occupancy : np.ndarray
            Occupancy values per bin.

        Returns
        -------
        np.ndarray
            Ratemap values for the given spike and position data.
        """
        # initialize ratemap
        ratemap = np.zeros((st_run.data.shape[0], occupancy.shape[0]))

        if st_run.isempty:
            return ratemap

        mask = ~np.isnan(pos_run.data).any(axis=0)
        x_pos, ts = (
            pos_run.data[0, mask],
            pos_run.abscissa_vals[mask],
        )
        # if data to map is spike train (point process)
        if isinstance(st_run, nel.core._eventarray.SpikeTrainArray):
            for i in range(st_run.data.shape[0]):
                # get spike counts in each bin
                (
                    ratemap[i, : len(self.x_edges)],
                    _,
                ) = np.histogram(
                    np.interp(st_run.data[i], ts, x_pos, left=np.nan, right=np.nan),
                    bins=self.x_edges,
                )

        # if data to map is analog signal (continuous)
        elif isinstance(st_run, nel.core._analogsignalarray.AnalogSignalArray):
            # get x location for every sample and mask invalid positions
            x = np.interp(st_run.abscissa_vals, ts, x_pos, left=np.nan, right=np.nan)
            positions = x.reshape(-1, 1)
            valid_mask = ~np.isnan(positions).any(axis=1)

            if np.any(valid_mask):
                # Use 1D binned statistic to compute mean values per bin
                pos_valid = positions[valid_mask][:, 0]
                for uu in range(st_run.data.shape[0]):
                    vals = st_run.data[uu, valid_mask]
                    ratemap[uu], _, _ = binned_statistic_dd(
                        pos_valid,
                        vals,
                        statistic="mean",
                        bins=[self.x_edges],
                    )

        # divide by occupancy only for spike-train (counts -> rates).
        if isinstance(st_run, nel.core._eventarray.SpikeTrainArray):
            _spike_counts_to_rates(
                ratemap, occupancy, [self.x_edges], None, self.smooth_mode
            )

        # remove nans and infs
        bad_idx = np.isnan(ratemap) | np.isinf(ratemap)
        ratemap[bad_idx] = 0

        return ratemap

    def map_2d(
        self,
        pos: Optional[Union[nel.AnalogSignalArray, nel.PositionArray]] = None,
        use_base_class: bool = False,
    ) -> tuple[Any, Any]:
        """Maps 2D data for the spatial tuning curve.

        Parameters
        ----------
        pos : Union[nel.AnalogSignalArray, nel.PositionArray]
            Position data.
        use_base_class : bool, optional
            Whether to use the new NDimensionalBinner base class functionality.
            Default is False to maintain backward compatibility.

        Returns
        -------
        tuple
            A tuple containing the tuning curve and restricted spike train.
        """
        # restrict spike trains to those epochs during which the animal was running
        st_run = self.st[self.run_epochs]

        # log warning if st_run is empty following restriction
        if st_run.isempty:
            logging.warning(
                "No spike trains during running epochs"
            )  # This will log it but not raise a warning
            warnings.warn("No spike trains during running epochs", UserWarning)

        # take pos as input for case of shuffling
        if pos is not None:
            pos_run = pos[self.run_epochs]
        else:
            pos_run = self.pos[self.run_epochs]

        # Use dimension-specific min/max values
        ext_xmin, ext_xmax = self.dim_minmax_array[0]
        ext_ymin, ext_ymax = self.dim_minmax_array[1]

        # create bin edges
        # Use dimension-specific bin sizes
        x_binsize = self.s_binsize_array[0]
        y_binsize = self.s_binsize_array[1]
        self.x_edges = np.arange(ext_xmin, ext_xmax + x_binsize, x_binsize)
        self.y_edges = np.arange(ext_ymin, ext_ymax + y_binsize, y_binsize)

        # Use new base class method if requested
        if use_base_class:
            bin_edges = [self.x_edges, self.y_edges]
            tc, occupancy, ratemap = self.create_nd_tuning_curve(
                st_data=st_run,
                pos_data=pos_run,
                bin_edges=bin_edges,
                min_duration=self.min_duration,
                minbgrate=self.minbgrate,
                tuning_curve_sigma=self.tuning_curve_sigma_array,
                smooth_mode=self.smooth_mode,
                smooth_before_division=self.smooth_before_division,
                interpolate_dwell=self.interpolate_dwell,
                mask_after_smoothing=self.mask_after_smoothing,
            )
            return tc, st_run

        # Original implementation
        # number of bins in each dimension
        ext_nx, ext_ny = len(self.x_edges) - 1, len(self.y_edges) - 1

        smooth_spikes = False
        if (self.smooth_before_division or self.interpolate_dwell) and isinstance(
            st_run, nel.core._eventarray.SpikeTrainArray
        ):
            occupancy, ratemap = self._compute_spike_map(
                st_run,
                pos_run,
                [self.x_edges, self.y_edges],
                self.interpolate_dwell,
                self.tuning_curve_sigma_array if self.smooth_before_division else None,
                self.smooth_mode,
            )
            smooth_spikes = self.smooth_before_division
        else:
            occupancy = self.compute_occupancy_2d(pos_run)
            ratemap = self.compute_ratemap_2d(st_run, pos_run, occupancy)

        # enforce minimum background occupancy
        _mask_low_dwell(ratemap, occupancy, self.min_duration)

        # enforce minimum background firing rate
        # background firing rate of xx Hz
        ratemap[ratemap < self.minbgrate] = self.minbgrate

        # Coordinate labels and physical smoothing widths must use the same
        # extent as the histograms, including bins extending past requested bounds.
        tc = nel.TuningCurve2D(
            ratemap=ratemap,
            ext_xmin=self.x_edges[0],
            ext_ymin=self.y_edges[0],
            ext_xmax=self.x_edges[-1],
            ext_ymax=self.y_edges[-1],
            ext_ny=ext_ny,
            ext_nx=ext_nx,
        )
        tc._occupancy = occupancy

        if not smooth_spikes and np.any(self.tuning_curve_sigma_array > 0):
            tc.smooth(
                sigma=self.tuning_curve_sigma_array, inplace=True, mode=self.smooth_mode
            )

        if self.mask_after_smoothing:
            tc.ratemap[:, ~_occupancy_mask(occupancy, self.min_duration)] = 0
        return tc, st_run

    def compute_occupancy_2d(
        self, pos_run: Union[nel.AnalogSignalArray, nel.PositionArray]
    ) -> NDArray[Any]:
        """Computes the occupancy for 2D position data.

        Parameters
        ----------
        pos_run : object
            Restricted position data for running.

        Returns
        -------
        np.ndarray
            Occupancy values per bin.
        """
        occupancy, _, _ = np.histogram2d(
            pos_run.data[0, :], pos_run.data[1, :], bins=(self.x_edges, self.y_edges)
        )
        return occupancy / pos_run.fs

    def compute_ratemap_2d(
        self,
        st_run: Union[nel.SpikeTrainArray, nel.AnalogSignalArray],
        pos_run: Union[nel.AnalogSignalArray, nel.PositionArray],
        occupancy: NDArray[Any],
    ) -> NDArray[Any]:
        """Computes the ratemap for 2D data.

        Parameters
        ----------
        st_run : object
            Spike train data restricted to running epochs.
        pos_run : object
            Position data restricted to running epochs.
        occupancy : np.ndarray
            Occupancy values per bin.

        Returns
        -------
        np.ndarray
            Ratemap values for the given spike and position data.
        """
        ratemap = np.zeros(
            (st_run.data.shape[0], occupancy.shape[0], occupancy.shape[1])
        )
        if st_run.isempty:
            return ratemap

        # remove nans from position data for interpolation
        mask = ~np.isnan(pos_run.data).any(axis=0)
        x_pos, y_pos, ts = (
            pos_run.data[0, mask],
            pos_run.data[1, mask],
            pos_run.abscissa_vals[mask],
        )

        if isinstance(st_run, nel.core._eventarray.SpikeTrainArray):
            for i in range(st_run.data.shape[0]):
                ratemap[i, : len(self.x_edges), : len(self.y_edges)], _, _ = (
                    np.histogram2d(
                        np.interp(st_run.data[i], ts, x_pos, left=np.nan, right=np.nan),
                        np.interp(st_run.data[i], ts, y_pos, left=np.nan, right=np.nan),
                        bins=(self.x_edges, self.y_edges),
                    )
                )

        elif isinstance(st_run, nel.core._analogsignalarray.AnalogSignalArray):
            x = np.interp(st_run.abscissa_vals, ts, x_pos, left=np.nan, right=np.nan)
            y = np.interp(st_run.abscissa_vals, ts, y_pos, left=np.nan, right=np.nan)
            positions = np.vstack((x, y)).T
            valid_mask = ~np.isnan(positions).any(axis=1)

            if np.any(valid_mask):
                pos_valid = positions[valid_mask]
                for uu in range(st_run.data.shape[0]):
                    vals = st_run.data[uu, valid_mask]
                    ratemap[uu], _, _ = binned_statistic_dd(
                        pos_valid,
                        vals,
                        statistic="mean",
                        bins=(self.x_edges, self.y_edges),
                    )

        # divide by occupancy only for spike-train (counts -> rates).
        if isinstance(st_run, nel.core._eventarray.SpikeTrainArray):
            _spike_counts_to_rates(
                ratemap, occupancy, [self.x_edges, self.y_edges], None, self.smooth_mode
            )

        bad_idx = np.isnan(ratemap) | np.isinf(ratemap)
        ratemap[bad_idx] = 0

        return ratemap

    def map_nd(
        self, pos: Optional[Union[nel.AnalogSignalArray, nel.PositionArray]] = None
    ) -> tuple[Any, Any]:
        """Maps N-dimensional data for the spatial tuning curve using the base class.

        Parameters
        ----------
        pos : Optional[Union[nel.AnalogSignalArray, nel.PositionArray]]
            Position data.

        Returns
        -------
        tuple
            A tuple containing the tuning curve and restricted spike train.
        """
        # restrict spike trains to those epochs during which the animal was running
        st_run = self.st[self.run_epochs]

        # log warning if st_run is empty following restriction
        if st_run.isempty:
            logging.warning(
                "No spike trains during running epochs"
            )  # This will log it but not raise a warning
            warnings.warn("No spike trains during running epochs", UserWarning)

        # take pos as input for case of shuffling
        if pos is not None:
            pos_run = pos[self.run_epochs]
        else:
            pos_run = self.pos[self.run_epochs]

        # Create bin edges for each dimension
        bin_edges = []
        for dim_idx in range(self.dim):
            # Use dimension-specific min/max from dim_minmax_array
            dim_min, dim_max = self.dim_minmax_array[dim_idx]

            # Use dimension-specific bin size
            dim_binsize = self.s_binsize_array[dim_idx]
            edges = np.arange(dim_min, dim_max + dim_binsize, dim_binsize)
            bin_edges.append(edges)

        # Store bin edges for compatibility with existing code
        self.x_edges = bin_edges[0]
        if len(bin_edges) > 1:
            self.y_edges = bin_edges[1]

        # Use the base class method to create the tuning curve
        tc, occupancy, ratemap = self.create_nd_tuning_curve(
            st_data=st_run,
            pos_data=pos_run,
            bin_edges=bin_edges,
            min_duration=self.min_duration,
            minbgrate=self.minbgrate,
            tuning_curve_sigma=self.tuning_curve_sigma_array,
            smooth_mode=self.smooth_mode,
            smooth_before_division=self.smooth_before_division,
            interpolate_dwell=self.interpolate_dwell,
            mask_after_smoothing=self.mask_after_smoothing,
        )

        return tc, st_run

    def shuffle_spatial_information(self) -> NDArray[Any]:
        """Shuffle spatial information and compute p-values for observed vs. null.

        This method creates shuffled coordinates of the position data and computes
        spatial information for each shuffle. The p-values for the observed
        spatial information against the null distribution are calculated.

        Returns
        -------
        np.ndarray
            P-values for the spatial information.

        Notes
        -----
        Draws distinct nonzero circular shifts without replacement. For N
        running position samples, p-values use at most N - 1 shifts. The
        requested ``n_shuff`` value is preserved. At least two running samples
        and a positive integer shuffle count are required.
        """

        if (
            isinstance(self.n_shuff, (bool, np.bool_))
            or not isinstance(self.n_shuff, (int, np.integer))
            or self.n_shuff <= 0
        ):
            raise ValueError("n_shuff must be a positive integer")

        pos_run = self.pos[self.run_epochs]
        if pos_run.isempty or pos_run.data.shape[1] < 2:
            raise ValueError(
                "Spatial information shuffling requires at least two running position samples"
            )

        # Offsets differing by a full recording length produce the same roll.
        # Zero is the observation, already included in the p-value correction.
        available = pos_run.data.shape[1] - 1
        count = min(self.n_shuff, available)
        shifts = np.random.choice(available, size=count, replace=False) + 1

        def get_spatial_infos(shift: int) -> NDArray[Any]:
            # Allocate a trajectory only when its worker needs it. Keep the
            # original timestamps, sampling rate and running support.
            shuffled_pos = copy.copy(pos_run)
            shuffled_pos.data = np.roll(pos_run.data, shift, axis=1)
            if self.dim == 1:
                tc, _ = self.map_1d(shuffled_pos)
            elif self.dim == 2:
                tc, _ = self.map_2d(shuffled_pos)
            else:
                tc, _ = self.map_nd(shuffled_pos)
            return tc.spatial_information()

        if self.parallel_shuff:
            num_cores = min(multiprocessing.cpu_count(), len(shifts))
            shuffle_spatial_info = Parallel(n_jobs=num_cores)(
                delayed(get_spatial_infos)(shift) for shift in shifts
            )
        else:
            shuffle_spatial_info = [get_spatial_infos(shift) for shift in shifts]

        # calculate p values for the obs vs null
        _, self.spatial_information_pvalues, self.spatial_information_zscore = (
            get_significant_events(
                self.tc.spatial_information(), np.array(shuffle_spatial_info)
            )
        )

        return self.spatial_information_pvalues

    def find_fields(self, *, mask_unvisited: bool = False) -> None:
        """Find place fields in the spatial maps.

        This method detects place fields from the spatial maps and calculates
        their properties, including width, peak firing rate, and a mask for
        each detected field.

        Parameters
        ----------
        mask_unvisited : bool, optional
            If True, set rates in bins with no recorded dwell time to zero
            before field detection. This leaves the stored rate map unchanged.
            Detector smoothing can still extend a field into unvisited bins.
            By default, use all estimated rates.
        """
        if self.dim not in (1, 2):
            raise ValueError("Field detection supports only 1D and 2D maps")

        from skimage import measure

        field_width = []
        peak_rate = []
        mask = []
        visited = self.occupancy > 0 if mask_unvisited else None
        min_size = 0 if self.place_field_min_size is None else self.place_field_min_size

        if self.place_field_max_size is None and self.dim == 1:
            # For 1D, use the bin size for dimension 0
            self.place_field_max_size = self.tc.n_bins * self.s_binsize_array[0]
        elif self.place_field_max_size is None and self.dim == 2:
            # For 2D, use the average of both dimensions or the maximum
            avg_binsize = np.mean(self.s_binsize_array[:2])
            self.place_field_max_size = self.tc.n_bins * avg_binsize

        if self.dim == 1:
            # Use bin size for dimension 0 (x-axis)
            x_binsize = self.s_binsize_array[0]
            for ratemap_ in self.tc.ratemap:
                if visited is not None:
                    ratemap_ = np.where(visited, ratemap_, 0)
                map_fields = fields.map_stats2(
                    ratemap_,
                    threshold=self.place_field_thres,
                    min_size=min_size / x_binsize,
                    max_size=self.place_field_max_size / x_binsize,
                    min_peak=self.place_field_min_peak,
                    sigma=self.place_field_sigma,
                )
                if len(map_fields["sizes"]) == 0:
                    field_width.append(np.nan)
                    peak_rate.append(np.nan)
                    mask.append(map_fields["fields"])
                else:
                    field_width.append(
                        np.array(map_fields["sizes"]).max() * len(ratemap_) * x_binsize
                    )
                    peak_rate.append(np.array(map_fields["peaks"]).max())
                    mask.append(map_fields["fields"])

        if self.dim == 2:
            # Keep the existing size filters independent of width measurement.
            avg_binsize = np.mean(self.s_binsize_array[:2])
            for ratemap_ in self.tc.ratemap:
                if visited is not None:
                    ratemap_ = np.where(visited, ratemap_, 0)
                peaks = fields.compute_2d_place_fields(
                    ratemap_,
                    min_firing_rate=self.place_field_min_peak,
                    thresh=self.place_field_thres,
                    min_size=min_size / avg_binsize,
                    max_size=(self.place_field_max_size / avg_binsize),
                    sigma=self.place_field_sigma,
                )
                mask.append(peaks)
                if not np.any(peaks):
                    field_width.append(np.nan)
                    peak_rate.append(np.nan)
                    continue

                primary_field = peaks == 1
                if not np.any(primary_field):
                    field_width.append(np.nan)
                    peak_rate.append(np.nan)
                    continue

                # Measure the strongest field boundary from its binary mask so
                # multi-field label transitions do not become the plotted width contour.
                bc = measure.find_contours(
                    primary_field.astype(float),
                    0.5,
                    fully_connected="low",
                    positive_orientation="low",
                )
                if len(bc) == 0:
                    field_width.append(np.nan)
                    peak_rate.append(np.nan)
                else:
                    primary_contour = max(bc, key=lambda contour: contour.shape[0])
                    if primary_contour.shape[0] < 3:
                        field_width.append(np.nan)
                        peak_rate.append(np.nan)
                    else:
                        # Contour axes follow the ratemap's (x, y) bin order.
                        coordinates = primary_contour * self.s_binsize_array
                        field_width.append(np.max(pdist(coordinates, "euclidean")))
                        peak_rate.append(ratemap_[primary_field].max())

        self.tc.field_width = np.array(field_width)
        self.tc.field_peak_rate = np.array(peak_rate)
        self.tc.field_mask = np.array(mask)
        self.tc.n_fields = np.array(
            [len(np.unique(mask_)) - 1 for mask_ in self.tc.field_mask]
        )

    def save_mat_file(self, basepath: str, UID: Optional[Any] = None) -> None:
        """Save firing rate map data to a .mat file in MATLAB format.

        The saved file will contain the following variables:
        - map: a 1xN cell array containing the ratemaps, where N is the number of ratemaps.
        - field: a 1xN cell array containing the field masks, if they exist.
        - n_fields: the number of fields detected.
        - size: the width of the detected fields.
        - peak: the peak firing rate of the detected fields.
        - occupancy: the occupancy map.
        - spatial_information: the spatial information of the ratemaps.
        - spatial_sparsity: the spatial sparsity of the ratemaps.
        - x_bins: the bin edges for the x-axis of the ratemaps.
        - y_bins: the bin edges for the y-axis of the ratemaps.
        - run_epochs: the time points at which the animal was running.
        - speed: the speed data.
        - timestamps: the timestamps for the speed data.
        - pos: the position data.

        The file will be saved to a .mat file with the name `basepath.ratemap.firingRateMap.mat`,
        where `basepath` is the base path of the data.

        Parameters
        ----------
        basepath : str
            The base path for saving the .mat file.
        UID : Optional[Any], optional
            A unique identifier for the data (default is None).

        Returns
        -------
        None
        """
        if self.dim != 2:
            raise ValueError("MATLAB export supports only 2D maps")

        # set up dict
        firingRateMap = {}

        # store UID if exist
        if UID is not None:
            firingRateMap["UID"] = UID.tolist()

        # set up empty fields for conversion to matlab cell array
        firingRateMap["map"] = np.empty(self.tc.ratemap.shape[0], dtype=object)

        # Iterate over the ratemaps and store each one in a cell of the cell array
        for i, ratemap in enumerate(self.tc.ratemap):
            firingRateMap["map"][i] = ratemap

        # store occupancy
        firingRateMap["occupancy"] = self.occupancy

        # store bin edges
        firingRateMap["x_bins"] = self.tc.xbins.tolist()
        firingRateMap["y_bins"] = self.tc.ybins.tolist()

        # store field mask if exist
        if hasattr(self.tc, "field_mask"):
            firingRateMap["field"] = np.empty(self.tc.ratemap.shape[0], dtype=object)
            for i, field_mask in enumerate(self.tc.field_mask):
                firingRateMap["field"][i] = field_mask

            # store field finding info
            firingRateMap["n_fields"] = self.tc.n_fields.tolist()
            firingRateMap["size"] = self.tc.field_width.tolist()
            firingRateMap["peak"] = self.tc.field_peak_rate.tolist()

        # store spatial metrics
        firingRateMap["spatial_information"] = self.tc.spatial_information().tolist()
        if hasattr(self, "spatial_information_pvalues"):
            firingRateMap["spatial_information_pvalues"] = (
                self.spatial_information_pvalues.tolist()
            )
        firingRateMap["spatial_sparsity"] = self.tc.spatial_sparsity().tolist()

        # store position speed and timestamps
        if self.speed is None:
            raise RuntimeError("Speed data is unavailable")
        firingRateMap["timestamps"] = self.speed.abscissa_vals.tolist()
        firingRateMap["pos"] = self.pos.data
        firingRateMap["speed"] = self.speed.data.tolist()
        firingRateMap["run_epochs"] = self.run_epochs.time.tolist()

        # store epoch interval
        firingRateMap["epoch_interval"] = [
            self.pos.support.start,
            self.pos.support.stop,
        ]

        # save matlab file
        savemat(
            os.path.join(
                basepath, os.path.basename(basepath) + ".ratemap.firingRateMap.mat"
            ),
            {"firingRateMap": firingRateMap},
        )

    def _unit_subset(self, unit_list):
        newtuningcurve = copy.copy(self)
        newtuningcurve.st = newtuningcurve.st._unit_subset(unit_list)
        newtuningcurve.st_run = newtuningcurve.st_run._unit_subset(unit_list)
        newtuningcurve.tc = self.tc._unit_subset(unit_list)
        return newtuningcurve

    @property
    def is2d(self):
        return self.tc.is2d

    @property
    def occupancy(self):
        return getattr(self, "_raw_occupancy", self.tc._occupancy)

    @property
    def smoothed_occupancy(self) -> NDArray[np.float64]:
        """Return local sampling support in seconds using the configured kernel.

        Returns
        -------
        np.ndarray
            Gaussian-filtered occupancy with the same shape as raw occupancy.
            For spike maps smoothed before division this is the rate denominator.
        """
        if not self.occupancy.size or not np.any(self.tuning_curve_sigma_array > 0):
            return self.occupancy.copy()
        sigma_bins = self.tuning_curve_sigma_array / self.s_binsize_array
        return gaussian_filter(self.occupancy, sigma=sigma_bins, mode=self.smooth_mode)

    @property
    def occupancy_mask(self) -> NDArray[np.bool_]:
        """Return bins with positive unsmoothed dwell meeting `min_duration`."""
        return _occupancy_mask(self.occupancy, self.min_duration)

    @property
    def n_units(self):
        return self.tc.n_units

    @property
    def shape(self):
        return self.tc.shape

    @override
    def __repr__(self) -> str:
        return self.tc.__repr__()

    @property
    def isempty(self):
        return self.tc.isempty

    @property
    def ratemap(self):
        return self.tc.ratemap

    def __len__(self):
        return self.tc.__len__()

    def smooth(self, **kwargs: Any) -> Any:
        """Smooth the tuning curve and optionally reapply the occupancy mask.

        Parameters
        ----------
        **kwargs
            Arguments passed to the nelpy tuning curve's smooth method.

        Returns
        -------
        nelpy tuning curve
            Smoothed curve, updated in place when `inplace=True`.
        """
        tc = self.tc.smooth(**kwargs)
        if self.mask_after_smoothing:
            tc.ratemap[:, ~self.occupancy_mask] = 0
        return tc

    @property
    def mean(self):
        return self.tc.mean

    @property
    def std(self):
        return self.tc.std

    @property
    def max(self):
        return self.tc.max

    @property
    def min(self):
        return self.tc.min

    @property
    def mask(self):
        return self.tc.mask

    @property
    def n_bins(self):
        return self.tc.n_bins

    @property
    def n_xbins(self):
        return self.tc.n_xbins

    @property
    def n_ybins(self):
        return self.tc.n_ybins

    @property
    def xbins(self):
        return self.tc.xbins

    @property
    def ybins(self):
        return self.tc.ybins

    @property
    def xbin_centers(self):
        return self.tc.xbin_centers

    @property
    def ybin_centers(self):
        return self.tc.ybin_centers

    @property
    def bin_centers(self):
        return self.tc.bin_centers

    @property
    def bins(self):
        return self.tc.bins

    def normalize(self, **kwargs):
        return self.tc.normalize(**kwargs)

    @property
    def spatial_sparsity(self):
        return self.tc.spatial_sparsity

    @property
    def spatial_information(self):
        return self.tc.spatial_information

    @property
    def information_rate(self):
        return self.tc.information_rate

    @property
    def spatial_selectivity(self):
        return self.tc.spatial_selectivity

    def __sub__(self, other):
        return self.tc.__sub__(other)

    def __mul__(self, other):
        return self.tc.__mul__(other)

    def __rmul__(self, other):
        return self.tc.__rmul__(other)

    def __truediv__(self, other):
        return self.tc.__truediv__(other)

    def __iter__(self):
        return self.tc.__iter__()

    def __next__(self):
        return self.tc.__next__()

    def __getitem__(self, *idx):
        return self.tc.__getitem__(*idx)

    def _get_peak_firing_order_idx(self):
        return self.tc._get_peak_firing_order_idx()

    def get_peak_firing_order_ids(self):
        return self.tc.get_peak_firing_order_ids()

    def _reorder_units_by_idx(self):
        return self.tc._reorder_units_by_idx()

    def reorder_units_by_ids(self):
        return self.tc.reorder_units_by_ids()

    def reorder_units(self):
        return self.tc.reorder_units()
