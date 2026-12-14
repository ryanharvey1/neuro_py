import multiprocessing
import warnings
from typing import Any, Iterator, List, Optional, Tuple, Union

import numpy as np
from joblib import Parallel, delayed
from nelpy import TuningCurve1D
from nelpy.analysis import replay
from nelpy.core import BinnedSpikeTrainArray
from nelpy.decoding import decode1D as decode
from numba import jit, njit, prange
from numpy.typing import NDArray
from typing_extensions import override

from neuro_py.ensemble.pairwise_bias_correlation import (
    _bias_tensor_unchecked,
    _check_bias_tensor_size,
    _shuffle_p_value,
    _shuffle_z_score,
    _validate_intervals,
    _validate_spike_sequence,
    bias_tensor,
    cosine_similarity_matrices,
    skew_bias_matrix,
)
from neuro_py.process.peri_event import crossCorr


@njit(cache=True, nogil=True)
def __weighted_regression_2d_jit(
    weights: NDArray[Any],
    x_coords: NDArray[Any],
    y_coords: NDArray[Any],
    time_coords: NDArray[Any],
) -> tuple[Any, Any, Any, Any, Any, Any, Any]:
    # One posterior pass, O(nx + ny + nt) scratch space. Marginal moments
    # avoid a full-size NaN-cleaned copy and repeated posterior traversals.
    # Serial nogil execution avoids thread-launch overhead for short events
    # and allows callers to parallelize across events/shuffles instead.
    nx, ny, nt = weights.shape
    wx = np.zeros(nx, dtype=np.float64)
    wy = np.zeros(ny, dtype=np.float64)
    wt = np.zeros(nt, dtype=np.float64)
    xt = np.zeros(nt, dtype=np.float64)
    yt = np.zeros(nt, dtype=np.float64)
    x_traj = np.full(nt, np.nan, dtype=weights.dtype)
    y_traj = np.full(nt, np.nan, dtype=weights.dtype)
    if nx == 0 or ny == 0 or nt == 0:
        return np.nan, x_traj, y_traj, np.nan, np.nan, np.nan, np.nan

    # Subtract origins in float64, including for float32 posteriors with
    # absolute timestamps. Never downcast supplied coordinates to float32.
    x = x_coords.astype(np.float64) - np.float64(x_coords[0])
    y = y_coords.astype(np.float64) - np.float64(y_coords[0])
    t = time_coords.astype(np.float64) - np.float64(time_coords[0])
    # Decoders often return transposed/Fortran views. Traverse their short
    # stride innermost without copying to a contiguous posterior.
    if abs(weights.strides[2]) <= min(abs(weights.strides[0]), abs(weights.strides[1])):
        for i in range(nx):
            for j in range(ny):
                mass = 0.0
                for k in range(nt):
                    w = np.float64(weights[i, j, k])
                    if np.isnan(w):
                        continue
                    if w < 0.0 or not np.isfinite(w):
                        raise ValueError(
                            "weights must be nonnegative and finite or NaN"
                        )
                    mass += w
                    wt[k] += w
                    xt[k] += w * x[i]
                    yt[k] += w * y[j]
                wx[i] += mass
                wy[j] += mass
    elif abs(weights.strides[0]) <= abs(weights.strides[1]):
        for k in range(nt):
            for j in range(ny):
                mass = 0.0
                x_mass = 0.0
                for i in range(nx):
                    w = np.float64(weights[i, j, k])
                    if np.isnan(w):
                        continue
                    if w < 0.0 or not np.isfinite(w):
                        raise ValueError(
                            "weights must be nonnegative and finite or NaN"
                        )
                    mass += w
                    x_mass += w * x[i]
                    wx[i] += w
                wy[j] += mass
                wt[k] += mass
                xt[k] += x_mass
                yt[k] += mass * y[j]
    else:
        # Time-major decoder slices can have Y, rather than X, contiguous.
        for k in range(nt):
            for i in range(nx):
                mass = 0.0
                y_mass = 0.0
                for j in range(ny):
                    w = np.float64(weights[i, j, k])
                    if np.isnan(w):
                        continue
                    if w < 0.0 or not np.isfinite(w):
                        raise ValueError(
                            "weights must be nonnegative and finite or NaN"
                        )
                    mass += w
                    y_mass += w * y[j]
                    wy[j] += w
                wx[i] += mass
                wt[k] += mass
                xt[k] += mass * x[i]
                yt[k] += y_mass

    total = np.sum(wt)
    if total == 0.0:
        return np.nan, x_traj, y_traj, np.nan, np.nan, np.nan, np.nan
    if not np.isfinite(total):
        raise ValueError("total weight must be finite")
    mx = np.dot(wx, x) / total
    my = np.dot(wy, y) / total
    mt = np.dot(wt, t) / total
    # Centered marginal variances avoid subtracting large raw second moments.
    vxx = 0.0
    vyy = 0.0
    vtt = 0.0
    cxt = 0.0
    cyt = 0.0
    for i in range(nx):
        vxx += wx[i] * (x[i] - mx) ** 2
    for j in range(ny):
        vyy += wy[j] * (y[j] - my) ** 2
    for k in range(nt):
        dt = t[k] - mt
        vtt += wt[k] * dt * dt
        cxt += (xt[k] - mx * wt[k]) * dt
        cyt += (yt[k] - my * wt[k]) * dt
    if vtt == 0.0:
        return np.nan, x_traj, y_traj, np.nan, np.nan, np.nan, np.nan

    slope_x = cxt / vtt
    slope_y = cyt / vtt
    mean_x = mx + np.float64(x_coords[0])
    mean_y = my + np.float64(y_coords[0])
    for k in range(nt):
        x_traj[k] = mean_x + slope_x * (t[k] - mt)
        y_traj[k] = mean_y + slope_y * (t[k] - mt)

    # Variance-weighted multivariate regression R². No direction
    # sign: opposing slopes must not cancel; spatial axes share physical units.
    spatial_var = vxx + vyy
    score = np.nan
    if spatial_var > 0.0:
        r2 = (cxt / spatial_var) * slope_x + (cyt / spatial_var) * slope_y
        score = min(1.0, max(0.0, r2))
    return score, x_traj, y_traj, slope_x, slope_y, mean_x, mean_y


weighted_regression_2d_jit = __weighted_regression_2d_jit


def weighted_regression_2d(
    weights: NDArray[Any],
    x_coords: Optional[NDArray[Any]] = None,
    y_coords: Optional[NDArray[Any]] = None,
    time_coords: Optional[NDArray[Any]] = None,
) -> tuple[Any, Any, Any, Any, Any, Any, Any]:
    """Score a linear 2D trajectory by posterior-weighted regression.

    Parameters
    ----------
    weights : ndarray, shape (n_x, n_y, n_time)
        Nonnegative posterior weights. NaNs contribute zero weight. Each time
        slice should sum to one for equal weighting of decoded time bins;
        otherwise its total mass determines its temporal weight. Float32 and
        float64 arrays are used without a full-size copy.
    x_coords, y_coords : ndarray, optional
        One-dimensional spatial bin centers, defaulting to bin indices. Use
        the same physical units on both axes for rotation invariance.
    time_coords : ndarray, optional
        One-dimensional time coordinates, defaulting to bin indices. Pass
        actual elapsed times when bins are irregular or have been removed.

    Returns
    -------
    r2 : float
        Variance-weighted multivariate regression R-squared, in [0, 1]. Higher values indicate stronger linear movement.
        NaN for zero total weight, zero temporal variance, or zero total
        spatial variance.
    x_traj, y_traj : ndarray
        Fitted straight trajectory at each supplied time (not posterior COM).
        Float32 inputs retain float32 trajectory arrays; otherwise float64.
    slope_x, slope_y : float
        Signed fitted velocities in spatial units per time unit.
    mean_x, mean_y : float
        Posterior-weighted spatial means, not regression intercepts.

    Raises
    ------
    ValueError
        If shapes are incompatible, coordinates are nonfinite, or weights
        contain negative values or infinities.

    Notes
    -----
    With posterior-weighted covariances C and variances V, the score is
    ``(C_xt**2 + C_yt**2) / (V_tt * (V_xx + V_yy))``.
    It equals ``1 - SSE / SST`` for the weighted vector regression
    ``(X, Y) = mean_position + velocity * (T - mean_time)``. This penalizes
    posterior uncertainty as well as departures from constant velocity.

    Direction is available through the slopes. Use an upper-tail shuffle
    test for R-squared. Curved or reversing sequences can have low R-squared;
    this is not a general measure of trajectory continuity.

    The cached, GIL-releasing Numba kernel scans the posterior once using
    float64 accumulators and O(n_x + n_y + n_time) auxiliary memory. Warm up
    each dtype/layout before timing; parallelize across events, not within
    each short event. ``weighted_regression_2d_jit`` exposes the same kernel for
    prevalidated float32/float64 arrays and matching finite coordinate arrays.

    Examples
    --------
    >>> weights = np.zeros((3, 3, 3))
    >>> weights[np.arange(3), np.arange(2, -1, -1), np.arange(3)] = 1
    >>> weighted_regression_2d(weights)[0]
    1.0
    """
    weights = np.asarray(weights)
    if weights.ndim != 3:
        raise ValueError("weights must have shape (n_x, n_y, n_time)")
    if weights.dtype not in (np.dtype("float32"), np.dtype("float64")):
        if weights.dtype.kind not in "biuf":
            raise ValueError("weights must be real numeric values")
        weights = weights.astype(np.float64)

    coords = []
    for values, size in zip((x_coords, y_coords, time_coords), weights.shape):
        coord = (
            np.arange(size, dtype=np.float64)
            if values is None
            else np.asarray(values, dtype=np.float64)
        )
        if coord.ndim != 1 or coord.size != size:
            raise ValueError("coordinate lengths must match the posterior axes")
        if not np.all(np.isfinite(coord)):
            raise ValueError("coordinates must be finite")
        coords.append(coord)
    return __weighted_regression_2d_jit(weights, coords[0], coords[1], coords[2])


def _position_estimator_1d(
    posterior_prob: NDArray[Any],
    bin_centers: NDArray[Any],
    method: str,
    n_time_bins: int,
):
    """Helper function for 1D position decoding."""
    if posterior_prob.shape[1] != len(bin_centers):
        raise ValueError(
            f"Posterior shape {posterior_prob.shape[1]} doesn't match "
            f"bin_centers length {len(bin_centers)}"
        )

    position = np.full(n_time_bins, np.nan)

    for t in range(n_time_bins):
        P = posterior_prob[t]
        if np.sum(P) > 0:
            if method == "com":
                # Normalize probabilities
                P_norm = P / np.sum(P)
                # Calculate center of mass
                position[t] = np.sum(bin_centers * P_norm)
            elif method == "max":
                # Find the index of the maximum probability
                max_idx = np.argmax(P)
                position[t] = bin_centers[max_idx]

    return position


def _position_estimator_2d(
    posterior_prob: NDArray[Any],
    ybin_centers: NDArray[Any],
    xbin_centers: NDArray[Any],
    method: str,
    n_time_bins: int,
):
    """Helper function for 2D position decoding."""
    if posterior_prob.shape[1] != len(ybin_centers) or posterior_prob.shape[2] != len(
        xbin_centers
    ):
        raise ValueError(
            f"Posterior shape {posterior_prob.shape[1:]} doesn't match "
            f"bin_centers shapes ({len(ybin_centers)}, {len(xbin_centers)})"
        )

    # Create coordinate meshgrids
    # Using xy indexing so xx contains x-coords and yy contains y-coords
    xx, yy = np.meshgrid(xbin_centers, ybin_centers, indexing="xy")

    position = np.full((n_time_bins, 2), np.nan)  # [x, y] coordinates

    for t in range(n_time_bins):
        P = posterior_prob[t]
        if np.sum(P) > 0:
            if method == "com":
                # Normalize probabilities
                P_norm = P / np.sum(P)

                # Calculate center of mass
                position[t, 0] = np.sum(xx * P_norm)  # x-coordinate
                position[t, 1] = np.sum(yy * P_norm)  # y-coordinate

            elif method == "max":
                # Find the index of the maximum probability
                max_idx = np.unravel_index(np.argmax(P), P.shape)
                position[t, 0] = xx[max_idx]  # x-coordinate
                position[t, 1] = yy[max_idx]  # y-coordinate

    return position


def position_estimator(
    posterior_prob: NDArray[Any], *bin_centers: NDArray[Any], method: str = "com"
) -> NDArray[Any]:
    """
    Decode 1D or 2D position from posterior probability distributions.

    Parameters
    ----------
    posterior_prob : np.ndarray
        Posterior probability distributions over spatial bins for each time bin.
        For 1D: shape (n_time_bins, n_bins)
        For 2D: shape (n_time_bins, n_y_bins, n_x_bins)
        Each time slice should contain non-negative values.
    *bin_centers : np.ndarray
        Coordinate values for the center of each spatial bin.
        For 1D: single array of shape (n_bins,)
        For 2D: two arrays - y_bin_centers of shape (n_y_bins,) and
                x_bin_centers of shape (n_x_bins,)
    method : str, optional
        Decoding method to use. Options are:
        - "com" : Center of mass (weighted average) (default)
        - "max" : Maximum a posteriori (position of maximum probability)

    Returns
    -------
    position : np.ndarray
        Decoded positions for each time bin.
        For 1D: shape (n_time_bins,) containing position coordinates
        For 2D: shape (n_time_bins, 2) where position[:, 0] contains
                x-coordinates and position[:, 1] contains y-coordinates
        Time bins with zero probability sum are filled with NaN.

    Raises
    ------
    ValueError
        If method is not "com" or "max", or if dimensions don't match expectations.

    Notes
    -----
    For the center of mass method, probabilities are normalized before computing
    the weighted average. For time bins where all probabilities are zero,
    the decoded position is set to NaN.

    The function automatically detects whether to perform 1D or 2D decoding
    based on the shape of the posterior_prob array and number of bin_centers provided.

    Examples
    --------
    1D example:
    >>> posterior_1d = np.random.rand(10, 20)  # 10 time bins, 20 spatial bins
    >>> bin_centers = np.linspace(0, 19, 20)
    >>> positions = decode_position(posterior_1d, bin_centers)
    >>> positions.shape
    (10,)

    2D example:
    >>> posterior_2d = np.random.rand(10, 5, 4)  # 10 time bins, 5x4 spatial grid
    >>> y_centers = np.linspace(0, 4, 5)
    >>> x_centers = np.linspace(0, 3, 4)
    >>> positions = decode_position(posterior_2d, y_centers, x_centers)
    >>> positions.shape
    (10, 2)
    """
    if method not in ["com", "max"]:
        raise ValueError(f"Method '{method}' not recognized. Use 'com' or 'max'.")

    n_dims = len(posterior_prob.shape) - 1  # Subtract time dimension
    n_time_bins = posterior_prob.shape[0]

    if n_dims == 1:
        return _position_estimator_1d(
            posterior_prob, bin_centers[0], method, n_time_bins
        )
    elif n_dims == 2:
        if len(bin_centers) != 2:
            raise ValueError(
                "For 2D decoding, provide exactly 2 bin_centers arrays (y_centers, x_centers)"
            )
        return _position_estimator_2d(
            posterior_prob, bin_centers[0], bin_centers[1], method, n_time_bins
        )
    else:
        raise ValueError(f"Only 1D and 2D decoding supported, got {n_dims}D")


def WeightedCorr(
    weights: NDArray[Any],
    x: Optional[NDArray[Any]] = None,
    y: Optional[NDArray[Any]] = None,
) -> float:
    """
    Calculate the weighted correlation between the X and Y dimensions of the matrix.

    Parameters
    ----------
    weights : np.ndarray
        A matrix of weights.
    x : Optional[np.ndarray], optional
        X-values for each column and row, by default None.
    y : Optional[np.ndarray], optional
        Y-values for each column and row, by default None.

    Returns
    -------
    float
        The weighted correlation coefficient.
    """
    weights[np.isnan(weights)] = 0.0

    if x is not None and x.size > 0:
        if np.ndim(x) == 1:
            x = np.tile(x, (weights.shape[0], 1))
    else:
        x, _ = np.meshgrid(
            np.arange(1, weights.shape[1] + 1), np.arange(1, weights.shape[0] + 1)
        )

    if y is not None and y.size > 0:
        if np.ndim(y) == 1:
            y = np.tile(y, (weights.shape[0], 1))
    else:
        _, y = np.meshgrid(
            np.arange(1, weights.shape[1] + 1), np.arange(1, weights.shape[0] + 1)
        )

    x = x.flatten()
    y = y.flatten()
    w = weights.flatten()

    mX = np.nansum(w * x) / np.nansum(w)
    mY = np.nansum(w * y) / np.nansum(w)

    covXY = np.nansum(w * (x - mX) * (y - mY)) / np.nansum(w)
    covXX = np.nansum(w * (x - mX) ** 2) / np.nansum(w)
    covYY = np.nansum(w * (y - mY) ** 2) / np.nansum(w)

    c = covXY / np.sqrt(covXX * covYY)

    return c


def WeightedCorrCirc(
    weights: NDArray[Any],
    x: Optional[NDArray[Any]] = None,
    alpha: Optional[NDArray[Any]] = None,
) -> float:
    """
    Compute the correlation between x and y dimensions of a matrix with angular (circular) values.

    Parameters
    ----------
    weights : np.ndarray
        A 2D numpy array of weights.
    x : Optional[np.ndarray], optional
        A 2D numpy array of x-values, by default None.
    alpha : Optional[np.ndarray], optional
        A 2D numpy array of angular (circular) y-values, by default None.

    Returns
    -------
    float
        The correlation between x and y dimensions.
    """
    weights[np.isnan(weights)] = 0.0

    if x is not None and x.size > 0:
        if np.ndim(x) == 1:
            x = np.tile(x, (weights.shape[0], 1))
    else:
        x, _ = np.meshgrid(
            np.arange(1, weights.shape[1] + 1), np.arange(1, weights.shape[0] + 1)
        )
    if alpha is None:
        alpha = np.tile(
            np.linspace(0, 2 * np.pi, weights.shape[0], endpoint=False),
            (weights.shape[1], 1),
        ).T

    rxs = WeightedCorr(weights, x, np.sin(alpha))
    rxc = WeightedCorr(weights, x, np.cos(alpha))
    rcs = WeightedCorr(weights, np.sin(alpha), np.cos(alpha))

    # Compute angular-linear correlation
    rho = np.sqrt((rxc**2 + rxs**2 - 2 * rxc * rxs * rcs) / (1 - rcs**2))
    return rho


def weighted_correlation(
    posterior: NDArray[Any],
    time: Optional[NDArray[Any]] = None,
    place_bin_centers: Optional[NDArray[Any]] = None,
    return_full_output: bool = False,
) -> Union[float, Tuple[float, NDArray[Any], float, float, float, float]]:
    """
    Calculate the weighted correlation between time and place bin centers using a posterior probability matrix.

    Parameters
    ----------
    posterior : np.ndarray
        A 2D numpy array representing the posterior probability matrix.
    time : Optional[np.ndarray], optional
        A 1D numpy array representing the time bins, by default None.
    place_bin_centers : Optional[np.ndarray], optional
        A 1D numpy array representing the place bin centers, by default None.
    return_full_output : bool, optional
        If True, return trajectory, slopes, means, and intercept in addition to correlation, by default False.
    Returns
    -------
    Union[float, Tuple[float, np.ndarray, float, float, float, float]]
        If return_full_output is False:
            The weighted correlation coefficient (float).
        If return_full_output is True:
            Tuple of (correlation, place_trajectory, slope_place, mean_time, mean_place, intercept_place)
            where:
            - correlation: weighted correlation coefficient
            - place_trajectory: place position at each time bin
            - slope_place: slope of place vs time
            - mean_time: weighted mean of time
            - mean_place: weighted mean of place
            - intercept_place: intercept of linear relationship (place = intercept + slope_place * time)

    Examples
    --------
    Basic usage with just a posterior matrix:

    >>> import numpy as np
    >>> import matplotlib.pyplot as plt
    >>> # Create a synthetic posterior with forward replay pattern
    >>> n_place_bins, n_time_bins = 20, 10
    >>> posterior = np.zeros((n_place_bins, n_time_bins))
    >>> for t in range(n_time_bins):
    ...     posterior[2*t:2*t+3, t] = 1.0  # diagonal pattern
    >>> correlation = weighted_correlation(posterior)
    >>> print(f"Correlation: {correlation:.3f}")

    With custom time and place bin centers:

    >>> time = np.linspace(0, 1, n_time_bins)  # 1 second duration
    >>> place_bin_centers = np.linspace(0, 100, n_place_bins)  # 100 cm track
    >>> correlation = weighted_correlation(posterior, time, place_bin_centers)

    Getting full output including trajectory and slope:

    >>> corr, traj, slope, mean_t, mean_p, intercept = weighted_correlation(
    ...     posterior, time, place_bin_centers, return_full_output=True
    ... )
    >>> print(f"Replay speed: {slope:.1f} cm/s")

    >>> plt.imshow(
    ...    posterior,
    ...    aspect="auto",
    ...    origin="lower",
    ...    extent=[time[0], time[-1], place_bin_centers[0], place_bin_centers[-1]],
    ...   cmap="bone_r"
    ... )
    >>> plt.colorbar(label="Posterior Probability Density")
    >>> plt.plot(time, slope * time + intercept, color="red", linewidth=2, label="fit line")
    >>> plt.legend()
    >>> plt.xlabel("Time (s)")
    """

    def _m(x, w) -> float:
        """Weighted Mean"""
        return np.sum(x * w) / np.sum(w)

    def _cov(x, y, w) -> float:
        """Weighted Covariance"""
        return np.sum(w * (x - _m(x, w)) * (y - _m(y, w))) / np.sum(w)

    def _corr(x, y, w) -> float:
        """Weighted Correlation"""
        return _cov(x, y, w) / np.sqrt(_cov(x, x, w) * _cov(y, y, w))

    if time is None:
        time = np.arange(posterior.shape[1])
    if place_bin_centers is None:
        place_bin_centers = np.arange(posterior.shape[0])

    time = np.asarray(time)
    place_bin_centers = place_bin_centers.squeeze()
    posterior = np.array(posterior, copy=True)
    posterior[np.isnan(posterior)] = 0.0

    correlation = _corr(
        time[:, np.newaxis], place_bin_centers[np.newaxis, :], posterior.T
    )

    if not return_full_output:
        return correlation

    # Compute full output (trajectory, slopes, means)
    weights = posterior.T.flatten()
    time_2d, place_2d = np.meshgrid(time, place_bin_centers, indexing="ij")
    time_flat = time_2d.flatten()
    place_flat = place_2d.flatten()

    # Compute weighted means
    total_weight = np.sum(weights)

    # Handle degenerate case: no weights
    if total_weight == 0.0:
        return (
            np.nan,
            np.full_like(time, np.nan),
            np.nan,
            np.nan,
            np.nan,
            np.nan,
        )

    mean_time = np.sum(weights * time_flat) / total_weight
    mean_place = np.sum(weights * place_flat) / total_weight

    # Compute covariances
    cov_time_place = (
        np.sum(weights * (time_flat - mean_time) * (place_flat - mean_place))
        / total_weight
    )
    cov_time_time = np.sum(weights * (time_flat - mean_time) ** 2) / total_weight

    # Handle degenerate case: no temporal variance
    if cov_time_time == 0.0:
        return (
            np.nan,
            np.full_like(time, np.nan),
            np.nan,
            mean_time,
            mean_place,
            np.nan,
        )

    # Compute slope and trajectory
    slope_place = cov_time_place / cov_time_time
    place_trajectory = mean_place + slope_place * (time - mean_time)
    intercept_place = mean_place - slope_place * mean_time

    return (
        correlation,
        place_trajectory,
        slope_place,
        mean_time,
        mean_place,
        intercept_place,
    )


def shuffle_and_score(
    posterior_array: NDArray[Any],
    w: NDArray[Any],
    normalize: bool,
    tc: NDArray[Any],
    ds: float,
    dp: float,
) -> tuple[Any, Any, Any, Any]:
    """
    Shuffle the posterior array and compute scores and weighted correlations.

    Parameters
    ----------
    posterior_array : np.ndarray
        The posterior probability array.
    w : np.ndarray
        Weights array.
    normalize : bool
        Whether to normalize the scores.

    Returns
    -------
    Tuple[np.ndarray, np.ndarray, float, float]
        Scores and weighted correlations for time-swapped and column-cycled arrays.
    """

    posterior_ts = replay.time_swap_array(posterior_array)
    posterior_cs = replay.column_cycle_array(posterior_array)

    scores_time_swap = replay.trajectory_score_array(
        posterior=posterior_ts, w=w, normalize=normalize
    )
    scores_col_cycle = replay.trajectory_score_array(
        posterior=posterior_cs, w=w, normalize=normalize
    )

    weighted_corr_time_swap = weighted_correlation(posterior_ts)
    weighted_corr_col_cycle = weighted_correlation(posterior_cs)

    return (
        scores_time_swap,
        scores_col_cycle,
        weighted_corr_time_swap,
        weighted_corr_col_cycle,
    )


def _shuffle_and_score(
    posterior_array: NDArray[Any],
    tuningcurve: NDArray[Any],
    w: NDArray[Any],
    normalize: bool,
    ds: float,
    dp: float,
    n_shuffles: int,
) -> tuple[Any, Any, Any, Any, Any, Any]:
    """
    Shuffle the posterior array and compute scores and weighted correlations.

    Parameters
    ----------
    posterior_array : np.ndarray
        The posterior probability array.
    tuningcurve : np.ndarray
        The tuning curve array.
    w : np.ndarray
        Weights array.
    normalize : bool
        Whether to normalize the scores.
    ds : float
        Delta space.
    dp : float
        Delta probability.
    n_shuffles : int
        Number of shuffles.

    Returns
    -------
    Tuple[np.ndarray, float, List[np.ndarray], List[np.ndarray], List[float], List[float]]
        Scores and weighted correlations for original, time-swapped, and column-cycled arrays.
    """
    weighted_corr = weighted_correlation(posterior_array)
    scores = replay.trajectory_score_array(
        posterior=posterior_array, w=w, normalize=normalize
    )

    (
        scores_time_swap,
        scores_col_cycle,
        weighted_corr_time_swap,
        weighted_corr_col_cycle,
    ) = zip(
        *[
            shuffle_and_score(posterior_array, w, normalize, tuningcurve, ds, dp)
            for _ in range(n_shuffles)
        ]
    )
    return (
        scores,
        weighted_corr,
        scores_time_swap,
        scores_col_cycle,
        weighted_corr_time_swap,
        weighted_corr_col_cycle,
    )


def trajectory_score_bst(
    bst: BinnedSpikeTrainArray,
    tuningcurve: TuningCurve1D,
    w: Optional[int] = None,
    n_shuffles: int = 1000,
    weights: Optional[NDArray[Any]] = None,
    normalize: bool = False,
    parallel: bool = True,
) -> tuple[Any, ...]:
    """
    Calculate trajectory scores and weighted correlations for Bayesian spike train decoding.

    Parameters
    ----------
    bst : BinnedSpikeTrainArray
        Binned spike train object.
    tuningcurve : TuningCurve1D
        Tuning curve object.
    w : Optional[int], optional
        Window size, by default None.
    n_shuffles : int, optional
        Number of shuffles, by default 1000.
    weights : Optional[np.ndarray], optional
        Weights array, by default None.
    normalize : bool, optional
        Whether to normalize the scores, by default False.
    parallel : bool, optional
        Whether to run in parallel, by default True.

    Returns
    -------
    Union[
        Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray],
        Tuple[np.ndarray, np.ndarray],
    ]
        Scores and weighted correlations for original, time-swapped, and column-cycled arrays.
    """

    if w is None:
        w = 0
    if not float(w).is_integer:
        raise ValueError("w has to be an integer!")

    if float(n_shuffles).is_integer:
        n_shuffles = int(n_shuffles)
    else:
        raise ValueError("n_shuffles must be an integer!")

    posterior, bdries, _, _ = decode(bst=bst, ratemap=tuningcurve)

    num_cores = 1

    if parallel:
        # all but one core
        num_cores = multiprocessing.cpu_count() - 1

    ds, dp = bst.ds, np.diff(tuningcurve.bins)[0]

    (
        scores,
        weighted_corr,
        scores_time_swap,
        scores_col_cycle,
        weighted_corr_time_swap,
        weighted_corr_col_cycle,
    ) = zip(
        *Parallel(n_jobs=num_cores)(
            delayed(_shuffle_and_score)(
                posterior[:, bdries[idx] : bdries[idx + 1]],
                tuningcurve,
                w,
                normalize,
                ds,
                dp,
                n_shuffles,
            )
            for idx in range(bst.n_epochs)
        )
    )

    if n_shuffles > 0:
        return (
            np.array(scores),
            np.array(weighted_corr),
            np.array(scores_time_swap).T,
            np.array(scores_col_cycle).T,
            np.array(weighted_corr_time_swap).T,
            np.array(weighted_corr_col_cycle).T,
        )
    return scores, weighted_corr


@jit(nopython=True)
def compute_bias_matrix_optimized_(spike_times, neuron_ids, total_neurons):
    """
    Optimized computation of the bias matrix B_k for a given sequence of spikes using vectorized operations.

    Parameters:
    - spike_times: list or array of spike times for the sequence.
    - neuron_ids: list or array of neuron identifiers corresponding to spike_times.
    - total_neurons: total number of neurons being considered.

    Returns:
    - bias_matrix: A matrix of size (total_neurons, total_neurons) representing the bias.
    """

    # Create an empty bias matrix
    bias_matrix = np.full((total_neurons, total_neurons), 0.5)

    # Create boolean masks for all neurons in advance
    masks = [neuron_ids == i for i in range(total_neurons)]

    # Iterate over each pair of neurons
    for i in range(total_neurons):
        spikes_i = spike_times[masks[i]]
        size_i = spikes_i.size

        if size_i == 0:
            continue  # Skip if neuron i has no spikes

        for j in range(total_neurons):
            if i == j:
                continue  # Skip self-correlation

            spikes_j = spike_times[masks[j]]
            size_j = spikes_j.size

            if size_j == 0:
                continue  # Skip if neuron j has no spikes

            crosscorr = crossCorr(spikes_i, spikes_j, 0.001, 100)

            # Count how many times neuron i spikes before neuron j
            before_count = crosscorr[:50].sum()
            after_count = crosscorr[51:].sum()

            # Only compute bias if we have any spikes between this neuron pair
            # Otherwise, keep the default neutral value of 0.5
            if before_count + after_count > 0:
                bias_matrix[i, j] = before_count / (before_count + after_count)
            # else: keep default 0.5 (neither forward nor reverse bias)

    return bias_matrix


def _interval_seeds(
    random_state: Union[None, int, np.random.Generator], n_intervals: int
) -> List[np.random.SeedSequence]:
    """
    One independent seed per post-task interval, so that an interval's
    shuffles do not depend on which worker runs it.

    With ``random_state=None`` the root seed is drawn from NumPy's global
    random state, so ``np.random.seed`` still makes results reproducible.
    """
    if random_state is None:
        root = np.random.SeedSequence(np.random.randint(0, 2**31, size=4).tolist())
    elif isinstance(random_state, np.random.Generator):
        root = np.random.SeedSequence(random_state.integers(0, 2**31, size=4).tolist())
    else:
        root = np.random.SeedSequence(int(random_state))
    return root.spawn(n_intervals)


class PairwiseBias(object):
    """
    Pairwise bias analysis for comparing task and post-task spike sequences.

    Parameters
    ----------
    num_shuffles : int, optional
        Number of shuffles to perform for significance testing. Default is 300.
    n_jobs : int, optional
        Number of parallel jobs to run for computing correlations. Default is 10.
    fillneutral : float, optional
        Value for neuron pairs that are undefined (a neuron paired with itself,
        or a neuron that does not spike). Default is ``np.nan``, which excludes
        them from the cosine similarity.
    random_state : int, numpy.random.Generator, or None, optional
        Seed for the neuron-identity shuffles. Each post-task interval gets
        its own random stream derived from it, so results are the same
        whether intervals run in parallel or in serial. With None (default),
        the streams are seeded from NumPy's global random state, so
        ``np.random.seed`` makes results reproducible.

    Attributes
    ----------
    total_neurons : int, or None
        Total number of neurons in the dataset.
    task_skew_bias : np.ndarray, or None
        Normalized skew-bias matrix for the task data.
    observed_correlation_ : np.ndarray, or None
        Observed cosine similarity between task and post-task bias matrices.
    shuffled_correlations_ : np.ndarray, or None
        Shuffled cosine similarities for significance testing.
    z_score_ : np.ndarray, or None
        Z-score of the observed correlation compared to the shuffled distribution.
    p_value_ : np.ndarray, or None
        p-value for significance test.

    Methods
    -------
    fit(task_spikes: Union[List[float], np.ndarray], task_neurons: Union[List[int], np.ndarray]) -> 'PairwiseBias'
        Fit the model using the task spike data.
    transform(post_spikes: Union[List[float], np.ndarray], post_neurons: Union[List[int], np.ndarray], post_intervals: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]
        Transform the post-task data to compute z-scores and p-values.
    fit_transform(task_spikes: Union[List[float], np.ndarray], task_neurons: Union[List[int], np.ndarray], post_spikes: Union[List[float], np.ndarray], post_neurons: Union[List[int], np.ndarray], post_intervals: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]
        Fit the model with task data and transform the post-task data.
    """

    def __init__(
        self,
        num_shuffles: int = 300,
        n_jobs: int = 10,
        fillneutral: float = np.nan,
        random_state: Union[None, int, np.random.Generator] = None,
    ):
        self.num_shuffles = num_shuffles
        self.n_jobs = n_jobs
        self.fillneutral = fillneutral
        self.random_state = random_state
        self.total_neurons: Optional[int] = None
        self.task_skew_bias: Optional[NDArray[Any]] = None
        self.observed_correlation_ = None
        self.shuffled_correlations_ = None
        self.z_score_ = None
        self.p_value_ = None

    @staticmethod
    def bias_matrix(
        spike_times: NDArray[Any],
        neuron_ids: NDArray[Any],
        total_neurons: int,
        fillneutral: float = np.nan,
    ) -> NDArray[Any]:
        """
        Optimized computation of the bias matrix B_k for a given sequence of spikes using vectorized operations.

        Parameters
        ----------
        spike_times : np.ndarray
            Spike times for the sequence.
        neuron_ids : np.ndarray
            Neuron identifiers corresponding to spike_times.
        total_neurons : int
            Total number of neurons being considered.
        fillneutral : float, optional
            Value to fill the diagonal of the bias matrix and other empty
            combinations, by default np.nan.

        Returns
        -------
        np.ndarray
            A matrix of size (total_neurons, total_neurons) representing the bias.
        """
        return skew_bias_matrix(spike_times, neuron_ids, total_neurons, fillneutral)

    @staticmethod
    def cosine_similarity_matrices(
        matrix1: NDArray[Any], matrix2: NDArray[Any]
    ) -> float:
        """
        Computes the cosine similarity between two flattened bias matrices.

        Parameters
        ----------
        matrix1 : np.ndarray
            A normalized bias matrix.
        matrix2 : np.ndarray
            Another normalized bias matrix.

        Returns
        -------
        float
            The cosine similarity between the two matrices.
        """
        return cosine_similarity_matrices(matrix1, matrix2)

    def observed_and_shuffled_correlation(
        self,
        post_spikes: NDArray[Any],
        post_neurons: NDArray[Any],
        task_skew_bias: NDArray[Any],
        post_intervals: NDArray[Any],
        interval_i: int,
        seed: Optional[np.random.SeedSequence] = None,
    ) -> Tuple[float, List[float]]:
        """
        Compute observed and shuffled correlation for a given post-task interval.

        Parameters
        ----------
        post_spikes : np.ndarray
            Spike times during post-task (e.g., sleep).
        post_neurons : np.ndarray
            Neuron identifiers for post-task spikes.
        task_skew_bias : np.ndarray
            Task skew bias matrix.
        post_intervals : np.ndarray
            Intervals for post-task epochs.
        interval_i : int
            Index of the current post-task interval.
        seed : numpy.random.SeedSequence, optional
            Seed for this interval's shuffles. By default one is derived from
            ``random_state``.

        Returns
        -------
        Tuple[float, List[float]]
            The observed correlation and a list of shuffled correlations.
        """
        if self.total_neurons is None:
            raise RuntimeError("Fit PairwiseBias before transforming data")
        if seed is None:
            (seed,) = _interval_seeds(self.random_state, 1)
        rng = np.random.default_rng(seed)
        post_neurons = np.asarray(post_neurons, dtype=int)

        start, end = post_intervals[interval_i]
        start_idx = np.searchsorted(post_spikes, start, side="left")
        end_idx = np.searchsorted(post_spikes, end, side="right")

        filtered_spikes = post_spikes[start_idx:end_idx]
        filtered_neurons = post_neurons[start_idx:end_idx]

        post_skew_bias = self.bias_matrix(
            filtered_spikes,
            filtered_neurons,
            self.total_neurons,
            fillneutral=self.fillneutral,
        )

        observed_correlation = self.cosine_similarity_matrices(
            task_skew_bias, post_skew_bias
        )

        shuffled_correlation = []
        for _ in range(self.num_shuffles):
            shuffled_neurons = rng.permutation(filtered_neurons)
            shuffled_skew_bias = self.bias_matrix(
                filtered_spikes,
                shuffled_neurons,
                self.total_neurons,
                fillneutral=self.fillneutral,
            )
            shuffled_correlation.append(
                self.cosine_similarity_matrices(task_skew_bias, shuffled_skew_bias)
            )

        return observed_correlation, shuffled_correlation

    def fit(
        self,
        task_spikes: NDArray[Any],
        task_neurons: NDArray[Any],
        task_intervals: Optional[NDArray[Any]] = None,
    ) -> "PairwiseBias":
        """
        Fit the model using the task spike data.

        Parameters
        ----------
        task_spikes : np.ndarray
            Spike times during the task.
        task_neurons : np.ndarray
            Neuron identifiers for task spikes.
        task_intervals : np.ndarray, optional
            Intervals for task epochs, by default None. If None, the entire task
            data is used. Otherwise, the average bias matrix is computed across
            all task intervals. Shape: (n_intervals, 2).

        Returns
        -------
        PairwiseBias
            Returns the instance itself.
        """
        # Convert task_neurons to numpy array of integers
        task_neurons = np.asarray(task_neurons, dtype=int)

        # Calculate the total number of neurons based on unique entries in task_neurons
        self.total_neurons = len(np.unique(task_neurons))

        if task_intervals is None:
            # Compute bias matrix for task data and normalize
            task_skew_bias = self.bias_matrix(
                task_spikes,
                task_neurons,
                self.total_neurons,
                fillneutral=self.fillneutral,
            )
            self.task_skew_bias = task_skew_bias
        else:
            # Compute bias matrices for each task interval
            task_skew_biases = []

            for interval in task_intervals:
                # find the indices of spikes within the interval
                start_idx = np.searchsorted(task_spikes, interval[0], side="left")
                end_idx = np.searchsorted(task_spikes, interval[1], side="right")

                # Extract spikes and neurons within the interval
                interval_spikes = task_spikes[start_idx:end_idx]
                interval_neurons = task_neurons[start_idx:end_idx]

                # Compute the bias matrix for the interval
                interval_skew_bias = self.bias_matrix(
                    interval_spikes,
                    interval_neurons,
                    self.total_neurons,
                    fillneutral=self.fillneutral,
                )
                task_skew_biases.append(interval_skew_bias)

            # Average the normalized bias matrices
            # I expect to see RuntimeWarnings in this block
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", category=RuntimeWarning)
                self.task_skew_bias = np.nanmean(task_skew_biases, axis=0)
        return self

    def transform(
        self,
        post_spikes: NDArray[Any],
        post_neurons: NDArray[Any],
        post_intervals: NDArray[Any],
        allow_reverse_replay: bool = False,
        parallel: bool = True,
    ) -> Tuple[NDArray[Any], NDArray[Any], NDArray[Any]]:
        """
        Transform the post-task data to compute z-scores and p-values.

        Parameters
        ----------
        post_spikes : np.ndarray
            Spike times during post-task (e.g., sleep).
        post_neurons : np.ndarray
            Neuron identifiers for post-task spikes.
        post_intervals : np.ndarray
            Intervals for post-task epochs. Shape: (n_intervals, 2).
        allow_reverse_replay : bool, optional
            Whether to allow reverse sequences, by default False. The p-value
            then tests the absolute correlation, which equals testing the
            time-reversed interval when ``fillneutral`` is NaN or 0.
        parallel : bool, optional
            Whether to run in parallel, by default True.

        Returns
        -------
        Tuple[np.ndarray, np.ndarray, np.ndarray]
            z_score: The z-score of the observed correlation compared to the shuffled distribution.
            p_value: ``(1 + n_ge) / (1 + n)``, where ``n`` counts the defined
            shuffled correlations and ``n_ge`` those at least as large as the
            observed one (ties included). NaN for intervals whose correlation
            is undefined.
            observed_correlation_: The observed correlation for each interval.
        """
        # Check if the number of jobs is less than the number of intervals
        if self.task_skew_bias is None:
            raise RuntimeError("Fit PairwiseBias before transforming data")
        if post_intervals.shape[0] < self.n_jobs:
            self.n_jobs = post_intervals.shape[0]
        seeds = _interval_seeds(self.random_state, post_intervals.shape[0])

        if parallel:
            observed_correlation, shuffled_correlations = zip(
                *Parallel(n_jobs=self.n_jobs)(
                    delayed(self.observed_and_shuffled_correlation)(
                        post_spikes,
                        post_neurons,
                        self.task_skew_bias,
                        post_intervals,
                        interval_i,
                        seeds[interval_i],
                    )
                    for interval_i in range(post_intervals.shape[0])
                )
            )
        else:  # Run in serial for debugging
            observed_correlation, shuffled_correlations = zip(
                *[
                    self.observed_and_shuffled_correlation(
                        post_spikes,
                        post_neurons,
                        self.task_skew_bias,
                        post_intervals,
                        interval_i,
                        seeds[interval_i],
                    )
                    for interval_i in range(post_intervals.shape[0])
                ]
            )

        self.observed_correlation_ = np.array(
            observed_correlation
        )  # Shape: (n_intervals,)
        self.shuffled_correlations_ = np.array(
            shuffled_correlations
        )  # Shape: (n_intervals, n_shuffles)

        self.z_score_ = _shuffle_z_score(
            self.observed_correlation_, self.shuffled_correlations_
        )

        observed_correlation = self.observed_correlation_
        shuffled_correlations = self.shuffled_correlations_
        if allow_reverse_replay:
            observed_correlation = np.abs(observed_correlation)
            shuffled_correlations = np.abs(shuffled_correlations)

        self.p_value_ = _shuffle_p_value(observed_correlation, shuffled_correlations)

        return self.z_score_, self.p_value_, self.observed_correlation_

    def fit_transform(
        self,
        task_spikes: NDArray[Any],
        task_neurons: NDArray[Any],
        task_intervals: NDArray[Any],
        post_spikes: NDArray[Any],
        post_neurons: NDArray[Any],
        post_intervals: NDArray[Any],
        allow_reverse_replay: bool = False,
        parallel: bool = True,
    ) -> Tuple[NDArray[Any], NDArray[Any], NDArray[Any]]:
        """
        Fit the model with task data and transform the post-task data.

        Parameters
        ----------
        task_spikes : np.ndarray
            Spike times during the task.
        task_neurons : np.ndarray
            Neuron identifiers for task spikes.
        task_intervals : np.ndarray
            Intervals for task epochs. Shape: (n_intervals, 2).
        post_spikes : np.ndarray
            Spike times during post-task (e.g., sleep).
        post_neurons : np.ndarray
            Neuron identifiers for post-task spikes.
        post_intervals : np.ndarray
            Intervals for post-task epochs. Shape: (n_intervals, 2).
        allow_reverse_replay : bool, optional
            Whether to allow reverse sequences, by default False. The p-value
            then tests the absolute correlation, which equals testing the
            time-reversed interval when ``fillneutral`` is NaN or 0.
        parallel : bool, optional
            Whether to run in parallel, by default True.

        Returns
        -------
        Tuple[np.ndarray, np.ndarray, np.ndarray]
            z_score: The z-score of the observed correlation compared to the shuffled distribution.
            p_value: ``(1 + n_ge) / (1 + n)``, where ``n`` counts the defined
            shuffled correlations and ``n_ge`` those at least as large as the
            observed one (ties included). NaN for intervals whose correlation
            is undefined.
            observed_correlation_: The observed correlation for each interval.
        """
        self.fit(task_spikes, task_neurons, task_intervals)
        return self.transform(
            post_spikes, post_neurons, post_intervals, allow_reverse_replay, parallel
        )


def _masked_bias_cosine(
    task_block: NDArray[np.float64],
    post_block: NDArray[np.float64],
    task_norm: float,
    task_sum: float,
    n_outside: int,
    fillneutral: float,
) -> float:
    """
    Cosine similarity of a full task bias tensor with a post bias tensor that
    is only computed on the neurons active in the post sequence.

    Every post entry outside ``post_block`` involves a silent neuron and so
    equals ``fillneutral``; its contribution is added analytically from the
    full task tensor's norm and sum. The result equals
    ``cosine_similarity_matrices(task, post)`` on the full tensors.
    """
    # A NaN task_norm marks an all-NaN task tensor.
    if np.isnan(task_norm):
        return np.nan
    fill_is_nan = bool(np.isnan(fillneutral))
    post_nan = np.isnan(post_block)
    if post_nan.all() and (fill_is_nan or n_outside == 0):
        return np.nan

    task_vals = np.nan_to_num(task_block).ravel()
    post_vals = np.nan_to_num(post_block).ravel()
    dot = float(task_vals @ post_vals)
    post_sq = float(post_vals @ post_vals)
    if not fill_is_nan and fillneutral != 0:
        dot += fillneutral * (task_sum - float(task_vals.sum()))
        post_sq += fillneutral**2 * n_outside

    denom = task_norm * np.sqrt(post_sq)
    if denom == 0:
        return 0.0
    return dot / denom


def _template_norm_and_sum(tensor: NDArray[Any]) -> Tuple[float, float]:
    """Norm and sum of a task template with NaN counted as zero.

    The norm is NaN for an all-NaN template, for which
    ``cosine_similarity_matrices`` returns NaN.
    """
    clean = np.nan_to_num(tensor)
    norm = float(np.linalg.norm(clean.ravel()))
    total = float(clean.sum())
    if np.isnan(tensor).all():
        norm = np.nan
    return norm, total


def _higher_order_bias_shuffles(
    spikes: NDArray[Any],
    local_ids: NDArray[np.int64],
    n_active: int,
    task_blocks: List[Tuple[NDArray[np.float64], float, float]],
    n_outside: int,
    order: int,
    fillneutral: float,
    num_shuffles: int,
    seed: np.random.SeedSequence,
) -> Tuple[NDArray[np.float64], NDArray[np.float64]]:
    """
    Observed and neuron-identity-shuffled correlations of one post interval
    against each task template in ``task_blocks``, given as (block of the
    template on the active neurons, template norm, template sum).

    Returns arrays of shape ``(n_templates,)`` and
    ``(n_templates, num_shuffles)``.
    """
    rng = np.random.default_rng(seed)

    def correlate(ids: NDArray[np.int64]) -> List[float]:
        # transform has validated the spikes; skip the checks per shuffle.
        post_block = _bias_tensor_unchecked(
            spikes, ids, n_active, order, "skew", fillneutral
        )
        return [
            _masked_bias_cosine(
                block, post_block, task_norm, task_sum, n_outside, fillneutral
            )
            for block, task_norm, task_sum in task_blocks
        ]

    observed = np.asarray(correlate(local_ids), dtype=np.float64)
    shuffled = np.full((len(task_blocks), num_shuffles), np.nan)
    if np.isnan(observed).all():
        # Undefined for every relabeling too: the interval has fewer than
        # `order` active neurons, or the template is all NaN.
        return observed, shuffled
    for i_shuffle in range(num_shuffles):
        shuffled[:, i_shuffle] = correlate(rng.permutation(local_ids))
    return observed, shuffled


class HigherOrderBias(PairwiseBias):
    r"""
    Order-k bias correlation for comparing task and post-task spike sequences.

    Generalizes :class:`PairwiseBias` from pairs of neurons to ordered
    k-tuples of neurons using the higher-order biases of [1]_ (Sec. 2.4).
    The task and each post-task interval are summarized by their order-k skew
    bias tensors (:func:`~neuro_py.ensemble.pairwise_bias_correlation.bias_tensor`),
    compared by cosine similarity, and tested against shuffles of neuron
    identity within each interval. With ``order=2`` and the same
    ``random_state``, the results equal those of :class:`PairwiseBias` when
    ``fillneutral`` is NaN (the default) or 0 and the task has no
    simultaneous spikes from different neurons (see Notes).

    Parameters
    ----------
    order : int, optional
        Number of neurons per bias, k (k >= 2). Default is 3.
    num_shuffles : int, optional
        Number of shuffles to perform for significance testing. Default is 300.
    n_jobs : int, optional
        Number of parallel jobs to run for computing correlations. Default is 10.
    fillneutral : float, optional
        Value for tuples with a repeated or silent neuron. Default is
        ``np.nan``, which excludes them from the cosine similarity.
    random_state : int, numpy.random.Generator, or None, optional
        Seed for the neuron-identity shuffles, as in :class:`PairwiseBias`.
        Each post-task interval gets its own random stream, so results do
        not depend on ``parallel`` or ``n_jobs``.

    Attributes
    ----------
    order : int
        Number of neurons per bias.
    total_neurons : int, or None
        Number of neurons, ``max(task_neurons) + 1``.
    task_skew_bias : np.ndarray, or None
        Order-k skew bias tensor of the task, shape
        ``(total_neurons,) * order``.
    task_skew_bias_reverse : np.ndarray, or None
        Skew bias tensor of the time-reflected task, used for reverse replay.
        Only stored when the task has simultaneous spikes from different
        neurons; otherwise it equals ``task_skew_bias`` with its axes
        reversed and is None.
    observed_correlation_ : np.ndarray, or None
        Cosine similarity between the task and each post-task interval.
        Shape ``(n_intervals,)``.
    shuffled_correlations_ : np.ndarray, or None
        Cosine similarities for the shuffled intervals. Shape
        ``(n_intervals, num_shuffles)``.
    z_score_ : np.ndarray, or None
        Z-score of ``observed_correlation_`` against the shuffles.
    p_value_ : np.ndarray, or None
        p-value for the significance test.
    observed_correlation_reverse_, shuffled_correlations_reverse_, z_score_reverse_ : np.ndarray, or None
        The same quantities against the time-reversed task template, set by
        :meth:`transform` with ``allow_reverse_replay=True`` (else None).

    Notes
    -----
    Reversing a sequence maps each bias :math:`\beta_{v_1 \dots v_k}` to
    :math:`\beta_{v_k \dots v_1}`. For pairs this is just a sign flip, which is
    why :class:`PairwiseBias` detects reverse replay with an absolute value.
    For :math:`k \geq 3` it is not: a perfectly reversed sequence has cosine
    :math:`-1/(k! - 1)` with the template (:math:`-1/5` at order 3). So with
    ``allow_reverse_replay=True`` each interval is also scored against the
    template of the time-reflected task, and the test statistic is the larger
    of the forward and reverse correlations, compared with the same maximum
    over each shuffle. This equals scoring the time-reversed interval against
    the task for any ``fillneutral``. For ``order=2`` it equals
    :class:`PairwiseBias`'s absolute value only when ``fillneutral`` is NaN or
    0; other fill values are not negated by reversal.

    Simultaneous spikes are ordered by neuron id, in the task and in its time
    reflection alike. Without them, the reflected template is the task
    template with its axes reversed. With them, :meth:`fit` computes it
    separately (``task_skew_bias_reverse``).

    The p-value is :math:`(1 + n_{\geq}) / (1 + n)`, where :math:`n` counts the
    defined shuffled statistics and :math:`n_{\geq}` those at least as large as
    the observed one, ties included. An interval with fewer than ``order``
    active neurons has no defined correlation, and its z-score and p-value
    are NaN.

    As in :class:`PairwiseBias`, tuples involving neurons that are silent in
    either sequence are set to zero before taking the cosine (with the default
    ``fillneutral=np.nan``), and the task tensor's norm is taken over all
    tuples. Only the neurons active in a post-task interval are used to build
    its tensor, so the per-shuffle cost depends on the number of active
    neurons rather than ``total_neurons``.

    Memory for the task tensor scales as ``total_neurons**order``, where
    ``total_neurons`` is the largest task neuron id plus one, so relabel
    sparse ids to ``0..n-1`` first. :meth:`fit` raises ``MemoryError`` if the
    tensors would not fit in physical memory.

    References
    ----------
    .. [1] Roth, Z. (2016). Analysis of neuronal sequences using pairwise
        biases. arXiv, 17-21, 51-56. https://arxiv.org/abs/1603.02916

    Examples
    --------
    >>> hob = HigherOrderBias(order=3, num_shuffles=100)
    >>> z_score, p_value, cosine = hob.fit_transform(
    ...     task_spikes, task_neurons, task_intervals,
    ...     post_spikes, post_neurons, post_intervals,
    ... )
    """

    def __init__(
        self,
        order: int = 3,
        num_shuffles: int = 300,
        n_jobs: int = 10,
        fillneutral: float = np.nan,
        random_state: Union[None, int, np.random.Generator] = None,
    ):
        if isinstance(order, bool) or int(order) != order or order < 2:
            raise ValueError(f"order must be an integer >= 2, got {order!r}")
        super().__init__(
            num_shuffles=num_shuffles,
            n_jobs=n_jobs,
            fillneutral=fillneutral,
            random_state=random_state,
        )
        self.order = int(order)
        self.observed_correlation_reverse_: Optional[NDArray[np.float64]] = None
        self.shuffled_correlations_reverse_: Optional[NDArray[np.float64]] = None
        self.z_score_reverse_: Optional[NDArray[np.float64]] = None
        self.task_skew_bias_reverse: Optional[NDArray[np.float64]] = None

    def _task_template(
        self,
        task_spikes: NDArray[Any],
        task_neurons: NDArray[np.int64],
        task_intervals: Optional[NDArray[Any]],
    ) -> NDArray[np.float64]:
        """Skew bias tensor of the task, NaN-averaged over task intervals."""
        n_neurons = self.total_neurons
        assert n_neurons is not None
        if task_intervals is None:
            return bias_tensor(
                task_spikes,
                task_neurons,
                n_neurons,
                order=self.order,
                kind="skew",
                fillneutral=self.fillneutral,
            )
        # Running NaN-mean so that per-interval tensors are not all kept.
        shape = (n_neurons,) * self.order
        tensor_sum = np.zeros(shape, dtype=np.float64)
        tensor_count = np.zeros(shape, dtype=np.int64)
        for start, end in task_intervals:
            start_idx = np.searchsorted(task_spikes, start, side="left")
            end_idx = np.searchsorted(task_spikes, end, side="right")
            interval_tensor = bias_tensor(
                task_spikes[start_idx:end_idx],
                task_neurons[start_idx:end_idx],
                n_neurons,
                order=self.order,
                kind="skew",
                fillneutral=self.fillneutral,
            )
            valid = ~np.isnan(interval_tensor)
            tensor_sum[valid] += interval_tensor[valid]
            tensor_count += valid
        task_tensor = np.full(shape, np.nan)
        np.divide(tensor_sum, tensor_count, out=task_tensor, where=tensor_count > 0)
        return task_tensor

    @override
    def fit(
        self,
        task_spikes: NDArray[Any],
        task_neurons: NDArray[Any],
        task_intervals: Optional[NDArray[Any]] = None,
    ) -> "HigherOrderBias":
        """
        Fit the model using the task spike data.

        Parameters
        ----------
        task_spikes : np.ndarray
            Spike times during the task, sorted.
        task_neurons : np.ndarray
            Neuron identifiers for task spikes, integers starting at 0.
        task_intervals : np.ndarray, optional
            Intervals for task epochs, by default None. If None, the entire task
            data is used. Otherwise, the bias tensor is averaged (ignoring NaN)
            across all task intervals. Shape: (n_intervals, 2).

        Returns
        -------
        HigherOrderBias
            Returns the instance itself.

        Notes
        -----
        If the task has simultaneous spikes from different neurons, ``fit``
        also computes the template of the time-reflected task,
        ``task_skew_bias_reverse``, for reverse replay. Otherwise that
        template is ``task_skew_bias`` with its axes reversed, and is not
        stored.
        """
        task_spikes, task_neurons = _validate_spike_sequence(
            task_spikes, task_neurons, require_sorted=True
        )
        if task_intervals is not None:
            task_intervals = _validate_intervals(task_intervals)
        self.total_neurons = int(task_neurons.max()) + 1 if task_neurons.size else 0

        # Simultaneous spikes are ordered by neuron id, both in the task and in
        # its time reflection, so reversing the template's axes would reverse
        # their order too. Their reverse template is computed directly.
        same_time = task_spikes[1:] == task_spikes[:-1]
        has_ties = bool(np.any(same_time & (task_neurons[1:] != task_neurons[:-1])))

        # The templates plus transform's working copy; with intervals, also
        # the running sum, count and one interval's tensor.
        _check_bias_tensor_size(
            self.total_neurons,
            self.order,
            n_copies=(2 if task_intervals is None else 4) + int(has_ties),
        )
        self.task_skew_bias = self._task_template(
            task_spikes, task_neurons, task_intervals
        )
        self.task_skew_bias_reverse = None
        if has_ties:
            self.task_skew_bias_reverse = self._task_template(
                -task_spikes[::-1],
                task_neurons[::-1],
                None if task_intervals is None else -task_intervals[:, ::-1],
            )
        return self

    def _interval_jobs(
        self,
        post_spikes: NDArray[Any],
        post_neurons: NDArray[np.int64],
        task_tensor: NDArray[Any],
        post_intervals: NDArray[Any],
        allow_reverse_replay: bool,
        seeds: List[np.random.SeedSequence],
    ) -> Iterator[Tuple[Any, ...]]:
        """
        Arguments of :func:`_higher_order_bias_shuffles` for each interval.

        A generator, so that the task block of each interval (a copy of
        ``n_active**order`` entries) exists only while its job is pending.
        """
        if self.total_neurons is None:
            raise RuntimeError("Fit HigherOrderBias before transforming data")
        n_neurons = self.total_neurons
        forward_stats = _template_norm_and_sum(task_tensor)
        reverse_template = self.task_skew_bias_reverse
        if allow_reverse_replay and reverse_template is not None:
            reverse_stats = _template_norm_and_sum(reverse_template)
        else:
            # Without simultaneous spikes, reversing a sequence reverses the
            # order of every neuron tuple, i.e. the axes of the template,
            # which leaves its norm and sum unchanged.
            reverse_stats = forward_stats

        for (start, end), seed in zip(post_intervals, seeds):
            start_idx = np.searchsorted(post_spikes, start, side="left")
            end_idx = np.searchsorted(post_spikes, end, side="right")
            neurons = post_neurons[start_idx:end_idx]
            active, local_ids = np.unique(neurons, return_inverse=True)
            if active.size and (active[0] < 0 or active[-1] >= n_neurons):
                raise ValueError(
                    "post_neurons contains neuron ids outside the "
                    f"[0, {n_neurons}) range seen during fit"
                )
            index = np.ix_(*([active] * self.order))
            task_block = task_tensor[index]
            task_blocks = [(task_block, *forward_stats)]
            if allow_reverse_replay:
                if reverse_template is None:
                    reverse_block = task_block.T
                else:
                    reverse_block = reverse_template[index]
                task_blocks.append((reverse_block, *reverse_stats))
            yield (
                post_spikes[start_idx:end_idx],
                local_ids.astype(np.int64).ravel(),
                int(active.size),
                task_blocks,
                n_neurons**self.order - int(active.size) ** self.order,
                self.order,
                self.fillneutral,
                self.num_shuffles,
                seed,
            )

    @override
    def observed_and_shuffled_correlation(
        self,
        post_spikes: NDArray[Any],
        post_neurons: NDArray[Any],
        task_skew_bias: NDArray[Any],
        post_intervals: NDArray[Any],
        interval_i: int,
        seed: Optional[np.random.SeedSequence] = None,
    ) -> Tuple[float, List[float]]:
        """
        Compute observed and shuffled correlation for a given post-task interval.

        Parameters
        ----------
        post_spikes : np.ndarray
            Spike times during post-task (e.g., sleep), sorted.
        post_neurons : np.ndarray
            Neuron identifiers for post-task spikes.
        task_skew_bias : np.ndarray
            Task skew bias tensor, shape ``(total_neurons,) * order``.
        post_intervals : np.ndarray
            Intervals for post-task epochs.
        interval_i : int
            Index of the current post-task interval.
        seed : numpy.random.SeedSequence, optional
            Seed for this interval's shuffles. By default one is derived from
            ``random_state``.

        Returns
        -------
        Tuple[float, List[float]]
            The observed correlation and a list of shuffled correlations.
        """
        if seed is None:
            (seed,) = _interval_seeds(self.random_state, 1)
        post_intervals = _validate_intervals(post_intervals)
        post_spikes, post_neurons = _validate_spike_sequence(
            post_spikes, post_neurons, require_sorted=True
        )
        (job,) = self._interval_jobs(
            post_spikes,
            post_neurons,
            task_skew_bias,
            post_intervals[interval_i : interval_i + 1],
            allow_reverse_replay=False,
            seeds=[seed],
        )
        observed, shuffled = _higher_order_bias_shuffles(*job)
        return float(observed[0]), shuffled[0].tolist()

    @override
    def transform(
        self,
        post_spikes: NDArray[Any],
        post_neurons: NDArray[Any],
        post_intervals: NDArray[Any],
        allow_reverse_replay: bool = False,
        parallel: bool = True,
    ) -> Tuple[NDArray[Any], NDArray[Any], NDArray[Any]]:
        """
        Transform the post-task data to compute z-scores and p-values.

        Parameters
        ----------
        post_spikes : np.ndarray
            Spike times during post-task (e.g., sleep), sorted.
        post_neurons : np.ndarray
            Neuron identifiers for post-task spikes.
        post_intervals : np.ndarray
            Intervals for post-task epochs. Shape: (n_intervals, 2).
        allow_reverse_replay : bool, optional
            Whether to also score each interval against the time-reversed
            task template, by default False. The p-value then uses the larger
            of the forward and reverse correlations.
        parallel : bool, optional
            Whether to run in parallel, by default True.

        Returns
        -------
        Tuple[np.ndarray, np.ndarray, np.ndarray]
            z_score: The z-score of the observed (forward) correlation compared
            to the shuffled distribution.
            p_value: p-value for significance test.
            observed_correlation_: The observed (forward) correlation for each
            interval.
        """
        if self.task_skew_bias is None:
            raise RuntimeError("Fit HigherOrderBias before transforming data")
        post_intervals = _validate_intervals(post_intervals)
        post_spikes, post_neurons = _validate_spike_sequence(
            post_spikes, post_neurons, require_sorted=True
        )
        n_intervals = len(post_intervals)
        jobs = self._interval_jobs(
            post_spikes,
            post_neurons,
            self.task_skew_bias,
            post_intervals,
            allow_reverse_replay,
            _interval_seeds(self.random_state, n_intervals),
        )

        if parallel and n_intervals > 1:
            # joblib consumes the job generator lazily (pre_dispatch).
            results = Parallel(n_jobs=min(self.n_jobs, n_intervals))(
                delayed(_higher_order_bias_shuffles)(*job) for job in jobs
            )
        else:  # Run in serial for debugging
            results = [_higher_order_bias_shuffles(*job) for job in jobs]

        n_templates = 2 if allow_reverse_replay else 1
        observed = np.array([r[0] for r in results]).reshape(n_intervals, n_templates)
        shuffled = np.array([r[1] for r in results]).reshape(
            n_intervals, n_templates, self.num_shuffles
        )

        self.observed_correlation_ = observed[:, 0]
        self.shuffled_correlations_ = shuffled[:, 0]
        self.z_score_ = _shuffle_z_score(
            self.observed_correlation_, self.shuffled_correlations_
        )

        if allow_reverse_replay:
            self.observed_correlation_reverse_ = observed[:, 1]
            self.shuffled_correlations_reverse_ = shuffled[:, 1]
            self.z_score_reverse_ = _shuffle_z_score(
                self.observed_correlation_reverse_,
                self.shuffled_correlations_reverse_,
            )
            observed_stat = observed.max(axis=1)
            shuffled_stat = shuffled.max(axis=1)
        else:
            self.observed_correlation_reverse_ = None
            self.shuffled_correlations_reverse_ = None
            self.z_score_reverse_ = None
            observed_stat = self.observed_correlation_
            shuffled_stat = self.shuffled_correlations_

        self.p_value_ = _shuffle_p_value(observed_stat, shuffled_stat)

        return self.z_score_, self.p_value_, self.observed_correlation_


def bottom_up_replay_detection(
    posterior: NDArray[Any],
    time_centers: NDArray[Any],
    bin_centers: NDArray[Any],
    speed_times: NDArray[Any],
    speed_values: NDArray[Any],
    window_dt: Optional[float] = None,
    speed_thresh: float = 5.0,
    spread_thresh: float = 10.0,
    com_jump_thresh: float = 20.0,
    merge_spatial_gap: float = 20.0,
    merge_time_gap: float = 0.05,
    min_duration: float = 0.1,
    dispersion_thresh: float = 12.0,
    method: str = "com",
) -> Tuple[NDArray[Any], dict[str, Any]]:
    """
    Bottom-up replay detector following Widloski & Foster (2022) "Replay detection and analysis".

    Parameters
    ----------
    posterior : np.ndarray
        Shape (n_time, n_space_bins) posterior probability for each time window.
    time_centers : np.ndarray
        Center time of each posterior time bin (length n_time) in seconds.
    bin_centers : np.ndarray
        Spatial bin centers (length n_space_bins) in same units as thresholds (cm).
    speed_times, speed_values : np.ndarray
        Time stamps and speed values (cm/s) for the animal; used to interpolate
        speed at time_centers.
    window_dt : Optional[float]
        Duration of each posterior time bin. If None, computed from time_centers diff.
    speed_thresh : float
        Speed threshold for filtering candidate replays (cm/s).
    spread_thresh : float
        Spread threshold for filtering candidate replays (cm).
    com_jump_thresh : float
        Center-of-mass jump threshold for filtering candidate replays (cm).
    merge_spatial_gap : float
        Spatial gap threshold for merging candidate replays (cm).
    merge_time_gap : float
        Temporal gap threshold for merging candidate replays (s).
    min_duration : float
        Minimum duration for keeping candidate replays (s).
    dispersion_thresh : float
        Dispersion threshold (mean absolute deviation of COM across sequence) for labeling replays (cm).

    Returns
    -------
    replays : np.ndarray
        Array of replay events that passed dispersion threshold; shape (k,2) start/end times.
    meta : dict
        Metadata dict with keys:
         - 'candidates': candidate subsequences before dispersion filter; list of dicts with keys:
            - 'start_time': start time of each candidate
            - 'end_time': end time of each candidate
            - 'start_idx': start index of each candidate
            - 'end_idx': end index of each candidate
            - 'duration': duration of each candidate (s)
            - 'D2': dispersion (RMS radial deviation) per candidate (cm)
            - 'com_trace': NaN-removed sequence of center-of-mass positions used for metrics
            - 'path_length': path length (sum of consecutive COM step distances) across valid bins (cm)
            - 'maxJump_NaN': maximum consecutive-step jump computed on the raw COM slice (may be NaN)
            - 'maxJump_NaNremoved': maximum consecutive-step jump computed on the NaN-removed COM trace (cm)
            - 'maxJump_NaNremoved_time': maximum temporal gap between valid (NaN-removed) samples (s)
            - 'posteriorSpreadMax': maximum per-bin posterior spread across the candidate (cm)
            - 'posteriorSpreadMean': mean per-bin posterior spread across the candidate (cm)
         - 'com': center-of-mass per kept bin (array of shape (n_time, ) or (n_time,2))
         - 'spread': posterior spread per kept bin (array of length n_time)
         - 'mask': boolean mask of kept bins (array of length n_time)

    Notes
    -----
    This implementation assumes 1D and 2D spatial decoding.
    """
    posterior = np.asarray(posterior)
    time_centers = np.asarray(time_centers)

    # Support posteriors where time is the last axis (space..., time)
    # Move time axis to front so internal code works with shape (n_time, ...)
    if posterior.ndim >= 2 and posterior.shape[0] != time_centers.shape[0]:
        if posterior.shape[-1] == time_centers.shape[0]:
            posterior = np.moveaxis(posterior, -1, 0)
        else:
            raise ValueError("posterior time dimension does not match time_centers")
    # bin_centers may be a 1D array for 1D posteriors or a tuple (y_centers, x_centers)
    # for 2D posteriors. Don't force-cast a tuple into an ndarray.
    if posterior.ndim == 3:
        if not (isinstance(bin_centers, (tuple, list)) and len(bin_centers) == 2):
            raise ValueError(
                "For 2D posterior, bin_centers must be (y_centers, x_centers)"
            )
        y_centers, x_centers = bin_centers
    else:
        bin_centers = np.asarray(bin_centers)

    if posterior.shape[0] != time_centers.shape[0]:
        raise ValueError(
            "posterior and time_centers must have matching first dimension"
        )

    n_time = posterior.shape[0]

    # bin duration
    if window_dt is None:
        if n_time > 1:
            window_dt = np.median(np.diff(time_centers))
        else:
            window_dt = 0.0

    # compute COMs and spread; support 1D and 2D posteriors
    if posterior.ndim == 2:
        # 1D posterior: shape (n_time, n_space)
        com = position_estimator(posterior, bin_centers, method=method)

        # compute posterior spread (weighted std)
        spread = np.full(n_time, np.nan)
        for ti in range(n_time):
            P = posterior[ti]
            s = np.sum(P)
            if s > 0:
                Pn = P / s
                mu = np.sum(bin_centers * Pn)
                spread[ti] = np.sqrt(np.sum(((bin_centers - mu) ** 2) * Pn))

        # compute COM jump sizes (between consecutive bins)
        com_jump = np.full(n_time, np.nan)
        com_diff = np.abs(np.diff(com, prepend=np.nan))
        com_jump[1:] = com_diff[1:]

    elif posterior.ndim == 3:
        # 2D posterior: shape (n_time, ny, nx)
        y_centers, x_centers = bin_centers
        xx, yy = np.meshgrid(x_centers, y_centers, indexing="xy")

        com = np.full((n_time, 2), np.nan)
        spread = np.full(n_time, np.nan)
        for ti in range(n_time):
            P = posterior[ti]
            s = np.sum(P)
            if s > 0:
                Pn = P / s
                mu_x = np.sum(xx * Pn)
                mu_y = np.sum(yy * Pn)
                com[ti, 0] = mu_x
                com[ti, 1] = mu_y
                # RMS distance from mean
                spread[ti] = np.sqrt(np.sum(((xx - mu_x) ** 2 + (yy - mu_y) ** 2) * Pn))

        # compute COM jump sizes (Euclidean distance between consecutive COMs)
        com_jump = np.full(n_time, np.nan)
        for ti in range(1, n_time):
            if not np.any(np.isnan(com[ti - 1])) and not np.any(np.isnan(com[ti])):
                com_jump[ti] = np.linalg.norm(com[ti] - com[ti - 1])
    else:
        raise ValueError("posterior must be 2D (time,x) or 3D (time,y,x)")

    # interpolate speed at time_centers
    speed = np.interp(time_centers, speed_times, speed_values)

    # treat NaN COM-jumps (e.g. first bin) as failing the com_jump criterion
    # to avoid letting NaNs silently pass (np.nan_to_num -> 0). Set NaNs to +inf
    # so they are excluded when compared to com_jump_thresh.
    com_jump = np.array(com_jump, copy=True)
    com_jump[np.isnan(com_jump)] = np.inf

    # mask time bins that satisfy all three criteria
    mask = (
        (speed < speed_thresh) & (spread < spread_thresh) & (com_jump < com_jump_thresh)
    )

    # find contiguous subsequences of True in mask
    subseqs = []
    if np.any(mask):
        edges = np.diff(mask.astype(int))
        starts = np.where(edges == 1)[0] + 1
        ends = np.where(edges == -1)[0] + 1
        if mask[0]:
            starts = np.concatenate(([0], starts))
        if mask[-1]:
            ends = np.concatenate((ends, [n_time]))

        for s, e in zip(starts, ends):
            subseqs.append(
                {
                    "start_idx": s,
                    "end_idx": e,
                    "start_time": time_centers[s],
                    "end_time": time_centers[e - 1],
                }
            )

    # merge neighboring subsequences based on spatial and temporal gaps
    merged = []
    for seq in subseqs:
        if not merged:
            merged.append(seq)
            continue
        prev = merged[-1]
        temporal_gap = seq["start_time"] - prev["end_time"]
        # compute spatial gap differently for 1D vs 2D COM
        if posterior.ndim == 2:
            spatial_gap = np.abs(com[seq["start_idx"]] - com[prev["end_idx"] - 1])
        else:
            # com entries are 2D vectors (mu_x, mu_y)
            a = com[seq["start_idx"]]
            b = com[prev["end_idx"] - 1]
            if np.any(np.isnan(a)) or np.any(np.isnan(b)):
                spatial_gap = np.inf
            else:
                spatial_gap = float(np.linalg.norm(a - b))

        if temporal_gap <= merge_time_gap and spatial_gap <= merge_spatial_gap:
            # merge
            prev["end_idx"] = seq["end_idx"]
            prev["end_time"] = seq["end_time"]
        else:
            merged.append(seq)

    # candidate sequences: duration > min_duration
    candidates = []
    for seq in merged:
        duration = (
            seq["end_time"] - seq["start_time"] + (window_dt if window_dt > 0 else 0.0)
        )
        if duration >= min_duration:
            # record COM trace for sequence and compute metrics on NaN-removed trace
            idxs = np.arange(seq["start_idx"], seq["end_idx"])
            com_trace = com[idxs]

            # remove NaN entries (bins with no posterior mass)
            if posterior.ndim == 2:
                # 1D case: com_trace is 1D array
                valid_mask = ~np.isnan(com_trace)
                com_trace_valid = com_trace[valid_mask]
            else:
                # 2D case: com_trace is (n_bins, 2)
                valid_mask = ~np.isnan(com_trace).any(axis=1)
                com_trace_valid = com_trace[valid_mask]

            # dispersion D2 = RMS radial deviation from centroid (match MATLAB)
            if com_trace_valid.size == 0:
                D2 = np.nan
                centroid = np.nan
            else:
                if posterior.ndim == 2:
                    centroid = np.nanmean(com_trace_valid)
                    D2 = np.sqrt(np.nanmean((com_trace_valid - centroid) ** 2))
                else:
                    centroid = np.nanmean(com_trace_valid, axis=0)
                    diffs = np.linalg.norm(com_trace_valid - centroid, axis=1)
                    D2 = np.sqrt(np.nanmean(diffs**2))

            # compute path length (sum of Euclidean distances between consecutive valid COM points)
            if com_trace_valid.size == 0:
                path_length = 0.0
            else:
                if com_trace_valid.ndim == 1:
                    steps = np.abs(np.diff(com_trace_valid))
                else:
                    steps = np.linalg.norm(np.diff(com_trace_valid, axis=0), axis=1)
                path_length = float(np.nansum(steps))

            # compute maxJump on raw (may contain NaNs) and on NaN-removed trace
            # For raw trace: compute diffs and allow NaNs to propagate (max may be NaN)
            try:
                if com_trace.size == 0:
                    maxJump_NaN = np.nan
                else:
                    if com_trace.ndim == 1:
                        raw_steps = np.abs(np.diff(com_trace))
                    else:
                        raw_steps = np.linalg.norm(np.diff(com_trace, axis=0), axis=1)
                    maxJump_NaN = (
                        float(np.nanmax(raw_steps)) if raw_steps.size > 0 else np.nan
                    )
            except Exception:
                maxJump_NaN = np.nan

            # For NaN-removed trace
            if com_trace_valid.size == 0:
                maxJump_NaNremoved = np.nan
                maxJump_NaNremoved_time = np.nan
            else:
                if com_trace_valid.ndim == 1:
                    valid_steps = np.abs(np.diff(com_trace_valid))
                else:
                    valid_steps = np.linalg.norm(
                        np.diff(com_trace_valid, axis=0), axis=1
                    )
                maxJump_NaNremoved = (
                    float(np.nanmax(valid_steps)) if valid_steps.size > 0 else np.nan
                )

                # compute times of valid samples to get max time gap
                times_seq = time_centers[idxs]
                times_valid = times_seq[valid_mask]
                if times_valid.size > 1:
                    maxJump_NaNremoved_time = float(np.max(np.diff(times_valid)))
                else:
                    maxJump_NaNremoved_time = np.nan

            # posteriorSpreadMax and posteriorSpreadMean for the sequence (NaN-removed)
            seq_spreads = spread[idxs]
            seq_spreads_valid = seq_spreads[~np.isnan(seq_spreads)]
            if seq_spreads_valid.size > 0:
                posteriorSpreadMax = float(np.max(seq_spreads_valid))
                posteriorSpreadMean = float(np.mean(seq_spreads_valid))
            else:
                posteriorSpreadMax = np.nan
                posteriorSpreadMean = np.nan

            candidates.append(
                {
                    "start_time": seq["start_time"],
                    "end_time": seq["end_time"],
                    "start_idx": seq["start_idx"],
                    "end_idx": seq["end_idx"],
                    "duration": duration,
                    "D2": D2,
                    "com_trace": com_trace_valid,
                    "path_length": path_length,
                    "maxJump_NaN": maxJump_NaN,
                    "maxJump_NaNremoved": maxJump_NaNremoved,
                    "maxJump_NaNremoved_time": maxJump_NaNremoved_time,
                    "posteriorSpreadMax": posteriorSpreadMax,
                    "posteriorSpreadMean": posteriorSpreadMean,
                }
            )

    # select replays by dispersion threshold
    replays = []
    for c in candidates:
        if c["D2"] > dispersion_thresh:
            replays.append([c["start_time"], c["end_time"]])

    replays = np.array(replays)

    meta = {
        "candidates": candidates,
        "com": com,
        "spread": spread,
        "mask": mask,
        "window_dt": window_dt,
    }

    return replays, meta


def _posterior_trajectory_nd(
    posterior: NDArray[Any], method: str = "com"
) -> NDArray[Any]:
    """Decode an N-dimensional posterior into a trajectory with time on the last axis."""
    posterior = np.asarray(posterior)

    if posterior.ndim < 2:
        raise ValueError(
            "posterior must have at least one spatial dimension and one time dimension"
        )

    spatial_shape = posterior.shape[:-1]
    n_time = posterior.shape[-1]
    n_spatial_dims = len(spatial_shape)

    trajectory = np.full((n_time, n_spatial_dims), np.nan, dtype=float)
    if n_time == 0:
        return trajectory

    coord_grids = np.indices(spatial_shape, dtype=float)

    for t in range(n_time):
        frame = np.nan_to_num(posterior[..., t], nan=0.0)
        total_weight = float(np.sum(frame))
        if total_weight <= 0.0:
            continue

        if method == "com":
            normalized = frame / total_weight
            for axis in range(n_spatial_dims):
                trajectory[t, axis] = float(np.sum(coord_grids[axis] * normalized))
        elif method == "max":
            max_index = np.unravel_index(int(np.argmax(frame)), spatial_shape)
            for axis, coord in enumerate(max_index):
                trajectory[t, axis] = float(coord)
        else:
            raise ValueError(f"Method '{method}' not recognized. Use 'com' or 'max'.")

    return trajectory


def jump_distance(posterior, method="com"):
    """Compute the maximum and mean step distance along a decoded posterior trajectory.

    Parameters
    ----------
    posterior : np.ndarray
        Posterior probability tensor with time on the last axis.
        Examples include ``(n_space, n_time)`` for 1D, ``(ny, nx, n_time)`` for 2D,
        and ``(d1, d2, ..., n_time)`` for higher-dimensional spatial posteriors.
    method : str, optional
        Decoding method used to extract the trajectory from each time slice.
        ``"com"`` computes the center of mass, and ``"max"`` uses the maximum
        a posteriori bin.

    Returns
    -------
    tuple of float
        ``(max_jump, jump)`` where ``max_jump`` is the largest Euclidean step
        between consecutive valid trajectory points and ``jump`` is the mean step
        size. Returns ``(nan, nan)`` if fewer than two valid time bins are available.

    Notes
    -----
    The jump distance is computed as the Euclidean distance between consecutive valid trajectory points in bin units.
    Output needs to be multiplied by the spatial bin size to get physical units (e.g. cm).

    Examples
    --------
    1D posterior with time on the last axis:

    >>> import numpy as np
    >>> posterior = np.zeros((3, 3))
    >>> posterior[0, 0] = 1.0
    >>> posterior[1, 1] = 1.0
    >>> posterior[2, 2] = 1.0
    >>> jump_distance(posterior)
    (1.0, 1.0)

    2D posterior with three time bins:

    >>> posterior = np.zeros((2, 2, 3))
    >>> posterior[0, 0, 0] = 1.0
    >>> posterior[1, 1, 1] = 1.0
    >>> posterior[1, 0, 2] = 1.0
    >>> jump_distance(posterior)
    (1.4142135623730951, 1.2071067811865475)
    """

    trajectory = _posterior_trajectory_nd(posterior, method=method)
    valid_trajectory = trajectory[~np.isnan(trajectory).any(axis=1)]

    if valid_trajectory.shape[0] < 2:
        return np.nan, np.nan

    step_distances = np.linalg.norm(np.diff(valid_trajectory, axis=0), axis=1)
    if step_distances.size == 0:
        return np.nan, np.nan

    return float(np.max(step_distances)), float(np.mean(step_distances))
