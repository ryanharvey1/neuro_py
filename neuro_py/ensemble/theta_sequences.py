"""Decode and quantify spatial sequences within individual theta cycles."""

from collections.abc import Sequence
from dataclasses import dataclass
from typing import cast

import nelpy as nel
import numpy as np
import pandas as pd
from numpy.typing import ArrayLike, NDArray
from scipy.ndimage import gaussian_filter1d
from scipy.signal import butter, find_peaks, hilbert, sosfiltfilt, welch

from neuro_py.tuning.maps import _interpolated_spike_map, _occupancy_mask

_Float = NDArray[np.float64]
_Int = NDArray[np.int64]
_Bool = NDArray[np.bool_]
_Spikes = Sequence[ArrayLike] | nel.SpikeTrainArray


@dataclass(frozen=True)
class ThetaSequenceConfig:
    """Settings for cycle-wise decoding, in seconds, centimeters, and hertz.

    Set `bins_per_cycle` for equal-duration subdivisions of each cycle.
    Otherwise `bin_width_s` and `bin_step_s` determine the windows. The
    default uses 20 ms windows stepped by 5 ms from the cycle start.
    Set `align_to_trigger=True` to center the fixed-width grid on the
    population firing trigger. Only complete windows within the scored
    interval are used, and coverage is relative to that interval.
    `map_bin_cm` and `map_sigma_cm` default to 2.5 and 4 in 1D, and 3
    and 3 in 2D. SpatialMap's tuning-curve estimator interpolates dwell
    and spike positions, smooths occupancy and counts before division, and
    requires `map_min_occupancy_s` of unsmoothed dwell (20 ms by default).
    `score_fraction` selects a prespecified portion of each
    cycle using normalized elapsed time. Set `n_shuffles` to test spike order.
    `n_folds=1` fits all eligible running data by default and supports the
    fixed-map shuffle. Values above one optionally use `fold_block_s`-second
    blocks to assess sensitivity to fitting the maps on separate data.
    """

    bin_width_s: float = 0.020
    bin_step_s: float = 0.005
    bins_per_cycle: int | None = None
    map_bin_cm: float | None = None
    map_sigma_cm: float | None = None
    map_min_occupancy_s: float = 0.020
    map_speed_cm_s: float = 4
    run_speed_cm_s: float = 10
    speed_sigma_s: float = 0.250
    min_run_s: float = 0.5
    max_tracking_gap_s: float = 0.1
    fold_block_s: float = 30
    n_folds: int = 1
    center_window_s: float = 0.125
    cycle_duration_s: tuple[float, float] = (0.080, 0.200)
    score_fraction: tuple[float, float] = (0, 1)
    theta_band_hz: tuple[float, float] = (6, 12)
    min_active_units: int = 5
    min_valid_bins: int = 3
    min_coverage: float = 0.5
    n_shuffles: int = 0
    seed: int = 0
    align_to_trigger: bool = False

    def __post_init__(self) -> None:
        positive = (
            self.bin_width_s,
            self.bin_step_s,
            self.max_tracking_gap_s,
            self.fold_block_s,
            self.center_window_s,
            *self.cycle_duration_s,
            *self.theta_band_hz,
        )
        nonnegative = (
            self.map_min_occupancy_s,
            self.map_speed_cm_s,
            self.run_speed_cm_s,
            self.speed_sigma_s,
            self.min_run_s,
        )
        if (
            any(not np.isfinite(x) or x <= 0 for x in positive)
            or any(not np.isfinite(x) or x < 0 for x in nonnegative)
            or self.bin_step_s > self.bin_width_s
            or self.cycle_duration_s[0] >= self.cycle_duration_s[1]
            or not 0 <= self.score_fraction[0] < self.score_fraction[1] <= 1
            or self.theta_band_hz[0] >= self.theta_band_hz[1]
            or not 0 < self.min_coverage <= 1
            or (self.map_bin_cm is not None and not 0 < self.map_bin_cm < np.inf)
            or (self.map_sigma_cm is not None and not 0 <= self.map_sigma_cm < np.inf)
        ):
            raise ValueError("Invalid temporal, spatial, or coverage settings")
        if self.align_to_trigger and self.bins_per_cycle is not None:
            raise ValueError("align_to_trigger requires fixed-width windows")
        for value, minimum in (
            (self.n_folds, 1),
            (self.min_active_units, 1),
            (self.min_valid_bins, 3),
            (self.n_shuffles, 0),
            (self.seed, 0),
            (self.bins_per_cycle if self.bins_per_cycle is not None else 3, 3),
        ):
            if not isinstance(value, (int, np.integer)) or value < minimum:
                raise ValueError("Invalid integer configuration value")


@dataclass
class ThetaPopulationTriggers:
    """Population firing landmarks aligned to existing theta cycles.

    `times` gives trigger timestamps in seconds in input cycle order.
    `phase_fraction` is the estimated peak phase as a fraction of elapsed
    cycle time, or NaN when each trough-to-trough cycle has its own peak.
    `phase_centers` and `firing_rate_hz_per_unit` describe the
    circularly smoothed calibration profile. `n_calibration_cycles` counts
    the eligible cycles used to fit it. Missing trigger times are NaN.
    """

    times: _Float
    phase_fraction: float
    phase_centers: _Float
    firing_rate_hz_per_unit: _Float
    n_calibration_cycles: int


@dataclass
class ThetaSequenceResult:
    """Cycle scores, decoded frames, and optional full spatial posteriors.

    `cycles` contains every supplied or detected interval in input order.
    `bins` contains the decoded frames keyed by `cycle_id`. Maps use
    `spatial_axes` order (x, then y), and each retained posterior has shape
    (time, x[, y]). Rows for empty spike windows are NaN. Center and frame
    columns are present for both methods when a cycle has a usable map.
    `population_triggers` describes the alignment landmark. The cycle
    column `trigger` is its timestamp and the frame column
    `time_from_trigger` is the elapsed time relative to it, both in seconds.
    `spike_fs` records the supplied acquisition rate in Hz, if known.
    """

    cycles: pd.DataFrame
    bins: pd.DataFrame
    spatial_axes: tuple[_Float, ...]
    posteriors: dict[int, _Float]
    cycle_source: str
    phase_reference: str
    config: ThetaSequenceConfig
    population_triggers: ThetaPopulationTriggers | None = None
    spike_fs: float | None = None


def _analog_support(signal: nel.AnalogSignalArray) -> _Float:
    """Represent retained analog endpoints as half-open sample intervals."""
    if signal.support.isempty:
        return np.empty((0, 2))
    intervals = np.array(signal.support.data, dtype=float, copy=True)
    intervals[:, 1] = np.nextafter(intervals[:, 1], np.inf)
    # Assign a shared boundary to the following interval only.
    intervals[:-1, 1] = np.minimum(intervals[:-1, 1], intervals[1:, 0])
    return intervals


def _intervals(values: ArrayLike | nel.EpochArray, name: str) -> _Float:
    if isinstance(values, nel.EpochArray):
        if values.isempty:
            return np.empty((0, 2))
        values = values.data
    intervals = np.asarray(values, dtype=float)
    if not intervals.size:
        return np.empty((0, 2))
    if (
        intervals.ndim != 2
        or intervals.shape[1] != 2
        or not np.isfinite(intervals).all()
        or np.any(intervals[:, 1] <= intervals[:, 0])
        or np.any(intervals[1:, 0] < intervals[:-1, 1])
    ):
        raise ValueError(
            f"{name} must be sorted, finite, nonoverlapping (start, stop) pairs"
        )
    return intervals


def _runs(mask: _Bool) -> list[tuple[int, int]]:
    edges = np.flatnonzero(np.diff(mask, prepend=False, append=False))
    return list(zip(edges[::2], edges[1::2]))


def _within(start: _Float, stop: _Float, intervals: _Float) -> _Bool:
    """Require each window to fit inside one observation interval."""
    if not len(intervals):
        return np.zeros(start.shape, dtype=bool)
    index = np.searchsorted(intervals[:, 0], start, side="right") - 1
    return (index >= 0) & (stop <= intervals[index, 1])


def _segments(t: _Float, valid: _Bool, max_gap: float) -> list[tuple[int, int]]:
    segments = []
    for lo, hi in _runs(valid):
        breaks = np.flatnonzero(np.diff(t[lo:hi]) > max_gap) + lo + 1
        bounds = [lo, *breaks, hi]
        segments.extend((a, b) for a, b in zip(bounds[:-1], bounds[1:]) if b - a >= 3)
    return segments


def _kinematics(
    t: _Float,
    xy: _Float,
    segments: list[tuple[int, int]],
    sigma_s: float,
) -> tuple[_Float, _Float]:
    speed = np.full(len(t), np.nan)
    direction = np.full_like(xy, np.nan)
    for lo, hi in segments:
        times = t[lo:hi]
        period = np.median(np.diff(times))
        grid = np.linspace(
            times[0], times[-1], 1 + round((times[-1] - times[0]) / period)
        )
        velocity = np.column_stack(
            [np.gradient(np.interp(grid, times, coord), grid) for coord in xy[lo:hi].T]
        )
        magnitude = np.linalg.norm(velocity, axis=1)
        if sigma_s:
            sigma = sigma_s / (grid[1] - grid[0])
            magnitude = gaussian_filter1d(magnitude, sigma)
            velocity = gaussian_filter1d(velocity, sigma, axis=0)
        speed[lo:hi] = np.interp(times, grid, magnitude)
        direction[lo:hi] = np.column_stack(
            [np.interp(times, grid, coord) for coord in velocity.T]
        )
    return speed, direction


def _regular_theta_trace(
    times: _Float, signal: _Float, dt: float, config: ThetaSequenceConfig
) -> tuple[_Float, _Float, _Float]:
    grid = np.arange(times[0], times[-1], dt)
    trace = np.interp(grid, times, signal)
    sos = butter(3, config.theta_band_hz, btype="bandpass", fs=1 / dt, output="sos")
    # Match the default padding for SciPy's forward-backward SOS filter.
    correction = min(np.count_nonzero(sos[:, 2] == 0), np.count_nonzero(sos[:, 5] == 0))
    padlen = 3 * (2 * len(sos) + 1 - correction)
    if len(grid) <= padlen:
        return grid[:0], trace[:0], trace[:0]
    return grid, trace, sosfiltfilt(sos, trace)


def _oscillation_cycles(
    t: _Float,
    signal: _Float,
    config: ThetaSequenceConfig,
    *,
    proxy: bool,
    trough_to_trough: bool = False,
) -> _Float:
    if t.ndim != 1 or signal.shape != t.shape or len(t) < 3:
        raise ValueError("LFP requires matching 1D timestamps and signal")
    if not np.isfinite(t).all() or np.any(np.diff(t) <= 0):
        raise ValueError("LFP timestamps must be finite and strictly increasing")
    dt = float(np.median(np.diff(t)))
    if 0.5 / dt <= config.theta_band_hz[1]:
        raise ValueError("Oscillation sample rate must exceed twice the theta band")
    cycles = []
    for lo, hi in _segments(t, np.isfinite(signal), 1.5 * dt):
        if (hi - lo) * dt < (2 if proxy else 1):
            continue
        times = t[lo:hi]
        grid, trace, filtered = _regular_theta_trace(times, signal[lo:hi], dt, config)
        if not len(grid):
            continue
        if proxy:
            freq, power = welch(
                trace, fs=1 / dt, nperseg=min(len(trace), round(2 / dt))
            )
            in_band = (freq >= config.theta_band_hz[0]) & (
                freq <= config.theta_band_hz[1]
            )
            background = (freq >= 2) & (freq <= 30)
            total = power[background].sum()
            if total == 0 or power[in_band].sum() / total < 0.3:
                continue
        if np.ptp(filtered) <= np.finfo(float).eps:
            continue
        edge_s = 1 / config.theta_band_hz[0]
        if trough_to_trough:
            troughs = find_peaks(-filtered)[0]
            for start, stop in zip(troughs[:-1], troughs[1:]):
                if grid[start] < grid[0] + edge_s or grid[stop] > grid[-1] - edge_s:
                    continue
                peak = start + 1 + np.argmax(filtered[start + 1 : stop])
                cycles.append((grid[start], grid[peak], grid[stop]))
            continue
        phase = np.unwrap(np.angle(hilbert(filtered)))
        levels = np.floor(phase / (2 * np.pi))
        forward = np.maximum.accumulate(levels)
        idx = np.flatnonzero(np.diff(forward) == 1) + 1
        target = forward[idx] * 2 * np.pi
        crossings = grid[idx - 1] + dt * (target - phase[idx - 1]) / (
            phase[idx] - phase[idx - 1]
        )
        keep = (
            (np.diff(forward[idx]) == 1)
            & (crossings[:-1] >= grid[0] + edge_s)
            & (crossings[1:] <= grid[-1] - edge_s)
        )
        cycles.extend(zip(crossings[:-1][keep], crossings[1:][keep]))
    return np.asarray(cycles, dtype=float).reshape(-1, 3 if trough_to_trough else 2)


def _lfp_cycles(
    lfp: tuple[ArrayLike, ArrayLike] | nel.AnalogSignalArray,
    config: ThetaSequenceConfig,
) -> _Float:
    """Filter each recorded LFP interval separately, even for short gaps."""
    if not isinstance(lfp, nel.AnalogSignalArray):
        times, signal = lfp
        return _oscillation_cycles(
            np.asarray(times, dtype=float),
            np.asarray(signal, dtype=float),
            config,
            proxy=False,
        )
    if lfp.isempty:
        return np.empty((0, 2))
    if lfp.n_signals != 1:
        raise ValueError("Select a single LFP channel")
    times = np.asarray(lfp.abscissa_vals, dtype=float)
    parts = [
        _oscillation_cycles(
            times[a:b], np.asarray(lfp.data[0, a:b], dtype=float), config, proxy=False
        )
        for a, b in np.searchsorted(times, _analog_support(lfp))
        if b - a >= 3
    ]
    return np.concatenate(parts) if parts else np.empty((0, 2))


def _pooled_firing(
    spikes: Sequence[_Float], start: float, stop: float
) -> tuple[_Float, _Float]:
    edges = np.arange(start, stop, 0.005, dtype=np.float64)
    pooled = _counts(spikes, edges[:-1], edges[1:]).sum(axis=1)
    return edges[:-1] + 0.0025, pooled.astype(float)


def _spike_cycles(
    spikes: Sequence[_Float],
    bounds: _Float,
    config: ThetaSequenceConfig,
    *,
    trough_to_trough: bool,
) -> _Float:
    periods = []
    for start, stop in bounds:
        times, pooled = _pooled_firing(spikes, start, stop)
        if len(times) < 3:
            continue
        periods.append(
            _oscillation_cycles(
                times,
                pooled,
                config,
                proxy=True,
                trough_to_trough=trough_to_trough,
            )
        )
    return (
        np.concatenate(periods)
        if periods
        else np.empty((0, 3 if trough_to_trough else 2))
    )


def _counts(spikes: Sequence[_Float], starts: _Float, stops: _Float) -> _Int:
    """Count sorted spike times in half-open windows, including overlaps."""
    return np.column_stack(
        [
            np.searchsorted(unit, stops) - np.searchsorted(unit, starts)
            for unit in spikes
        ]
    ).astype(np.int64, copy=False)


def _spike_arrays(values: _Spikes) -> list[_Float]:
    if isinstance(values, nel.SpikeTrainArray):
        if values.data is None or values.support.isempty:
            raise ValueError("SpikeTrainArray has no recording support")
        values = values.data
    arrays = [np.asarray(unit, dtype=float) for unit in values]
    if not arrays or any(
        unit.ndim != 1 or not np.isfinite(unit).all() for unit in arrays
    ):
        raise ValueError("Supply one finite 1D spike-time array per unit")
    return [np.sort(unit) for unit in arrays]


@dataclass
class _Decoder:
    log_rates: _Float
    total_rates: _Float
    coordinates: _Float
    mask: _Bool

    def posterior(self, counts: _Int, widths: _Float) -> _Float:
        logp = counts @ self.log_rates - widths[..., None] * self.total_rates
        logp -= logp.max(axis=-1, keepdims=True)
        np.exp(logp, out=logp)
        logp /= logp.sum(axis=-1, keepdims=True)
        logp[counts.sum(axis=-1) == 0] = np.nan
        return logp


def _block_ids(times: _Float, origin: float, width: float) -> _Int:
    blocks = np.floor((times - origin) / width).astype(np.int64)
    # Use the same geometric edges as window containment, including at large origins.
    return (
        blocks
        + (times >= origin + (blocks + 1) * width)
        - (times < origin + blocks * width)
    )


def _fit_decoders(
    t: _Float,
    xy: _Float,
    spikes: list[_Float],
    speed: _Float,
    direction: _Float,
    segments: list[tuple[int, int]],
    config: ThetaSequenceConfig,
    origin: float,
    route_codes: _Int | None,
    position_fs: float | None,
) -> tuple[tuple[_Float, ...], dict[tuple[int, int], _Decoder]]:
    width = config.map_bin_cm or (2.5 if xy.shape[1] == 1 else 3)
    sigma = config.map_sigma_cm
    if sigma is None:
        sigma = 4 if xy.shape[1] == 1 else 3
    valid_pairs = np.zeros(len(t), dtype=bool)
    cross_validate = config.n_folds > 1
    blocks = (
        _block_ids(t, origin, config.fold_block_s)
        if cross_validate
        else np.zeros(len(t), dtype=np.int64)
    )
    for lo, hi in segments:
        valid_pairs[lo : hi - 1] = blocks[lo : hi - 1] == blocks[lo + 1 : hi]
    use = valid_pairs & (speed >= config.map_speed_cm_s)
    if not use.any():
        return (), {}
    dims = xy.shape[1]
    # Both endpoints contribute to interpolated dwell, including the last
    # sample before a speed, route, fold, or tracking boundary.
    positions = xy[use | np.r_[False, use[:-1]]]
    low = np.floor(positions.min(axis=0) / width) * width
    shape = tuple(np.floor((positions.max(axis=0) - low) / width).astype(int) + 1)
    axes = tuple(a + width * (np.arange(n) + 0.5) for a, n in zip(low, shape))
    edges = [a + width * np.arange(n + 1) for a, n in zip(low, shape)]
    coords = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1).reshape(-1, dims)
    fold = blocks % config.n_folds
    inferred_direction = dims == 1 and route_codes is None
    groups = (
        np.unique(route_codes[use])
        if route_codes is not None
        else ((1, -1) if dims == 1 else (0,))
    )
    decoders = {}
    support = nel.EpochArray([[t[0], np.nextafter(t[-1], np.inf)]])
    pos = nel.AnalogSignalArray(
        data=xy.T,
        timestamps=t,
        fs=position_fs or 1 / np.median(np.diff(t)),
        support=support,
    )
    for group in groups:
        selected = use.copy()
        if route_codes is not None:
            selected &= route_codes == group
        elif inferred_direction:
            selected &= direction[:, 0] * group > 0
        for k in range(config.n_folds):
            training = selected & (fold != k) if cross_validate else selected
            runs = _runs(training)
            if not runs:
                continue
            intervals = t[np.asarray(runs, dtype=np.int64)]
            # Inferred directions can share an endpoint at a turn. Use
            # half-open spike intervals to give that spike to one direction.
            train_spikes = spikes
            if inferred_direction:
                boundaries = intervals.ravel()
                train_spikes = [
                    unit[np.searchsorted(boundaries, unit, side="right") % 2 == 1]
                    for unit in spikes
                ]
            # Include the final pair's right endpoint for position interpolation.
            intervals[:, 1] = np.nextafter(intervals[:, 1], np.inf)
            occupancy, ratemap = _interpolated_spike_map(
                train_spikes,
                pos[nel.EpochArray(intervals)],
                edges,
                np.asarray(sigma),
                "reflect",
            )
            mask = _occupancy_mask(occupancy.ravel(), config.map_min_occupancy_s)
            if mask.sum() < 2:
                continue
            rates = ratemap.reshape(len(spikes), len(coords))[:, mask]
            decoders[k, int(group)] = _Decoder(
                np.log(np.maximum(rates, 1e-10)),
                rates.sum(axis=0),
                coords[mask],
                mask,
            )
    return axes, decoders


def _windows(
    start: float,
    stop: float,
    config: ThetaSequenceConfig,
    *,
    trigger: float | None = None,
) -> tuple[_Float, _Float]:
    if config.bins_per_cycle is not None:
        edges = np.linspace(start, stop, config.bins_per_cycle + 1, dtype=np.float64)
        return edges[:-1], edges[1:]
    if trigger is not None:
        first_edge = trigger - config.bin_width_s / 2
        steps = np.ceil((start - first_edge - 1e-10) / config.bin_step_s)
        start = max(start, first_edge + float(steps) * config.bin_step_s)
    return _sliding_windows(start, stop, config.bin_width_s, config.bin_step_s)


def _sliding_windows(
    start: float,
    stop: float,
    width: float,
    step: float,
) -> tuple[_Float, _Float]:
    count = 1 + int(np.floor((stop - start - width + 1e-10) / step))
    if count > 0 and step == width:
        edges = np.minimum(start + step * np.arange(count + 1), stop)
        return edges[:-1], edges[1:]
    starts = np.asarray(start + step * np.arange(max(0, count)), dtype=np.float64)
    return starts, np.minimum(starts + width, stop)


def _moments(
    posterior: _Float,
    times: _Float,
    coords: _Float,
) -> tuple[_Float, _Float, _Float, _Float]:
    """Posterior means, spread, signed velocity, and squared linear score."""
    valid = np.isfinite(posterior[..., 0])
    weights = valid.sum(axis=-1, keepdims=True)
    times = times - times[0]
    mean_t = (valid * times).sum(axis=-1, keepdims=True) / np.maximum(weights, 1)
    dt = np.where(valid, times - mean_t, 0)
    origin = coords[0]
    centered_coords = coords - origin
    squared_radius = (centered_coords**2).sum(axis=-1)
    means = posterior @ centered_coords
    second = posterior @ squared_radius
    spread = np.sqrt(np.maximum(0, second - (means**2).sum(axis=-1)))
    means_zero = np.where(valid[..., None], means, 0)
    center = means_zero.sum(axis=-2) / np.maximum(weights, 1)
    cov = (dt[..., None] * means_zero).sum(axis=-2)
    var_t = (dt**2).sum(axis=-1)
    var_x = np.nansum(second, axis=-1) - weights[..., 0] * (center**2).sum(axis=-1)
    with np.errstate(divide="ignore", invalid="ignore"):
        velocity = cov / var_t[..., None]
        score = (cov**2).sum(axis=-1) / (var_t * np.maximum(var_x, 0))
    score = np.where((var_x > 0) & (var_t > 0), np.clip(score, 0, 1), np.nan)
    return means + origin, spread, velocity, score


def _coverage(valid: _Bool, starts: _Float, stops: _Float, duration: float) -> _Float:
    # Sum the union of occupied windows, including when adjacent windows overlap.
    end = np.maximum.accumulate(np.where(valid, stops, starts[0]), axis=-1)
    previous = np.concatenate(
        (np.full_like(end[..., :1], starts[0]), end[..., :-1]), axis=-1
    )
    return (np.maximum(0, stops - np.maximum(starts, previous)) * valid).sum(
        axis=-1
    ) / duration


def _order_p(
    decoder: _Decoder,
    spikes: Sequence[_Float],
    start: float,
    stop: float,
    left: _Float,
    right: _Float,
    observed: float,
    config: ThetaSequenceConfig,
    cycle_id: int,
) -> float:
    """Permute cell labels conditional on pooled spike times and unit totals."""
    times = [
        unit[np.searchsorted(unit, start) : np.searchsorted(unit, stop)]
        for unit in spikes
    ]
    pooled = np.concatenate(times)
    sizes = np.array([len(unit) for unit in times])
    active = np.flatnonzero(sizes)
    labels = np.repeat(np.arange(len(active)), sizes[active])
    # Nonparticipating units still contribute to the Poisson rate penalty.
    shuffle_decoder = _Decoder(
        decoder.log_rates[active],
        decoder.total_rates,
        decoder.coordinates,
        decoder.mask,
    )
    rows, cols = np.where((pooled >= left[:, None]) & (pooled < right[:, None]))
    occupied = np.bincount(rows, minlength=len(left)) > 0
    rng = np.random.default_rng(np.random.SeedSequence([config.seed, cycle_id]))
    extreme = 0
    for first in range(0, config.n_shuffles, 16):
        batch = min(16, config.n_shuffles - first)
        counts = np.empty((batch, len(left), len(active)), dtype=np.int64)
        for j in range(batch):
            code = rows * len(active) + rng.permutation(labels)[cols]
            counts[j] = np.bincount(code, minlength=len(left) * len(active)).reshape(
                len(left),
                len(active),
            )
        posterior = shuffle_decoder.posterior(counts, right - left)
        score = _moments(
            posterior[:, occupied], ((left + right) / 2)[occupied], decoder.coordinates
        )[3]
        extreme += int(np.sum(np.nan_to_num(score, nan=0) >= observed - 1e-12))
    return (1 + extreme) / (1 + config.n_shuffles)


def _at(times: float | np.float64, t: _Float, values: _Float) -> _Float:
    return np.stack([np.interp(times, t, coord) for coord in values.T], axis=-1)


def _unit_direction(vector: _Float) -> _Float:
    norm = np.linalg.norm(vector)
    return vector / norm if norm > 0 else np.full_like(vector, np.nan)


def _reference_offsets(
    means: _Float,
    center: _Float,
    advance: _Float,
    early: _Bool,
    late: _Bool,
) -> dict[str, float]:
    side = (
        np.array([-advance[1], advance[0]]) if len(advance) == 2 else np.full(1, np.nan)
    )
    displacement = means - center
    ahead = displacement @ advance
    lateral = displacement @ side
    offsets: dict[str, float] = {}
    for label, window in (("early", early), ("late", late)):
        for axis, projection in (("ahead", ahead), ("lateral", lateral)):
            selected = projection[window]
            offsets[f"{label}_{axis}_cm"] = (
                float(selected.mean()) if selected.size else np.nan
            )
    return offsets


def _make_cycle_table(intervals: _Float, dimension: int) -> pd.DataFrame:
    table = pd.DataFrame(
        {
            "cycle_id": np.arange(len(intervals)),
            "start": intervals[:, 0],
            "stop": intervals[:, 1],
            "center": intervals.mean(axis=1),
            "duration": intervals[:, 1] - intervals[:, 0],
            "status": "outside_running",
            "eligible": False,
            "scorable": False,
        }
    )
    float_columns = [
        "speed_cm_s",
        "fold",
        "n_spikes",
        "n_active_units",
        "n_valid_bins",
        "coverage",
        "sequence_r",
        "sequence_r2",
        "order_p_value",
        "sweep_speed_cm_s",
        "sweep_angle_rad",
        "ahead_change_cm",
        "lateral_change_cm",
        "displacement_cm",
        "tracked_displacement_cm",
        "center_error_cm",
        "center_ahead_bias_cm",
        "center_lateral_bias_cm",
    ]
    for axis in ("x", "y")[:dimension]:
        float_columns.extend((f"velocity_{axis}_cm_s", f"direction_{axis}"))
        for center in ("tracked", "decoded"):
            float_columns.append(f"{center}_{axis}_cm")
    for center in ("tracked", "decoded"):
        for end in ("early", "late"):
            for axis in ("ahead", "lateral"):
                float_columns.append(f"{center}_{end}_{axis}_cm")
    return table.assign(**dict.fromkeys(float_columns, np.nan)).set_index(
        "cycle_id", drop=False
    )


@dataclass
class ThetaPositionDecode:
    """Position posteriors and frame metadata from a continuous decode.

    `times`, `spike_count`, and `supported` match the shape of the input
    window arrays. `posterior` appends the spatial axes, in x[, y] order.
    `tracked_position` and `travel_direction` append a coordinate axis.
    Unsupported or spike-free windows have NaN posteriors. On a supported
    window, unsampled spatial bins have zero posterior mass.
    """

    times: _Float
    posterior: _Float
    tracked_position: _Float
    travel_direction: _Float
    spike_count: _Int
    supported: _Bool


class ThetaSequenceDecoder:
    """Fit the shared spatial decoder for cycle and continuous views.

    Use `ThetaSequenceDecoder(t, xy, spikes)` for arrays or
    `ThetaSequenceDecoder(pos, spikes)` for timestamped nelpy positions.

    Parameters
    ----------
    timestamps : array_like, shape (n_samples,), optional
        For timestamped nelpy positions, pass (pos, spikes) or omit timestamps.
        Strictly increasing position timestamps in seconds.
    positions : array_like or nel.AnalogSignalArray
        Arrays are sample-first. A nel.PositionArray or nel.AnalogSignalArray
        supplies timestamps, support and one or two rows of coordinates.
        A linearized track or two Cartesian coordinates in centimeters.
        Nonfinite samples break tracking support.
    spike_times : nel.SpikeTrainArray or sequence of array_like
        One array of spike times in seconds per unit, on the position clock.
        A SpikeTrainArray's support also restricts map fitting and decoding,
        so build it with the recording or epoch support. Otherwise nelpy
        infers a support that spans only the first to last spike.
    spike_fs : float, optional
        Optional acquisition metadata in Hz for spike arrays. A SpikeTrainArray
        supplies its own rate. Spike times must always be in seconds.
    epochs : array_like or nel.EpochArray, optional
        Sorted, nonoverlapping intervals for map fitting and decoding.
    linear_route : array_like, shape (n_samples,), optional
        Align to the samples retained by the position object's support,
        before applying any additional epochs or spike support.
        For 1D positions, externally assigned string or integer labels for
        each position sample. Fit a separate map for each label, e.g. for
        each direction, route, or compartment. Missing labels and label
        changes break tracking and running support. By default, maps split
        by the sign of smoothed linear velocity.
    config : ThetaSequenceConfig, optional
        Settings for behavior, map fitting, and the sliding window grid.

    Attributes
    ----------
    spike_fs : float or None
        Spike acquisition rate in Hz, if supplied. All computations use seconds.
    spatial_axes : tuple of ndarray
        Spatial bin centers in centimeters, in x[, y] order.
    running_intervals : ndarray, shape (n_intervals, 2)
        Tracking-safe running intervals, split at route changes and at
        block boundaries when cross-validation is enabled.
    """

    def __init__(
        self,
        timestamps: ArrayLike | nel.AnalogSignalArray | None = None,
        positions: ArrayLike | nel.AnalogSignalArray | _Spikes | None = None,
        spike_times: _Spikes | None = None,
        *,
        spike_fs: float | None = None,
        epochs: ArrayLike | nel.EpochArray | None = None,
        linear_route: ArrayLike | None = None,
        config: ThetaSequenceConfig | None = None,
    ) -> None:
        self._config = config or ThetaSequenceConfig()
        if isinstance(timestamps, nel.AnalogSignalArray):
            if positions is not None:
                if spike_times is not None:
                    raise ValueError(
                        "Supply spikes only once with timestamped positions"
                    )
                if not isinstance(
                    positions, (nel.SpikeTrainArray, Sequence, np.ndarray)
                ):
                    raise ValueError("Expected spike times after timestamped positions")
                spike_times = cast(_Spikes, positions)
            positions, timestamps = timestamps, None
        if spike_times is None or positions is None:
            raise ValueError("Supply positions and spike_times")
        # Missing recording time must contribute neither spikes nor dwell.
        support = (
            None if epochs is None else nel.EpochArray(_intervals(epochs, "epochs"))
        )
        self._spikes = _spike_arrays(spike_times)
        if isinstance(spike_times, nel.SpikeTrainArray):
            if spike_fs is not None:
                raise ValueError("SpikeTrainArray already supplies spike_fs")
            spike_fs = spike_times.fs
            support = (
                spike_times.support
                if support is None
                else support & spike_times.support
            )
        if spike_fs is not None and (not np.isfinite(spike_fs) or spike_fs <= 0):
            raise ValueError("spike_fs must be positive and finite")
        self.spike_fs = spike_fs

        position_fs = None
        if isinstance(positions, nel.AnalogSignalArray):
            if timestamps is not None:
                raise ValueError(
                    "Omit timestamps when positions supply their own clock"
                )
            timestamps = positions.abscissa_vals
            position_fs = positions.fs
            tracking = nel.EpochArray(_analog_support(positions))
            support = tracking if support is None else support & tracking
            positions = positions.data.T
        elif timestamps is None:
            raise ValueError("Array positions require timestamps")
        t = np.array(timestamps, dtype=float, copy=True)
        xy = np.array(positions, dtype=float, copy=True)
        if xy.ndim == 1:
            xy = xy[:, None]
        if (
            t.ndim != 1
            or len(t) < 3
            or not np.isfinite(t).all()
            or np.any(np.diff(t) <= 0)
            or xy.ndim != 2
            or xy.shape[0] != len(t)
            or xy.shape[1] not in (1, 2)
        ):
            raise ValueError(
                "Supply increasing timestamps and aligned positions with one or two coordinates"
            )
        self._t, self._xy = t, xy
        valid = np.asarray(np.isfinite(xy).all(axis=1), dtype=bool)
        self._route_codes: _Int | None = None
        self._route_labels: NDArray[np.object_] | None = None
        if linear_route is not None:
            labels = np.array(linear_route, dtype=object, copy=True)
            if xy.shape[1] != 1 or labels.shape != t.shape:
                raise ValueError(
                    "linear_route requires one label per 1D position sample "
                    f"(expected {len(t)} after position support trimming, got {labels.shape})"
                )
            codes, _ = pd.factorize(labels)
            self._route_codes = np.asarray(codes, dtype=np.int64)
            self._route_labels = labels
            valid &= self._route_codes >= 0
        max_gap = self._config.max_tracking_gap_s
        if support is None:
            segments = _segments(t, valid, max_gap)
        else:
            segments = []
            for start, stop in _intervals(support, "epochs"):
                lo, hi = np.searchsorted(t, [start, stop])
                segments.extend(
                    (a + lo, b + lo)
                    for a, b in _segments(t[lo:hi], valid[lo:hi], max_gap)
                )
        if self._route_codes is not None:
            route_segments = []
            for lo, hi in segments:
                changes = np.flatnonzero(np.diff(self._route_codes[lo:hi])) + lo + 1
                bounds = [lo, *changes, hi]
                route_segments.extend(
                    (a, b) for a, b in zip(bounds[:-1], bounds[1:]) if b - a >= 3
                )
            segments = route_segments
        self._origin = float(t[segments[0][0]]) if segments else float(t[0])
        self._speed, self._direction = _kinematics(
            t, xy, segments, self._config.speed_sigma_s
        )
        self._bouts = [
            (lo + a, lo + b - 1)
            for lo, hi in segments
            for a, b in _runs(self._speed[lo:hi] >= self._config.run_speed_cm_s)
            if b - a >= 2 and t[lo + b - 1] - t[lo + a] >= self._config.min_run_s
        ]
        self._bounds = np.asarray([(t[a], t[b]) for a, b in self._bouts]).reshape(-1, 2)
        self._block_intervals = self._bounds
        if self._config.n_folds > 1:
            width = self._config.fold_block_s
            intervals = []
            for lo, hi in self._bounds:
                first, last = _block_ids(np.array([lo, hi]), self._origin, width)
                edges = np.r_[
                    lo, self._origin + width * np.arange(first + 1, last + 1), hi
                ]
                intervals.extend((a, b) for a, b in zip(edges[:-1], edges[1:]) if b > a)
            self._block_intervals = np.asarray(intervals, dtype=float).reshape(-1, 2)
        self.spatial_axes, self._maps = _fit_decoders(
            t,
            xy,
            self._spikes,
            self._speed,
            self._direction,
            segments,
            self._config,
            self._origin,
            self._route_codes,
            position_fs,
        )

    @property
    def running_intervals(self) -> _Float:
        """Return a copy of the running intervals split at map boundaries."""
        return self._block_intervals.copy()

    @property
    def smoothed_speed_cm_s(self) -> _Float:
        """Return smoothed speed in cm/s on the input position timestamps."""
        return self._speed.copy()

    @staticmethod
    def _edges(starts: ArrayLike, stops: ArrayLike) -> tuple[_Float, _Float]:
        left, right = np.asarray(starts, dtype=float), np.asarray(stops, dtype=float)
        if (
            left.shape != right.shape
            or not np.isfinite(left).all()
            or not np.isfinite(right).all()
            or np.any(right <= left)
        ):
            raise ValueError(
                "Window starts and stops must be finite, aligned, and strictly ordered"
            )
        return left, right

    def count_spikes(self, starts: ArrayLike, stops: ArrayLike) -> _Int:
        """Count each unit's spikes in arbitrary half-open windows.

        Parameters
        ----------
        starts, stops : array_like
            Matching arrays of window boundaries in seconds.

        Returns
        -------
        ndarray
            The input window shape followed by the unit axis.
        """
        left, right = self._edges(starts, stops)
        return _counts(self._spikes, left.ravel(), right.ravel()).reshape(
            (*left.shape, len(self._spikes))
        )

    def _trigger_eligible(self, cycles: _Float) -> _Bool:
        start, stop = cycles.T
        duration = stop - start
        minimum, maximum = self._config.cycle_duration_s
        return np.asarray(
            _within(start, stop, self._bounds)
            & (duration >= minimum - 1e-10)
            & (duration <= maximum + 1e-10),
            dtype=bool,
        )

    def population_triggers(
        self,
        cycles: ArrayLike | nel.EpochArray,
        *,
        calibration_cycles: ArrayLike | nel.EpochArray | None = None,
        spike_times: _Spikes | None = None,
    ) -> ThetaPopulationTriggers:
        """Estimate one population firing phase and apply it to each cycle.

        Parameters
        ----------
        cycles : array_like or nel.EpochArray, shape (n_cycles, 2)
            Sorted, nonoverlapping cycle boundaries in seconds.
        calibration_cycles : array_like or nel.EpochArray, shape (n_calibration, 2), optional
            Cycle boundaries to estimate the phase from. Defaults to
            `cycles`. Calibration uses complete running cycles in the
            configured duration range.
        spike_times : nel.SpikeTrainArray or sequence of array_like, optional
            Spike times in seconds for each unit in a separate calibration
            population. Defaults to the decoder's units.

        Returns
        -------
        ThetaPopulationTriggers
            One trigger per eligible cycle, using the peak of the mean
            rate across 36 equal phase bins after circular Gaussian
            smoothing with sigma 1.5 bins. A flat or unavailable profile
            yields NaN trigger times. Cycle boundaries remain fixed.
        """
        intervals = _intervals(cycles, "cycles")
        eligible = self._trigger_eligible(intervals)
        if calibration_cycles is None:
            calibration = intervals[eligible]
        else:
            pool = _intervals(calibration_cycles, "calibration_cycles")
            calibration = pool[self._trigger_eligible(pool)]
        if isinstance(spike_times, nel.SpikeTrainArray):
            support = _intervals(spike_times.support, "anchor support")
            calibration = calibration[
                _within(calibration[:, 0], calibration[:, 1], support)
            ]
        edges = np.linspace(0, 1, 37)
        centers = (edges[:-1] + edges[1:]) / 2
        rate = np.full(len(centers), np.nan)
        phase = np.nan
        times = np.full(len(intervals), np.nan)
        if len(calibration):
            units = self._spikes if spike_times is None else _spike_arrays(spike_times)
            start, stop = calibration.T
            first, last = start[0], stop[-1]
            pooled = np.sort(
                np.concatenate(
                    [
                        unit[np.searchsorted(unit, first) : np.searchsorted(unit, last)]
                        for unit in units
                    ]
                )
            )
            duration = stop - start
            windows = start[:, None] + duration[:, None] * edges
            windows[:, -1] = stop
            counts = np.diff(np.searchsorted(pooled, windows), axis=1)
            exposure = duration[:, None] / len(centers)
            rate = gaussian_filter1d(
                (counts / exposure).mean(axis=0) / len(units),
                1.5,
                mode="wrap",
            )
            if np.ptp(rate) > np.finfo(float).eps * np.max(rate):
                phase = float(centers[np.argmax(rate)])
                times[eligible] = intervals[eligible, 0] + phase * (
                    intervals[eligible, 1] - intervals[eligible, 0]
                )
        return ThetaPopulationTriggers(times, phase, centers, rate, len(calibration))

    def _map_keys(self, refs: _Float) -> tuple[_Int, _Int, _Float]:
        fold = (
            _block_ids(refs, self._origin, self._config.fold_block_s)
            % self._config.n_folds
        )
        velocity = np.column_stack(
            [np.interp(refs, self._t, v) for v in self._direction.T]
        )
        norm = np.linalg.norm(velocity, axis=1, keepdims=True)
        direction = np.divide(
            velocity, norm, out=np.full_like(velocity, np.nan), where=norm > 0
        )
        groups = np.zeros(len(refs), dtype=np.int64)
        if self._route_codes is not None:
            samples = np.searchsorted(self._t, refs, side="right") - 1
            in_range = (samples >= 0) & (refs <= self._t[-1])
            groups[:] = -1
            groups[in_range] = self._route_codes[samples[in_range]]
        elif self._xy.shape[1] == 1:
            groups = np.nan_to_num(np.sign(direction[:, 0])).astype(np.int64)
        return fold, groups, direction

    def place_field_peaks(
        self, reference_s: float, *, spatial_mask: ArrayLike | None = None
    ) -> _Float:
        """Return the position of each unit's rate-map peak.

        Parameters
        ----------
        reference_s : float
            Timestamp in seconds selecting the spatial map and, in 1D, travel direction.
        spatial_mask : array_like of bool, optional
            Restrict the peak search to these positions. The shape must match
            `spatial_axes` in x[, y] order.

        Returns
        -------
        ndarray
            Shape (n_units, n_dimensions), in centimeters. Missing maps or
            masks with no sampled positions yield NaNs.
        """
        if not np.isfinite(reference_s):
            raise ValueError("The reference timestamp must be finite")
        fold, group, _ = self._map_keys(np.array([reference_s]))
        model = self._maps.get((fold[0], group[0]))
        mask = None if spatial_mask is None else np.asarray(spatial_mask, dtype=bool)
        if mask is not None and mask.shape != tuple(
            len(axis) for axis in self.spatial_axes
        ):
            raise ValueError("spatial_mask must match the decoder's spatial axes")
        if model is None:
            return np.full((len(self._spikes), self._xy.shape[1]), np.nan)
        if mask is None:
            return model.coordinates[np.argmax(model.log_rates, axis=1)]
        keep = mask.ravel()[model.mask]
        if not keep.any():
            return np.full((len(self._spikes), self._xy.shape[1]), np.nan)
        return model.coordinates[keep][np.argmax(model.log_rates[:, keep], axis=1)]

    def decode_windows(
        self,
        starts: ArrayLike,
        stops: ArrayLike,
        *,
        reference_s: ArrayLike | None = None,
    ) -> ThetaPositionDecode:
        """Decode arbitrary time windows wholly supported by a running interval.

        Parameters
        ----------
        starts, stops : array_like
            Matching arrays of half-open window boundaries in seconds.
        reference_s : array_like, optional
            A scalar or array broadcastable to the window shape. Selects the
            spatial map and travel direction. Must lie in the same running
            interval as the window, and the same block if cross-validating.
            Defaults to the window midpoint.

        Returns
        -------
        ThetaPositionDecode
            Posteriors and metadata in input order, including unsupported windows.
        """
        left, right = self._edges(starts, stops)
        shape = left.shape
        times = (left + right) / 2
        refs = (
            times
            if reference_s is None
            else np.broadcast_to(
                np.asarray(reference_s, dtype=float),
                shape,
            )
        )
        if not np.isfinite(refs).all():
            raise ValueError("Reference timestamps must be finite")
        left, right, refs = left.ravel(), right.ravel(), refs.ravel()
        dims = self._xy.shape[1]
        spatial_shape = tuple(len(axis) for axis in self.spatial_axes) or (0,) * dims
        posterior = np.full((len(left), int(np.prod(spatial_shape))), np.nan)
        position = np.full((len(left), dims), np.nan)
        supported = np.zeros(len(left), dtype=bool)
        count = _counts(self._spikes, left, right)
        fold, groups, direction = self._map_keys(refs)
        intervals = self._block_intervals
        if len(intervals):
            bout = np.searchsorted(intervals[:, 0], refs, side="right") - 1
            inside = (
                (bout >= 0)
                & (left >= intervals[bout, 0])
                & (right <= intervals[bout, 1])
                & (refs <= intervals[bout, 1])
            )
            for (k, group), model in self._maps.items():
                selected = np.flatnonzero(inside & (fold == k) & (groups == group))
                if not len(selected):
                    continue
                supported[selected] = True
                active = selected[count[selected].any(axis=1)]
                posterior[active] = 0
                posterior[np.ix_(active, model.mask)] = model.posterior(
                    count[active],
                    right[active] - left[active],
                )
                position[selected] = np.column_stack(
                    [
                        np.interp(times.ravel()[selected], self._t, axis)
                        for axis in self._xy.T
                    ]
                )
        direction[~supported] = np.nan
        return ThetaPositionDecode(
            times,
            posterior.reshape((*shape, *spatial_shape)),
            position.reshape((*shape, dims)),
            direction.reshape((*shape, dims)),
            count.sum(axis=1).reshape(shape),
            supported.reshape(shape),
        )

    def decode_continuous(
        self,
        start: float,
        stop: float,
        *,
        step_s: float | None = None,
        reference_s: float | None = None,
    ) -> ThetaPositionDecode:
        """Decode sliding windows on a continuous time grid.

        Parameters
        ----------
        start, stop : float
            Bounds in seconds. Windows fit entirely within this interval.
        step_s : float, optional
            Time between successive windows. Defaults to the configured step.
        reference_s : float, optional
            Shared map reference for an uninterrupted excerpt in one block.
            By default, each window uses its midpoint.

        Returns
        -------
        ThetaPositionDecode
            Time-major posteriors with NaN rows at unsupported windows.
        """
        self._edges(start, stop)
        step = self._config.bin_step_s if step_s is None else step_s
        if not 0 < step <= self._config.bin_width_s:
            raise ValueError(
                "The sliding step must be positive and no wider than the window"
            )
        left, right = _sliding_windows(start, stop, self._config.bin_width_s, step)
        return self.decode_windows(left, right, reference_s=reference_s)


def analyze_theta_sequences(
    timestamps: ArrayLike | nel.AnalogSignalArray | None = None,
    positions: ArrayLike | nel.AnalogSignalArray | _Spikes | None = None,
    spike_times: _Spikes | None = None,
    *,
    spike_fs: float | None = None,
    cycles: ArrayLike | nel.EpochArray | None = None,
    lfp: tuple[ArrayLike, ArrayLike] | nel.AnalogSignalArray | None = None,
    epochs: ArrayLike | nel.EpochArray | None = None,
    linear_route: ArrayLike | None = None,
    head_direction: ArrayLike | None = None,
    anchor_spike_times: _Spikes | None = None,
    population_window_s: float | None = None,
    phase_reference: str | None = None,
    trigger_calibration_cycles: ArrayLike | nel.EpochArray | None = None,
    config: ThetaSequenceConfig | None = None,
    posterior_cycles: Sequence[int] = (),
    shuffle_cycles: Sequence[int] | None = None,
) -> ThetaSequenceResult:
    """Decode and score 1D or 2D spatial progress within theta cycles.

    Use `analyze_theta_sequences(t, xy, spikes, cycles=cycles)` for arrays or
    `analyze_theta_sequences(pos, spikes, cycles=cycles)` for nelpy positions.
    Both forms accept a SpikeTrainArray or per-unit arrays in seconds.

    Parameters
    ----------
    timestamps : array_like, shape (n_samples,), optional
        For timestamped nelpy positions, pass (pos, spikes) or omit timestamps.
        Strictly increasing position timestamps in seconds, on the spike clock.
    positions : array_like or nel.AnalogSignalArray
        Arrays are sample-first. A nel.PositionArray or nel.AnalogSignalArray
        supplies timestamps, support and one or two rows of coordinates.
        Position in centimeters. Supply a linearized track for 1D; use two
        Cartesian coordinates for 2D. Nonfinite samples break tracking support.
    spike_times : nel.SpikeTrainArray or sequence of array_like
        One spike-time array in seconds for each unit included in the decoder.
        A SpikeTrainArray's support also restricts map fitting and decoding,
        so build it with the recording or epoch support. Otherwise nelpy
        infers a support that spans only the first to last spike.
    cycles : array_like or nel.EpochArray, shape (n_cycles, 2), optional
        Sorted, nonoverlapping theta boundaries in seconds. Takes precedence
        over LFP. Cycle intervals and spike-counting windows are half-open.
    lfp : nel.AnalogSignalArray or tuple of array_like, optional
        A single channel with its own timestamps and support, or
        (timestamps in seconds, signal) on the same clock. When cycles are
        missing, use bandpass/Hilbert phase-zero crossings in finite segments.
        With neither source, detect spike-derived candidates in rhythmic bouts.
    spike_fs : float, optional
        Optional acquisition metadata in Hz for spike arrays. A SpikeTrainArray
        supplies its own rate. Spike times must always be in seconds.
    epochs : array_like or nel.EpochArray, optional
        Sorted, nonoverlapping intervals that constrain both map training and
        cycle analysis. For remapping environments, call separately per map.
    linear_route : array_like, shape (n_samples,), optional
        Align to the samples retained by the position object's support,
        before applying any additional epochs or spike support.
        Externally assigned string or integer map labels for 1D positions.
        Use distinct labels for each direction, route, or compartment that
        should have its own map. Missing labels are excluded and cycles
        cannot span label changes. Use `epochs` to separate successive laps
        that have the same label. The cycle table includes a `linear_route`
        column when labels are supplied. By default, the sign of smoothed
        linear velocity determines the map. Signed displacement still
        uses the measured travel direction when labels are supplied.
    head_direction : array_like, shape (n_samples,), optional
        Align to the samples retained by the position object's support,
        before applying any additional epochs or spike support.
        Absolute heading in radians counterclockwise from +x, for rotating
        2D offsets. Travel direction is used by default.
    anchor_spike_times : nel.SpikeTrainArray or sequence of array_like, optional
        Separate population for trigger calibration and spike-derived
        candidates. Both use only intervals observed by this population.
        With spike-derived candidates, order p-values require
        independent anchor units.
    population_window_s : float, optional
        Full width in seconds of windows centered on theta-band population
        firing peaks during running. Supply with neither `cycles` nor `lfp`.
        If omitted, spike-derived windows span consecutive troughs, with the
        intervening theta-band firing peak as each window's trigger.
        Overlapping candidates are skipped in chronological order.
    phase_reference : str, optional
        Source convention for supplied boundaries, e.g. "CA1so peak to peak".
    trigger_calibration_cycles : array_like or nel.EpochArray, shape (n_calibration, 2), optional
        Intervals used to estimate the population firing phase. Defaults
        to the eligible cycles in the analysis.
    config : ThetaSequenceConfig, optional
        Decoding, behavior, and inference settings.
    posterior_cycles : sequence of int, optional
        Input row indices for which to retain full posteriors.
    shuffle_cycles : sequence of int, optional
        Restrict the order test to the supplied cycle indices. If omitted,
        test every scorable cycle when `n_shuffles` is positive.

    Returns
    -------
    ThetaSequenceResult
        Cycle table, frame table, spatial axes, and requested posteriors.
        Sequence scores use the world-coordinate posterior and are shared by
        the two origin choices. The tracked origin is the cycle midpoint.
        The decoded origin averages two flanking window estimates when both
        are inside the same running bout and, if cross-validating, block.
        The population firing phase supplies a time origin for alignment.
        Score windows still use the original cycle boundaries.

    Notes
    -----
    Rate maps use occupancy-normalized, Gaussian-smoothed spike counts
    with a uniform prior on sampled bins. Maps use all eligible running data
    by default. Signed 1D scores use direction-specific maps.

    The shuffle p-value measures how often shuffled neuron labels yield a
    sequence R² at least as high as the observed R², with a plus-one
    correction. Shuffles keep the fitted rate maps, pooled spike times,
    and each neuron's spike total in the scored interval fixed. The result
    describes the observed order relative to this fixed-map null. The
    default maps can include the tested spikes, so the p-value does not
    establish generalization to independent data.

    Folds are optional for decoding and for the fixed-map shuffle. Set
    `n_folds > 1` to check sensitivity to excluding each cycle's fold
    from map fitting. When candidate boundaries or score alignment depend
    on spiking, use anchor units disjoint from the decoder units for the
    shuffle. For sub-cycle scoring, count and coverage columns describe
    the scored interval, and the center refers to the full cycle.
    """
    fitted = ThetaSequenceDecoder(
        timestamps,
        positions,
        spike_times,
        spike_fs=spike_fs,
        epochs=epochs,
        linear_route=linear_route,
        config=config,
    )
    config = fitted._config
    if population_window_s is not None:
        if cycles is not None or lfp is not None:
            raise ValueError("population_window_s requires spike-derived boundaries")
        minimum, maximum = config.cycle_duration_s
        if not minimum <= population_window_s <= maximum:
            raise ValueError("population_window_s must be within cycle_duration_s")
    t, xy = fitted._t, fitted._xy
    heading = (
        None if head_direction is None else np.asarray(head_direction, dtype=float)
    )
    if heading is not None and (heading.shape != t.shape or xy.shape[1] != 2):
        raise ValueError(
            "Head direction must match the timestamps and requires 2D positions "
            f"(expected {len(t)} after position support trimming, got {heading.shape})"
        )
    heading_vectors = (
        None if heading is None else np.column_stack((np.cos(heading), np.sin(heading)))
    )
    spikes = fitted._spikes
    speed, direction = fitted._speed, fitted._direction
    population_peaks = None
    if cycles is not None:
        intervals = _intervals(cycles, "cycles")
        source = "supplied"
        reference = phase_reference or "supplied boundaries"
    elif lfp is not None:
        intervals = _lfp_cycles(lfp, config)
        source, reference = "lfp", "bandpass Hilbert phase-zero crossings"
    else:
        anchor = (
            spikes if anchor_spike_times is None else _spike_arrays(anchor_spike_times)
        )
        bounds = fitted._bounds
        if isinstance(anchor_spike_times, nel.SpikeTrainArray) and len(bounds):
            bounds = _intervals(
                nel.EpochArray(bounds) & anchor_spike_times.support, "anchor support"
            )
        landmarks = _spike_cycles(
            anchor,
            bounds,
            config,
            trough_to_trough=population_window_s is None,
        )
        source = "spikes"
        if population_window_s is None:
            intervals = landmarks[:, [0, 2]]
            population_peaks = landmarks[:, 1]
            reference = "theta-band population firing trough to trough"
        else:
            half = population_window_s / 2
            windows: list[tuple[float, float]] = []
            for peak in np.unique(landmarks):
                start, stop = float(peak - half), float(peak + half)
                bout = int(np.searchsorted(bounds[:, 0], start, side="right")) - 1
                if (
                    bout < 0
                    or stop > bounds[bout, 1]
                    or (windows and start < windows[-1][1])
                ):
                    continue
                windows.append((start, stop))
            intervals = np.asarray(windows, dtype=np.float64).reshape(-1, 2)
            reference = "fixed windows centered on theta-band population firing peaks"
    if source == "spikes" and anchor_spike_times is None and config.n_shuffles:
        raise ValueError(
            "Spike-derived order tests require independent anchor_spike_times"
        )
    if any(not 0 <= i < len(intervals) for i in posterior_cycles):
        raise ValueError("Requested posterior cycle index is out of range")
    if shuffle_cycles is not None and any(
        not 0 <= i < len(intervals) for i in shuffle_cycles
    ):
        raise ValueError("Requested shuffle cycle index is out of range")
    table = _make_cycle_table(intervals, xy.shape[1])
    if fitted._route_labels is not None:
        table["linear_route"] = pd.Series(None, index=table.index, dtype=object)
    triggers = fitted.population_triggers(
        intervals,
        calibration_cycles=trigger_calibration_cycles,
        spike_times=anchor_spike_times,
    )
    if population_window_s is not None:
        triggers.times = intervals.mean(axis=1)
        triggers.phase_fraction = 0.5
    elif population_peaks is not None:
        triggers.times = population_peaks
        triggers.phase_fraction = np.nan
    table["trigger"] = triggers.times
    posteriors: dict[int, _Float] = {}
    frame_tables = []
    axis_names = ("x", "y")[: xy.shape[1]]
    frame_columns = [
        "cycle_id",
        "start",
        "stop",
        "time",
        "cycle_fraction",
        "time_from_trigger",
        "n_spikes",
        "posterior_spread_cm",
        *(f"position_{axis}_cm" for axis in axis_names),
    ]
    keep = set(posterior_cycles)
    test = None if shuffle_cycles is None else set(shuffle_cycles)
    origin = fitted._origin
    axes, decoders = fitted.spatial_axes, fitted._maps
    bout_bounds = fitted._bounds
    bout_ids = np.searchsorted(bout_bounds[:, 0], intervals[:, 0], side="right") - 1
    cross_validate = config.n_folds > 1
    interval_blocks = (
        _block_ids(intervals[:, 0], origin, config.fold_block_s)
        if cross_validate
        else np.zeros(len(intervals), dtype=np.int64)
    )
    for cycle_id, (start, stop) in enumerate(intervals):
        duration = stop - start
        min_duration, max_duration = config.cycle_duration_s
        if duration < min_duration - 1e-10 or duration > max_duration + 1e-10:
            table.at[cycle_id, "status"] = "duration"
            continue
        bout = bout_ids[cycle_id]
        if bout < 0 or stop > bout_bounds[bout, 1]:
            continue
        table.at[cycle_id, "eligible"] = True
        sample = fitted._bouts[bout][0]
        if fitted._route_labels is not None:
            table.at[cycle_id, "linear_route"] = fitted._route_labels[sample]
        midpoint = start + duration / 2
        table.at[cycle_id, "speed_cm_s"] = np.interp(midpoint, t, speed)
        start_block = interval_blocks[cycle_id]
        block_start, block_stop = -np.inf, np.inf
        if cross_validate:
            block_start = origin + start_block * config.fold_block_s
            block_stop = origin + (start_block + 1) * config.fold_block_s
        if stop > block_stop:
            table.at[cycle_id, "status"] = "fold_boundary"
            continue
        fold = start_block % config.n_folds
        travel = _unit_direction(_at(midpoint, t, direction))
        advance = (
            travel
            if heading_vectors is None
            else _unit_direction(_at(midpoint, t, heading_vectors))
        )
        if fitted._route_codes is not None:
            group = fitted._route_codes[sample]
        else:
            group = (
                int(np.sign(travel[0]))
                if xy.shape[1] == 1 and np.isfinite(travel[0])
                else 0
            )
        decoder = decoders.get((fold, int(group)))
        table.at[cycle_id, "fold"] = fold
        if decoder is None:
            table.at[cycle_id, "status"] = "no_training_map"
            continue
        score_start = start + config.score_fraction[0] * duration
        score_stop = (
            stop
            if config.score_fraction[1] == 1
            else start + config.score_fraction[1] * duration
        )
        score_duration = score_stop - score_start
        trigger = None
        if config.align_to_trigger:
            trigger = float(triggers.times[cycle_id])
            if not np.isfinite(trigger):
                table.at[cycle_id, "status"] = "no_population_trigger"
                continue
        left, right = _windows(score_start, score_stop, config, trigger=trigger)
        cycle_counts = _counts(spikes, np.array([score_start]), np.array([score_stop]))[
            0
        ]
        table.at[cycle_id, "n_spikes"] = cycle_counts.sum()
        table.at[cycle_id, "n_active_units"] = np.count_nonzero(cycle_counts)
        if not len(left):
            table.at[cycle_id, "status"] = "too_few_bins"
            continue
        counts = _counts(spikes, left, right)
        n_spikes = counts.sum(axis=1)
        occupied = n_spikes > 0
        coverage = float(_coverage(occupied, left, right, score_duration))
        table.at[cycle_id, "coverage"] = coverage
        table.at[cycle_id, "n_valid_bins"] = occupied.sum()
        times = (left + right) / 2
        posterior = decoder.posterior(counts, right - left)
        means, spread, velocity, score = _moments(posterior, times, decoder.coordinates)
        if cycle_id in keep:
            full = np.zeros((len(times), decoder.mask.size))
            full[:, decoder.mask] = posterior
            full[~occupied] = np.nan
            posteriors[cycle_id] = full.reshape(
                (len(times), *(len(axis) for axis in axes))
            )
        fraction = (times - start) / duration
        frame_tables.append(
            pd.DataFrame(
                {
                    "cycle_id": cycle_id,
                    "start": left,
                    "stop": right,
                    "time": times,
                    "cycle_fraction": fraction,
                    "time_from_trigger": times - triggers.times[cycle_id],
                    "n_spikes": n_spikes,
                    "posterior_spread_cm": spread,
                    **{
                        f"position_{axis}_cm": means[:, k]
                        for k, axis in enumerate(axis_names)
                    },
                }
            )
        )
        tracked = _at(midpoint, t, xy)
        decoded = np.full_like(tracked, np.nan)
        flank_left = np.array([start - config.center_window_s, stop])
        flank_right = np.array([start, stop + config.center_window_s])
        if (
            flank_left[0] >= bout_bounds[bout, 0]
            and flank_right[1] <= bout_bounds[bout, 1]
            and flank_left[0] >= block_start
            and flank_right[1] <= block_stop
        ):
            flank_counts = _counts(spikes, flank_left, flank_right)
            if np.all(flank_counts.sum(axis=1) > 0):
                decoded = (
                    decoder.posterior(flank_counts, flank_right - flank_left)
                    @ decoder.coordinates
                ).mean(axis=0)
        for k, axis in enumerate(axis_names):
            table.at[cycle_id, f"tracked_{axis}_cm"] = tracked[k]
            table.at[cycle_id, f"decoded_{axis}_cm"] = decoded[k]
            table.at[cycle_id, f"direction_{axis}"] = advance[k]
        offset = decoded - tracked
        table.at[cycle_id, "center_error_cm"] = np.linalg.norm(offset)
        table.at[cycle_id, "center_ahead_bias_cm"] = offset @ advance
        if len(advance) == 2:
            table.at[cycle_id, "center_lateral_bias_cm"] = offset @ np.array(
                [-advance[1], advance[0]]
            )
        table.at[cycle_id, "tracked_displacement_cm"] = np.linalg.norm(
            _at(stop, t, xy) - _at(start, t, xy),
        )
        score_fraction = (times - score_start) / score_duration
        early, late = (
            occupied & (score_fraction <= 1 / 3),
            occupied & (score_fraction >= 2 / 3),
        )
        for name, center in (("tracked", tracked), ("decoded", decoded)):
            for metric, value in _reference_offsets(
                means, center, advance, early, late
            ).items():
                table.at[cycle_id, f"{name}_{metric}"] = value
        if early.any() and late.any():
            displacement = means[late].mean(axis=0) - means[early].mean(axis=0)
            table.at[cycle_id, "displacement_cm"] = np.linalg.norm(displacement)
            table.at[cycle_id, "ahead_change_cm"] = displacement @ advance
            if len(advance) == 2:
                table.at[cycle_id, "lateral_change_cm"] = displacement @ np.array(
                    [-advance[1], advance[0]]
                )
        if np.count_nonzero(cycle_counts) < config.min_active_units:
            status = "too_few_units"
        elif occupied.sum() < config.min_valid_bins or coverage < config.min_coverage:
            status = "too_little_coverage"
        elif not np.isfinite(score):
            status = "undefined_score"
        else:
            status = "scored"
            table.at[cycle_id, "scorable"] = True
            table.at[cycle_id, "sequence_r2"] = float(score)
            table.at[cycle_id, "sweep_speed_cm_s"] = np.linalg.norm(velocity)
            if len(axis_names) == 1:
                table.at[cycle_id, "sequence_r"] = float(
                    np.sign(velocity @ advance) * np.sqrt(score)
                )
            elif np.linalg.norm(velocity) > 0:
                table.at[cycle_id, "sweep_angle_rad"] = np.arctan2(
                    velocity @ np.array([-advance[1], advance[0]]),
                    velocity @ advance,
                )
            for k, axis in enumerate(axis_names):
                table.at[cycle_id, f"velocity_{axis}_cm_s"] = velocity[k]
            if config.n_shuffles and (test is None or cycle_id in test):
                table.at[cycle_id, "order_p_value"] = _order_p(
                    decoder,
                    spikes,
                    score_start,
                    score_stop,
                    left,
                    right,
                    float(score),
                    config,
                    cycle_id,
                )
        table.at[cycle_id, "status"] = status
    frames = (
        pd.concat(frame_tables, ignore_index=True)
        if frame_tables
        else pd.DataFrame(columns=pd.Index(frame_columns))
    )
    return ThetaSequenceResult(
        table.reset_index(drop=True),
        frames,
        axes,
        posteriors,
        source,
        reference,
        config,
        triggers,
        fitted.spike_fs,
    )
