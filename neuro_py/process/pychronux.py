import warnings
from typing import Any, Iterator, List, NamedTuple, Optional, Sequence, Tuple, Union

import nelpy as nel
import numpy as np
import pandas as pd
from numba import njit
from numpy.typing import ArrayLike, NDArray
from scipy.signal.windows import dpss


_TimeSupport = (
    Sequence[float]
    | Sequence[Sequence[float]]
    | NDArray[np.number[Any]]
    | nel.EpochArray
)
_PointInput = NDArray[Any] | Sequence[NDArray[Any]] | nel.SpikeTrainArray
_NativeSignal = nel.RegularlySampledAnalogSignalArray
_ContinuousInput = NDArray[Any] | _NativeSignal
_TaperSpec = NDArray[Any] | tuple[float, int]


def getfgrid(
    Fs: float, nfft: int, fpass: List[float]
) -> Tuple[NDArray[Any], NDArray[Any]]:
    """
    Get frequency grid for evaluation.

    Parameters
    ----------
    Fs : float
        Sampling frequency.
    nfft : int
        Number of points for FFT.
    fpass : List[float]
        Frequency range to evaluate (as [fmin, fmax]).

    Returns
    -------
    f : np.ndarray
        Frequency vector within the specified range.
    findx : np.ndarray
        Boolean array indicating the indices of the frequency vector that fall within the specified range.

    Notes
    -----
    The frequency vector is computed based on the sampling frequency and the number of FFT points.
    Only frequencies within the range defined by `fpass` are returned.

    Examples
    --------
    >>> from neuro_py.process import pychronux as px
    >>> frequencies, mask = px.getfgrid(128, 128, [6, 10])
    >>> frequencies.tolist()
    [6.0, 7.0, 8.0, 9.0, 10.0]
    """
    if Fs <= 0 or nfft < 1:
        raise ValueError("Fs and nfft must be positive")
    f = np.arange(nfft) * (Fs / nfft)
    findx = (f >= fpass[0]) & (f <= fpass[-1])
    f = f[findx]
    return f, findx


def dpsschk(tapers: _TaperSpec, N: int, Fs: float) -> NDArray[Any]:
    """
    Check and generate DPSS tapers.

    Parameters
    ----------
    tapers : np.ndarray or tuple of (float, int)
        Unscaled DPSS matrix in samples-by-tapers or tapers-by-samples order,
        or a pair giving the time-bandwidth product NW and taper count K.
    N : int
        Number of observed samples.
    Fs : float
        Sampling frequency.

    Returns
    -------
    tapers : np.ndarray
        Scaled tapers with shape (N, K).

    Notes
    -----
    For an (NW, K) pair, generate symmetric DPSS (Discrete Prolate Spheroidal
    Sequences) as in Chronux. All tapers are scaled by ``sqrt(Fs)``.

    Examples
    --------
    >>> from neuro_py.process import pychronux as px
    >>> tapers = px.dpsschk((3, 5), N=128, Fs=128)
    >>> tapers.shape  # samples by tapers
    (128, 5)
    """
    # Keep accepting a one-dimensional (NW, K) array as a parameter pair.
    if isinstance(tapers, np.ndarray) and tapers.ndim != 1:
        bank = _orient_tapers(tapers, N)
    else:
        bank = dpss(N, NW=tapers[0], Kmax=tapers[1], sym=True).T
    return bank * np.sqrt(Fs)


def get_tapers(
    N: int,
    bandwidth: float,
    *,
    fs: float = 1.0,
    min_lambda: float = 0.95,
    n_tapers: Optional[int] = None,
) -> Tuple[NDArray[Any], NDArray[Any]]:
    """
    Compute tapers and associated energy concentrations for the Thomson
    multitaper method.

    Parameters
    ----------
    N : int
        Length of taper.
    bandwidth : float
        Half-bandwidth of the taper, in Hz (NW = bandwidth * N / fs).
    fs : float, optional
        Sampling rate, in Hz. Default is 1 Hz.
    min_lambda : float, optional
        Minimum energy concentration that each taper must satisfy. Default is 0.95.
    n_tapers : Optional[int], optional
        Number of tapers to compute. Default is to use all tapers that satisfy 'min_lambda'.

    Returns
    -------
    tapers : np.ndarray
        Array of tapers with shape (n_tapers, N).
    lambdas : np.ndarray
        Energy concentrations for each taper with shape (n_tapers,).

    Raises
    ------
    ValueError
        If not enough tapers are available or if none of the tapers satisfy the
        minimum energy concentration criteria.

    Examples
    --------
    >>> from neuro_py.process import pychronux as px
    >>> tapers, concentration = px.get_tapers(128, bandwidth=3, fs=128, n_tapers=3)
    >>> tapers.shape  # tapers by samples
    (3, 128)
    >>> bool((concentration > 0.95).all())
    True
    """

    NW = bandwidth * N / fs
    K = int(np.ceil(2 * NW)) - 1
    if n_tapers is not None:
        K = min(K, n_tapers)
    if K < 1:
        raise ValueError(
            f"Not enough tapers, with 'NW' of {NW}. Increase the bandwidth or "
            "use more data points"
        )

    tapers, lambdas = dpss(N, NW=NW, Kmax=K, sym=True, norm=2, return_ratios=True)
    mask = lambdas > min_lambda
    if not np.sum(mask) > 0:
        raise ValueError(
            "None of the tapers satisfied the minimum energy concentration"
            f" criteria of {min_lambda}"
        )
    tapers = tapers[mask]
    lambdas = lambdas[mask]

    if n_tapers is not None:
        if n_tapers > tapers.shape[0]:
            raise ValueError(
                f"'n_tapers' of {n_tapers} is greater than the {tapers.shape[0]}"
                f" that satisfied the minimum energy concentration criteria of {min_lambda}"
            )
        tapers = tapers[:n_tapers]
        lambdas = lambdas[:n_tapers]

    return tapers, lambdas


def mtfftpt(
    data: _PointInput,
    tapers: NDArray[Any],
    nfft: int,
    t: NDArray[Any],
    f: NDArray[Any],
    findx: NDArray[Any],
) -> tuple[NDArray[Any], float | NDArray[np.float64], int | NDArray[np.intp]]:
    """
    Multitaper FFT for point process times.

    Parameters
    ----------
    data : np.ndarray, sequence of np.ndarray, or nelpy.SpikeTrainArray
        Spike times in seconds, one array or one row per unit. A native
        input must have one contiguous support interval. The supplied
        ``t`` defines the grid for all units.
    tapers : np.ndarray
        DPSS tapers with shape (n_samples, n_tapers). Use tapers scaled by
        ``sqrt(Fs)`` for Chronux-normalized spectra.
    nfft : int
        FFT length, at least the number of samples in ``t``.
    t : np.ndarray
        Uniform taper time grid in seconds.
    f : np.ndarray
        Frequency bins in Hz returned by ``getfgrid`` for this FFT length.
    findx : np.ndarray of bool
        Matching FFT-bin mask returned by ``getfgrid``.

    Returns
    -------
    J : np.ndarray
        Shape (frequencies, tapers) for one unit, or
        (frequencies, tapers, units) in input order for multiple units.
    Msp : float or np.ndarray
        Mean spikes per time-grid sample for each unit.
    Nsp : int or np.ndarray
        Number of spikes on the transform grid for each unit.

    Notes
    -----
    The function computes the multitaper FFT of spike times using
    the specified tapers and returns the FFT result, mean spikes,
    and total spike count.

    Examples
    --------
    >>> import numpy as np
    >>> from neuro_py.process import pychronux as px
    >>> fs = nfft = 128
    >>> t = np.arange(nfft) / fs
    >>> spikes = np.array([0.09, 0.24, 0.48, 0.71])  # seconds
    >>> tapers = px.dpsschk((2, 3), len(t), fs)
    >>> frequencies, mask = px.getfgrid(fs, nfft, [1, 20])
    >>> transform, mean_spikes, n_spikes = px.mtfftpt(
    ...     spikes, tapers, nfft, t, frequencies, mask
    ... )
    >>> transform.shape, n_spikes  # (frequency bins, tapers), spike count
    ((20, 3), 4)
    """
    if isinstance(data, nel.SpikeTrainArray):
        if data.support.isempty or len(data.support.data) != 1:
            raise ValueError("mtfftpt requires a single contiguous support interval")
    if nfft < len(t):
        raise ValueError("nfft must be at least the number of taper samples")
    group = _spike_group(data)
    taper_fft = _point_taper_fft(tapers, nfft, findx)
    angular_phase = -2j * np.pi * f
    if len(group.ids) == 1:
        return _point_fft(group.trains[0], tapers, t, angular_phase, taper_fft)
    transforms = np.empty((*taper_fft.shape, len(group.ids)), dtype=np.complex128)
    means = np.empty(len(group.ids))
    counts = np.empty(len(group.ids), dtype=np.intp)
    for i, train in enumerate(group.trains):
        transforms[:, :, i], means[i], counts[i] = _point_fft(
            train, tapers, t, angular_phase, taper_fft
        )
    return transforms, means, counts


def _point_taper_fft(
    tapers: NDArray[Any], nfft: int, findx: NDArray[Any]
) -> NDArray[np.complex128]:
    return np.fft.fft(tapers, nfft, axis=0)[findx].astype(np.complex128, copy=False)


def _point_fft(
    data: NDArray[Any],
    tapers: NDArray[Any],
    t: NDArray[Any],
    angular_phase: NDArray[Any],
    taper_fft: NDArray[np.complex128],
    *,
    events_in_window: bool = False,
) -> tuple[NDArray[np.complex128], float, int]:
    """Evaluate the spike-time Fourier sum using a reusable taper FFT."""
    times = data if events_in_window else data[(data >= t[0]) & (data <= t[-1])]
    count = len(times)
    mean_count = count / len(t)
    spectrum = np.zeros_like(taper_fft)
    if not count or not angular_phase.size:
        return spectrum, mean_count, count

    # Each frequency/spike phase is shared across all tapers. Bound the large
    # temporary to 2**18 complex values (4 MiB), even for dense spike trains.
    spike_block = 4096
    for lo in range(0, count, spike_block):
        block = times[lo : lo + spike_block]
        weights = np.column_stack([np.interp(block, t, taper) for taper in tapers.T])
        elapsed = block - t[0]
        frequency_block = (1 << 18) // len(block)
        for i in range(0, len(angular_phase), frequency_block):
            rows = slice(i, i + frequency_block)
            phase = angular_phase[rows, None] * elapsed
            np.exp(phase, out=phase)
            spectrum[rows] += np.einsum("fs,sk->fk", phase, weights, optimize=False)
    spectrum -= taper_fft * mean_count
    return spectrum, mean_count, count


def _orient_tapers(tapers: ArrayLike, n_samples: int) -> NDArray[Any]:
    """Orient supplied tapers as (samples, tapers)."""
    tapers = np.asarray(tapers)
    if tapers.ndim != 2:
        raise ValueError("tapers must be a two-dimensional sample/taper matrix")
    if tapers.shape[0] == n_samples:
        return tapers
    if tapers.shape[1] == n_samples:
        return tapers.T
    raise ValueError("tapers must have one dimension matching the number of samples")


def _spike_times(data: NDArray[Any]) -> NDArray[np.float64]:
    times = np.asarray(data, dtype=np.float64)
    if times.ndim != 1 or not np.all(np.isfinite(times)):
        raise ValueError(
            "Each spike train must be a one-dimensional array of finite times"
        )
    return times


def _point_time_grid(
    trains: Sequence[NDArray[np.float64]],
    Fs: int,
    time_support: list[float] | None,
    tapers_ts: NDArray[Any] | None,
) -> NDArray[np.float64]:
    if not np.isfinite(Fs) or Fs <= 0:
        raise ValueError("Fs must be positive and finite")
    dt = 1 / Fs
    if time_support is not None:
        if (
            len(time_support) != 2
            or not np.all(np.isfinite(time_support))
            or time_support[0] >= time_support[1]
        ):
            raise ValueError("time_support must contain finite times with start < stop")
    if tapers_ts is not None:
        t = np.asarray(tapers_ts, dtype=np.float64)
        if (
            t.ndim != 1
            or t.size < 2
            or not np.all(np.isfinite(t))
            or not np.allclose(np.diff(t), dt, rtol=1e-6, atol=0)
        ):
            raise ValueError("tapers_ts must be a finite time grid spaced by 1 / Fs")
        if time_support is not None and (
            t[0] > time_support[0] + dt * 1e-6 or t[-1] < time_support[1] - dt * 1e-6
        ):
            raise ValueError("tapers_ts must cover time_support")
        return t
    if time_support is not None:
        start, stop = time_support
    else:
        nonempty = [train for train in trains if train.size]
        if not nonempty:
            raise ValueError(
                "time_support or tapers_ts is required for empty spike trains"
            )
        start = min(train.min() for train in nonempty)
        stop = max(train.max() for train in nonempty)
    # Match Chronux's start-dt:dt:stop+dt, including the final sample when it
    # falls on the grid. Count in samples to avoid a floating-point stop test.
    intervals = (stop - start) * Fs + 2
    n_samples = int(np.floor(intervals + 4 * np.spacing(intervals))) + 1
    return start + (np.arange(n_samples) - 1) / Fs


def _fft_size(n_samples: int, nfft: int | None = None, pad: int = 0) -> int:
    if nfft is None:
        return max(n_samples, (1 << (n_samples - 1).bit_length()) + pad)
    if nfft < n_samples:
        raise ValueError("nfft must be at least the number of taper samples")
    return nfft


def _spectrum_grid(
    Fs: float, nfft: int, fpass: list[float]
) -> tuple[NDArray[Any], NDArray[Any]]:
    if len(fpass) != 2 or not np.all(np.isfinite(fpass)):
        raise ValueError("fpass must be a pair of finite frequencies in Hz")
    if fpass[0] > fpass[1]:
        raise ValueError(
            "Invalid frequency range: fpass[0] should be less than fpass[1]."
        )
    if not 0 <= fpass[0] <= fpass[1] <= Fs / 2:
        raise ValueError("fpass must lie between 0 and the Nyquist frequency (Fs / 2)")
    return getfgrid(Fs, nfft, fpass)


def _restrict_spike_times(
    times: NDArray[np.float64],
    support: list[float] | None,
    *,
    include_stop: bool = True,
) -> NDArray[np.float64]:
    if support is None:
        return times
    before_stop = times <= support[1] if include_stop else times < support[1]
    return times[(times >= support[0]) & before_stop]


def _support_array(support: _TimeSupport | None) -> NDArray[np.float64] | None:
    if support is None:
        return None
    message = "time_support must contain finite [start, stop] pairs with start < stop"
    try:
        values = np.asarray(
            support.data if isinstance(support, nel.EpochArray) else support
        )
        if np.iscomplexobj(values):
            raise ValueError(message)
        bounds = np.asarray(values, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise ValueError(message) from exc
    if (
        (bounds.shape != (2,) and (bounds.ndim != 2 or bounds.shape[1] != 2))
        or not bounds.size
        or not np.isfinite(bounds).all()
        or np.any(bounds[..., 0] >= bounds[..., 1])
    ):
        raise ValueError(message)
    return bounds


def _native_support(
    requested: _TimeSupport | None, *observations: nel.EpochArray
) -> NDArray[np.float64] | None:
    """Restrict observed epochs without replacing or bridging their support."""
    bounds = _support_array(requested)
    if not observations:
        return bounds
    common = observations[0].merge()
    for observed in observations[1:]:
        common = common & observed.merge()
    if bounds is not None:
        common = common & nel.EpochArray(_merged_support(bounds))
    if common.isempty:
        raise ValueError("No shared observation time in the requested support")
    shared = _support_array(common)
    assert shared is not None
    if bounds is not None and bounds.ndim == 1 and len(shared) == 1:
        return shared[0]
    return shared


class _SpikeGroup(NamedTuple):
    trains: list[NDArray[np.float64]]
    ids: list[int]


def _spike_group(data: _PointInput) -> _SpikeGroup:
    if isinstance(data, nel.SpikeTrainArray):
        if data.data is None or not len(data.data):
            raise ValueError("Select at least one spike train from the nelpy object")
        return _SpikeGroup(
            [_spike_times(train) for train in data.data], list(data.series_ids)
        )
    if isinstance(data, np.ndarray) and data.ndim not in (1, 2):
        raise ValueError("Provide one array of spike times per unit")
    if len(data) == 0 or np.ndim(data[0]) == 0:
        return _SpikeGroup([_spike_times(np.asarray(data))], [0])
    return _SpikeGroup([_spike_times(train) for train in data], list(range(len(data))))


def _point_inputs(
    support: _TimeSupport | None, *data: _PointInput
) -> tuple[list[_SpikeGroup], NDArray[np.float64] | None]:
    groups = [_spike_group(value) for value in data]
    observed = [
        value.support for value in data if isinstance(value, nel.SpikeTrainArray)
    ]
    bounds = _native_support(support, *observed)
    if observed and bounds is not None and bounds.ndim == 1:
        # A flat span uses the legacy taper grid, but native support remains
        # half-open, including when the other train is a NumPy array.
        span = _single_span(bounds)
        groups = [
            _SpikeGroup(
                [
                    _restrict_spike_times(train, span, include_stop=False)
                    for train in group.trains
                ],
                group.ids,
            )
            for group in groups
        ]
    return groups, bounds


def _single_span(support: NDArray[np.float64] | None) -> list[float] | None:
    return None if support is None else [float(support[0]), float(support[1])]


def _merged_support(support: NDArray[np.float64]) -> NDArray[np.float64]:
    """Sort valid intervals and form their union without bridging gaps."""
    bounds = support.reshape(-1, 2)
    bounds = bounds[np.argsort(bounds[:, 0], kind="stable")]
    ends = np.maximum.accumulate(bounds[:, 1])
    cuts = np.flatnonzero(bounds[1:, 0] > ends[:-1]) + 1
    return np.column_stack(
        (bounds[np.r_[0, cuts], 0], ends[np.r_[cuts - 1, len(ends) - 1]])
    )


def _complete_bins(bounds: NDArray[np.float64], Fs: int) -> NDArray[np.int64]:
    # Subtracting absolute times can leave a nominally complete bin a few
    # ulps short. Account for precision on the original time axis.
    span = (bounds[:, 1] - bounds[:, 0]) * Fs
    tolerance = 4 * np.spacing(np.max(np.abs(bounds), axis=1)) * Fs
    return np.floor(span + tolerance).astype(np.int64)


class _PointWindows(NamedTuple):
    starts: NDArray[np.float64]
    stops: NDArray[np.float64]
    centers: NDArray[np.float64]
    frequencies: NDArray[np.float64]
    t: NDArray[np.float64]
    tapers: NDArray[np.float64]
    phase: NDArray[np.complex128]
    taper_fft: NDArray[np.complex128]
    observed_duration: float


def _point_windows(
    support: NDArray[np.float64],
    Fs: int,
    fpass: list[float],
    movingwin: tuple[float, float],
    NW: float,
    n_tapers: int,
    tapers: NDArray[Any] | None = None,
    nfft: int | None = None,
) -> _PointWindows:
    length, stride = _window_samples(movingwin, Fs)
    bounds = _merged_support(support)
    counts = _complete_bins(bounds, Fs)
    offsets = [np.arange(0, n - length + 1, stride) for n in counts]
    origins = np.repeat(bounds[:, 0], [len(part) for part in offsets])
    limits = np.repeat(bounds[:, 1], [len(part) for part in offsets])
    samples = np.concatenate(offsets)
    starts = origins + samples / Fs
    stops = np.minimum(origins + (samples + length) / Fs, limits)
    centers = origins + (samples + length / 2) / Fs

    t = np.arange(-1, length + 2) / Fs
    nfft = _fft_size(len(t), nfft)
    f, mask = _spectrum_grid(Fs, nfft, fpass)
    if starts.size:
        bank = (
            dpss(len(t), NW, n_tapers).T
            if tapers is None
            else _orient_tapers(tapers, len(t))
        )
        bank = bank * np.sqrt(Fs)
        taper_fft = _point_taper_fft(bank, nfft, mask)
    else:
        bank = np.empty((len(t), 0))
        taper_fft = np.empty((len(f), 0), dtype=np.complex128)
    return _PointWindows(
        starts,
        stops,
        centers,
        f,
        t,
        bank,
        -2j * np.pi * f,
        taper_fft,
        float(np.sum(bounds[:, 1] - bounds[:, 0])),
    )


def _point_window_slices(
    times: NDArray[np.float64], windows: _PointWindows
) -> tuple[NDArray[np.float64], NDArray[np.intp], NDArray[np.intp]]:
    if np.any(times[1:] < times[:-1]):
        times = np.sort(times)
    return (
        times,
        np.searchsorted(times, windows.starts),
        np.searchsorted(times, windows.stops),
    )


def _point_window_fft(
    times: NDArray[np.float64], start: float, windows: _PointWindows
) -> NDArray[np.complex128]:
    j, _, _ = _point_fft(
        times - start, windows.tapers, windows.t, windows.phase, windows.taper_fft
    )
    return j


def _require_windows(count: int) -> None:
    if not count:
        raise ValueError(
            "No complete analysis windows fit in time_support; use a shorter window_duration"
        )


def _warn_low_coverage(count: int, covered: float, observed: float) -> None:
    if covered < 0.5 * observed:
        warnings.warn(
            f"{count} complete analysis windows cover only {covered / observed:.1%} of "
            "time_support. Check bout duration and choose window_duration for the "
            "frequency resolution and observation time you need.",
            UserWarning,
            stacklevel=4,
        )


def _point_window_power(
    trains: Sequence[NDArray[np.float64]], windows: _PointWindows
) -> pd.DataFrame:
    values = np.zeros((len(windows.frequencies), len(trains)))
    for unit, times in enumerate(trains):
        times, left, right = _point_window_slices(times, windows)
        for i in np.flatnonzero(right > left):
            j = _point_window_fft(times[left[i] : right[i]], windows.starts[i], windows)
            values[:, unit] += np.mean(np.abs(j) ** 2, axis=1)
    return pd.DataFrame(values / len(windows.starts), index=windows.frequencies)


class _WindowedSpikes(NamedTuple):
    trains: list[NDArray[np.float64]]
    left: NDArray[np.intp]
    right: NDArray[np.intp]


def _windowed_spikes(
    group: _SpikeGroup, starts: NDArray[np.float64], stops: NDArray[np.float64]
) -> _WindowedSpikes:
    trains = []
    left = np.empty((len(starts), len(group.ids)), dtype=np.intp)
    right = np.empty_like(left)
    for i, train in enumerate(group.trains):
        if np.any(train[1:] < train[:-1]):
            train = np.sort(train)
        trains.append(train)
        left[:, i] = np.searchsorted(train, starts)
        right[:, i] = np.searchsorted(train, stops)
    return _WindowedSpikes(trains, left, right)


def _group_fft(
    trains: Sequence[NDArray[np.float64]],
    tapers: NDArray[Any],
    t: NDArray[np.float64],
    angular_phase: NDArray[np.complex128],
    taper_fft: NDArray[np.complex128],
    *,
    events_in_window: bool = False,
) -> NDArray[np.complex128]:
    result = np.zeros((*taper_fft.shape, len(trains)), dtype=np.complex128)
    for i, events in enumerate(trains):
        if events.size:
            result[:, :, i], _, _ = _point_fft(
                events,
                tapers,
                t,
                angular_phase,
                taper_fft,
                events_in_window=events_in_window,
            )
    return result


def _window_events(
    spikes: _WindowedSpikes, i: int, origin: float
) -> list[NDArray[np.float64]]:
    return [
        train[left:right] - origin
        for train, left, right in zip(spikes.trains, spikes.left[i], spikes.right[i])
    ]


def _point_group_window_fft(
    spikes: _WindowedSpikes, i: int, windows: _PointWindows
) -> NDArray[np.complex128]:
    return _group_fft(
        _window_events(spikes, i, windows.starts[i]),
        windows.tapers,
        windows.t,
        windows.phase,
        windows.taper_fft,
    )


class _CrossPairs(NamedTuple):
    first: NDArray[np.intp]
    second: NDArray[np.intp]
    columns: pd.MultiIndex
    all_pairs: bool


def _cross_pairs(
    first: _SpikeGroup, second: _SpikeGroup, pairs: Sequence[tuple[int, int]] | None
) -> _CrossPairs:
    names = ["unit1", "unit2"]
    if pairs is None:
        a = np.repeat(np.arange(len(first.ids), dtype=np.intp), len(second.ids))
        b = np.tile(np.arange(len(second.ids), dtype=np.intp), len(first.ids))
        columns = pd.MultiIndex.from_product([first.ids, second.ids], names=names)
    else:
        if len(pairs) == 0:
            raise ValueError("pairs must name at least one (unit1, unit2) pair")
        columns = pd.MultiIndex.from_tuples(list(pairs), names=names)
        if not columns.is_unique:
            raise ValueError("pairs must not contain duplicates")
        a = pd.Index(first.ids).get_indexer(columns.get_level_values(0))
        b = pd.Index(second.ids).get_indexer(columns.get_level_values(1))
        if np.any(a < 0) or np.any(b < 0):
            raise ValueError(
                "pairs must contain unit IDs from the corresponding inputs"
            )
    return _CrossPairs(a, b, columns, pairs is None)


def _selected_pair_groups(
    first: _SpikeGroup, second: _SpikeGroup, pairs: _CrossPairs
) -> tuple[_SpikeGroup, _SpikeGroup, _CrossPairs]:
    if pairs.all_pairs:
        return first, second, pairs
    a, a_index = np.unique(pairs.first, return_inverse=True)
    b, b_index = np.unique(pairs.second, return_inverse=True)
    first = _SpikeGroup([first.trains[i] for i in a], [first.ids[i] for i in a])
    second = _SpikeGroup([second.trains[i] for i in b], [second.ids[i] for i in b])
    return first, second, _CrossPairs(a_index, b_index, pairs.columns, False)


def _group_cross_spectra(
    a: NDArray[np.complex128], b: NDArray[np.complex128], pairs: _CrossPairs
) -> NDArray[np.complex128]:
    """Pair columns correspond to the ordered group product or a selected subset."""
    n_freq, n_tapers, _ = a.shape
    if a.shape[2] == b.shape[2] == 1:
        return np.mean(a.conj() * b, axis=1)
    if pairs.all_pairs:
        cross = a.conj().transpose(0, 2, 1) @ b
        return cross.reshape(n_freq, len(pairs.first)) / n_tapers
    cross = np.empty((n_freq, len(pairs.first)), dtype=np.complex128)
    # Bound temporary gathers for a sparse pair request.
    chunk = max(1, (1 << 18) // max(1, n_freq * n_tapers))
    for start in range(0, len(pairs.first), chunk):
        slc = slice(start, start + chunk)
        cross[:, slc] = np.mean(
            a[:, :, pairs.first[slc]].conj() * b[:, :, pairs.second[slc]], axis=1
        )
    return cross


def _point_segment_plan(
    support: NDArray[np.float64],
    Fs: int,
    fpass: list[float],
    window_duration: float,
    NW: float,
    n_tapers: int,
    tapers: NDArray[Any] | None,
    tapers_ts: NDArray[Any] | None,
    nfft: int | None,
) -> _PointWindows:
    if tapers_ts is not None:
        raise ValueError(
            "tapers_ts is not supported for interval arrays; each window uses a local grid"
        )
    windows = _point_windows(
        support,
        Fs,
        fpass,
        (window_duration, window_duration),
        NW,
        n_tapers,
        tapers,
        nfft,
    )
    count = len(windows.starts)
    _require_windows(count)
    covered = float(np.sum(windows.stops - windows.starts))
    _warn_low_coverage(count, covered, windows.observed_duration)
    return windows


def mtspectrumpt(
    data: NDArray[Any] | Sequence[NDArray[Any]] | nel.SpikeTrainArray,
    Fs: int,
    fpass: list[float],
    NW: Union[int, float] = 2.5,
    n_tapers: int = 4,
    time_support: _TimeSupport | None = None,
    tapers: Union[NDArray[Any], None] = None,
    tapers_ts: Union[NDArray[Any], None] = None,
    nfft: Optional[int] = None,
    *,
    window_duration: float = 4.0,
) -> pd.DataFrame:
    """
    Multitaper power spectrum estimation for point process data.

    Parameters
    ----------
    data : np.ndarray, sequence of np.ndarray, or nelpy.SpikeTrainArray
        Spike times in seconds, one array per unit. A native spike train
        supplies its observation support, which explicit support can narrow.
    Fs : int
        Taper interpolation grid rate in Hz. Spike times remain in seconds.
    fpass : list of float
        Frequency range to evaluate.
    NW : Union[int, float], optional
        Time-bandwidth product (default is 2.5).
    n_tapers : int, optional
        Number of tapers (default is 4).
    time_support : array-like or nelpy.EpochArray, optional
        A single ``[start, stop]`` pair retains the full-span estimator. An
        ``(n_intervals, 2)`` array in seconds uses pooled, equal-length windows
        wholly inside the union of the half-open intervals, excluding gaps.
        With raw arrays and no support, use ``tapers_ts`` or the first and last
        spike across units. Native spike trains use their support instead.
    tapers : Union[np.ndarray, None], optional
        Precomputed, unscaled DPSS tapers in samples-by-tapers or
        tapers-by-samples order. Internally scaled by ``sqrt(Fs)``. Default is None.
    tapers_ts : Union[np.ndarray, None], optional
        Optional taper timestamps in seconds, uniformly spaced by ``1 / Fs``.
        Available for a single span only. Windowed tapers must match the
        local grid from ``-1 / Fs`` to window duration plus ``1 / Fs``.
    nfft : Optional[int], optional
        FFT length, at least the length of the taper grid. Defaults to the
        next power of two.
    window_duration : float, optional
        Window duration in seconds (default 4), rounded to a grid sample.
        Used only with interval arrays. Short bouts and leftover partial
        windows are omitted; complete windows without spikes are retained.
        Warns if complete windows cover less than half of the supplied support.

    Returns
    -------
    pd.DataFrame
        Power density indexed by frequency in Hz, with one column per unit.
        Positive-frequency bins retain the two-sided normalization.

    Examples
    --------
    >>> import numpy as np
    >>> from neuro_py.process import pychronux as px
    >>> spikes = np.arange(0.06, 4, 0.125)  # spike times in seconds
    >>> power = px.mtspectrumpt(
    ...     [spikes, spikes + 0.01], Fs=128, fpass=[1, 20], time_support=[0, 4]
    ... )
    >>> power.shape[1]  # one column per unit
    2
    """

    include_stop = not isinstance(data, nel.SpikeTrainArray)
    if isinstance(data, nel.SpikeTrainArray):
        if data.data is None or not len(data.data):
            return pd.DataFrame()
        support = _native_support(time_support, data.support)
        data = data.data
    else:
        support = _support_array(time_support)
    if len(data) == 0:
        if (
            support is None
            or support.ndim == 1
            or not isinstance(data, np.ndarray)
            or data.ndim != 1
        ):
            return pd.DataFrame()
        trains = [_spike_times(np.asarray(data, dtype=np.float64))]  # one silent unit
    elif isinstance(data, np.ndarray) and data.ndim == 1 and np.ndim(data[0]) == 0:
        trains = [_spike_times(np.asarray(data, dtype=np.float64))]
    else:
        trains = [_spike_times(train) for train in data]
    if support is not None and support.ndim == 2:
        windows = _point_segment_plan(
            support, Fs, fpass, window_duration, NW, n_tapers, tapers, tapers_ts, nfft
        )
        return _point_window_power(trains, windows)
    span = _single_span(support)
    t = _point_time_grid(trains, Fs, span, tapers_ts)
    nfft = _fft_size(len(t), nfft)
    f, findx = _spectrum_grid(Fs, nfft, fpass)
    if tapers is None:
        tapers = dpss(len(t), NW, n_tapers).T
    # Apply the same Chronux scaling to generated and supplied DPSS tapers.
    tapers = _orient_tapers(tapers, len(t)) * np.sqrt(Fs)
    taper_fft = _point_taper_fft(tapers, nfft, findx)
    angular_phase = -2j * np.pi * f

    spec = np.empty((len(f), len(trains)))
    for i, train in enumerate(trains):
        observed = _restrict_spike_times(train, span, include_stop=include_stop)
        J, _, _ = _point_fft(observed, tapers, t, angular_phase, taper_fft)
        spec[:, i] = np.mean(np.abs(J) ** 2, axis=1)

    return pd.DataFrame(spec, index=f)


@njit(cache=True)
def _within_bout_pairs(
    bouts: NDArray[np.intp], bins: NDArray[np.int64], max_offset: int
) -> NDArray[np.int64]:
    """Count distinct spike pairs on the local grid without forming pair arrays."""
    counts = np.zeros(max_offset + 1, dtype=np.int64)
    for i in range(len(bins)):
        for j in range(i + 1, len(bins)):
            if bouts[j] != bouts[i]:
                break
            offset = bins[j] - bins[i]
            if offset > max_offset:
                break
            counts[offset] += 1
    counts[0] *= 2  # two ordered pairs for distinct events in the same bin
    return counts


def _lag_pair_totals(
    lengths: NDArray[np.int64],
    lags: NDArray[np.int64],
    first: NDArray[np.intp],
    weights: NDArray[np.float64],
) -> NDArray[np.float64]:
    """Sum weights[b] * max(lengths[b] - lag, 0) without a bout-by-lag matrix."""
    weighted_lengths = np.r_[np.cumsum((lengths * weights)[::-1])[::-1], 0]
    remaining_weights = np.r_[np.cumsum(weights[::-1])[::-1], 0]
    return weighted_lengths[first] - lags * remaining_weights[first]


def point_lag_spectrum(
    data: NDArray[Any] | Sequence[NDArray[Any]] | nel.SpikeTrainArray,
    Fs: int,
    fpass: list[float],
    *,
    max_lag: float = 1.0,
    time_support: _TimeSupport | None = None,
    nfft: int | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Estimate rhythmic spiking by pooling pairs within observed bouts.

    Parameters
    ----------
    data : np.ndarray, sequence of np.ndarray, or nelpy.SpikeTrainArray
        Spike times in seconds, one array per unit. A native spike train
        supplies its support, which explicit support can narrow.
    Fs : int
        Spike binning rate in Hz, not the original timestamp sampling rate.
        Use substantially more than twice the upper frequency to limit
        attenuation from binning.
    fpass : list of float
        Inclusive frequency range in Hz.
    max_lag : float, optional
        Largest lag in seconds, rounded to a bin (default 1 s). The full
        width at half maximum of the Hann lag window's spectral kernel is
        approximately ``1 / max_lag`` Hz. Both the number of available pairs
        and the rhythmic persistence limit what can be resolved in practice.
    time_support : array-like or nelpy.EpochArray, optional
        Half-open observation interval(s) in seconds. Required for raw
        spike times. Overlapping or touching intervals are merged, and
        only complete time bins within each interval are used.
    nfft : int, optional
        FFT length, at least twice the largest lag in bins plus one. The
        default is the next power of two. Padding only refines the grid.

    Returns
    -------
    spectrum : pd.DataFrame
        Signed excess spectral density (spikes squared per second, two-sided
        normalization) indexed by frequency in Hz, with one column per unit.
        This is not a nonnegative power spectral density.
    exposure : pd.DataFrame
        Lag in seconds as the index. Columns report the number of bouts
        that can contribute and eligible bin pairs expressed in seconds.
        Check exposure at the lags that determine your resolution.

    Notes
    -----
    For each lag, pool distinct spike pairs and divide by the number of
    eligible same-bout bin pairs. Subtract the expected counts under
    independent uniform spike times conditional on each bout's spike count.
    For a bout with ``m`` bins and ``n`` spikes this expectation at bin offset
    ``k`` is ``n * (n - 1) * max(m - k, 0) / m**2``; this also applies
    at lag zero after excluding spike self-pairs. Transform the symmetric,
    Hann-tapered excess correlation. Bouts can have unrelated phases, but
    the estimator does not remove an event-locked firing rate envelope or
    test phase locking to an LFP. No pair ever crosses a gap. A bout shorter
    than a requested lag contributes only to shorter lags.

    Examples
    --------
    >>> import numpy as np
    >>> from neuro_py.process import pychronux as px
    >>> bouts = np.array([[0., 2.], [30., 32.]])
    >>> spikes = np.r_[np.arange(0.1, 2, 0.125), np.arange(30.1, 32, 0.125)]
    >>> spectrum, exposure = px.point_lag_spectrum(spikes, 128, [4, 12], time_support=bouts)
    >>> float(exposure.loc[1.0, "pair_exposure_s"])
    2.0
    """
    if not np.isfinite(Fs) or Fs <= 0 or not np.isfinite(max_lag) or max_lag <= 0:
        raise ValueError("Fs and max_lag must be positive and finite")
    max_offset = int(np.floor(max_lag * Fs + 0.5))
    if max_offset < 2:
        raise ValueError("max_lag must span at least two bins")
    if isinstance(data, nel.SpikeTrainArray):
        support = _native_support(time_support, data.support)
        data = data.data if data.data is not None else []
    else:
        support = _support_array(time_support)
    if support is None:
        raise ValueError("time_support is required for raw spike times")
    bounds = _merged_support(support)
    lengths = _complete_bins(bounds, Fs)
    keep = lengths > 0
    bounds, lengths = bounds[keep], lengths[keep]
    if not lengths.size or np.max(lengths) <= max_offset:
        raise ValueError("No same-bout bin pairs at max_lag; use a shorter max_lag")

    nfft = _fft_size(2 * max_offset + 1, nfft)
    f, mask = _spectrum_grid(Fs, nfft, fpass)
    starts = bounds[:, 0]
    stops = np.minimum(bounds[:, 1], starts + lengths / Fs)
    precision = 4 * np.spacing(np.max(np.abs(bounds), axis=1)) * Fs
    lags = np.arange(max_offset + 1, dtype=np.int64)
    order = np.argsort(lengths)
    sorted_lengths = lengths[order]
    first = np.searchsorted(sorted_lengths, lags, side="right")
    eligible = _lag_pair_totals(sorted_lengths, lags, first, np.ones(len(lengths)))
    lag_taper = 0.5 * (1 + np.cos(np.pi * lags / max_offset))
    if (
        isinstance(data, np.ndarray)
        and data.ndim == 1
        and (not data.size or np.ndim(data[0]) == 0)
    ):
        trains = [_spike_times(np.asarray(data, dtype=np.float64))]
    else:
        trains = [_spike_times(train) for train in data]

    spectra = np.empty((len(f), len(trains)))
    for unit, times in enumerate(trains):
        if np.any(times[1:] < times[:-1]):
            times = np.sort(times)
        bouts = np.searchsorted(starts, times, side="right") - 1
        in_bout = (bouts >= 0) & (times < stops[bouts])
        bouts, times = bouts[in_bout], times[in_bout]
        local = (times - starts[bouts]) * Fs
        bins = np.minimum(
            np.floor(local + precision[bouts]).astype(np.int64), lengths[bouts] - 1
        )
        pairs = _within_bout_pairs(bouts, bins, max_offset)
        spikes_per_bout = np.bincount(bouts, minlength=len(lengths))[order].astype(
            float
        )
        baseline_weights = (
            spikes_per_bout * (spikes_per_bout - 1) / sorted_lengths.astype(float) ** 2
        )
        expected = _lag_pair_totals(sorted_lengths, lags, first, baseline_weights)
        tapered = lag_taper * (pairs - expected) / eligible
        cosine_sum = np.fft.rfft(tapered, n=nfft).real
        spectra[:, unit] = Fs * (2 * cosine_sum[mask[: len(cosine_sum)]] - tapered[0])

    exposure = pd.DataFrame(
        {"pair_exposure_s": eligible / Fs, "n_bouts": len(lengths) - first},
        index=pd.Index(lags / Fs, name="lag_s"),
    )
    return pd.DataFrame(spectra, index=pd.Index(f, name="frequency_hz")), exposure


def _continuous_rate(Fs: float | None, *data: _ContinuousInput) -> float:
    rates: list[float] = []
    for value in data:
        if isinstance(value, _NativeSignal):
            if value.isempty:
                raise ValueError(
                    "Select exactly one nonempty channel from the nelpy signal"
                )
            rates.append(float(value.fs))
    if Fs is None:
        if not rates:
            raise ValueError("Fs is required for NumPy signals")
        Fs = rates[0]
    if not np.isfinite(Fs) or Fs <= 0:
        raise ValueError("Fs must be positive and finite")
    if any(not np.isclose(rate, Fs, rtol=1e-8, atol=0) for rate in rates):
        raise ValueError("Fs must match the sampling rate of each nelpy signal")
    return Fs


def _continuous_band(fpass: list[float] | None) -> list[float]:
    if fpass is None:
        raise ValueError("fpass is required; supply [fmin, fmax] in Hz")
    return fpass


def _continuous_channel(data: _ContinuousInput) -> NDArray[Any]:
    if isinstance(data, _NativeSignal):
        if data.isempty or data.n_signals != 1:
            raise ValueError(
                "Select exactly one nonempty channel from the nelpy signal"
            )
        return np.asarray(data.data[0])
    if data.ndim != 1:
        raise ValueError("data must be a 1D signal")
    return data


class _ContinuousBlocks(NamedTuple):
    data: NDArray[Any]
    other: NDArray[Any] | None
    bounds: NDArray[np.intp]
    other_starts: NDArray[np.intp]
    times: NDArray[np.float64]
    windowed: bool


def _check_sample_clock(
    time: NDArray[np.float64], first: int, stop: int, dt: float, atol: float
) -> None:
    # Inspect fixed chunks so a long memory-mapped channel doesn't require
    # an equally large temporary array just to validate the sampling grid.
    for lo in range(first, stop - 1, 65536):
        hi = min(lo + 65537, stop)
        if not np.allclose(np.diff(time[lo:hi]), dt, rtol=0, atol=atol):
            raise ValueError(
                "nelpy samples must be uniformly spaced within each support interval"
            )


def _native_continuous_blocks(
    data: _ContinuousInput,
    Fs: float,
    support: _TimeSupport | None,
    other: _ContinuousInput | None = None,
) -> _ContinuousBlocks:
    native = [value for value in (data, other) if isinstance(value, _NativeSignal)]
    reference = native[0]
    first = _continuous_channel(data)
    second = None if other is None else _continuous_channel(other)
    time = np.asarray(reference.abscissa_vals, dtype=np.float64).reshape(-1)
    # A mixed NumPy input is defined to be sampled on the native clock.
    if len(native) == 1 and second is not None:
        _check_continuous_pair(first, second)
    dt = 1 / Fs
    atol = 1e-5 * dt
    shared = _native_support(support, *(value.support for value in native))
    assert shared is not None
    bounds = np.searchsorted(time, shared.reshape(-1, 2))
    bounds = bounds[bounds[:, 1] > bounds[:, 0]]
    if not len(bounds):
        raise ValueError("No samples in the shared observation support")
    for left, right in bounds:
        _check_sample_clock(time, int(left), int(right), dt, atol)
    origins = time[bounds[:, 0]]
    other_starts = bounds[:, 0]
    if len(native) == 2:
        other_time = np.asarray(native[1].abscissa_vals, dtype=np.float64).reshape(-1)
        other_starts = np.searchsorted(other_time, origins - atol)
        sizes = bounds[:, 1] - bounds[:, 0]
        for (left, right), other_left, size in zip(bounds, other_starts, sizes):
            end = other_left + size
            if end > len(other_time):
                raise ValueError(
                    "nelpy signals must have aligned sample times on shared support"
                )
            for lo in range(0, int(size), 65536):
                hi = min(lo + 65536, int(size))
                if not np.allclose(
                    time[left + lo : left + hi],
                    other_time[other_left + lo : other_left + hi],
                    rtol=0,
                    atol=atol,
                ):
                    raise ValueError(
                        "nelpy signals must have aligned sample times on shared support"
                    )
    requested = _support_array(support)
    windowed = len(bounds) > 1 or (requested is not None and requested.ndim == 2)
    return _ContinuousBlocks(first, second, bounds, other_starts, origins, windowed)


def mtfftc(
    data: _ContinuousInput, tapers: NDArray[Any], nfft: int, Fs: float | None = None
) -> NDArray[Any]:
    """
    Multi-taper Fourier Transform - Continuous Data (Single Signal)

    Parameters
    ----------
    data : np.ndarray or nelpy.AnalogSignalArray
        1D sample array or a single native channel with contiguous support.
    tapers : np.ndarray
        Precomputed DPSS tapers with shape (samples, tapers).
    nfft : int
        Length of padded data for FFT.
    Fs : float, optional
        Sampling frequency in Hz. Inferred for native input; required for arrays.

    Returns
    -------
    J : np.ndarray
        FFT in the form (nfft, K), where K is the number of tapers.

    Examples
    --------
    >>> import numpy as np
    >>> from neuro_py.process import pychronux as px
    >>> fs = 128
    >>> signal = np.sin(2 * np.pi * 8 * np.arange(fs) / fs)
    >>> tapers = px.dpsschk((2, 3), len(signal), fs)
    >>> transform = px.mtfftc(signal, tapers, nfft=128, Fs=fs)
    >>> transform.shape  # FFT bins by tapers
    (128, 3)
    """
    if isinstance(data, _NativeSignal):
        Fs = _continuous_rate(Fs, data)
        blocks = _native_continuous_blocks(data, Fs, None)
        if len(blocks.bounds) != 1:
            raise ValueError("mtfftc requires a single contiguous support interval")
        ((start, stop),) = blocks.bounds
        data = blocks.data[start:stop]
    if Fs is None:
        raise ValueError("Fs is required for NumPy signals")
    # Ensure data is 1D
    if data.ndim != 1:
        raise ValueError("Input data must be a 1D array.")

    NC = data.shape[0]  # Number of samples in data
    NK, K = tapers.shape  # Number of samples and tapers

    if NK != NC:
        raise ValueError("Length of tapers is incompatible with length of data.")

    # Project data onto tapers
    data_proj = data[:, np.newaxis] * tapers  # Shape: (samples, tapers)

    # Compute FFT for each taper
    J = np.fft.fft(data_proj, n=nfft, axis=0) / Fs  # Shape: (nfft, K)

    return J


def mtspectrumc(
    data: _ContinuousInput,
    Fs: float | None = None,
    fpass: list[float] | None = None,
    tapers: _TaperSpec = (2.5, 4),
    *,
    time_support: _TimeSupport | None = None,
    window_duration: float = 4.0,
) -> pd.Series:
    """
    Compute the multitaper power spectrum for continuous data.

    Parameters
    ----------
    data : np.ndarray or nelpy.AnalogSignalArray
        1D sample array or single native channel (e.g., an LFP).
    Fs : float, optional
        Sampling frequency in Hz. Inferred for native input; required for arrays.
    fpass : list
        Frequency range to evaluate as [min_freq, max_freq].
    tapers : np.ndarray or tuple of (float, int)
        Unscaled DPSS matrix (see ``dpsschk``) or ``(NW, K)``.
    time_support : array-like or nelpy.EpochArray, optional
        Half-open bounds in seconds, relative to the first sample for arrays
        and on the recording clock for native input. Explicit bounds can
        narrow native support. Disjoint support pools only complete windows.
    window_duration : float, optional
        Complete, non-overlapping window duration for interval arrays (default 4 s).

    Returns
    -------
    S : pd.Series
        Power density with frequency in Hz as the index. The density has
        units of input amplitude squared per Hz. Positive-frequency bins
        retain the two-sided normalization.

    Notes
    -----
    This function utilizes the multitaper method for spectral estimation
    and returns the power spectrum as a pandas Series.

    Examples
    --------
    >>> import numpy as np
    >>> from neuro_py.process import pychronux as px
    >>> fs = 128
    >>> t = np.arange(4 * fs) / fs
    >>> signal = np.sin(2 * np.pi * 8 * t)
    >>> power = px.mtspectrumc(signal, fs, [1, 20], tapers=(3, 5))
    >>> abs(float(power.idxmax()) - 8) < 1  # peak frequency in Hz
    True
    """
    Fs = _continuous_rate(Fs, data)
    fpass = _continuous_band(fpass)
    if isinstance(data, _NativeSignal):
        blocks = _native_continuous_blocks(data, Fs, time_support)
        if blocks.windowed:
            windows = _native_continuous_windows(
                blocks, Fs, fpass, (window_duration, window_duration)
            )
            f, values = _pool_continuous_windows(blocks.data, None, Fs, tapers, windows)
            return pd.Series(values, index=f)
        ((start, stop),) = blocks.bounds
        data = blocks.data[start:stop]
        time_support = None
    support = _support_array(time_support)
    if support is not None and support.ndim == 2:
        f, values = _continuous_window_spectrum(
            data, Fs, fpass, tapers, support, window_duration
        )
        return pd.Series(values, index=f)
    if support is not None:
        ((start, stop),) = _continuous_support_samples(support, len(data), Fs)
        data = data[start:stop]
    N = len(data)
    if N == 0:
        raise ValueError("data must contain at least one sample")
    nfft = _fft_size(N)
    # get the frequency grid
    f, findx = _spectrum_grid(Fs, nfft, fpass)
    # get the fft of the tapers
    tapers = dpsschk(tapers, N, Fs)
    # get the fft of the data
    J = mtfftc(data, tapers, nfft, Fs)
    # restrict fft of tapers to required frequencies
    J = J[findx, :]
    # get the power spectrum
    S = np.real(np.mean(np.conj(J) * J, 1))
    # return the power spectrum
    return pd.Series(index=f, data=S)


def point_spectra(
    times: _PointInput,
    Fs: int = 1250,
    freq_range: List[float] = [1, 20],
    tapers0: List[int] = [3, 5],
    pad: int = 0,
    nfft: Optional[int] = None,
    *,
    time_support: _TimeSupport | None = None,
    window_duration: float = 4.0,
) -> Tuple[NDArray[Any], NDArray[Any]]:
    """
    Compute multitaper power spectrum for point processes.

    Parameters
    ----------
    times : np.ndarray, sequence of np.ndarray, or nelpy.SpikeTrainArray
        Spike times in seconds, one array per unit.
    Fs : int, optional
        Taper interpolation grid rate in Hz (default is 1250 Hz).
    freq_range : List[float], optional
        Frequency range to evaluate (default is [1, 20] Hz).
    tapers0 : List[int], optional
        Time-bandwidth product and number of tapers (default is [3, 5]).
        The time-bandwidth product is used to compute the tapers.
    pad : int, optional
        Extra FFT bins beyond the default power-of-two length (default is 0).
        Ignored when ``nfft`` is specified.
    nfft : Optional[int], optional
        FFT length, at least the length of the taper grid. Default is None.
    time_support : array-like or nelpy.EpochArray, optional
        Intervals in seconds as in ``mtspectrumpt``. Native input uses its
        recorded support. Raw input defaults to the first and last spike.
    window_duration : float, optional
        Complete, non-overlapping window duration for interval arrays (default 4 s).

    Returns
    -------
    spectra : np.ndarray
        Power density using the same normalization as ``mtspectrumpt``.
        Shape is (frequencies,) for one unit or (frequencies, units)
        in input order for multiple units.
    f : np.ndarray
        Frequency vector.

    Notes
    -----
    Alternative function to `mtspectrumpt` for computing the power spectrum

    Examples
    --------
    >>> import numpy as np
    >>> from neuro_py.process import pychronux as px
    >>> spikes = np.arange(0.06, 4, 0.125)  # seconds
    >>> power, frequencies = px.point_spectra(
    ...     spikes, Fs=128, freq_range=[1, 20], time_support=[0, 4]
    ... )
    >>> power.ndim, power.shape == frequencies.shape
    (1, True)
    """

    (group,), support = _point_inputs(time_support, times)
    t = None
    if support is not None and support.ndim == 2:
        length, _ = _window_samples((window_duration, window_duration), Fs)
        nfft = _fft_size(length + 3, nfft, pad)
    else:
        t = _point_time_grid(group.trains, Fs, _single_span(support), None)
        nfft = _fft_size(len(t), nfft, pad)
    NW, n_tapers = tapers0
    spectrum = mtspectrumpt(
        group.trains,
        Fs,
        freq_range,
        NW,
        n_tapers,
        time_support=support,
        tapers_ts=t,
        nfft=nfft,
        window_duration=window_duration,
    )
    values = spectrum.to_numpy()
    return (values[:, 0] if len(group.ids) == 1 else values), spectrum.index.to_numpy()


def _pooled_point_pair(
    first: _SpikeGroup,
    second: _SpikeGroup,
    pairs: _CrossPairs,
    support: NDArray[np.float64] | None,
    Fs: int,
    fpass: list[float],
    NW: float,
    n_tapers: int,
    tapers: NDArray[Any] | None,
    tapers_ts: NDArray[Any] | None,
    nfft: int | None,
    window_duration: float,
) -> tuple[
    NDArray[np.float64],
    NDArray[np.complex128],
    NDArray[np.float64],
    NDArray[np.float64],
]:
    """Average the cross- and auto-spectra before normalizing coherence."""
    observed = first.trains + second.trains
    first, second, pairs = _selected_pair_groups(first, second, pairs)
    if support is not None and support.ndim == 2:
        windows = _point_segment_plan(
            support, Fs, fpass, window_duration, NW, n_tapers, tapers, tapers_ts, nfft
        )
        a = _windowed_spikes(first, windows.starts, windows.stops)
        b = _windowed_spikes(second, windows.starts, windows.stops)
        n_freq = len(windows.frequencies)
        cross = np.zeros((n_freq, len(pairs.first)), dtype=np.complex128)
        xx = np.zeros((n_freq, len(first.ids)))
        yy = np.zeros((n_freq, len(second.ids)))
        for i in range(len(windows.starts)):
            j1 = _point_group_window_fft(a, i, windows)
            j2 = _point_group_window_fft(b, i, windows)
            cross += _group_cross_spectra(j1, j2, pairs)
            xx += np.mean(np.abs(j1) ** 2, axis=1)
            yy += np.mean(np.abs(j2) ** 2, axis=1)
        count = len(windows.starts)
        return (
            windows.frequencies,
            cross / count,
            xx[:, pairs.first] / count,
            yy[:, pairs.second] / count,
        )

    span = _single_span(support)
    t = _point_time_grid(observed, Fs, span, tapers_ts)
    nfft = _fft_size(len(t), nfft)
    f, findx = _spectrum_grid(Fs, nfft, fpass)
    if tapers is None:
        tapers = dpss(len(t), NW, n_tapers).T
    tapers = _orient_tapers(tapers, len(t)) * np.sqrt(Fs)
    taper_fft = _point_taper_fft(tapers, nfft, findx)
    angular_phase = -2j * np.pi * f
    j1 = _group_fft(
        [_restrict_spike_times(train, span) for train in first.trains],
        tapers,
        t,
        angular_phase,
        taper_fft,
    )
    j2 = _group_fft(
        [_restrict_spike_times(train, span) for train in second.trains],
        tapers,
        t,
        angular_phase,
        taper_fft,
    )
    return (
        f,
        _group_cross_spectra(j1, j2, pairs),
        np.mean(np.abs(j1) ** 2, axis=1)[:, pairs.first],
        np.mean(np.abs(j2) ** 2, axis=1)[:, pairs.second],
    )


def mtcsdpt(
    data1: _PointInput,
    data2: _PointInput,
    Fs: int,
    fpass: list[float],
    NW: Union[int, float] = 2.5,
    n_tapers: int = 4,
    time_support: _TimeSupport | None = None,
    tapers: Union[NDArray[Any], None] = None,
    tapers_ts: Union[NDArray[Any], None] = None,
    nfft: Optional[int] = None,
    *,
    return_complex: bool = False,
    window_duration: float = 4.0,
    pairs: Sequence[tuple[int, int]] | None = None,
) -> pd.DataFrame:
    """
    Multitaper cross-spectral density (CSD) for point processes.

    Parameters
    ----------
    data1, data2 : np.ndarray, sequence of np.ndarray, or nelpy.SpikeTrainArray
        Spike times in seconds, one array per unit in each input.
    Fs : int
        Taper interpolation grid rate in Hz.
    fpass : list
        Frequency range to evaluate as [min_freq, max_freq].
    NW : Union[int, float], optional
        Time-bandwidth product, by default 2.5.
    n_tapers : int, optional
        Number of tapers, by default 4.
    time_support : array-like or nelpy.EpochArray, optional
        Observation interval or array of intervals in seconds, as in
        ``mtspectrumpt``. Interval arrays pool complex cross-spectra across
        complete windows. Native inputs use the intersection of their supports,
        optionally narrowed by these intervals.
    tapers : Union[np.ndarray, None], optional
        Precomputed, unscaled DPSS tapers in samples-by-tapers or
        tapers-by-samples order. Internally scaled by ``sqrt(Fs)``. Default is None.
    tapers_ts : Union[np.ndarray, None], optional
        Taper timestamps in seconds, uniformly spaced by ``1 / Fs``.
        Available for a single span only.
    nfft : Optional[int], optional
        FFT length, at least the length of the taper grid. Default is None.

    return_complex : bool, optional
        Return the full complex cross-spectrum when True. Default False retains
        the historical real cospectrum for existing callers.
    window_duration : float, optional
        Complete, non-overlapping window duration for interval arrays (default 4 s).
    pairs : sequence of tuple of int, optional
        Evaluate only these (unit1, unit2) IDs, in the supplied order.
        Defaults to all cross-group pairs. Use nelpy's ``series_ids`` for
        native inputs or zero-based indices for raw inputs.

    Returns
    -------
    pd.DataFrame
        Cross-spectral density (or its real component by default), with one
        ``CSD`` column for single-unit inputs or (unit1, unit2) columns for groups.

    Examples
    --------
    >>> import numpy as np
    >>> from neuro_py.process import pychronux as px
    >>> first = np.arange(0.06, 4, 0.125)  # seconds
    >>> second = first + 0.01  # second spike train lags by 10 ms
    >>> cross = px.mtcsdpt(
    ...     first, second, 128, [1, 20], time_support=[0, 4], return_complex=True
    ... )
    >>> np.iscomplexobj(cross["CSD"])
    True
    """
    (first, second), support = _point_inputs(time_support, data1, data2)
    pairing = _cross_pairs(first, second, pairs)
    f, csd, _, _ = _pooled_point_pair(
        first,
        second,
        pairing,
        support,
        Fs,
        fpass,
        NW,
        n_tapers,
        tapers,
        tapers_ts,
        nfft,
        window_duration,
    )
    if not return_complex:
        csd = csd.real
    columns = (
        pd.Index(["CSD"]) if len(first.ids) == len(second.ids) == 1 else pairing.columns
    )
    return pd.DataFrame(csd, index=f, columns=columns)


def mtcoherencept(
    data1: _PointInput,
    data2: _PointInput,
    Fs: int,
    fpass: list[float],
    NW: Union[int, float] = 2.5,
    n_tapers: int = 4,
    time_support: _TimeSupport | None = None,
    tapers: Union[NDArray[Any], None] = None,
    tapers_ts: Union[NDArray[Any], None] = None,
    nfft: Optional[int] = None,
    *,
    window_duration: float = 4.0,
    pairs: Sequence[tuple[int, int]] | None = None,
) -> pd.DataFrame:
    """
    Multitaper coherence for point processes.

    Parameters
    ----------
    data1, data2 : np.ndarray, sequence of np.ndarray, or nelpy.SpikeTrainArray
        Spike times in seconds, one array per unit in each input.
    Fs : int
        Taper interpolation grid rate in Hz.
    fpass : list
        Frequency range to evaluate as [min_freq, max_freq].
    NW : Union[int, float], optional
        Time-bandwidth product, by default 2.5.
    n_tapers : int, optional
        Number of tapers, by default 4.
    time_support : array-like or nelpy.EpochArray, optional
        Observation interval or array of intervals in seconds, as in
        ``mtspectrumpt``. Native inputs use the intersection of their supports,
        optionally narrowed by these intervals.
    tapers : Union[np.ndarray, None], optional
        Precomputed, unscaled DPSS tapers in samples-by-tapers or
        tapers-by-samples order. Default is None.
    tapers_ts : Union[np.ndarray, None], optional
        Taper timestamps in seconds, uniformly spaced by ``1 / Fs``.
        Available for a single span only.
    nfft : Optional[int], optional
        FFT length, at least the length of the taper grid. Default is None.
    window_duration : float, optional
        Complete, non-overlapping window duration for interval arrays (default 4 s).
    pairs : sequence of tuple of int, optional
        Evaluate only these (unit1, unit2) IDs, in the supplied order.
        Defaults to all cross-group pairs. Use nelpy's ``series_ids`` for
        native inputs or zero-based indices for raw inputs.

    Returns
    -------
    pd.DataFrame
        Magnitude-squared coherence, with one ``Coherence`` column for
        single-unit inputs or (unit1, unit2) columns for groups.

    Notes
    -----
    Both auto-spectra and the complex cross-spectrum use a shared time grid,
    support, taper set and FFT size. Supplied tapers may be samples-by-tapers
    or its transpose. Zero-power frequencies have undefined (NaN) coherence.
    With an interval array, average the complex cross-spectrum and both
    auto-spectra across complete windows before computing coherence. A single
    taper in a single window gives coherence of one where both powers are nonzero.

    Examples
    --------
    >>> import numpy as np
    >>> from neuro_py.process import pychronux as px
    >>> first = np.arange(0.06, 4, 0.125)  # 8 Hz spike train, in seconds
    >>> second = first + 0.01
    >>> coherence = px.mtcoherencept(first, second, 128, [1, 20], time_support=[0, 4])
    >>> float(coherence.loc[8.0, "Coherence"]) > 0.9
    True
    """
    (first, second), support = _point_inputs(time_support, data1, data2)
    pairing = _cross_pairs(first, second, pairs)
    f, cross, xx, yy = _pooled_point_pair(
        first,
        second,
        pairing,
        support,
        Fs,
        fpass,
        NW,
        n_tapers,
        tapers,
        tapers_ts,
        nfft,
        window_duration,
    )
    columns = (
        pd.Index(["Coherence"])
        if len(first.ids) == len(second.ids) == 1
        else pairing.columns
    )
    return pd.DataFrame(
        _coherence_from_spectra(cross, xx, yy), index=f, columns=columns
    )


def _cross_and_auto(
    J1: NDArray[Any], J2: NDArray[Any]
) -> tuple[NDArray[np.complex128], NDArray[np.float64], NDArray[np.float64]]:
    return (
        np.mean(J1.conj() * J2, axis=1),
        np.mean(np.abs(J1) ** 2, axis=1),
        np.mean(np.abs(J2) ** 2, axis=1),
    )


def _coherence_from_spectra(
    cross: NDArray[np.complex128],
    power1: NDArray[np.float64],
    power2: NDArray[np.float64],
) -> NDArray[np.float64]:
    with np.errstate(divide="ignore", invalid="ignore"):
        # Suppress roundoff above the Cauchy–Schwarz bound; zero power stays NaN.
        return np.clip(np.abs(cross) ** 2 / (power1 * power2), 0, 1)


def _coherence(J1: NDArray[Any], J2: NDArray[Any]) -> NDArray[np.float64]:
    return _coherence_from_spectra(*_cross_and_auto(J1, J2))


def _check_continuous_pair(data1: NDArray[Any], data2: NDArray[Any]) -> None:
    if data1.ndim != 1 or data1.shape != data2.shape or not data1.size:
        raise ValueError("data1 and data2 must be nonempty 1D arrays of equal length")


def mtcoherencec(
    data1: _ContinuousInput,
    data2: _ContinuousInput,
    Fs: float | None = None,
    fpass: list[float] | None = None,
    tapers: _TaperSpec = (2.5, 4),
    *,
    time_support: _TimeSupport | None = None,
    window_duration: float = 4.0,
) -> pd.Series:
    """
    Estimate magnitude-squared coherence between two continuous signals.

    Parameters
    ----------
    data1, data2 : np.ndarray or nelpy.AnalogSignalArray
        One channel per input. Native pairs are aligned on their common
        sample times and support. A mixed NumPy input must be aligned to
        the full native sample array.
    Fs : float, optional
        Sampling frequency in Hz. Inferred from native input and required
        when both inputs are arrays. Different sample rates are not resampled.
    fpass : list of float
        Inclusive frequency range in Hz, from zero to Nyquist.
    tapers : np.ndarray or tuple of (float, int)
        Unscaled DPSS matrix (see ``dpsschk``) or ``(NW, K)``.
    time_support : array-like or nelpy.EpochArray, optional
        Half-open bounds in seconds from the first sample for arrays, or on
        the recording clock for native input. Bounds can narrow native support.
        Disjoint support pools the cross- and auto-spectra before normalization.
    window_duration : float, optional
        Complete, non-overlapping window duration for interval arrays (default 4 s).

    Returns
    -------
    pd.Series
        Magnitude-squared coherence indexed by frequency in Hz. Frequencies
        with zero power in either signal have NaN coherence.

    Notes
    -----
    This is the square of the magnitude returned by Chronux ``coherencyc``.
    With one taper, coherence is one wherever both spectra have power.

    Examples
    --------
    >>> import numpy as np
    >>> from neuro_py.process import pychronux as px
    >>> fs = 128
    >>> t = np.arange(4 * fs) / fs
    >>> x = np.sin(2 * np.pi * 8 * t)
    >>> y = np.cos(2 * np.pi * 8 * t) + 0.5 * np.sin(2 * np.pi * 15 * t)
    >>> coherence = px.mtcoherencec(x, y, fs, [1, 20], tapers=(3, 5))
    >>> float(coherence.loc[8.0]) > 0.9  # shared oscillation
    True
    """
    Fs = _continuous_rate(Fs, data1, data2)
    fpass = _continuous_band(fpass)
    if isinstance(data1, _NativeSignal) or isinstance(data2, _NativeSignal):
        blocks = _native_continuous_blocks(data1, Fs, time_support, data2)
        assert blocks.other is not None
        if blocks.windowed:
            windows = _native_continuous_windows(
                blocks, Fs, fpass, (window_duration, window_duration)
            )
            f, values = _pool_continuous_windows(
                blocks.data, blocks.other, Fs, tapers, windows
            )
            return pd.Series(values, index=f, name="Coherence")
        ((start, stop),) = blocks.bounds
        other_start = blocks.other_starts[0]
        data1 = blocks.data[start:stop]
        data2 = blocks.other[other_start : other_start + stop - start]
        time_support = None
    data1, data2 = _continuous_channel(data1), _continuous_channel(data2)
    _check_continuous_pair(data1, data2)
    support = _support_array(time_support)
    if support is not None and support.ndim == 2:
        f, values = _continuous_window_spectrum(
            data1, Fs, fpass, tapers, support, window_duration, other=data2
        )
        return pd.Series(values, index=f, name="Coherence")
    if support is not None:
        ((start, stop),) = _continuous_support_samples(support, len(data1), Fs)
        data1, data2 = data1[start:stop], data2[start:stop]
        _check_continuous_pair(data1, data2)
    nfft = _fft_size(len(data1))
    f, findx = _spectrum_grid(Fs, nfft, fpass)
    bank = dpsschk(tapers, len(data1), Fs)
    j1 = mtfftc(data1, bank, nfft, Fs)[findx]
    j2 = mtfftc(data2, bank, nfft, Fs)[findx]
    return pd.Series(_coherence(j1, j2), index=f, name="Coherence")


def mtcoherencecpt(
    lfp: _ContinuousInput,
    spikes: _PointInput,
    Fs: float | None = None,
    fpass: list[float] | None = None,
    tapers: tuple[float, int] = (2.5, 4),
    *,
    time_support: _TimeSupport | None = None,
    window_duration: float = 4.0,
    return_spectra: bool = False,
) -> pd.DataFrame:
    """
    Estimate multitaper magnitude-squared coherence between LFP and spike times.

    Parameters
    ----------
    lfp : np.ndarray or nelpy.AnalogSignalArray
        A uniformly sampled 1D trace or a single native channel.
    spikes : np.ndarray, sequence of np.ndarray, or nelpy.SpikeTrainArray
        Spike times in seconds, one array per unit. Compare every unit with
        the same LFP channel.
        Times must be on the LFP clock. For a NumPy LFP the first sample is
        at zero; rebase spikes or pass a native LFP for an absolute clock.
    Fs : float, optional
        LFP sampling rate in Hz. Inferred for a native LFP, required for
        arrays. This is not the spike acquisition or binning rate.
    fpass : list of float
        Required inclusive frequency band in Hz, from zero to Nyquist.
    tapers : tuple of (float, int), optional
        Time-bandwidth product and number of tapers ``(NW, K)``.
        Default is ``(2.5, 4)``.
    time_support : array-like or nelpy.EpochArray, optional
        Half-open bounds in seconds on the LFP clock. Bounds restrict the
        shared observed support of the two inputs and never bridge gaps.
    window_duration : float, optional
        Complete, non-overlapping window duration in seconds, rounded to
        LFP samples. Default is 4 seconds. Partial windows are excluded,
        but windows with no spikes are retained.
    return_spectra : bool, optional
        Include the complex ``CSD`` and the ``LFP_power`` and ``Spike_power``
        densities alongside coherence and phase. These use two-sided
        scaling even when only the positive frequencies are returned.
        Default is False.

    Returns
    -------
    pd.DataFrame
        Indexed by frequency in Hz. ``Coherence`` is magnitude-squared
        coherence in [0, 1] and ``Phase`` is the angle of
        ``mean(conj(J_lfp) * J_spike)`` in radians. A spike delay relative
        to the LFP gives a negative phase for an unwrapped sinusoid.
        Coherence with zero auto-power and phase of zero CSD are NaN.
        ``attrs["windows_s"]`` gives the half-open windows used and
        ``attrs["n_spikes"]`` the number of spikes in those windows.
        Multiple units use (unit, metric) columns and spike counts
        in ``attrs["unit_ids"]`` order.

    Notes
    -----
    Both signals use the same DPSS bank on the LFP sample grid. Tapers
    are interpolated at the actual spike times without binning them; the
    last taper sample covers the remainder of the final sample interval.
    The mean-rate term is subtracted separately in each spike window.
    Average the cross-spectrum and both auto-spectra across tapers and
    windows before normalizing. This estimates frequency-specific coupling,
    not causality. The nominal smoothing half-bandwidth is NW divided by
    window duration. Prefer enough windows and spikes to stabilize the
    estimate; no analytical significance or finite-spike correction is
    applied. Chronux reports coherence magnitude instead of its square.

    Examples
    --------
    >>> import numpy as np
    >>> from neuro_py.process import pychronux as px
    >>> fs = 128
    >>> x = np.cos(2 * np.pi * 8 * np.arange(8 * fs) / fs)
    >>> spikes = np.arange(0.03, 8, 0.125)
    >>> coh = px.mtcoherencecpt(x, spikes, fs, [1, 20], window_duration=2)
    >>> float(coh.loc[8.0, "Coherence"]) > 0.9
    True
    """
    fs = _continuous_rate(Fs, lfp)
    windows = _spike_lfp_windows(
        lfp,
        spikes,
        fs,
        _continuous_band(fpass),
        (window_duration, window_duration),
        time_support,
    )
    count = len(windows.starts)
    _require_windows(count)
    _warn_low_coverage(count, count * windows.length, windows.observed_samples)
    f = windows.frequencies
    n_units = len(windows.unit_ids)
    lfp_power = np.zeros(len(f))
    spike_power = np.zeros((len(f), n_units))
    cross = np.zeros((len(f), n_units), dtype=np.complex128)
    for xy, xx, yy in _spike_lfp_window_spectra(windows, fs, tapers):
        cross += xy
        lfp_power += xx
        spike_power += yy

    columns = {
        "Coherence": _coherence_from_spectra(cross, lfp_power[:, None], spike_power),
        "Phase": np.where(cross != 0, np.angle(cross), np.nan),
    }
    if return_spectra:
        columns.update(
            CSD=cross / count,
            LFP_power=np.broadcast_to(lfp_power[:, None] / count, cross.shape),
            Spike_power=spike_power / count,
        )
    index = pd.Index(f, name="frequency_hz")
    totals = (windows.spikes.right - windows.spikes.left).sum(axis=0)
    if n_units == 1:
        result = pd.DataFrame(
            {name: col[:, 0] for name, col in columns.items()}, index=index
        )
        result.attrs["n_spikes"] = int(totals[0])
    else:
        result = pd.DataFrame(
            {
                (unit, name): col[:, i]
                for i, unit in enumerate(windows.unit_ids)
                for name, col in columns.items()
            },
            index=index,
        )
        result.columns.names = ["unit", "metric"]
        result.attrs.update(unit_ids=windows.unit_ids, n_spikes=totals.tolist())
    result.attrs["windows_s"] = windows.bounds.tolist()
    return result


def _window_samples(movingwin: tuple[float, float], Fs: float) -> tuple[int, int]:
    """Convert window duration and step seconds to sample counts."""
    if not np.isfinite(Fs) or Fs <= 0:
        raise ValueError("Fs must be positive and finite")
    duration, step = movingwin
    if not np.all(np.isfinite(movingwin)) or duration <= 0 or step <= 0:
        raise ValueError(
            "movingwin must contain positive finite duration and step values"
        )
    length = int(np.floor(duration * Fs + 0.5))
    stride = int(np.floor(step * Fs + 0.5))
    if length < 2 or stride < 1:
        raise ValueError(
            "movingwin must span at least two samples and step by at least one"
        )
    return length, stride


def _gram_frame(
    values: NDArray[np.float64], f: NDArray[Any], centers: NDArray[Any]
) -> pd.DataFrame:
    return pd.DataFrame(
        values,
        index=pd.Index(f, name="frequency_hz"),
        columns=pd.Index(centers, name="time_s"),
    )


def _point_gram_frame(
    values: NDArray[np.float64],
    frequencies: NDArray[np.float64],
    centers: NDArray[np.float64],
    units: pd.Index,
    single: bool,
) -> pd.DataFrame:
    """Format frequency-by-unit/pair-by-time values without copying data."""
    if single:
        return _gram_frame(values[:, 0, :], frequencies, centers)
    arrays = [
        np.repeat(units.get_level_values(i).to_numpy(), len(centers))
        for i in range(units.nlevels)
    ]
    columns = pd.MultiIndex.from_arrays(
        [*arrays, np.tile(centers, len(units))], names=[*units.names, "time_s"]
    )
    return pd.DataFrame(
        values.reshape(len(frequencies), len(units) * len(centers)),
        index=pd.Index(frequencies, name="frequency_hz"),
        columns=columns,
    )


def _continuous_support_samples(
    support: NDArray[np.float64], n_samples: int, Fs: float
) -> NDArray[np.intp]:
    if not np.isfinite(Fs) or Fs <= 0:
        raise ValueError("Fs must be positive and finite")
    bounds = _merged_support(support)
    if bounds[0, 0] < 0 or bounds[-1, 1] > n_samples / Fs:
        raise ValueError(
            "time_support for continuous data must lie within [0, len(data) / Fs]"
        )
    # Indices of the first sample at or after each boundary.
    return np.ceil(np.nextafter(bounds * Fs, -np.inf)).astype(np.intp)


class _ContinuousWindows(NamedTuple):
    starts: NDArray[np.intp]
    length: int
    nfft: int
    frequencies: NDArray[np.float64]
    mask: NDArray[np.bool_]
    observed_samples: int
    other_starts: NDArray[np.intp]
    centers: NDArray[np.float64]


def _continuous_windows(
    data: NDArray[Any],
    Fs: float,
    fpass: list[float],
    movingwin: tuple[float, float],
    support: NDArray[np.float64] | None,
) -> _ContinuousWindows:
    if data.ndim != 1:
        raise ValueError("data must be a 1D signal")
    length, stride = _window_samples(movingwin, Fs)
    nfft = _fft_size(length)
    f, mask = _spectrum_grid(Fs, nfft, fpass)
    if support is None:
        starts = np.arange(0, len(data) - length + 1, stride, dtype=np.intp)
        observed_samples = len(data)
    else:
        bounds = _continuous_support_samples(support, len(data), Fs)
        observed_samples = int(np.sum(bounds[:, 1] - bounds[:, 0]))
        starts = np.concatenate(
            [
                np.arange(start, stop - length + 1, stride, dtype=np.intp)
                for start, stop in bounds
            ]
        )
    centers = (starts + length / 2) / Fs
    return _ContinuousWindows(
        starts, length, nfft, f, mask, observed_samples, starts, centers
    )


def _native_continuous_windows(
    blocks: _ContinuousBlocks,
    Fs: float,
    fpass: list[float],
    movingwin: tuple[float, float],
) -> _ContinuousWindows:
    length, stride = _window_samples(movingwin, Fs)
    nfft = _fft_size(length)
    f, mask = _spectrum_grid(Fs, nfft, fpass)
    observed = blocks.bounds[:, 1] - blocks.bounds[:, 0]
    offsets = [
        np.arange(0, size - length + 1, stride, dtype=np.intp) for size in observed
    ]
    counts = [len(local) for local in offsets]
    local = np.concatenate(offsets)
    starts = np.repeat(blocks.bounds[:, 0], counts) + local
    other_starts = np.repeat(blocks.other_starts, counts) + local
    centers = np.repeat(blocks.times, counts) + (local + length / 2) / Fs
    return _ContinuousWindows(
        starts, length, nfft, f, mask, int(observed.sum()), other_starts, centers
    )


class _SpikeLFPWindows(NamedTuple):
    signal: NDArray[Any]
    spikes: _WindowedSpikes
    unit_ids: list[int]
    starts: NDArray[np.intp]
    bounds: NDArray[np.float64]
    length: int
    nfft: int
    frequencies: NDArray[np.float64]
    mask: NDArray[np.bool_]
    observed_samples: int


def _spike_lfp_windows(
    lfp: _ContinuousInput,
    spikes: _PointInput,
    fs: float,
    fpass: list[float],
    movingwin: tuple[float, float],
    time_support: _TimeSupport | None,
) -> _SpikeLFPWindows:
    signal = _continuous_channel(lfp)
    if not signal.size:
        raise ValueError("lfp must contain at least one sample")
    observed = (
        lfp.support
        if isinstance(lfp, _NativeSignal)
        else nel.EpochArray([[0, len(signal) / fs]])
    )
    bounds = (
        _native_support(time_support, observed, spikes.support)
        if isinstance(spikes, nel.SpikeTrainArray)
        else _native_support(time_support, observed)
    )
    assert bounds is not None
    bounds = bounds.reshape(-1, 2)
    if isinstance(lfp, _NativeSignal):
        blocks = _native_continuous_blocks(lfp, fs, bounds)
        windows = _native_continuous_windows(blocks, fs, fpass, movingwin)
        time = np.asarray(lfp.abscissa_vals, dtype=np.float64).reshape(-1)
        start_times = time[windows.starts]
        end_samples = windows.starts + windows.length
        last_sample_stops = time[end_samples - 1] + 1 / fs
        clock_tolerance = 1e-5 / fs
        # Anchor extrapolated endpoints to the recording grid, even when
        # requested support clips the start of a continuous stretch.
        bout_starts = np.searchsorted(time, lfp.support.data[:, 0])
        bout = np.searchsorted(bout_starts, windows.starts, side="right") - 1
        first_samples = bout_starts[bout]
        grid_stops = time[first_samples] + (end_samples - first_samples) / fs
        stops = np.where(
            np.isclose(grid_stops, last_sample_stops, rtol=0, atol=clock_tolerance),
            grid_stops,
            last_sample_stops,
        )
        # On the same clock, the next recorded sample is the exact boundary.
        has_next = end_samples < len(time)
        next_times = time[end_samples[has_next]]
        stops[has_next] = np.where(
            np.isclose(
                next_times, last_sample_stops[has_next], rtol=0, atol=clock_tolerance
            ),
            next_times,
            stops[has_next],
        )
    else:
        windows = _continuous_windows(signal, fs, fpass, movingwin, bounds)
        start_times = windows.starts / fs
        stops = (windows.starts + windows.length) / fs
    limits = bounds[np.searchsorted(bounds[:, 0], start_times, side="right") - 1, 1]
    fits = stops <= limits + 4 * np.spacing(np.abs(limits))
    start_times, stops = start_times[fits], np.minimum(stops[fits], limits[fits])
    group = _spike_group(spikes)
    return _SpikeLFPWindows(
        signal,
        _windowed_spikes(group, start_times, stops),
        group.ids,
        windows.starts[fits],
        np.column_stack((start_times, stops)),
        windows.length,
        windows.nfft,
        windows.frequencies,
        windows.mask,
        windows.observed_samples,
    )


def _spike_lfp_window_spectra(
    windows: _SpikeLFPWindows,
    fs: float,
    tapers: tuple[float, int],
) -> Iterator[tuple[NDArray[np.complex128], NDArray[np.float64], NDArray[np.float64]]]:
    """Yield taper-averaged cross- and auto-spectra, with no cross-window averaging."""
    if not windows.starts.size:
        return
    t = np.arange(windows.length) / fs
    bank = dpsschk(tapers, windows.length, fs)
    taper_fft = _point_taper_fft(bank, windows.nfft, windows.mask)
    phase = np.asarray(-2j * np.pi * windows.frequencies, dtype=np.complex128)
    for i, (start, (origin, _)) in enumerate(zip(windows.starts, windows.bounds)):
        trace = windows.signal[start : start + windows.length]
        j_lfp = mtfftc(trace, bank, windows.nfft, fs)[windows.mask]
        j_spike = _group_fft(
            _window_events(windows.spikes, i, origin),
            bank,
            t,
            phase,
            taper_fft,
            # Membership is already decided on the original clock. Subtracting
            # the origin can round a valid spike onto the local stop time.
            events_in_window=True,
        )
        cross = np.mean(j_lfp.conj()[:, :, None] * j_spike, axis=1)
        cross[:, windows.spikes.left[i] == windows.spikes.right[i]] = 0
        yield (
            cross,
            np.mean(np.abs(j_lfp) ** 2, axis=1),
            np.mean(np.abs(j_spike) ** 2, axis=1),
        )


def _continuous_window_ffts(
    data: NDArray[Any],
    other: NDArray[Any] | None,
    Fs: float,
    tapers: _TaperSpec,
    windows: _ContinuousWindows,
) -> Iterator[tuple[NDArray[np.complex128], NDArray[np.complex128] | None]]:
    if not windows.starts.size:
        return
    bank = dpsschk(tapers, windows.length, Fs)
    for start, other_start in zip(windows.starts, windows.other_starts):
        window = slice(start, start + windows.length)
        j1 = mtfftc(data[window], bank, windows.nfft, Fs)[windows.mask]
        j2 = (
            None
            if other is None
            else mtfftc(
                other[other_start : other_start + windows.length],
                bank,
                windows.nfft,
                Fs,
            )[windows.mask]
        )
        yield j1, j2


def _continuous_window_spectrum(
    data: NDArray[Any],
    Fs: float,
    fpass: list[float],
    tapers: _TaperSpec,
    support: NDArray[np.float64],
    window_duration: float,
    other: NDArray[Any] | None = None,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    windows = _continuous_windows(
        data, Fs, fpass, (window_duration, window_duration), support
    )
    return _pool_continuous_windows(data, other, Fs, tapers, windows)


def _pool_continuous_windows(
    data: NDArray[Any],
    other: NDArray[Any] | None,
    Fs: float,
    tapers: _TaperSpec,
    windows: _ContinuousWindows,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    _require_windows(len(windows.starts))
    _warn_low_coverage(
        len(windows.starts),
        len(windows.starts) * windows.length,
        windows.observed_samples,
    )
    f = windows.frequencies
    power1 = np.zeros(len(f))
    power2 = np.zeros_like(power1)
    cross = np.zeros(len(f), dtype=np.complex128)
    for j1, j2 in _continuous_window_ffts(data, other, Fs, tapers, windows):
        if j2 is None:
            power1 += np.mean(np.abs(j1) ** 2, axis=1)
        else:
            xy, xx, yy = _cross_and_auto(j1, j2)
            cross += xy
            power1 += xx
            power2 += yy
    if other is None:
        return f, power1 / len(windows.starts)
    return f, _coherence_from_spectra(cross, power1, power2)


def _continuous_gram(
    data: _ContinuousInput,
    Fs: float,
    fpass: list[float],
    tapers: _TaperSpec,
    movingwin: tuple[float, float],
    other: _ContinuousInput | None = None,
    support: _TimeSupport | None = None,
) -> pd.DataFrame:
    if isinstance(data, _NativeSignal) or isinstance(other, _NativeSignal):
        blocks = _native_continuous_blocks(data, Fs, support, other)
        windows = _native_continuous_windows(blocks, Fs, fpass, movingwin)
        first, second = blocks.data, blocks.other
    else:
        first, second = _continuous_channel(data), other
        if second is not None:
            _check_continuous_pair(first, second)
        windows = _continuous_windows(
            first, Fs, fpass, movingwin, _support_array(support)
        )
    values = np.empty((len(windows.frequencies), len(windows.starts)), dtype=float)
    for i, (j1, j2) in enumerate(
        _continuous_window_ffts(first, second, Fs, tapers, windows)
    ):
        values[:, i] = (
            np.mean(np.abs(j1) ** 2, axis=1) if j2 is None else _coherence(j1, j2)
        )
    return _gram_frame(values, windows.frequencies, windows.centers)


def mtspecgramc(
    data: _ContinuousInput,
    Fs: float | None = None,
    fpass: list[float] | None = None,
    tapers: _TaperSpec = (2.5, 4),
    *,
    movingwin: tuple[float, float],
    time_support: _TimeSupport | None = None,
) -> pd.DataFrame:
    """
    Estimate a continuous-signal multitaper spectrogram.

    Parameters
    ----------
    data : np.ndarray or nelpy.AnalogSignalArray
        1D uniformly sampled signal or a single native channel.
    Fs : float, optional
        Sampling frequency in Hz. Inferred for native input; required for arrays.
    fpass : list of float
        Inclusive frequency range in Hz, from zero to Nyquist.
    tapers : np.ndarray or tuple of (float, int)
        Unscaled DPSS matrix (see ``dpsschk``) or ``(NW, K)``.
    movingwin : tuple of float
        Window duration and step in seconds, rounded to whole samples.
    time_support : array-like or nelpy.EpochArray, optional
        Half-open bounds in seconds from the first sample for arrays, or on
        the recording clock for native input. Only complete windows inside
        the observed support and requested intervals are returned.

    Returns
    -------
    pd.DataFrame
        Power density as in ``mtspectrumc``. Rows are frequencies in Hz and
        columns are centers of complete windows in seconds. Native input
        retains the recording clock; array input starts at zero.

    Examples
    --------
    >>> import numpy as np
    >>> from neuro_py.process import pychronux as px
    >>> fs = 128
    >>> t = np.arange(4 * fs) / fs
    >>> signal = np.sin(2 * np.pi * (6 * t + 0.5 * t**2))  # chirp from 6 to 10 Hz
    >>> gram = px.mtspecgramc(signal, fs, [1, 20], (2, 3), movingwin=(2, 1))
    >>> gram.columns.tolist()  # window centers in seconds
    [1.0, 2.0, 3.0]
    """
    return _continuous_gram(
        data,
        _continuous_rate(Fs, data),
        _continuous_band(fpass),
        tapers,
        movingwin,
        support=time_support,
    )


def mtcohgramc(
    data1: _ContinuousInput,
    data2: _ContinuousInput,
    Fs: float | None = None,
    fpass: list[float] | None = None,
    tapers: _TaperSpec = (2.5, 4),
    *,
    movingwin: tuple[float, float],
    time_support: _TimeSupport | None = None,
) -> pd.DataFrame:
    """
    Estimate a continuous-signal multitaper coherogram.

    Parameters
    ----------
    data1, data2 : np.ndarray or nelpy.AnalogSignalArray
        One channel per input. Native pairs are aligned on shared support.
        A mixed NumPy input must follow the full native sample grid.
    Fs : float, optional
        Sampling frequency in Hz. Inferred from native input and required
        when both inputs are arrays. Different rates are not resampled.
    fpass : list of float
        Inclusive frequency range in Hz, from zero to Nyquist.
    tapers : np.ndarray or tuple of (float, int)
        Unscaled DPSS matrix (see ``dpsschk``) or ``(NW, K)``.
    movingwin : tuple of float
        Window duration and step in seconds, rounded to whole samples.
    time_support : array-like or nelpy.EpochArray, optional
        Half-open bounds in seconds from the first sample for arrays, or on
        the recording clock for native input. Only complete windows inside
        the observed support and requested intervals are returned.

    Returns
    -------
    pd.DataFrame
        Magnitude-squared coherence. Rows are frequencies in Hz and columns
        are centers of complete windows in seconds. Native input retains the
        recording clock; array input starts at zero. Frequencies with zero
        power in either signal are NaN.

    Examples
    --------
    >>> import numpy as np
    >>> from neuro_py.process import pychronux as px
    >>> fs = 128
    >>> t = np.arange(4 * fs) / fs
    >>> x = np.sin(2 * np.pi * 8 * t)
    >>> y = np.cos(2 * np.pi * 8 * t) + 0.5 * np.sin(2 * np.pi * 15 * t)
    >>> gram = px.mtcohgramc(x, y, fs, [1, 20], (2, 3), movingwin=(2, 1))
    >>> bool((gram.loc[8.0] > 0.9).all())  # high coherence at 8 Hz in each window
    True
    """
    return _continuous_gram(
        data1,
        _continuous_rate(Fs, data1, data2),
        _continuous_band(fpass),
        tapers,
        movingwin,
        other=data2,
        support=time_support,
    )


def mtcohgramcpt(
    lfp: _ContinuousInput,
    spikes: _PointInput,
    Fs: float | None = None,
    fpass: list[float] | None = None,
    tapers: tuple[float, int] = (2.5, 4),
    *,
    movingwin: tuple[float, float],
    time_support: _TimeSupport | None = None,
) -> pd.DataFrame:
    """
    Estimate a spike–LFP multitaper coherogram from exact spike timestamps.

    Parameters
    ----------
    lfp : np.ndarray or nelpy.AnalogSignalArray
        Uniformly sampled 1D trace or one native channel.
    spikes : np.ndarray, sequence of np.ndarray, or nelpy.SpikeTrainArray
        Spike timestamps in seconds, one array per unit. Times must be
        on the LFP clock, which starts at zero for NumPy LFP input.
    Fs : float, optional
        LFP sampling frequency in Hz; inferred from a native LFP and
        required otherwise. Spike times are not binned at this rate.
    fpass : list of float
        Inclusive frequency range in Hz, from zero to Nyquist.
    tapers : tuple of (float, int), optional
        DPSS time-bandwidth product and number of tapers, ``(NW, K)``.
        At least two tapers are required. Default is ``(2.5, 4)``.
    movingwin : tuple of float
        Window duration and step in seconds, rounded to whole LFP samples.
    time_support : array-like or nelpy.EpochArray, optional
        Half-open bounds in seconds on the LFP clock. Retain only complete
        windows in the requested and shared observed support; never join
        disjoint intervals.

    Returns
    -------
    pd.DataFrame
        Magnitude-squared coherence, with frequencies in Hz as rows and
        window centers in seconds as columns. Native LFP retains its
        recording clock. Bins with zero power in either signal are NaN.
        Multiple units use (unit, time_s) columns, with native IDs or
        zero-based indices for raw inputs.
        If the shared support has samples but fits no complete windows,
        the result has no columns. The ``attrs["windows_s"]`` and
        ``attrs["n_spikes"]`` lists give the half-open bounds and spike
        counts for each window, including silent windows. For groups,
        counts are window-by-unit in ``attrs["unit_ids"]`` order.

    Notes
    -----
    Like Chronux ``cohgramcpt``, this estimates coupling separately in
    each window. Unlike Chronux, the returned coherency is squared in
    magnitude. Use `mtcoherencecpt` for a single pooled estimate;
    averaging the columns here is not equivalent to pooling spectra.
    Overlapping columns are dependent. The window duration determines
    temporal smearing and the nominal half-bandwidth (NW / duration);
    a shorter step only adds evaluation times. Low spike counts can
    make estimates unstable. No significance threshold or finite-spike
    correction is applied.

    Examples
    --------
    >>> import numpy as np
    >>> from neuro_py.process import pychronux as px
    >>> fs = 128
    >>> lfp = np.cos(2 * np.pi * 8 * np.arange(6 * fs) / fs)
    >>> spikes = np.arange(0.025, 6, 0.125)
    >>> gram = px.mtcohgramcpt(lfp, spikes, fs, [4, 15], movingwin=(2, 1))
    >>> gram.columns.tolist()
    [1.0, 2.0, 3.0, 4.0, 5.0]
    >>> bool((gram.loc[8.0] > 0.9).all())
    True
    """
    if tapers[1] < 2:
        raise ValueError("at least two tapers are required for a spike–LFP coherogram")
    fs = _continuous_rate(Fs, lfp)
    windows = _spike_lfp_windows(
        lfp,
        spikes,
        fs,
        _continuous_band(fpass),
        movingwin,
        time_support,
    )
    n_units = len(windows.unit_ids)
    values = np.empty((len(windows.frequencies), n_units, len(windows.starts)))
    for i, (xy, xx, yy) in enumerate(_spike_lfp_window_spectra(windows, fs, tapers)):
        values[:, :, i] = _coherence_from_spectra(xy, xx[:, None], yy)
    result = _point_gram_frame(
        values,
        windows.frequencies,
        windows.bounds.mean(axis=1),
        pd.Index(windows.unit_ids, name="unit"),
        n_units == 1,
    )
    counts = windows.spikes.right - windows.spikes.left
    result.attrs.update(
        windows_s=windows.bounds.tolist(),
        n_spikes=(counts[:, 0] if n_units == 1 else counts).tolist(),
    )
    if n_units > 1:
        result.attrs["unit_ids"] = windows.unit_ids
    return result


def mtcohgrampt(
    data1: _PointInput,
    data2: _PointInput,
    Fs: int,
    fpass: list[float],
    *,
    movingwin: tuple[float, float],
    NW: float = 2.5,
    n_tapers: int = 4,
    time_support: _TimeSupport | None = None,
    pairs: Sequence[tuple[int, int]] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Estimate a multitaper spike–spike coherogram and cross-spectral phase.

    Parameters
    ----------
    data1, data2 : np.ndarray, sequence of np.ndarray, or nelpy.SpikeTrainArray
        Spike times in seconds, one array per unit. All units must use
        the same clock.
    Fs : int
        Taper interpolation grid rate in Hz, not the spike acquisition
        rate. Spike timestamps are not binned.
    fpass : list of float
        Inclusive frequency range in Hz, from zero to Nyquist.
    movingwin : tuple of float
        Window duration and step in seconds, rounded to grid samples.
    NW : float, optional
        DPSS time-bandwidth product. Default is 2.5.
    n_tapers : int, optional
        Number of DPSS tapers. Default is 4; at least two are required.
    time_support : array-like or nelpy.EpochArray, optional
        Observation bounds in seconds. Only complete half-open windows
        within shared native support and the requested bounds are used.
        Gaps are never bridged. With two raw trains and no bounds, use
        the span from the earliest to the latest spike across both.
        Supply bounds for raw trains with missing observation time or
        silent intervals, or if either raw group has no spikes.
    pairs : sequence of tuple of int, optional
        Evaluate only these (unit1, unit2) IDs, in the supplied order.
        Use nelpy's ``series_ids`` for native inputs or zero-based indices
        for raw inputs. Defaults to every cross-group pair. Specify
        pairs to limit the size of both maps.

    Returns
    -------
    coherence : pd.DataFrame
        Magnitude-squared coherence in [0, 1], with frequencies in Hz
        as rows. Columns are window centers in seconds for one pair or
        (unit1, unit2, time_s) for groups.
    phase : pd.DataFrame
        Phase of the taper-averaged ``conj(J1) * J2`` in radians, on the
        same axes. A delay in the second train gives negative phase
        for a sinusoid before wrapping. Phase is undefined when the
        cross-spectrum is zero; both outputs are NaN when either
        auto-spectrum is zero.

    Notes
    -----
    Both tables provide ``attrs["windows_s"]`` (half-open boundaries)
    on the time axis. For single-unit inputs, ``attrs["n_spikes"]``
    contains a pair of counts per window. Batch calls record the analyzed
    unit IDs and window-by-unit counts as ``unit_ids1``, ``unit_ids2``,
    ``spike_counts1``, and ``spike_counts2``. If no complete windows fit,
    both tables have no columns. Silent windows are retained. As in
    Chronux ``cohgrampt``, spectra are estimated separately in each
    window. Chronux reports coherence magnitude, not its square. Overlapping windows are
    dependent. Sparse firing can make coherence and phase unstable.
    No significance or finite-spike correction is applied, and phase
    alone does not establish a transmission delay or causality.

    Examples
    --------
    >>> import numpy as np
    >>> from neuro_py.process import pychronux as px
    >>> first = np.arange(0.03, 6, 0.125)
    >>> second = first + 0.02
    >>> coh, phase = px.mtcohgrampt(
    ...     first, second, 128, [4, 16], movingwin=(2, 1), time_support=[0, 6]
    ... )
    >>> coh.columns.tolist()
    [1.0, 2.0, 3.0, 4.0, 5.0]
    >>> bool((coh.loc[8.0] > 0.9).all() and (phase.loc[8.0] < 0).all())
    True
    """
    if n_tapers < 2:
        raise ValueError(
            "at least two tapers are required for a spike–spike coherogram"
        )
    (first, second), support = _point_inputs(time_support, data1, data2)
    pairing = _cross_pairs(first, second, pairs)
    single = len(first.ids) == len(second.ids) == 1
    if support is None:
        a_observed = [train for train in first.trains if train.size]
        b_observed = [train for train in second.trains if train.size]
        if not a_observed or not b_observed:
            raise ValueError("time_support is required for an empty spike train")
        start = min(train.min() for train in a_observed + b_observed)
        stop = max(train.max() for train in a_observed + b_observed)
        if start == stop:
            raise ValueError("time_support is required when spike times have no span")
        support = np.array([start, stop])

    first, second, pairing = _selected_pair_groups(first, second, pairing)
    windows = _point_windows(support, Fs, fpass, movingwin, NW, n_tapers)
    a = _windowed_spikes(first, windows.starts, windows.stops)
    b = _windowed_spikes(second, windows.starts, windows.stops)
    counts1, counts2 = a.right - a.left, b.right - b.left
    shape = (len(windows.frequencies), len(pairing.first), len(windows.starts))
    values = np.full(shape, np.nan)
    angles = np.full(shape, np.nan)
    for i in np.flatnonzero((counts1 > 0).any(axis=1) & (counts2 > 0).any(axis=1)):
        j1 = _point_group_window_fft(a, i, windows)
        j2 = _point_group_window_fft(b, i, windows)
        xy = _group_cross_spectra(j1, j2, pairing)
        xx = np.mean(np.abs(j1) ** 2, axis=1)[:, pairing.first]
        yy = np.mean(np.abs(j2) ** 2, axis=1)[:, pairing.second]
        values[:, :, i] = _coherence_from_spectra(xy, xx, yy)
        angles[:, :, i] = np.where(
            (xy != 0) & (xx > 0) & (yy > 0), np.angle(xy), np.nan
        )

    coherence = _point_gram_frame(
        values, windows.frequencies, windows.centers, pairing.columns, single
    )
    phase = _point_gram_frame(
        angles, windows.frequencies, windows.centers, pairing.columns, single
    )
    metadata: dict[str, Any] = {
        "windows_s": np.column_stack((windows.starts, windows.stops)).tolist(),
    }
    if single:
        metadata["n_spikes"] = np.column_stack((counts1, counts2)).tolist()
    else:
        metadata.update(
            unit_ids1=first.ids,
            unit_ids2=second.ids,
            spike_counts1=counts1.tolist(),
            spike_counts2=counts2.tolist(),
        )
    coherence.attrs.update(metadata)
    phase.attrs.update(metadata)
    return coherence, phase


def mtspecgrampt(
    data: _PointInput,
    Fs: int,
    fpass: list[float],
    *,
    movingwin: tuple[float, float],
    NW: float = 2.5,
    n_tapers: int = 4,
    time_support: _TimeSupport | None = None,
) -> pd.DataFrame:
    """
    Estimate a multitaper spectrogram of one spike train.

    Parameters
    ----------
    data : np.ndarray, sequence of np.ndarray, or nelpy.SpikeTrainArray
        Spike times in seconds, one array per unit.
    Fs : int
        Taper interpolation grid rate in Hz.
    fpass : list of float
        Inclusive frequency range in Hz, from zero to Nyquist.
    movingwin : tuple of float
        Window duration and step in seconds, rounded to whole grid samples.
    NW : float, optional
        DPSS time-bandwidth product. Default is 2.5.
    n_tapers : int, optional
        Number of DPSS tapers. Default is 4.
    time_support : array-like or nelpy.EpochArray, optional
        Observation intervals in seconds. Native input supplies its support,
        which these intervals can narrow. With raw input this defaults to the
        first and last spike. Windows never cross gaps.

    Returns
    -------
    pd.DataFrame
        Power density as in ``mtspectrumpt``. Rows are frequencies in Hz
        and columns are centers of complete windows for one unit or
        (unit, time_s) for multiple units. Native inputs use their unit IDs;
        raw inputs use zero-based indices. Windows are half-open and have
        zero power for a silent unit.

    Examples
    --------
    >>> import numpy as np
    >>> from neuro_py.process import pychronux as px
    >>> spikes = np.arange(0.06, 4, 0.125)  # seconds
    >>> gram = px.mtspecgrampt(
    ...     spikes, Fs=128, fpass=[1, 20], movingwin=(2, 1), time_support=[0, 4]
    ... )
    >>> gram.columns.tolist()  # window centers in seconds
    [1.0, 2.0, 3.0]
    """
    (group,), support = _point_inputs(time_support, data)
    if support is None:
        observed = [train for train in group.trains if train.size]
        if not observed:
            raise ValueError("time_support is required for an empty spike train")
        support = np.array(
            [
                min(train.min() for train in observed),
                max(train.max() for train in observed),
            ]
        )
    windows = _point_windows(support, Fs, fpass, movingwin, NW, n_tapers)
    values = np.zeros((len(windows.frequencies), len(group.ids), len(windows.starts)))
    spikes = _windowed_spikes(group, windows.starts, windows.stops)
    for i in np.flatnonzero((spikes.right > spikes.left).any(axis=1)):
        j = _point_group_window_fft(spikes, i, windows)
        values[:, :, i] = np.mean(np.abs(j) ** 2, axis=1)
    return _point_gram_frame(
        values,
        windows.frequencies,
        windows.centers,
        pd.Index(group.ids, name="unit"),
        len(group.ids) == 1,
    )
