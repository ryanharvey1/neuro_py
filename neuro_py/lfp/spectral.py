import warnings
from concurrent.futures import ThreadPoolExecutor
from typing import Any, List, Optional, Tuple, Union

import numpy as np
import pandas as pd
import pywt
from numpy.typing import NDArray
from scipy import signal
from scipy.linalg import toeplitz
from scipy.signal import butter, filtfilt, firwin


def filter_signal(
    sig: NDArray[Any],
    fs: float,
    pass_type: str,
    f_range: Union[float, Tuple[Optional[float], Optional[float]]],
    filter_type: str = "fir",
    n_cycles: int = 3,
    n_seconds: Optional[float] = None,
    butterworth_order: int = 4,
    remove_edges: bool = True,
) -> NDArray[Any]:
    """
    Filter a neural signal using an FIR or IIR filter.

    Parameters
    ----------
    sig : np.ndarray
        Time series to be filtered. N signals x M samples array.
    fs : float
        Sampling rate, in Hz.
    pass_type : {'bandpass', 'bandstop', 'lowpass', 'highpass'}
        Type of filter to apply.
    f_range : float or tuple of float
        Frequency range for filtering. For 'lowpass' and 'highpass', a single float can be provided.
        For 'bandpass' and 'bandstop', a tuple specifying (f_low, f_high) is required.
    filter_type : {'fir', 'iir'}, optional
        Type of filter to apply: 'fir' for FIR or 'iir' for IIR (Butterworth). Default is 'fir'.
    n_cycles : int, optional
        Number of cycles to define the kernel length for FIR filters. Default is 3.
    n_seconds : float, optional
        Length of the FIR filter in seconds. Overrides `n_cycles` if specified. Ignored for IIR.
    butterworth_order : int, optional
        Order of the Butterworth filter. Only applies to IIR filters. Default is 4.
    remove_edges : bool, optional
        If True, replace samples within half the kernel length with NaN (FIR filters only). Default is True.

    Returns
    -------
    np.ndarray
        Filtered time series.

    Examples
    --------
    Apply a lowpass FIR filter to a signal:

    >>> import numpy as np
    >>> import matplotlib.pyplot as plt
    >>> from your_module import filter_signal
    >>> fs = 1000  # Sampling rate (Hz)
    >>> t = np.linspace(0, 1, fs, endpoint=False)
    >>> sig = np.sin(2 * np.pi * 1 * t) + 0.5 * np.sin(2 * np.pi * 50 * t)  # Signal with 1Hz and 50Hz components
    >>> pass_type = 'lowpass'
    >>> f_range = 10  # Lowpass filter at 10 Hz
    >>> filt_sig = filter_signal(sig, fs, pass_type, f_range, filter_type='fir')
    >>> plt.plot(t, sig, label='Original Signal')
    >>> plt.plot(t, filt_sig, label='Filtered Signal')
    >>> plt.legend()
    >>> plt.show()
    """

    # Validate pass_type
    if pass_type not in ["bandpass", "bandstop", "lowpass", "highpass"]:
        raise ValueError(
            "`pass_type` must be one of: 'bandpass', 'bandstop', 'lowpass', 'highpass'."
        )

    # Ensure `f_range` is properly defined for the filter type
    if isinstance(f_range, (int, float)):
        if pass_type == "lowpass":
            f_range = (None, f_range)  # Convert single value to tuple for lowpass
        elif pass_type == "highpass":
            f_range = (f_range, None)  # Convert single value to tuple for highpass
        else:
            raise ValueError(
                "`f_range` must be a tuple for 'bandpass' or 'bandstop' filters."
            )

    low_cutoff, high_cutoff = f_range
    if low_cutoff is None and high_cutoff is None:
        raise ValueError("At least one cutoff frequency must be specified.")

    if pass_type == "lowpass" and high_cutoff is None:
        raise ValueError("A high cutoff frequency must be specified for 'lowpass'.")
    if pass_type == "highpass" and low_cutoff is None:
        raise ValueError("A low cutoff frequency must be specified for 'highpass'.")

    low_cutoff_value = float(low_cutoff) if low_cutoff is not None else 0.0
    high_cutoff_value = float(high_cutoff) if high_cutoff is not None else 0.0

    # Validate bandpass/bandstop filters
    if pass_type in ["bandpass", "bandstop"]:
        if low_cutoff is None or high_cutoff is None:
            raise ValueError(
                "Both frequencies must be specified for 'bandpass' and 'bandstop' filters."
            )

    # Nyquist frequency
    nyquist = fs / 2

    # FIR filter implementation
    kernel_len = 0
    fir_coefs: NDArray[Any] = np.array([])
    if filter_type == "fir":
        # Compute filter kernel length
        if n_seconds is not None:
            kernel_len = int(n_seconds * fs)
        else:
            kernel_len = (
                int((n_cycles / low_cutoff_value) * fs)
                if low_cutoff is not None
                else int((n_cycles / high_cutoff_value) * fs)
            )
        if kernel_len % 2 == 0:
            kernel_len += 1  # Ensure kernel length is odd

        # Define FIR filter coefficients
        if pass_type in ["bandpass", "bandstop"]:
            fir_coefs = firwin(
                kernel_len,
                [low_cutoff_value / nyquist, high_cutoff_value / nyquist],
                pass_zero=(pass_type == "bandstop"),
            )
        elif pass_type == "lowpass":
            fir_coefs = firwin(kernel_len, high_cutoff_value / nyquist, pass_zero=True)
        elif pass_type == "highpass":
            fir_coefs = firwin(kernel_len, low_cutoff_value / nyquist, pass_zero=False)

        # Apply the FIR filter
        if len(sig.shape) == 1:
            sig_filt = signal.convolve(sig, fir_coefs, mode="same", method="direct")
        else:
            sig_filt = np.vstack(
                [
                    signal.convolve(channel, fir_coefs, mode="same", method="direct")
                    for channel in sig
                ]
            )

    # IIR filter implementation
    elif filter_type == "iir":
        b: NDArray[Any] = np.array([])
        a: NDArray[Any] = np.array([])
        # Design a Butterworth filter
        if pass_type in ["bandpass", "bandstop"]:
            b, a = butter(
                butterworth_order,
                [low_cutoff_value / nyquist, high_cutoff_value / nyquist],
                btype=pass_type,
            )
        elif pass_type == "lowpass":
            b, a = butter(butterworth_order, high_cutoff_value / nyquist, btype="low")
        elif pass_type == "highpass":
            b, a = butter(butterworth_order, low_cutoff_value / nyquist, btype="high")

        # Apply the IIR filter
        sig_filt = filtfilt(b, a, sig)

    else:
        raise ValueError("`filter_type` must be 'fir' or 'iir'.")

    # Optionally remove edges
    if remove_edges and filter_type == "fir" and kernel_len > 1:
        edge_len = kernel_len // 2
        sig_filt[..., :edge_len] = np.nan
        sig_filt[..., -edge_len:] = np.nan

    return sig_filt


def yule_walker(
    x: Union[NDArray[Any], list[Any]],
    order: int = 1,
    method: str = "adjusted",
    df: Optional[int] = None,
    inv: bool = False,
    demean: bool = True,
) -> Union[Tuple[NDArray[Any], float], Tuple[NDArray[Any], float, NDArray[Any]]]:
    """
    Estimate autoregressive (AR) parameters using the Yule-Walker equations.

    Parameters
    ----------
    x : array_like
        A 1D array containing the input sequence.
    order : int, optional
        The order of the autoregressive process. Default is 1.
    method : {"adjusted", "mle"}, optional
        Determines the denominator in the estimate of the autocorrelation function (ACF) at lag `k`.
        - If "mle", the denominator is `n = x.shape[0]`.
        - If "adjusted", the denominator is `n - k`.
        Default is "adjusted".
    df : int, optional
        Specifies the degrees of freedom. If `df` is supplied, it is used in place of `n`. Default is None.
    inv : bool, optional
        If True, the inverse of the autocorrelation matrix is also returned. Default is False.
    demean : bool, optional
        If True, the mean is subtracted from `x` before estimation. Default is True.

    Returns
    -------
    rho : np.ndarray
        AR coefficients of size `(order,)` computed using the Yule-Walker method.
    sigma : float
        The estimate of the residual standard deviation.
    inv_matrix : np.ndarray, optional
        The inverse of the autocorrelation matrix (only returned if `inv=True`).

    Notes
    -----
    The function solves the Yule-Walker equations to compute the autoregressive coefficients of an AR process.

    - The Toeplitz matrix of autocorrelations is constructed for solving the equations.
    - If the autocorrelation matrix is singular, the pseudoinverse (`pinv`) is used as a fallback.
    - For further details, see the [AR model Wikipedia page](https://en.wikipedia.org/wiki/Autoregressive_moving_average_model).

    See Also
    --------
    statsmodels.regression.linear_model.yule_walker : Original implementation in statsmodels.

    Examples
    --------
    Estimate AR(2) coefficients from a time series:

    >>> x = np.random.randn(1000)
    >>> rho, sigma = yule_walker(x, order=2)

    Estimate AR(3) coefficients and get the autocorrelation matrix inverse:

    >>> rho, sigma, inv_matrix = yule_walker(x, order=3, inv=True)
    """

    if method not in ("adjusted", "mle"):
        raise ValueError("ACF estimation method must be 'adjusted' or 'MLE'")
    x = np.array(x, dtype=np.float64)
    if demean:
        x -= x.mean()
    n = df or x.shape[0]

    # this handles df_resid ie., n - p
    adj_needed = method == "adjusted"

    if x.ndim > 1 and x.shape[1] != 1:
        raise ValueError("expecting a vector to estimate AR parameters")
    r = np.zeros(order + 1, np.float64)
    r[0] = (x**2).sum() / n
    for k in range(1, order + 1):
        r[k] = (x[0:-k] * x[k:]).sum() / (n - k * adj_needed)
    R = toeplitz(r[:-1])

    try:
        rho = np.linalg.solve(R, r[1:])
    except np.linalg.LinAlgError as err:
        if "Singular matrix" in str(err):
            warnings.warn("Matrix is singular. Using pinv.")
            rho = np.linalg.pinv(R) @ r[1:]
        else:
            raise

    sigmasq = r[0] - (r[1:] * rho).sum()
    if not np.isnan(sigmasq) and sigmasq > 0:
        sigma = np.sqrt(sigmasq)
    else:
        sigma = np.nan
    if inv:
        return rho, sigma, np.linalg.inv(R)
    else:
        return rho, sigma


def whiten_lfp(lfp: NDArray[Any], order: int = 2) -> NDArray[Any]:
    """
    Perform temporal whitening of Local Field Potential (LFP) data using an Autoregressive (AR) model.

    This function applies temporal whitening to LFP data by fitting an AR model of the specified order
    and using the model to remove temporal correlations, resulting in a 'whitened' signal.

    Parameters
    ----------
    lfp : ndarray
        A 1D numpy array containing the LFP data.
    order : int, optional (default=2)
        The order of the AR model to be used for whitening the LFP data.

    Returns
    -------
    ndarray
        The temporally whitened LFP data as a 1D numpy array.
    """

    yule_walker_result = yule_walker(lfp, order=order)
    rho = yule_walker_result[0]

    a = np.concatenate(([1.0], -rho))

    # Apply the whitening filter to the LFP data and return the result as a 1D array
    return signal.convolve(lfp, a, "same")


def event_triggered_wavelet(
    signal: NDArray[Any],
    timestamps: NDArray[Any],
    events: NDArray[Any],
    max_lag: float = 1,
    freq_min: float = 4,
    freq_max: float = 100,
    freq_step: float = 4,
    return_pandas: bool = False,
    parallel: bool = True,
    whiten: bool = True,
    whiten_order: int = 2,
    fs: Optional[float] = None,
    **kwargs,
) -> Union[
    Tuple[NDArray[Any], NDArray[Any], NDArray[Any], NDArray[Any]],
    Tuple[pd.DataFrame, pd.Series],
]:
    """
    Compute the event-triggered wavelet transform of a signal.

    Parameters
    ----------
    signal : 1d array
        Time series.
    timestamps : 1d array
        Time points for each sample in the signal.
    events : 1d array
        Time points of events.
    max_lag : float
        Maximum lag to consider, in seconds.
    freq_min : float
        Minimum frequency to consider, in Hz.
    freq_max : float
        Maximum frequency to consider, in Hz.
    freq_step : float
        Step size for frequency range, in Hz.
    return_pandas : bool
        If True, return the output as pandas objects.
    parallel : bool
        If True, use parallel processing to compute the wavelet transform.
    whiten : bool
        If True, whiten the signal before computing the wavelet transform.
    whiten_order : int
        Order of the autoregressive model used for whitening.
    fs : float
        Sampling rate, in Hz.
    kwargs
        Additional keyword arguments to pass to `compute_wavelet_transform`.

    Returns
    -------
    mwt : 2d array
        Time frequency representation of the input signal.
    sigs : 1d array
        Average signal.
    times : 1d array
        Time points for each sample in the output.
    freqs : 1d array
        Frequencies used in the wavelet transform.

    Notes
    -----
    Events are sampled on a half-open [-max_lag, max_lag) grid with spacing
    1/fs. Off-grid targets are interpolated. Only complete event windows enter
    the average; if none are valid, the function warns and returns NaN arrays.
    Serial and parallel execution use the same extraction and counting rules.

    Examples
    -------
    >>> from neuro_py.lfp.spectral import event_triggered_wavelet

    >>> basepath = "Z:/Data/hpc_ctx_project/HP04/day_34_20240503"

    >>> # load lfp
    >>> nChannels, fs, _, _ = loading.loadXML(basepath)
    >>> # Load the LFP data
    >>> lfp, ts = loading.loadLFP(basepath, n_channels=nChannels,
    >>>                channel=23,
    >>>                frequency=fs)
    >>> # load events
    >>> opto = loading.load_events(basepath, epoch_name="optoStim")
    >>> opto = opto.merge(gap=.1)

    >>> # compute event triggered averate
    >>> mwt, sigs, times, freqs = event_triggered_wavelet(
    >>>    lfp,
    >>>    ts,
    >>>    opto.starts,
    >>> )

    >>> # plot
    >>> plt.figure(figsize=set_size("thesis", fraction=1, subplots=(1, 1)))

    >>> im = plt.imshow(
    >>>     abs(mwt),
    >>>     aspect="auto",
    >>>     extent=[times[0], times[-1], freqs[-1], freqs[0]],
    >>>     cmap="magma",
    >>>     vmax=600,
    >>>     vmin=50,
    >>> )
    >>> plt.axhline(23, color="orange", linestyle="--", label="23hz")

    >>> plt.yscale("log")
    >>> # move legend outside of plot
    >>> plt.legend(loc="upper right", bbox_to_anchor=(1.1, 1.1), frameon=False)

    >>> plt.gca().invert_yaxis()

    >>> plt.colorbar(location="top", label="Power (uV^2)")
    >>> # move colorbar more to the left
    >>> plt.gcf().axes[1].set_position([0.5, 0.8, 0.4, 0.6])


    >>> plt.gca().set_ylabel("Frequency (Hz)")

    >>> plt.gca().set_xlabel("Time from opto stim (s)")

    >>> plt.twinx()
    >>> plt.yscale("linear")
    >>> plt.axvline(0, color="k", linestyle="--")
    >>> plt.axvline(0.5, color="k", linestyle="--")
    >>> plt.plot(times, sigs, "w", linewidth=0.5)


    >>> # plt.gca().set_xlabel('Time (s)')
    >>> plt.gca().set_ylabel("Voltage (uV)")
    >>> plt.gca().set_title("PFC during 23Hz stim in behavior", y=1)
    """

    from neuro_py.process.peri_event import _event_sampling_info, _event_time_lags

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
        raise ValueError("timestamps must contain at least two samples")
    if not np.all(np.isfinite(timestamps)) or np.any(np.diff(timestamps) <= 0):
        raise ValueError("timestamps must be finite and strictly increasing")
    if signal.ndim != 1 or signal.size != timestamps.size:
        raise ValueError("signal must be one-dimensional with one value per timestamp")
    if events.ndim != 1:
        raise ValueError("events must be one-dimensional")
    if not np.isfinite(max_lag) or max_lag <= 0:
        raise ValueError("max_lag must be finite and positive")
    if (
        not (np.isfinite(freq_min) and np.isfinite(freq_max) and np.isfinite(freq_step))
        or freq_min <= 0
        or freq_step <= 0
        or freq_max <= freq_min
    ):
        raise ValueError(
            "frequency bounds and step must be finite, positive and increasing"
        )
    rate_tolerance = 0.0
    if fs is None:
        inferred_rate, regular, rate_tolerance = _event_sampling_info(
            timestamps, None, timestamp_precision
        )
        fs = inferred_rate if regular else float(1 / np.median(np.diff(timestamps)))
    times = _event_time_lags([-max_lag, max_lag], fs, rate_tolerance)
    freqs = np.arange(freq_min, freq_max, freq_step)
    signal_ = whiten_lfp(signal, order=whiten_order) if whiten else signal
    mwt = np.zeros((len(freqs), len(times)))
    sigs = np.zeros(len(times))
    tolerance = 8 * np.finfo(float).eps * max(1.0, np.max(np.abs(timestamps)))

    def process_event(start: float) -> tuple[NDArray[Any], NDArray[Any]] | None:
        if not np.isfinite(start):
            return None
        targets = start + times
        if (
            targets[0] < timestamps[0] - tolerance
            or targets[-1] > timestamps[-1] + tolerance
        ):
            return None
        targets = np.clip(targets, timestamps[0], timestamps[-1])
        lower = max(0, int(np.searchsorted(timestamps, targets[0], side="right")) - 1)
        upper = min(
            len(timestamps),
            int(np.searchsorted(timestamps, targets[-1], side="left")) + 1,
        )
        # Resample onto the declared event-relative grid. Inclusive timestamp
        # masks otherwise return N+1 samples for sample-aligned events.
        segment = np.interp(targets, timestamps[lower:upper], signal_[lower:upper])
        raw = np.interp(targets, timestamps[lower:upper], signal[lower:upper])
        transformed = np.abs(
            compute_wavelet_transform(sig=segment, fs=fs, freqs=freqs, **kwargs)
        )
        return transformed, raw

    event_count = 0
    executor = ThreadPoolExecutor() if parallel else None
    try:
        results = (
            executor.map(process_event, events)
            if executor is not None
            else map(process_event, events)
        )
        for result in results:
            if result is None:
                continue
            transformed, raw = result
            if transformed.shape != mwt.shape:
                raise ValueError("Wavelet transform returned an unexpected event shape")
            mwt += transformed
            sigs += raw
            event_count += 1
    finally:
        if executor is not None:
            executor.shutdown()
    if event_count:
        mwt /= event_count
        sigs /= event_count
    else:
        warnings.warn("No events found within the valid signal range")
        mwt.fill(np.nan)
        sigs.fill(np.nan)
    if return_pandas:
        return pd.DataFrame(mwt.T, index=times, columns=freqs), pd.Series(
            sigs, index=times
        )
    return mwt, sigs, times, freqs


def compute_wavelet_transform(
    sig: NDArray[Any],
    fs: float,
    freqs: Union[NDArray[Any], List[float], Tuple[float, float, Optional[float]]],
    wavelet: str = "cmor",
    center_frequency: float = 0.5,
    bandwidth_frequency: float = 1.5,
    method="conv",
) -> NDArray[Any]:
    """
    Compute the time-frequency representation of a signal using Morlet wavelets via PyWavelets.

    Parameters
    ----------
    sig : np.ndarray
        Time series data (1D array).
    fs : float
        Sampling rate, in Hz.
    freqs : Union[np.ndarray, List[float], Tuple[float, float, Optional[float]]]
        Frequencies to analyze with Morlet wavelets.
        - If an array or list, specifies exact frequency values.
        - If a tuple, defines a frequency range as `(freq_start, freq_stop[, freq_step])`.
            The `freq_step` is optional and defaults to 1. Range is inclusive of `freq_stop`.
    wavelet : str, optional
        The name of the wavelet to use for the CWT. Default is 'cmor'.
        - wavelist = pywt.wavelist(kind='continuous') to get a list of available wavelets.
    center_frequency : float, optional
        The center frequency of the Morlet wavelet.
    bandwidth_frequency : float, optional
        The bandwidth of the Morlet wavelet.
    method : {'conv', 'fft'}, optional
        The method used to compute the CWT. Can be any of:
            - ``conv`` uses ``numpy.convolve``.
            - ``fft`` uses frequency domain convolution.
            - ``auto`` uses automatic selection based on an estimate of the
              computational complexity at each scale.
    Returns
    -------
    np.ndarray
        The time-frequency representation of the input signal. Shape is `(n_freqs, n_time_points)`.

    Notes
    -----
    This function uses `pywt.cwt` with Morlet wavelets to compute the time-frequency representation.
    """

    # Convert the frequency range to an array if it is given as a list or tuple
    if isinstance(freqs, (tuple, list)):
        freqs = (
            np.arange(*freqs)
            if len(freqs) == 3
            else np.linspace(freqs[0], freqs[1], 100)
        )

    # Time step
    dt = 1 / fs

    # Define the wavelet name
    wavelet_name = f"{wavelet}{center_frequency}-{bandwidth_frequency}"

    # Convert frequencies to scales
    scales = pywt.frequency2scale(wavelet_name, freqs / fs)

    # Perform the Continuous Wavelet Transform
    coefficients, _ = pywt.cwt(
        sig, scales, wavelet_name, sampling_period=dt, method=method
    )

    return coefficients
