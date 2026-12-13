"""Test whether shared population activity improves spatial firing predictions."""

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Protocol

import nelpy as nel
import numpy as np
from numpy.typing import ArrayLike, NDArray

from neuro_py.tuning.maps import SpatialMap, _flat_spatial_bins


class _JumpModel(Protocol):
    def fit_em(
        self, y: NDArray[np.float64], *, n_iter: int
    ) -> Mapping[str, ArrayLike]: ...

    def decode_latent(self, y: NDArray[np.float64]) -> Mapping[str, ArrayLike]: ...


@dataclass(frozen=True)
class SpatialGainResult:
    """Held-out predictions in target ID order.

    Attributes
    ----------
    unit_ids : tuple of int
        Target unit IDs in the requested order.
    bin_centers : ndarray of shape (n_test,)
        Test bin centers in seconds.
    spatial_hz, combined_hz : ndarray of shape (n_targets, n_test)
        SpatialMap and state-modulated rates in Hz. Both are NaN outside
        spatial bins visited during training.
    bits_per_spike : ndarray of shape (n_targets,)
        Improvement in Poisson log score per scored spike. NaN for targets
        with no scored spikes.
    latent_posterior : ndarray of shape (n_test, n_states)
        Smoothed JumpLVM state probabilities from the reference units.
    jump_probability : ndarray of shape (n_test,)
        Probability of jump dynamics, not of a behavioral event.
    gain : ndarray of shape (n_targets, n_states)
        Dimensionless training gain for each target and latent state.
    """

    unit_ids: tuple[int, ...]
    bin_centers: NDArray[np.float64]
    spatial_hz: NDArray[np.float64]
    combined_hz: NDArray[np.float64]
    bits_per_spike: NDArray[np.float64]
    latent_posterior: NDArray[np.float64]
    jump_probability: NDArray[np.float64]
    gain: NDArray[np.float64]


def _posterior(
    values: ArrayLike, n_time: int, n_states: int | None = None
) -> NDArray[np.float64]:
    """Check the backend's time-by-state marginals before scoring."""
    p = np.asarray(values, dtype=float)
    if (
        p.ndim != 2
        or p.shape[0] != n_time
        or (n_states is not None and p.shape[1] != n_states)
        or not np.isfinite(p).all()
        or (p < 0).any()
        or not np.allclose(p.sum(axis=1), 1, atol=1e-4)
    ):
        raise ValueError("Expected normalized time-by-state posterior probabilities")
    return p / p.sum(axis=1, keepdims=True)


def _spatial_rates(
    targets: NDArray[np.float64],
    xy: NDArray[np.float64],
    times: NDArray[np.float64],
    dt: float,
    n_train: int,
    s_binsize: float,
    tuning_curve_sigma: float,
    rate_floor_hz: float,
) -> NDArray[np.float64]:
    """Fit a training-only map and evaluate both blocks on its occupied bins."""
    train_xy = xy[:, :n_train]
    # Include a full spatial bin even for a stationary coordinate.
    bounds = [
        [np.floor(x.min()), max(np.ceil(x.max()), np.floor(x.min()) + s_binsize)]
        for x in train_xy
    ]
    spatial = SpatialMap(
        nel.AnalogSignalArray(train_xy, time=times[:n_train], fs=1 / dt),
        nel.AnalogSignalArray(
            targets[:, :n_train] / dt, time=times[:n_train], fs=1 / dt
        ),
        dim_minmax=bounds,
        s_binsize=s_binsize,
        tuning_curve_sigma=tuning_curve_sigma,
        speed_thres=0,
        min_duration=0,
        max_gap=1.01 * dt,
    )
    edges = [spatial.x_edges]
    if spatial.dim == 2:
        edges.append(spatial.y_edges)
    bins = _flat_spatial_bins(xy.T, edges, spatial.occupancy.shape)
    valid = (bins >= 0) & (spatial.occupancy.ravel()[bins] > 0)
    if not valid[:n_train].all() or not valid[n_train:].any():
        raise ValueError("Training and test positions must share occupied spatial bins")
    rates = np.full_like(targets, np.nan)
    rates[:, valid] = np.maximum(
        spatial.ratemap.reshape(targets.shape[0], -1)[:, bins[valid]], rate_floor_hz
    )
    return rates


def compare_spatial_latent(
    bst: nel.BinnedSpikeTrainArray,
    pos: nel.AnalogSignalArray,
    *,
    target_ids: Sequence[int],
    n_train: int,
    model_factory: Callable[[int], _JumpModel],
    s_binsize: float = 3,
    tuning_curve_sigma: float = 3,
    n_iter: int = 20,
    prior_spikes: float = 1,
    rate_floor_hz: float = 1e-3,
) -> SpatialGainResult:
    """Score JumpLVM population states beyond position on a later time block.

    Parameters
    ----------
    bst : nelpy.BinnedSpikeTrainArray
        Unsmoothed spike counts for one continuous epoch (units by time).
    pos : nelpy.AnalogSignalArray
        One or two position coordinates sampled at every bst bin center.
    target_ids : sequence of int
        Units to predict. All other units form the reference population.
    n_train : int
        Number of initial bins for fitting. The remaining bins are scored.
    model_factory : callable
        Given the number of reference units, return a fresh, unfitted
        poor_man_gplvm.PoissonGPLVMJump1D (standard two dynamics).
        Use functools.partial to set model-specific hyperparameters.
    s_binsize, tuning_curve_sigma : float, optional
        SpatialMap bin width and smoothing sigma in position units.
    n_iter : int, optional
        Number of JumpLVM EM iterations.
    prior_spikes : float, optional
        Positive pseudocount shrinking each state's gain toward one.
    rate_floor_hz : float, optional
        Positive floor on the spatial rate before applying state gain.

    Returns
    -------
    SpatialGainResult
        Predictions, posterior probabilities and incremental bits per spike.

    Notes
    -----
    SpatialMap averages training counts divided by bin duration at the
    corresponding bin centers. No speed filter is applied. For each state,
    divide posterior-weighted observed spikes by posterior-weighted expected
    spatial counts, adding the same prior to both. Normalize gains to
    preserve the total spatial prediction on training data. At test time,
    multiply the spatial rate by the posterior mean gain.

    The score compares two Poisson means. Smoothing uses other neurons
    throughout the test block, so this measures offline prediction, not
    forecasting. A gain can reflect behavior or residual spatial tuning.
    """
    times = np.asarray(bst.bin_centers, dtype=float)
    dt = float(bst.ds)
    if bst.n_epochs != 1 or not np.allclose(np.diff(times), dt, rtol=1e-6):
        raise ValueError("Use a single continuous epoch of equal-width bins")
    if (
        not isinstance(n_train, (int, np.integer))
        or not isinstance(n_iter, (int, np.integer))
        or not 2 <= n_train < times.size
        or n_iter < 1
    ):
        raise ValueError("Need at least two training bins, a test bin and n_iter >= 1")
    if (
        pos.n_intervals != 1
        or pos.n_signals not in (1, 2)
        or pos.abscissa_vals.shape != times.shape
        or not np.allclose(pos.abscissa_vals, times, atol=dt * 1e-6, rtol=0)
    ):
        raise ValueError("Align 1D or 2D position samples to the spike bin centers")
    xy = np.asarray(pos.data, dtype=float)
    counts = np.asarray(bst.data, dtype=float)
    if not np.isfinite(xy).all():
        raise ValueError("Position must be finite throughout the epoch")
    if (
        not np.isfinite(counts).all()
        or (counts < 0).any()
        or (counts != np.floor(counts)).any()
    ):
        raise ValueError("Expected finite nonnegative integer spike counts")
    if not all(np.isfinite(x) and x > 0 for x in (prior_spikes, rate_floor_hz)):
        raise ValueError("prior_spikes and rate_floor_hz must be positive and finite")

    ids = tuple(target_ids)
    units = list(bst.unit_ids)
    if not ids or len(set(ids)) != len(ids) or not set(ids) < set(units):
        raise ValueError(
            "Choose unique, known target IDs and leave at least one reference unit"
        )
    targets = counts[[units.index(uid) for uid in ids]]
    reference = counts[~np.isin(units, ids)].T

    rates = _spatial_rates(
        targets, xy, times, dt, n_train, s_binsize, tuning_curve_sigma, rate_floor_hz
    )
    model = model_factory(reference.shape[1])
    train_p = _posterior(
        model.fit_em(reference[:n_train], n_iter=n_iter)["posterior_latent_marg"],
        n_train,
    )
    decoded = model.decode_latent(reference[n_train:])
    n_test = times.size - n_train
    test_p = _posterior(decoded["posterior_latent_marg"], n_test, train_p.shape[1])
    dynamics = _posterior(decoded["posterior_dynamics_marg"], n_test, 2)

    observed = targets[:, :n_train] @ train_p
    expected = (rates[:, :n_train] * dt) @ train_p
    gain = (observed + prior_spikes) / (expected + prior_spikes)
    gain *= expected.sum(axis=1, keepdims=True) / (expected * gain).sum(
        axis=1, keepdims=True
    )
    # A silent training unit provides no evidence for state modulation.
    gain[observed.sum(axis=1) == 0] = 1
    baseline = rates[:, n_train:]
    combined = baseline * (gain @ test_p.T)

    score = np.isfinite(baseline[0])
    y = targets[:, n_train:][:, score]
    base, full = baseline[:, score], combined[:, score]
    delta = (y * np.log(full / base) - dt * (full - base)).sum(axis=1)
    spikes = y.sum(axis=1)
    bits = np.divide(
        delta, spikes * np.log(2), out=np.full_like(delta, np.nan), where=spikes > 0
    )
    return SpatialGainResult(
        unit_ids=ids,
        bin_centers=times[n_train:].copy(),
        spatial_hz=baseline,
        combined_hz=combined,
        bits_per_spike=bits,
        latent_posterior=test_p,
        jump_probability=dynamics[:, 1],
        gain=gain,
    )
