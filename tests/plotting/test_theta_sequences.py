import numpy as np
import pytest

from neuro_py.ensemble import ThetaSequenceConfig, ThetaSequenceDecoder
from neuro_py.ensemble.theta_sequences import _windows
from neuro_py.plotting.theta_sequences import (
    _cycle_phase_average,
    _phase_windows,
    _repeat_phase_average,
)


def test_repeated_phase_display_preserves_values_and_missing_edges() -> None:
    phase = np.array([45.0, 135.0, 225.0, 315.0])
    rate = np.array([np.nan, 2.0, 1.0, np.nan])
    posterior = np.column_stack((rate, rate / 2))
    display_phase, (display_rate, display_posterior) = _repeat_phase_average(
        phase, rate, posterior
    )
    np.testing.assert_array_equal(display_phase, np.arange(45.0, 1080.0, 90.0))
    for repeat in range(3):
        take = slice(repeat * len(phase), (repeat + 1) * len(phase))
        np.testing.assert_array_equal(display_rate[take], rate)
        np.testing.assert_array_equal(display_posterior[take], posterior)


def test_phase_grid_reuses_exact_scoring_windows_without_extrapolation() -> None:
    cycles = np.array([[1.0, 1.1], [2.0, 2.15]])
    config = ThetaSequenceConfig()
    phase, left, right, supported = _phase_windows(cycles, config)
    assert len(phase) == 25
    assert np.diff(phase) == pytest.approx(np.full(24, 360 / 25))
    for i, (start, stop) in enumerate(cycles):
        native_left, native_right = _windows(start, stop, config)
        centers = ((native_left + native_right) / 2 - start) / (stop - start)
        requested = phase[supported[i]] / 360
        expected = np.abs(centers[:, None] - requested).argmin(axis=0)
        np.testing.assert_array_equal(left[i, supported[i]], native_left[expected])
        np.testing.assert_array_equal(right[i, supported[i]], native_right[expected])
        assert not supported[i, 0] and not supported[i, -1]
        assert ((requested >= centers[0]) & (requested <= centers[-1])).all()


@pytest.mark.parametrize("dimensions", [1, 2])
def test_phase_average_preserves_mass_and_missing_phase_edges(dimensions: int) -> None:
    config = ThetaSequenceConfig()
    t = np.arange(0, 4, 0.01)
    xy = t * 25 if dimensions == 1 else np.column_stack((t * 25, t * 4))
    spikes = [t[20::3], t[40::2], t[55::4]]
    cycles = np.array([[1.0, 1.1], [2.0, 2.12], [3.0, 3.2]])
    decoder = ThetaSequenceDecoder(t, xy, spikes, config=config)
    edges = np.arange(-150.0, 151.0, 5.0)
    phase, count, (ahead, lateral, joint, rate, error) = _cycle_phase_average(
        decoder, cycles, config, edges, spikes
    )
    assert count == len(cycles)
    valid = np.isfinite(error)
    assert not valid[[0, -1]].any()
    assert valid[len(phase) // 2]
    assert np.isnan(rate[[0, -1]]).all()
    _, _, _, supported = _phase_windows(cycles, config)
    minority = supported.sum(axis=0) == 1
    assert minority.any()
    assert np.isnan(rate[minority]).all() and np.isnan(ahead[minority]).all()
    np.testing.assert_allclose(ahead[valid].sum(axis=1), 1)
    if dimensions == 2:
        assert lateral is not None and joint is not None
        np.testing.assert_allclose(joint[valid].sum(axis=2), ahead[valid])
        np.testing.assert_allclose(joint[valid].sum(axis=1), lateral[valid])
    else:
        assert lateral is None and joint is None
