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


def test_phase_grid_reuses_scoring_windows_and_decodes_across_boundaries() -> None:
    cycles = np.array([[1.0, 1.1], [2.0, 2.15]])
    config = ThetaSequenceConfig()
    phase, left, right = _phase_windows(cycles, config)
    assert len(phase) == 25
    assert np.diff(phase) == pytest.approx(np.full(24, 360 / 25))
    for i, (start, stop) in enumerate(cycles):
        native_left, native_right = _windows(start, stop, config)
        centers = ((native_left + native_right) / 2 - start) / (stop - start)
        requested = phase / 360
        inside = (requested >= centers[0] - 1e-10) & (requested <= centers[-1] + 1e-10)
        expected = np.abs(centers[:, None] - requested[inside]).argmin(axis=0)
        np.testing.assert_array_equal(left[i, inside], native_left[expected])
        np.testing.assert_array_equal(right[i, inside], native_right[expected])
        assert left[i, 0] < start < right[i, 0]
        assert left[i, -1] < stop < right[i, -1]
        grid_index = (left[i] - start) / config.bin_step_s
        np.testing.assert_allclose(grid_index, np.rint(grid_index), atol=1e-10)
        np.testing.assert_allclose(right[i] - left[i], config.bin_width_s)


@pytest.mark.parametrize("dimensions", [1, 2])
def test_phase_average_preserves_mass_through_supported_boundaries(
    dimensions: int,
) -> None:
    config = ThetaSequenceConfig()
    t = np.arange(0, 4, 0.01)
    xy = t * 25 if dimensions == 1 else np.column_stack((t * 25, t * 4))
    spikes = [t[20::3], t[40::2], t[55::4]]
    cycles = np.array([[1.0, 1.1], [2.0, 2.12], [3.0, 3.2]])
    decoder = ThetaSequenceDecoder(t, xy, spikes, config=config)
    edges = np.arange(-150.0, 151.0, 5.0)
    _, count, (ahead, lateral, joint, rate, error) = _cycle_phase_average(
        decoder, cycles, config, edges, spikes
    )
    assert count == len(cycles)
    valid = np.isfinite(error)
    assert valid.all() and np.isfinite(rate).all()
    np.testing.assert_allclose(ahead[valid].sum(axis=1), 1)
    if dimensions == 2:
        assert lateral is not None and joint is not None
        np.testing.assert_allclose(joint[valid].sum(axis=2), ahead[valid])
        np.testing.assert_allclose(joint[valid].sum(axis=1), lateral[valid])
    else:
        assert lateral is None and joint is None


def test_boundary_window_requires_running_support() -> None:
    config = ThetaSequenceConfig()
    t = np.arange(0, 4, 0.01)
    spikes = [t[::2], t[::3]]
    decoder = ThetaSequenceDecoder(t, t * 25, spikes, config=config)
    cycles = np.array([[0.0, 0.12]])
    edges = np.arange(-150.0, 151.0, 5.0)
    _, count, (ahead, _, _, rate, _) = _cycle_phase_average(
        decoder, cycles, config, edges, spikes
    )
    assert count == 1
    assert np.isnan(ahead[0]).all() and np.isnan(rate[0])
    assert np.isfinite(ahead[-1]).all() and np.isfinite(rate[-1])
