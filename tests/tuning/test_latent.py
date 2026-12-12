import nelpy as nel
import numpy as np
import pytest
from scipy.stats import poisson

from neuro_py.tuning import compare_spatial_latent


class TwoStates:
    """Deterministic reference population with known posterior probabilities."""

    def __init__(self, n_units):
        assert n_units == 1

    def fit_em(self, y, *, n_iter):
        np.testing.assert_array_equal(y, [[0], [0], [1], [1]])
        assert n_iter == 3
        return {"posterior_latent_marg": np.eye(2)[y[:, 0].astype(int)]}

    def decode_latent(self, y):
        np.testing.assert_array_equal(y, [[1], [0], [1], [0]])
        return {
            "posterior_latent_marg": [[0, 1], [1, 0], [0.25, 0.75], [1, 0]],
            "posterior_dynamics_marg": [[0.8, 0.2]] * 4,
        }


def recording(test=(4, 0, 3, 0), x=None, offset=0.0):
    dt = 0.125
    counts = [
        [0, 0, 4, 4, *test],
        [0, 0, 1, 1, 1, 0, 1, 0],
        [1, 2, 1, 2, 1, 2, 1, 2],
    ]
    spikes = [
        np.concatenate(
            [i * dt + 0.001 * np.arange(1, k + 1) for i, k in enumerate(row)]
        )
        for row in counts
    ]
    st = nel.SpikeTrainArray(
        spikes, fs=1000, support=nel.EpochArray([0, 1]), unit_ids=[42, 7, 103]
    )
    bst = st.bin(ds=dt)
    if x is None:
        x = [0.5, 1.5] * 4
    pos = nel.AnalogSignalArray(np.asarray(x), time=bst.bin_centers + offset, fs=1 / dt)
    return bst, pos


def compare(bst, pos, **kwargs):
    options = dict(
        target_ids=[103, 42],
        n_train=4,
        model_factory=TwoStates,
        s_binsize=1,
        tuning_curve_sigma=0,
        n_iter=3,
    )
    return compare_spatial_latent(bst, pos, **(options | kwargs))


def test_held_out_poisson_score_and_soft_gain():
    bst, pos = recording()
    result = compare(bst, pos)
    assert result.unit_ids == (103, 42)
    np.testing.assert_allclose(result.bin_centers, bst.bin_centers[4:])
    np.testing.assert_allclose(result.jump_probability, 0.2)
    np.testing.assert_allclose(result.spatial_hz, [[8, 16, 8, 16], [16] * 4])
    np.testing.assert_allclose(result.gain, [[1, 1], [0.2, 1.8]])
    np.testing.assert_allclose(
        result.combined_hz[1], 16 * np.array([1.8, 0.2, 1.4, 0.2])
    )
    y = bst.data[0, 4:]
    delta = poisson.logpmf(y, result.combined_hz[1] * bst.ds) - poisson.logpmf(y, 2)
    assert result.bits_per_spike[0] == pytest.approx(0)
    assert result.bits_per_spike[1] == pytest.approx(delta.sum() / np.log(2) / y.sum())
    assert result.bits_per_spike[1] > 0


def test_held_out_target_spikes_affect_only_score():
    predicted = compare(*recording())
    reversed_state = compare(*recording(test=(0, 4, 0, 4)))
    silent = compare(*recording(test=(0, 0, 0, 0)))
    for other in (reversed_state, silent):
        np.testing.assert_array_equal(other.combined_hz, predicted.combined_hz)
        np.testing.assert_array_equal(other.spatial_hz, predicted.spatial_hz)
    assert reversed_state.bits_per_spike[1] < 0
    assert np.isnan(silent.bits_per_spike[1])


def test_two_dimensional_coverage_and_final_edge():
    # An unvisited combination, an out-of-range x, and the inclusive upper edge.
    x = [[0.5, 1.5] * 2 + [0.5, 3, 2, 0.5], [0.5, 1.5] * 2 + [1.5, 1, 2, 0.5]]
    result = compare(*recording(x=x))
    np.testing.assert_allclose(result.spatial_hz[0], [np.nan, np.nan, 16, 8])
    assert np.isnan(result.combined_hz[:, :2]).all()
    y = np.array([3, 0])
    delta = poisson.logpmf(y, [2.8, 0.4]) - poisson.logpmf(y, 2)
    assert result.bits_per_spike[1] == pytest.approx(delta.sum() / np.log(2) / 3)


@pytest.mark.parametrize("ids", [[], [7, 7], [9], [42, 7, 103]])
def test_reference_and_target_populations_must_be_disjoint_and_nonempty(ids):
    with pytest.raises(ValueError, match="target IDs"):
        compare(*recording(), target_ids=ids)


def test_invalid_support_and_alignment():
    with pytest.raises(ValueError, match="bin centers"):
        compare(*recording(offset=0.01))
    with pytest.raises(ValueError, match="occupied"):
        compare(*recording(x=[0.5, 1.5] * 2 + [3] * 4))
    with pytest.raises(ValueError, match="training bins"):
        compare(*recording(), n_train=8)
    bst, pos = recording()
    with pytest.raises(ValueError, match="continuous epoch"):
        compare(bst[nel.EpochArray([[0, 0.25], [0.5, 1]])], pos)


def test_malformed_backend_results_are_rejected():
    class BadModel(TwoStates):
        def decode_latent(self, y):
            return {"posterior_latent_marg": np.ones((4, 2))}

    with pytest.raises(ValueError, match="posterior"):
        compare(*recording(), model_factory=BadModel)


def test_one_target_with_no_training_spikes_has_unit_gain():
    bst, pos = recording(x=[0.0] * 8)
    bst.data[0, :4] = 0
    result = compare(bst, pos)
    np.testing.assert_array_equal(result.gain[1], [1, 1])
    np.testing.assert_allclose(result.spatial_hz[1], 1e-3)
    assert result.bits_per_spike[1] == 0
