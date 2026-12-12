import numpy as np
import pytest
from scipy.ndimage import gaussian_filter

from neuro_py.process.peri_event import joint_peth


@pytest.mark.parametrize("smooth_std", [0, 1])
def test_joint_peth_uses_only_paired_finite_events(smooth_std):
    peth_1 = np.array([[1, 3], [100, np.nan], [40, 30], [2, 4], [np.inf, 8]])
    peth_2 = np.array([[4, 2, 3], [5, 8, 7], [-np.inf, 1, 1], [1, 4, 2], [6, 8, 5]])

    joint, expected, difference = joint_peth(peth_1, peth_2, smooth_std=smooth_std)

    kept_1, kept_2 = peth_1[[0, 3]], peth_2[[0, 3]]
    joint_ref = np.sqrt(gaussian_filter(kept_1.T @ kept_2 / 2, smooth_std))
    expected_ref = np.sqrt(
        gaussian_filter(np.outer(kept_1.mean(axis=0), kept_2.mean(axis=0)), smooth_std)
    )
    np.testing.assert_allclose(joint, joint_ref)
    np.testing.assert_allclose(expected, expected_ref)
    np.testing.assert_allclose(difference, joint_ref - expected_ref)


@pytest.mark.parametrize(
    ("peth_1", "peth_2"),
    [
        (np.array([[1, 2], [np.nan, 3]]), np.array([[4, np.inf], [5, 6]])),
        (np.empty((0, 2)), np.empty((0, 3))),
    ],
)
def test_joint_peth_requires_a_finite_event_pair(peth_1, peth_2):
    with pytest.raises(ValueError, match="at least one finite event pair"):
        joint_peth(peth_1, peth_2)


def test_joint_peth_preserves_float32_outputs_for_finite_inputs():
    peth_1 = np.array([[1, 3], [2, 4]], dtype=np.float32)
    peth_2 = np.array([[4, 2, 3], [1, 4, 2]], dtype=np.float32)

    joint, expected, difference = joint_peth(peth_1, peth_2, smooth_std=0)

    assert joint.dtype == expected.dtype == difference.dtype == np.dtype(np.float32)
    np.testing.assert_array_equal(joint, np.sqrt(peth_1.T @ peth_2 / 2))
    np.testing.assert_array_equal(
        expected, np.sqrt(np.outer(peth_1.mean(axis=0), peth_2.mean(axis=0)))
    )
