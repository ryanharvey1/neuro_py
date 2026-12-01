import numpy as np
import pytest

from neuro_py.lfp.theta_cycles import _detect_bycycle_features, get_theta_channel


def test_native_theta_cycle_detector_returns_saved_feature_columns() -> None:
    fs = 1_000.0
    times = np.arange(0, 5, 1 / fs)
    signal = np.sin(2 * np.pi * 8 * times)
    thresholds = {
        "amp_fraction": 0.1,
        "amp_consistency": 0.4,
        "period_consistency": 0.5,
        "monotonicity": 0.6,
        "min_n_cycles": 3,
    }

    features = _detect_bycycle_features(signal, fs, (6, 10), thresholds)

    assert {"sample_peak", "sample_last_trough", "band_amp", "is_burst"}.issubset(
        features.columns
    )
    assert features["sample_peak"].is_monotonic_increasing
    assert features["is_burst"].any()


def test_native_theta_cycle_detector_matches_bycycle_1_2_golden_features() -> None:
    """Regression fixture generated with Bycycle 1.2.0 on a deterministic trace."""
    fs = 1_000.0
    times = np.arange(0, 2, 1 / fs)
    signal = np.sin(2 * np.pi * 8 * times) + 0.15 * np.sin(2 * np.pi * 17 * times)
    thresholds = {
        "amp_fraction": 0.1,
        "amp_consistency": 0.4,
        "period_consistency": 0.5,
        "monotonicity": 0.6,
        "min_n_cycles": 3,
    }

    features = _detect_bycycle_features(signal, fs, (6, 10), thresholds)

    np.testing.assert_array_equal(
        features["sample_peak"].head(6).to_numpy(), [150, 285, 413, 536, 658, 781]
    )
    np.testing.assert_array_equal(
        features["sample_last_trough"].head(6).to_numpy(),
        [97, 219, 342, 464, 587, 715],
    )
    np.testing.assert_allclose(
        features["band_amp"].head(6).to_numpy(),
        [0.967221, 1.000108, 1.000042, 1.000017, 1.000004, 1.0],
        atol=1e-6,
    )
    np.testing.assert_array_equal(
        features["is_burst"].head(6).to_numpy(),
        [False, False, True, True, True, True],
    )


def test_theta_channel_uses_zero_based_brain_regions_and_excludes_bad_channels(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from neuro_py.lfp.theta_cycles import loading

    monkeypatch.setattr(
        loading,
        "load_brain_regions",
        lambda _: {
            "CA1so": {"channels": np.array([0, 2, 4], dtype=np.uint8)},
            "CA1sp": {"channels": np.array([1], dtype=np.uint8)},
        },
    )
    monkeypatch.setattr(
        loading, "load_channel_tags", lambda _: {"Bad": {"channels": [3]}}
    )

    assert get_theta_channel("session") == 0
    assert get_theta_channel("session", preferred=4) == 4
    assert get_theta_channel("session", preferred=2) is None
    assert get_theta_channel("session", preferred=1) is None


def test_theta_channel_converts_matlab_tags_once(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from neuro_py.lfp.theta_cycles import loading

    monkeypatch.setattr(loading, "load_brain_regions", lambda _: None)
    monkeypatch.setattr(
        loading, "load_channel_tags", lambda _: {"CA1so": {"channels": 1}}
    )

    assert get_theta_channel("session") == 0


def test_theta_channel_falls_back_when_matlab_channel_tags_are_empty(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from neuro_py.lfp.theta_cycles import loading

    monkeypatch.setattr(
        loading, "load_brain_regions", lambda _: {"CA1so": {"channels": 2}}
    )
    monkeypatch.setattr(loading, "load_channel_tags", lambda _: np.empty((0, 0)))

    assert get_theta_channel("session", preferred=2) == 2
