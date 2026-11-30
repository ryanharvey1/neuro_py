import os
import tempfile
import warnings
from unittest.mock import patch

import nelpy as nel
import numpy as np
import pandas as pd
import pytest
import scipy.io as sio
from numpy.typing import NDArray

from neuro_py.io.loading import (
    LFPLoader,
    VirtualConcatenatedDat,
    load_all_cell_metrics,
    load_animal_behavior,
    load_barrage_events,
    load_basic_data,
    load_brain_regions,
    load_cell_metrics,
    load_channel_tags,
    load_deepSuperficialfromRipple,
    load_dentate_spikes,
    load_emg,
    load_epoch,
    load_events,
    load_extracellular_metadata,
    load_ied_events,
    load_manipulation,
    load_mua_events,
    load_position,
    load_probe_layout,
    load_ripples_events,
    load_SleepState_states,
    load_spikes,
    load_SWRunitMetrics,
    load_theta_cycles,
    load_theta_rem_shift,
    load_trials,
    loadLFP,
    loadXML,
)


def test_add_manual_events_lazy_export():
    """The lazy io package export should expose the manual-event helper."""
    import neuro_py.io as nio

    df = pd.DataFrame({"start": [0.0], "stop": [2.0], "peaks": [1.0]})

    result = nio.add_manual_events(df, [4.0])

    assert list(result["peaks"]) == [1.0, 4.0]
    assert result.loc[1, "start"] == 3.0
    assert result.loc[1, "stop"] == 5.0


# test load_trials
def test_load_trials_file_not_found():
    """Test that the function returns an empty DataFrame and issues a warning when the file does not exist."""
    basepath = "/fake/path"

    with warnings.catch_warnings(record=True) as w:
        result = load_trials(basepath)

        # Check that the result is an empty DataFrame
        assert result.empty
        # Check that a warning was issued
        assert len(w) == 1
        assert "file does not exist" in str(w[0].message)


def test_load_trials_no_trials_key():
    """Test that the function returns an empty DataFrame and issues a warning when the 'trials' key is not found."""
    basepath = "/fake/path"

    # Mock the file existence and the loadmat function
    with (
        patch("os.path.exists", return_value=True),
        patch("scipy.io.loadmat", return_value={"behavior": {}}),
    ):
        with warnings.catch_warnings(record=True) as w:
            result = load_trials(basepath)

            # Check that the result is an empty DataFrame
            assert result.empty
            # Check that a warning was issued
            assert len(w) == 1
            assert "trials not found in file" in str(w[0].message)


def test_load_trials_current_standard():
    """Test that the function correctly loads trials following the current standard."""
    basepath = "/fake/path"

    # Mock data following the current standard
    mock_data = {
        "behavior": {
            "trials": {
                "starts": [1.0, 2.0, 3.0],
                "stops": [1.5, 2.5, 3.5],
                "stateName": ["A", "B", "C"],
            }
        }
    }

    # Mock the file existence and the loadmat function
    with (
        patch("os.path.exists", return_value=True),
        patch("scipy.io.loadmat", return_value=mock_data),
    ):
        result = load_trials(basepath)

        # Check that the result is a DataFrame with the correct columns and data
        assert isinstance(result, pd.DataFrame)
        assert list(result.columns) == ["startTime", "stopTime", "trialsID"]
        assert result["startTime"].tolist() == [1.0, 2.0, 3.0]
        assert result["stopTime"].tolist() == [1.5, 2.5, 3.5]
        assert result["trialsID"].tolist() == ["A", "B", "C"]


@pytest.mark.parametrize(
    "trials",
    [
        np.array([[1.0, 2.0]]),
        {"start": np.array([1.0]), "stop": np.array([2.0])},
        {"starts": np.array([1.0]), "stops": np.array([2.0])},
    ],
    ids=["interval_matrix", "start_stop", "starts_stops"],
)
def test_load_animal_behavior_basic(
    trials: NDArray[np.float64] | dict[str, NDArray[np.float64]],
) -> None:
    """Test basic successful loading of animal behavior data."""
    with tempfile.TemporaryDirectory() as temp_dir:
        basepath = os.path.join(temp_dir, "session_behavior")
        basename = os.path.basename(basepath)

        behavior = {
            "timestamps": np.array([0.0, 1.0, 2.0, 3.0]),
            "position": {
                "x": np.array([0.0, 1.0, 2.0, 3.0]),
                "y": np.array([0.0, 1.0, 0.0, 1.0]),
                "z": np.array([0.0, 0.0, 0.0, 0.0]),
            },
            "linearized": np.array([0.0, 1.0, 2.0, 3.0]),
            "trials": trials,
            "states": np.array([[0, 1], [1, 0], [0, 1], [1, 0]]),
        }

        create_temp_mat_file(
            basepath,
            {
                f"{basename}.animal.behavior.mat": {"behavior": behavior},
                f"{basename}.session.mat": {
                    "session": {
                        "epochs": [
                            {
                                "name": "task",
                                "startTime": 0.0,
                                "stopTime": 3.0,
                                "environment": "box",
                            }
                        ]
                    }
                },
            },
        )

        df = load_animal_behavior(basepath)

        assert not df.empty
        for col in [
            "time",
            "x",
            "y",
            "z",
            "linearized",
            "speed",
            "acceleration",
            "epochs",
            "environment",
        ]:
            assert col in df.columns

        assert "states" not in df.columns
        assert (df["epochs"] == "task").all()
        assert (df["environment"] == "box").all()
        np.testing.assert_array_equal(df["trials"], [np.nan, 0, 0, np.nan])


def test_load_animal_behavior_filters_random_fields():
    """Test that random/invalid fields are filtered out from behavior payloads."""
    with tempfile.TemporaryDirectory() as temp_dir:
        basepath = os.path.join(temp_dir, "session_behavior_extra")
        basename = os.path.basename(basepath)

        behavior = {
            "timestamps": np.array([0.0, 1.0, 2.0, 3.0]),
            "position": {
                "x": np.array([0.0, 1.0, 2.0, 3.0]),
                "y": np.array([0.0, 1.0, 0.0, 1.0]),
            },
            "linearized": np.array([0.0, 1.0, 2.0, 3.0]),
            "trials": np.array([[1.0, 2.0]]),
            "notes": "freeform text",
            "random_dict": {"foo": 1, "bar": 2},
            "empty_array": np.array([]),
            "wrong_len": np.array([1.0, 2.0]),
            "two_d": np.array([[1, 2], [3, 4], [5, 6], [7, 8]]),
        }

        create_temp_mat_file(
            basepath,
            {
                f"{basename}.animal.behavior.mat": {"behavior": behavior},
                f"{basename}.session.mat": {
                    "session": {
                        "epochs": [
                            {
                                "name": "task",
                                "startTime": 0.0,
                                "stopTime": 3.0,
                                "environment": "box",
                            }
                        ]
                    }
                },
            },
        )

        df = load_animal_behavior(basepath)

        assert not df.empty
        assert "random_dict" not in df.columns
        assert "wrong_len" not in df.columns
        assert "two_d" not in df.columns
        assert "empty_array" not in df.columns
    assert "notes" in df.columns
    assert (df["epochs"] == "task").all()


def test_load_animal_behavior_skips_ragged_metadata(monkeypatch):
    """Ragged v7.3 metadata is not mistaken for a sample-aligned column."""
    data = {
        "behavior": {
            "timestamps": np.array([0.0, 1.0, 2.0]),
            "speed": np.array([1.0, 2.0, 3.0]),
            "notes": [np.array(["first"]), np.array(["second", "third"])],
        }
    }
    monkeypatch.setattr("glob.glob", lambda _: ["behavior.mat"])
    monkeypatch.setattr("neuro_py.io.loading.load_mat", lambda _: data)
    monkeypatch.setattr(
        "neuro_py.io.loading.load_epoch",
        lambda _: pd.DataFrame(
            {
                "name": ["task"],
                "startTime": [0.0],
                "stopTime": [2.0],
                "environment": ["linear"],
            }
        ),
    )

    df = load_animal_behavior("session")

    assert df["speed"].tolist() == [1.0, 2.0, 3.0]
    assert "notes" not in df.columns


@pytest.mark.parametrize("malformed", [False, True])
@pytest.mark.parametrize("spatial_series", [False, True])
def test_load_animal_behavior_distinguishes_position_metadata(
    tmp_path, malformed, spatial_series
):
    """Skip metadata and empty coordinates, and reject malformed coordinates."""
    basename = tmp_path.name
    position = {
        "x": np.array([1.0, 2.0]),
        "y": np.array([3.0, 4.0]),
        "z": np.empty(0),
        "linearized": np.ones((2, 2)) if malformed else np.array([1.0, np.nan]),
        "polar_rho": np.array([5.0, 6.0]),
        "BodyPart": np.array(
            [["x y", "RightLED"], ["x1 y1", "LeftLED"]], dtype=object
        ),
        "other_metadata": np.array([1.0, 2.0, 3.0]),
        "x2_point": np.array([5.0, 6.0]),
    }
    behavior = {"timestamps": np.array([0.0, 1.0])}
    if spatial_series:
        behavior["SpatialSeries"] = {"position": position}
    else:
        behavior["position"] = position
    create_temp_mat_file(
        str(tmp_path),
        {
            f"{basename}.animal.behavior.mat": {"behavior": behavior},
            f"{basename}.session.mat": {
                "session": {
                    "epochs": [{"name": "task", "startTime": 0.0, "stopTime": 1.0}]
                }
            },
        },
    )

    if malformed:
        with pytest.raises(ValueError, match=r"position\.linearized"):
            load_animal_behavior(str(tmp_path))
        return

    df = load_animal_behavior(str(tmp_path))

    assert "BodyPart" not in df.columns
    assert "other_metadata" not in df.columns
    assert "x2_point" not in df.columns
    assert "z" not in df.columns
    np.testing.assert_array_equal(df["time"], [0.0, 1.0])
    np.testing.assert_array_equal(df["linearized"], [1.0, np.nan])
    np.testing.assert_array_equal(df["polar_rho"], [5.0, 6.0])


def test_load_animal_behavior_filters_scalar_arrays():
    """Test that 0-D (scalar) arrays are retained as metadata without errors."""
    with tempfile.TemporaryDirectory() as temp_dir:
        basepath = os.path.join(temp_dir, "session_scalar")
        basename = os.path.basename(basepath)

        behavior = {
            "timestamps": np.array([0.0, 1.0, 2.0, 3.0]),
            "position": {
                "x": np.array([0.0, 1.0, 2.0, 3.0]),
                "y": np.array([0.0, 1.0, 0.0, 1.0]),
            },
            "linearized": np.array([0.0, 1.0, 2.0, 3.0]),
            "scalar_metadata": np.array(42.0),  # 0-D array
            "another_scalar": np.array(3.14),  # Another 0-D array
        }

        create_temp_mat_file(
            basepath,
            {
                f"{basename}.animal.behavior.mat": {"behavior": behavior},
                f"{basename}.session.mat": {
                    "session": {
                        "epochs": [
                            {
                                "name": "task",
                                "startTime": 0.0,
                                "stopTime": 3.0,
                                "environment": "box",
                            }
                        ]
                    }
                },
            },
        )

        # Should not raise TypeError when encountering 0-D arrays
        df = load_animal_behavior(basepath)

        assert not df.empty
        assert "scalar_metadata" in df.columns
        assert "another_scalar" in df.columns
        assert "x" in df.columns
        assert len(df) == 4


def test_load_animal_behavior_spatialseries_fields():
    """Test SpatialSeries parsing for position, pupil, and orientation."""
    with tempfile.TemporaryDirectory() as temp_dir:
        basepath = os.path.join(temp_dir, "session_spatialseries")
        basename = os.path.basename(basepath)

        behavior = {
            "timestamps": np.array([0.0, 1.0, 2.0, 3.0]),
            "SpatialSeries": {
                "position": {
                    "x": np.array([0.0, 1.0, 2.0, 3.0]),
                    "y": np.array([0.0, 1.0, 0.0, 1.0]),
                    "units": "cm",
                    "resolution": 0.1,
                    "coordinateSystem": "cartesian",
                },
                "pupil": {
                    "x": np.array([1.0, 1.1, 1.2, 1.3]),
                    "y": np.array([2.0, 2.1, 2.2, 2.3]),
                    "diameter": np.array([0.5, 0.6, 0.7, 0.8]),
                    "units": "px",
                },
                "orientation": {
                    "x": np.array([0.1, 0.2, 0.3, 0.4]),
                    "y": np.array([0.2, 0.3, 0.4, 0.5]),
                    "z": np.array([0.3, 0.4, 0.5, 0.6]),
                    "w": np.array([0.9, 0.9, 0.9, 0.9]),
                    "units": "radians",
                },
            },
        }

        create_temp_mat_file(
            basepath,
            {
                f"{basename}.animal.behavior.mat": {"behavior": behavior},
                f"{basename}.session.mat": {
                    "session": {
                        "epochs": [
                            {
                                "name": "task",
                                "startTime": 0.0,
                                "stopTime": 3.0,
                                "environment": "box",
                            }
                        ]
                    }
                },
            },
        )

        df = load_animal_behavior(basepath)

        assert not df.empty
        assert "x" in df.columns
        assert "y" in df.columns
        assert "pupil_x" in df.columns
        assert "pupil_y" in df.columns
        assert "pupil_diameter" in df.columns
        assert "orientation_x" in df.columns
        assert "orientation_y" in df.columns
        assert "orientation_z" in df.columns
        assert "orientation_w" in df.columns


def test_load_animal_behavior_fails_on_overwrite():
    """Ensure loader raises when a column would be overwritten."""
    with tempfile.TemporaryDirectory() as temp_dir:
        basepath = os.path.join(temp_dir, "session_overwrite")
        basename = os.path.basename(basepath)

        behavior = {
            "timestamps": np.array([0.0, 1.0, 2.0, 3.0]),
            "position": {
                "x": np.array([0.0, 1.0, 2.0, 3.0]),
                "y": np.array([0.0, 1.0, 0.0, 1.0]),
            },
            "SpatialSeries": {
                "position": {
                    "x": np.array([10.0, 11.0, 12.0, 13.0]),
                    "y": np.array([10.0, 11.0, 10.0, 11.0]),
                }
            },
        }

        create_temp_mat_file(
            basepath,
            {
                f"{basename}.animal.behavior.mat": {"behavior": behavior},
                f"{basename}.session.mat": {
                    "session": {
                        "epochs": [
                            {
                                "name": "task",
                                "startTime": 0.0,
                                "stopTime": 3.0,
                                "environment": "box",
                            }
                        ]
                    }
                },
            },
        )

        with pytest.raises(ValueError, match="already exists"):
            load_animal_behavior(basepath)


def test_load_animal_behavior_stress_missing_position_keys():
    """Stress test: handle missing position coordinate keys."""
    with tempfile.TemporaryDirectory() as temp_dir:
        basepath = os.path.join(temp_dir, "session_missing_pos")
        basename = os.path.basename(basepath)

        # Missing 'y' coordinate
        behavior = {
            "timestamps": np.array([0.0, 1.0, 2.0, 3.0]),
            "position": {
                "x": np.array([0.0, 1.0, 2.0, 3.0]),
                "z": np.array([0.0, 0.0, 0.0, 0.0]),
            },
            "linearized": np.array([0.0, 1.0, 2.0, 3.0]),
        }

        create_temp_mat_file(
            basepath,
            {
                f"{basename}.animal.behavior.mat": {"behavior": behavior},
                f"{basename}.session.mat": {
                    "session": {
                        "epochs": [{"name": "task", "startTime": 0.0, "stopTime": 3.0}]
                    }
                },
            },
        )

        df = load_animal_behavior(basepath)

        assert not df.empty
        assert "x" in df.columns
        assert "z" in df.columns
        assert "y" not in df.columns
        assert len(df) == 4


def test_load_animal_behavior_stress_empty_position_dict():
    """Stress test: handle empty position dictionary."""
    with tempfile.TemporaryDirectory() as temp_dir:
        basepath = os.path.join(temp_dir, "session_empty_pos")
        basename = os.path.basename(basepath)

        behavior = {
            "timestamps": np.array([0.0, 1.0, 2.0, 3.0]),
            "position": {},  # Empty position dict
            "linearized": np.array([0.0, 1.0, 2.0, 3.0]),
        }

        create_temp_mat_file(
            basepath,
            {
                f"{basename}.animal.behavior.mat": {"behavior": behavior},
                f"{basename}.session.mat": {
                    "session": {
                        "epochs": [{"name": "task", "startTime": 0.0, "stopTime": 3.0}]
                    }
                },
            },
        )

        df = load_animal_behavior(basepath)

        assert not df.empty
        assert "time" in df.columns
        assert "linearized" in df.columns


def test_load_animal_behavior_stress_mismatched_lengths():
    """Stress test: handle fields with mismatched array lengths."""
    with tempfile.TemporaryDirectory() as temp_dir:
        basepath = os.path.join(temp_dir, "session_mismatch")
        basename = os.path.basename(basepath)

        behavior = {
            "timestamps": np.array([0.0, 1.0, 2.0, 3.0]),
            "position": {
                "x": np.array([0.0, 1.0, 2.0, 3.0]),
                "y": np.array([0.0, 1.0, 0.0, 1.0]),
            },
            "linearized": np.array([0.0, 1.0, 2.0, 3.0]),
            "speed": np.array([0.1, 0.2, 0.3]),  # Wrong length
            "acceleration": np.array(
                [0.01, 0.02, 0.03, 0.04, 0.05]
            ),  # Also wrong length
        }

        create_temp_mat_file(
            basepath,
            {
                f"{basename}.animal.behavior.mat": {"behavior": behavior},
                f"{basename}.session.mat": {
                    "session": {
                        "epochs": [{"name": "task", "startTime": 0.0, "stopTime": 3.0}]
                    }
                },
            },
        )

        df = load_animal_behavior(basepath)

        # Wrong length fields should be ignored, but speed is calculated from x,y so it will be present
        assert "speed" in df.columns  # Calculated from position
        assert "acceleration" in df.columns  # Calculated from speed


def test_load_animal_behavior_stress_multidimensional_arrays():
    """Stress test: reject multidimensional arrays that aren't position."""
    with tempfile.TemporaryDirectory() as temp_dir:
        basepath = os.path.join(temp_dir, "session_multidim")
        basename = os.path.basename(basepath)

        behavior = {
            "timestamps": np.array([0.0, 1.0, 2.0, 3.0]),
            "position": {
                "x": np.array([0.0, 1.0, 2.0, 3.0]),
                "y": np.array([0.0, 1.0, 0.0, 1.0]),
            },
            "bad_2d": np.array([[1, 2], [3, 4], [5, 6], [7, 8]]),
            "bad_3d": np.ones((4, 2, 3)),
        }

        create_temp_mat_file(
            basepath,
            {
                f"{basename}.animal.behavior.mat": {"behavior": behavior},
                f"{basename}.session.mat": {
                    "session": {
                        "epochs": [{"name": "task", "startTime": 0.0, "stopTime": 3.0}]
                    }
                },
            },
        )

        df = load_animal_behavior(basepath)

        assert not df.empty
        assert "bad_2d" not in df.columns
        assert "bad_3d" not in df.columns
        assert "x" in df.columns


def test_load_animal_behavior_stress_nan_values():
    """Stress test: handle NaN values in arrays."""
    with tempfile.TemporaryDirectory() as temp_dir:
        basepath = os.path.join(temp_dir, "session_nan")
        basename = os.path.basename(basepath)

        behavior = {
            "timestamps": np.array([0.0, 1.0, 2.0, 3.0]),
            "position": {
                "x": np.array([0.0, np.nan, 2.0, 3.0]),
                "y": np.array([np.nan, 1.0, np.nan, 1.0]),
            },
            "linearized": np.array([0.0, 1.0, np.nan, 3.0]),
        }

        create_temp_mat_file(
            basepath,
            {
                f"{basename}.animal.behavior.mat": {"behavior": behavior},
                f"{basename}.session.mat": {
                    "session": {
                        "epochs": [{"name": "task", "startTime": 0.0, "stopTime": 3.0}]
                    }
                },
            },
        )

        df = load_animal_behavior(basepath)

        assert not df.empty
        assert len(df) == 4
        assert df["x"].isna().sum() == 1
        assert df["y"].isna().sum() == 2


def test_load_animal_behavior_stress_all_nan_column():
    """Stress test: handle columns that are entirely NaN."""
    with tempfile.TemporaryDirectory() as temp_dir:
        basepath = os.path.join(temp_dir, "session_all_nan")
        basename = os.path.basename(basepath)

        behavior = {
            "timestamps": np.array([0.0, 1.0, 2.0, 3.0]),
            "position": {
                "x": np.array([0.0, 1.0, 2.0, 3.0]),
                "y": np.array([np.nan, np.nan, np.nan, np.nan]),
            },
            "linearized": np.array([0.0, 1.0, 2.0, 3.0]),
        }

        create_temp_mat_file(
            basepath,
            {
                f"{basename}.animal.behavior.mat": {"behavior": behavior},
                f"{basename}.session.mat": {
                    "session": {
                        "epochs": [{"name": "task", "startTime": 0.0, "stopTime": 3.0}]
                    }
                },
            },
        )

        df = load_animal_behavior(basepath)

        assert not df.empty
        assert "y" in df.columns
        assert df["y"].isna().all()


def test_load_animal_behavior_stress_inf_values():
    """Stress test: handle infinity values in arrays."""
    with tempfile.TemporaryDirectory() as temp_dir:
        basepath = os.path.join(temp_dir, "session_inf")
        basename = os.path.basename(basepath)

        behavior = {
            "timestamps": np.array([0.0, 1.0, 2.0, 3.0]),
            "position": {
                "x": np.array([0.0, np.inf, 2.0, 3.0]),
                "y": np.array([-np.inf, 1.0, 0.0, 1.0]),
            },
            "linearized": np.array([0.0, 1.0, 2.0, np.inf]),
        }

        create_temp_mat_file(
            basepath,
            {
                f"{basename}.animal.behavior.mat": {"behavior": behavior},
                f"{basename}.session.mat": {
                    "session": {
                        "epochs": [{"name": "task", "startTime": 0.0, "stopTime": 3.0}]
                    }
                },
            },
        )

        # Suppress expected RuntimeWarning from numpy operations with inf values
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            df = load_animal_behavior(basepath)

        assert not df.empty
        assert np.isinf(df["x"].iloc[1])
        assert np.isinf(df["y"].iloc[0])


def test_load_animal_behavior_stress_integer_arrays():
    """Stress test: handle integer arrays gracefully."""
    with tempfile.TemporaryDirectory() as temp_dir:
        basepath = os.path.join(temp_dir, "session_int")
        basename = os.path.basename(basepath)

        behavior = {
            "timestamps": np.array([0, 1, 2, 3], dtype=np.int32),
            "position": {
                "x": np.array([0, 1, 2, 3], dtype=np.int16),
                "y": np.array([0, 1, 0, 1], dtype=np.int64),
            },
            "linearized": np.array([0, 1, 2, 3], dtype=np.int32),
        }

        create_temp_mat_file(
            basepath,
            {
                f"{basename}.animal.behavior.mat": {"behavior": behavior},
                f"{basename}.session.mat": {
                    "session": {
                        "epochs": [{"name": "task", "startTime": 0, "stopTime": 3}]
                    }
                },
            },
        )

        df = load_animal_behavior(basepath)

        assert not df.empty
        assert len(df) == 4
        assert "x" in df.columns


def test_load_animal_behavior_stress_very_large_array():
    """Stress test: handle very large behavior arrays."""
    with tempfile.TemporaryDirectory() as temp_dir:
        basepath = os.path.join(temp_dir, "session_large")
        basename = os.path.basename(basepath)

        n_samples = 100000
        behavior = {
            "timestamps": np.linspace(0, 1000, n_samples),
            "position": {
                "x": np.sin(np.linspace(0, 10 * np.pi, n_samples)),
                "y": np.cos(np.linspace(0, 10 * np.pi, n_samples)),
            },
            "linearized": np.linspace(0, 100, n_samples),
        }

        create_temp_mat_file(
            basepath,
            {
                f"{basename}.animal.behavior.mat": {"behavior": behavior},
                f"{basename}.session.mat": {
                    "session": {
                        "epochs": [
                            {"name": "task", "startTime": 0.0, "stopTime": 1000.0}
                        ]
                    }
                },
            },
        )

        df = load_animal_behavior(basepath)

        assert len(df) == n_samples
        assert "speed" in df.columns  # Should be calculated
        assert "acceleration" in df.columns


def test_load_animal_behavior_stress_nested_position_structures():
    """Stress test: handle deeply nested position structures."""
    with tempfile.TemporaryDirectory() as temp_dir:
        basepath = os.path.join(temp_dir, "session_nested")
        basename = os.path.basename(basepath)

        behavior = {
            "timestamps": np.array([0.0, 1.0, 2.0, 3.0]),
            "position": {
                "x": np.array([0.0, 1.0, 2.0, 3.0]),
                "y": np.array([0.0, 1.0, 0.0, 1.0]),
                "nested_pos": {"a": 1, "b": 2},  # Nested dict in position
            },
            "linearized": np.array([0.0, 1.0, 2.0, 3.0]),
        }

        create_temp_mat_file(
            basepath,
            {
                f"{basename}.animal.behavior.mat": {"behavior": behavior},
                f"{basename}.session.mat": {
                    "session": {
                        "epochs": [{"name": "task", "startTime": 0.0, "stopTime": 3.0}]
                    }
                },
            },
        )

        df = load_animal_behavior(basepath)

        assert not df.empty
        assert "x" in df.columns
        assert "nested_pos" not in df.columns  # Nested dicts should be skipped


def test_load_animal_behavior_stress_special_string_values():
    """Stress test: handle special string values in fields."""
    with tempfile.TemporaryDirectory() as temp_dir:
        basepath = os.path.join(temp_dir, "session_strings")
        basename = os.path.basename(basepath)

        behavior = {
            "timestamps": np.array([0.0, 1.0, 2.0, 3.0]),
            "position": {
                "x": np.array([0.0, 1.0, 2.0, 3.0]),
                "y": np.array([0.0, 1.0, 0.0, 1.0]),
            },
            "linearized": np.array([0.0, 1.0, 2.0, 3.0]),
            "notes": "Test with special chars: !@#$%^&*()",
            "unicode_field": "Test with unicode: αβγδε",
        }

        create_temp_mat_file(
            basepath,
            {
                f"{basename}.animal.behavior.mat": {"behavior": behavior},
                f"{basename}.session.mat": {
                    "session": {
                        "epochs": [{"name": "task", "startTime": 0.0, "stopTime": 3.0}]
                    }
                },
            },
        )

        df = load_animal_behavior(basepath)

        assert not df.empty
        assert "notes" in df.columns
        assert "unicode_field" in df.columns


def test_load_animal_behavior_stress_zero_length_arrays():
    """Stress test: handle zero-length arrays."""
    with tempfile.TemporaryDirectory() as temp_dir:
        basepath = os.path.join(temp_dir, "session_zero_len")
        basename = os.path.basename(basepath)

        behavior = {
            "timestamps": np.array([]),
            "position": {
                "x": np.array([]),
                "y": np.array([]),
            },
            "linearized": np.array([]),
        }

        create_temp_mat_file(
            basepath,
            {
                f"{basename}.animal.behavior.mat": {"behavior": behavior},
                f"{basename}.session.mat": {
                    "session": {
                        "epochs": [{"name": "task", "startTime": 0.0, "stopTime": 3.0}]
                    }
                },
            },
        )

        df = load_animal_behavior(basepath)

        assert df.empty or len(df) == 0


def test_load_animal_behavior_stress_single_sample():
    """Stress test: handle single sample behavior data gracefully."""
    with tempfile.TemporaryDirectory() as temp_dir:
        basepath = os.path.join(temp_dir, "session_single")
        basename = os.path.basename(basepath)

        behavior = {
            "timestamps": np.array([0.0]),
            "position": {
                "x": np.array([0.0]),
                "y": np.array([0.0]),
            },
            "linearized": np.array([0.0]),
        }

        create_temp_mat_file(
            basepath,
            {
                f"{basename}.animal.behavior.mat": {"behavior": behavior},
                f"{basename}.session.mat": {
                    "session": {
                        "epochs": [{"name": "task", "startTime": 0.0, "stopTime": 1.0}]
                    }
                },
            },
        )

        df = load_animal_behavior(basepath)

        assert len(df) == 1
        np.testing.assert_array_equal(df["time"], [0.0])
        np.testing.assert_array_equal(df["x"], [0.0])


def test_load_animal_behavior_stress_duplicate_trials():
    """Stress test: handle overlapping and duplicate trial intervals."""
    with tempfile.TemporaryDirectory() as temp_dir:
        basepath = os.path.join(temp_dir, "session_dup_trials")
        basename = os.path.basename(basepath)

        behavior = {
            "timestamps": np.array([0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0]),
            "position": {
                "x": np.array([0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0]),
                "y": np.array([0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0]),
            },
            "linearized": np.array([0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0]),
            "trials": np.array(
                [
                    [0.0, 1.0],
                    [0.5, 1.5],  # Overlapping
                    [1.0, 2.0],
                    [1.5, 2.5],  # Overlapping
                ]
            ),
        }

        create_temp_mat_file(
            basepath,
            {
                f"{basename}.animal.behavior.mat": {"behavior": behavior},
                f"{basename}.session.mat": {
                    "session": {
                        "epochs": [{"name": "task", "startTime": 0.0, "stopTime": 3.0}]
                    }
                },
            },
        )

        df = load_animal_behavior(basepath)

        assert len(df) == 7
        # Some timestamps will be in multiple trials
        assert "trials" in df.columns


def test_load_animal_behavior_stress_no_position_key():
    """Stress test: handle missing 'position' key entirely."""
    with tempfile.TemporaryDirectory() as temp_dir:
        basepath = os.path.join(temp_dir, "session_no_pos")
        basename = os.path.basename(basepath)

        behavior = {
            "timestamps": np.array([0.0, 1.0, 2.0, 3.0]),
            "linearized": np.array([0.0, 1.0, 2.0, 3.0]),
            "some_field": np.array([1, 2, 3, 4]),
        }

        create_temp_mat_file(
            basepath,
            {
                f"{basename}.animal.behavior.mat": {"behavior": behavior},
                f"{basename}.session.mat": {
                    "session": {
                        "epochs": [{"name": "task", "startTime": 0.0, "stopTime": 3.0}]
                    }
                },
            },
        )

        df = load_animal_behavior(basepath)

        assert not df.empty
        assert "time" in df.columns
        assert "linearized" in df.columns


def test_load_animal_behavior_stress_mixed_data_types():
    """Stress test: handle mixed data types in position dict."""
    with tempfile.TemporaryDirectory() as temp_dir:
        basepath = os.path.join(temp_dir, "session_mixed")
        basename = os.path.basename(basepath)

        behavior = {
            "timestamps": np.array([0.0, 1.0, 2.0, 3.0]),
            "position": {
                "x": np.array([0.0, 1.0, 2.0, 3.0], dtype=np.float64),
                "y": np.array([0, 1, 0, 1], dtype=np.int32),
                "z": [0.0, 0.0, 0.0, 0.0],  # Python list instead of array
            },
            "linearized": np.array([0.0, 1.0, 2.0, 3.0]),
        }

        create_temp_mat_file(
            basepath,
            {
                f"{basename}.animal.behavior.mat": {"behavior": behavior},
                f"{basename}.session.mat": {
                    "session": {
                        "epochs": [{"name": "task", "startTime": 0.0, "stopTime": 3.0}]
                    }
                },
            },
        )

        df = load_animal_behavior(basepath)

        assert not df.empty
        assert "x" in df.columns
        assert "y" in df.columns


def test_load_animal_behavior_stress_no_epochs_file():
    """Stress test: handle missing epochs/session file gracefully."""
    with tempfile.TemporaryDirectory() as temp_dir:
        basepath = os.path.join(temp_dir, "session_no_epoch")
        basename = os.path.basename(basepath)

        behavior = {
            "timestamps": np.array([0.0, 1.0, 2.0, 3.0]),
            "position": {
                "x": np.array([0.0, 1.0, 2.0, 3.0]),
                "y": np.array([0.0, 1.0, 0.0, 1.0]),
            },
            "linearized": np.array([0.0, 1.0, 2.0, 3.0]),
        }

        # Only create behavior file, no session file
        create_temp_mat_file(
            basepath,
            {f"{basename}.animal.behavior.mat": {"behavior": behavior}},
        )

        # Suppress expected UserWarning about missing session file
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            df = load_animal_behavior(basepath)

        # Should still load behavior data even without epochs
        assert not df.empty
        assert "time" in df.columns
        assert "epochs" in df.columns  # Will be NaN


def test_load_animal_behavior_stress_negative_timestamps():
    """Stress test: handle negative timestamps."""
    with tempfile.TemporaryDirectory() as temp_dir:
        basepath = os.path.join(temp_dir, "session_neg_ts")
        basename = os.path.basename(basepath)

        behavior = {
            "timestamps": np.array([-2.0, -1.0, 0.0, 1.0]),
            "position": {
                "x": np.array([0.0, 1.0, 2.0, 3.0]),
                "y": np.array([0.0, 1.0, 0.0, 1.0]),
            },
            "linearized": np.array([0.0, 1.0, 2.0, 3.0]),
        }

        create_temp_mat_file(
            basepath,
            {
                f"{basename}.animal.behavior.mat": {"behavior": behavior},
                f"{basename}.session.mat": {
                    "session": {
                        "epochs": [{"name": "task", "startTime": -2.0, "stopTime": 1.0}]
                    }
                },
            },
        )

        df = load_animal_behavior(basepath)

        assert len(df) == 4
        assert df["time"].min() == -2.0


def test_load_animal_behavior_stress_unsorted_timestamps():
    """Stress test: handle unsorted/reverse-ordered timestamps."""
    with tempfile.TemporaryDirectory() as temp_dir:
        basepath = os.path.join(temp_dir, "session_unsorted")
        basename = os.path.basename(basepath)

        behavior = {
            "timestamps": np.array([3.0, 1.0, 0.0, 2.0]),  # Unsorted
            "position": {
                "x": np.array([3.0, 1.0, 0.0, 2.0]),
                "y": np.array([3.0, 1.0, 0.0, 2.0]),
            },
            "linearized": np.array([3.0, 1.0, 0.0, 2.0]),
        }

        create_temp_mat_file(
            basepath,
            {
                f"{basename}.animal.behavior.mat": {"behavior": behavior},
                f"{basename}.session.mat": {
                    "session": {
                        "epochs": [{"name": "task", "startTime": 0.0, "stopTime": 3.0}]
                    }
                },
            },
        )

        df = load_animal_behavior(basepath)

        # Should still load the data despite being unsorted
        assert len(df) == 4


def test_load_epoch_basic():
    """Test basic successful loading of epochs with missing columns filled."""
    with tempfile.TemporaryDirectory() as temp_dir:
        basepath = os.path.join(temp_dir, "session_epoch")
        basename = os.path.basename(basepath)

        create_temp_mat_file(
            basepath,
            {
                f"{basename}.session.mat": {
                    "session": {
                        "epochs": {
                            "name": "task",
                            "startTime": 0.0,
                            "stopTime": 3.0,
                        }
                    }
                }
            },
        )

        epoch_df = load_epoch(basepath)

        assert not epoch_df.empty
        for col in [
            "name",
            "startTime",
            "stopTime",
            "environment",
            "manipulation",
            "behavioralParadigm",
            "stimuli",
            "notes",
            "basepath",
        ]:
            assert col in epoch_df.columns
        assert epoch_df.name.iloc[0] == "task"
        assert epoch_df.basepath.iloc[0] == basepath


def test_load_epoch_with_distractor_fields():
    """Test that distractor fields are preserved when loading epochs."""
    with tempfile.TemporaryDirectory() as temp_dir:
        basepath = os.path.join(temp_dir, "session_epoch_extra")
        basename = os.path.basename(basepath)

        create_temp_mat_file(
            basepath,
            {
                f"{basename}.session.mat": {
                    "session": {
                        "epochs": [
                            {
                                "name": "sleep",
                                "startTime": 0.0,
                                "stopTime": 10.0,
                                "environment": "home",
                                "extraField": "ignore_me",
                                "weirdMetric": 123,
                            }
                        ]
                    }
                }
            },
        )

        epoch_df = load_epoch(basepath)

        assert not epoch_df.empty
        assert "extraField" in epoch_df.columns
        assert "weirdMetric" in epoch_df.columns
        assert epoch_df.extraField.iloc[0] == "ignore_me"
        assert epoch_df.weirdMetric.iloc[0] == 123


def test_load_cell_metrics_only_metrics():
    """Test loading cell metrics with only_metrics=True."""
    with tempfile.TemporaryDirectory() as temp_dir:
        basepath = os.path.join(temp_dir, "session_metrics")
        basename = os.path.basename(basepath)

        create_temp_mat_file(
            basepath,
            {
                f"{basename}.cell_metrics.cellinfo.mat": {
                    "cell_metrics": {
                        "UID": np.array([1, 2, 3], dtype="object"),
                        "putativeCellType": np.array(
                            ["Pyramidal", "Interneuron", "Pyramidal"], dtype="object"
                        ),
                        "brainRegion": np.array(["CA1", "CA3", "CA1"], dtype="object"),
                        "tags": {},
                        "spikes": {
                            "times": np.array(
                                [
                                    np.array([[1.0], [2.0]]),
                                    np.array([[3.0], [4.0]]),
                                    np.array([[5.0], [6.0]]),
                                ],
                                dtype="object",
                            )
                        },
                        "waveforms": {"filt": np.array([[[1, 2]], [[3, 4]], [[5, 6]]])},
                        "acg": {
                            "wide": np.array([[1, 2], [3, 4], [5, 6]]),
                            "narrow": np.array([[1, 2], [3, 4], [5, 6]]),
                            "log10": np.array([[1, 2], [3, 4], [5, 6]]),
                        },
                        "general": {
                            "basename": basename,
                            "cellCount": 3,
                            "animal": {
                                "sex": "male",
                                "species": "rat",
                                "strain": "long-evans",
                                "geneticLine": "WT",
                            },
                        },
                    }
                },
            },
        )

        df = load_cell_metrics(basepath, only_metrics=True)

        assert df is not None
        assert len(df) == 3
        assert "UID" in df.columns
        assert "putativeCellType" in df.columns
        assert "brainRegion" in df.columns
        assert "basename" in df.columns
        assert "basepath" in df.columns
        assert df.basepath.iloc[0] == basepath


def test_load_cell_metrics_with_data():
    """Test loading cell metrics with only_metrics=False returns data dict."""
    with tempfile.TemporaryDirectory() as temp_dir:
        basepath = os.path.join(temp_dir, "session_metrics_full")
        basename = os.path.basename(basepath)

        create_temp_mat_file(
            basepath,
            {
                f"{basename}.cell_metrics.cellinfo.mat": {
                    "cell_metrics": {
                        "UID": np.array([1, 2], dtype="object"),
                        "putativeCellType": np.array(
                            ["Pyramidal", "Interneuron"], dtype="object"
                        ),
                        "brainRegion": np.array(["CA1", "CA3"], dtype="object"),
                        "tags": {"Bad": np.array([])},
                        "spikes": {
                            "times": np.array(
                                [
                                    np.array([[1.0], [2.0]]),
                                    np.array([[3.0], [4.0]]),
                                ],
                                dtype="object",
                            )
                        },
                        "waveforms": {"filt": np.array([[[1, 2]], [[3, 4]]])},
                        "acg": {
                            "wide": np.array([[1, 2], [3, 4]]),
                            "narrow": np.array([[1, 2], [3, 4]]),
                            "log10": np.array([[1, 2], [3, 4]]),
                        },
                        "general": {
                            "basename": basename,
                            "cellCount": 2,
                            "animal": {
                                "sex": "male",
                                "species": "rat",
                                "strain": "long-evans",
                                "geneticLine": "WT",
                            },
                        },
                    }
                },
            },
        )

        df, data = load_cell_metrics(basepath, only_metrics=False)

        assert df is not None
        assert data is not None
        assert len(df) == 2
        assert isinstance(data, dict)
        assert "spikes" in data
        assert "waveforms" in data
        assert "acg_wide" in data
        assert len(data["spikes"]) == 2


def test_load_trials_old_standard():
    """Test that the function correctly loads trials following the old standard."""
    basepath = "/fake/path"

    # Mock data following the old standard
    mock_data = {
        "behavior": {
            "trials": [[1.0, 1.5], [2.0, 2.5], [3.0, 3.5]],
            "trialsID": ["A", "B", "C"],
        }
    }

    # Mock the file existence and the loadmat function
    with (
        patch("os.path.exists", return_value=True),
        patch("scipy.io.loadmat", return_value=mock_data),
    ):
        result = load_trials(basepath)

        # Check that the result is a DataFrame with the correct columns and data
        assert isinstance(result, pd.DataFrame)
        assert list(result.columns) == ["startTime", "stopTime", "trialsID"]
        assert result["startTime"].tolist() == [1.0, 2.0, 3.0]
        assert result["stopTime"].tolist() == [1.5, 2.5, 3.5]
        assert result["trialsID"].tolist() == ["A", "B", "C"]


def test_load_trials_old_standard_exception():
    """Test that the function handles exceptions when loading trials following the old standard."""
    basepath = "/fake/path"

    # Mock data that will cause an exception when trying to load the old standard
    mock_data = {
        "behavior": {
            "trials": [
                1.0,
                1.5,
            ],  # This will cause an exception when trying to convert to DataFrame
            "trialsID": ["A", "B"],
        }
    }

    # Mock the file existence and the loadmat function
    with (
        patch("os.path.exists", return_value=True),
        patch("scipy.io.loadmat", return_value=mock_data),
    ):
        result = load_trials(basepath)

        # Check that the result is a DataFrame with the correct columns and data
        assert isinstance(result, pd.DataFrame)
        assert list(result.columns) == ["startTime", "stopTime"]
        assert result["startTime"].tolist() == [1.0]
        assert result["stopTime"].tolist() == [1.5]


# test load_brain_regions
def test_load_brain_regions_file_not_found():
    """Test that the function returns an empty dict/DataFrame and issues a warning when the file does not exist."""
    basepath = "/fake/path"

    with warnings.catch_warnings(record=True):
        # Test for dict output
        result_dict = load_brain_regions(basepath, out_format="dict")
        assert result_dict == {}
        # assert len(w) == 1
        # assert "does not exist" in str(w[0].message)

        # Test for DataFrame output
        result_df = load_brain_regions(basepath, out_format="DataFrame")
        assert result_df.empty
        # assert len(w) == 2
        # assert "does not exist" in str(w[1].message)


def test_load_brain_regions_no_brain_regions_key():
    """Test that the function returns an empty dict/DataFrame and issues a warning when the 'brainRegions' key is not found."""
    basepath = "/fake/path"

    # Mock the file existence and the loadmat function
    with (
        patch("os.path.exists", return_value=True),
        patch("scipy.io.loadmat", return_value={"session": {}}),
    ):
        with warnings.catch_warnings(record=True):
            # Test for dict output
            result_dict = load_brain_regions(basepath, out_format="dict")
            assert result_dict == {}
            # assert len(w) == 1
            # assert "brainRegions not found in file" in str(w[0].message)

            # Test for DataFrame output
            result_df = load_brain_regions(basepath, out_format="DataFrame")
            assert result_df.empty
            # assert len(w) == 2
            # assert "brainRegions not found in file" in str(w[1].message)


def test_load_brain_regions_dict_output():
    """Test that the function correctly loads brain regions and returns a dictionary."""
    basepath = "/fake/path"

    # Mock data with brain regions
    mock_data = {
        "session": {
            "brainRegions": {
                "CA1": {
                    "channels": np.array([1, 2, 3]),
                    "electrodeGroups": np.array([17, 18]),
                },
                "Unknown": {
                    "channels": np.array([4, 5]),
                    "electrodeGroups": np.nan,
                },
            }
        }
    }

    # Mock the file existence, loadmat, and loadXML functions
    with (
        patch("os.path.exists", return_value=True),
        patch("scipy.io.loadmat", return_value=mock_data),
        patch(
            "neuro_py.io.loading.loadXML",
            return_value=(None, None, None, {0: [1, 2, 3], 1: [4, 5]}),
        ),
    ):
        result = load_brain_regions(basepath, out_format="dict")

        # Check that the result is a dictionary with the correct structure
        assert isinstance(result, dict)
        assert "CA1" in result
        assert "Unknown" in result
        assert np.array_equal(result["CA1"]["channels"], np.array([0, 1, 2]))
        assert np.array_equal(result["CA1"]["electrodeGroups"], np.array([17, 18]))
        assert np.array_equal(result["Unknown"]["channels"], np.array([3, 4]))
        assert np.isnan(result["Unknown"]["electrodeGroups"])


def test_load_brain_regions_dataframe_output():
    """Test that the function correctly loads brain regions and returns a DataFrame."""
    basepath = "/fake/path"

    # Mock data with brain regions
    mock_data = {
        "session": {
            "brainRegions": {
                "CA1": {
                    "channels": np.array([1, 2, 3, 4]),
                    "electrodeGroups": np.array(0),
                },
                "PFC": {
                    "channels": np.array([5, 6]),
                    "electrodeGroups": np.nan,
                },
            },
            "extracellular": {
                "electrodeGroups": {
                    "channels": np.array([[1, 2, 3, 4], [5, 6, 7, 8]]),
                },
            },
        }
    }

    # Mock the file existence, loadmat, and loadXML functions
    with (
        patch("os.path.exists", return_value=True),
        patch("scipy.io.loadmat", return_value=mock_data),
    ):
        result = load_brain_regions(basepath, out_format="DataFrame")

        # Check that the result is a DataFrame with the correct structure
        assert isinstance(result, pd.DataFrame)
        assert list(result.columns) == ["channels", "region", "shank"]
        # Zero-indexed
        assert result["channels"].tolist() == [
            0,
            1,
            2,
            3,
            4,
            5,
            6,
            7,
        ]
        assert result["region"].tolist() == [
            "CA1",
            "CA1",
            "CA1",
            "CA1",
            "PFC",
            "PFC",
            "Unknown",
            "Unknown",
        ]
        assert result["shank"].tolist() == [0, 0, 0, 0, 1, 1, 1, 1]


# test load_spikes

# Test cases


def create_temp_mat_file(basepath, content_dict):
    """Helper function to create temporary MAT files."""
    os.makedirs(basepath, exist_ok=True)
    for filename, content in content_dict.items():
        sio.savemat(os.path.join(basepath, filename), content)


def test_load_spikes_basic_success():
    """Test basic successful loading of spikes without any filters."""
    with tempfile.TemporaryDirectory() as temp_dir:
        # Create test data
        basepath = os.path.join(temp_dir, "session1")
        basename = os.path.basename(basepath)

        # Create MATLAB-style cell array for spike times
        # Each cell's spikes are stored as a column vector (Nx1 array)
        cell1_spikes = np.array([1, 2, 3, 4], dtype="float64").reshape(-1, 1)
        cell2_spikes = np.array([3, 4], dtype="float64").reshape(-1, 1)

        # Create the times structure as a numpy object array
        times_array = np.array([cell1_spikes, cell2_spikes], dtype="object")

        # Create the full nested structure that matches your indexing
        spikes_struct = {"times": times_array}

        create_temp_mat_file(
            basepath,
            {
                f"{basename}.session.mat": {
                    "session": {"extracellular": {"sr": 20000}}
                },
                f"{basename}.cell_metrics.cellinfo.mat": {
                    "cell_metrics": {
                        "UID": np.array([1, 2], dtype="object"),
                        "putativeCellType": np.array(
                            ["Pyramidal", "Interneuron"], dtype="object"
                        ),
                        "brainRegion": np.array(["CA1", "CA3"], dtype="object"),
                        "tags": {"Bad": np.array([])},  # will be UID labels
                        "spikes": spikes_struct,
                        "waveforms": {"filt": np.array([[[1, 2], [3, 4]]])},
                        "acg": {
                            "wide": np.array([[1, 2], [3, 4]]),
                            "narrow": np.array([[1, 2], [3, 4]]),
                            "log10": np.array([[1, 2], [3, 4]]),
                        },
                        "general": {
                            "basename": basename,
                            "cellCount": 2,
                            "animal": {
                                "sex": "male",
                                "species": "rat",
                                "strain": "long-evans",
                                "geneticLine": "WT",
                            },
                        },
                    },
                },
            },
        )

        # Call function
        st, metrics = load_spikes(basepath)

        # Assertions
        assert st is not None
        assert metrics is not None
        assert st.n_active == 2
        assert len(metrics) == 2


def test_load_spikes_no_sampling_rate():
    """Test when sampling rate is not available in metadata."""
    with tempfile.TemporaryDirectory() as temp_dir:
        basepath = os.path.join(temp_dir, "session2")
        basename = os.path.basename(basepath)

        create_temp_mat_file(
            basepath,
            {
                f"{basename}.session.mat": {"session": {"extracellular": {}}},
                f"{basename}.cell_metrics.cellinfo.mat": {
                    "cell_metrics": {
                        "UID": np.array([1], dtype="object"),
                        "putativeCellType": np.array(["Pyramidal"], dtype="object"),
                        "brainRegion": np.array(["CA1"], dtype="object"),
                        "tags": {"Bad": np.array([])},
                        "spikes": {
                            "times": np.array(
                                [np.array([[1.0], [2.0]])], dtype="object"
                            )
                        },
                        "waveforms": {"filt": np.array([[[1, 2]]])},
                        "acg": {
                            "wide": np.array([[1, 2]]),
                            "narrow": np.array([[1, 2]]),
                            "log10": np.array([[1, 2]]),
                        },
                        "general": {
                            "basename": basename,
                            "cellCount": 1,
                            "animal": {
                                "sex": "male",
                                "species": "rat",
                                "strain": "long-evans",
                                "geneticLine": "WT",
                            },
                        },
                    }
                },
            },
        )

        st, metrics = load_spikes(basepath)
        assert st is None
        assert metrics is None


def test_load_spikes_no_cell_metrics():
    """Test when cell metrics cannot be loaded."""
    with tempfile.TemporaryDirectory() as temp_dir:
        basepath = os.path.join(temp_dir, "session3")
        basename = os.path.basename(basepath)

        create_temp_mat_file(
            basepath,
            {f"{basename}.session.mat": {"session": {"extracellular": {"sr": 20000}}}},
        )

        st, metrics = load_spikes(basepath)
        assert st is None
        assert metrics is None


def test_load_spikes_filter_by_cell_type():
    """Test filtering by putative cell type."""
    with tempfile.TemporaryDirectory() as temp_dir:
        basepath = os.path.join(temp_dir, "session4")
        basename = os.path.basename(basepath)

        cell_types = ["Pyramidal", "Interneuron", "Pyramidal"]
        # Create MATLAB-style cell array for spike times
        # Each cell's spikes are stored as a column vector (Nx1 array)
        cell1_spikes = np.array([1, 2, 3, 4], dtype="float64").reshape(-1, 1)
        cell2_spikes = np.array([3, 4], dtype="float64").reshape(-1, 1)
        cell3_spikes = np.array([5, 6], dtype="float64").reshape(-1, 1)

        # Create the times structure as a numpy object array
        times_array = np.array(
            [cell1_spikes, cell2_spikes, cell3_spikes], dtype="object"
        )

        # Create the full nested structure that matches your indexing
        spikes_struct = {"times": times_array}

        create_temp_mat_file(
            basepath,
            {
                f"{basename}.session.mat": {
                    "session": {"extracellular": {"sr": 20000}}
                },
                f"{basename}.cell_metrics.cellinfo.mat": {
                    "cell_metrics": {
                        "UID": np.array([1, 2, 3], dtype="object"),
                        "putativeCellType": np.array(cell_types, dtype="object"),
                        "brainRegion": np.array(["CA1", "CA3", "CA1"], dtype="object"),
                        "tags": {"Bad": np.array([])},
                        "spikes": spikes_struct,
                        "waveforms": {"filt": np.array([[[1, 2]], [[3, 4]], [[5, 6]]])},
                        "acg": {
                            "wide": np.array([[1, 2], [3, 4], [5, 6]]),
                            "narrow": np.array([[1, 2], [3, 4], [5, 6]]),
                            "log10": np.array([[1, 2], [3, 4], [5, 6]]),
                        },
                        "general": {
                            "basename": basename,
                            "cellCount": 3,
                            "animal": {
                                "sex": "male",
                                "species": "rat",
                                "strain": "long-evans",
                                "geneticLine": "WT",
                            },
                        },
                    }
                },
            },
        )

        st, metrics = load_spikes(basepath, putativeCellType=["Pyramidal"])
        assert st.n_active == 2
        assert all(metrics.putativeCellType == "Pyramidal")


def test_load_spikes_filter_by_brain_region():
    """Test filtering by brain region."""
    with tempfile.TemporaryDirectory() as temp_dir:
        basepath = os.path.join(temp_dir, "session5")
        basename = os.path.basename(basepath)

        regions = ["CA1", "CA3", "CA1"]
        # Create MATLAB-style cell array for spike times
        # Each cell's spikes are stored as a column vector (Nx1 array)
        cell1_spikes = np.array([1, 2, 3, 4], dtype="float64").reshape(-1, 1)
        cell2_spikes = np.array([3, 4], dtype="float64").reshape(-1, 1)
        cell3_spikes = np.array([5, 6], dtype="float64").reshape(-1, 1)

        # Create the times structure as a numpy object array
        times_array = np.array(
            [cell1_spikes, cell2_spikes, cell3_spikes], dtype="object"
        )

        # Create the full nested structure that matches your indexing
        spikes_struct = {"times": times_array}

        create_temp_mat_file(
            basepath,
            {
                f"{basename}.session.mat": {
                    "session": {"extracellular": {"sr": 20000}}
                },
                f"{basename}.cell_metrics.cellinfo.mat": {
                    "cell_metrics": {
                        "UID": np.array([1, 2, 3], dtype="object"),
                        "putativeCellType": np.array(["Pyr"] * 3, dtype="object"),
                        "brainRegion": np.array(regions, dtype="object"),
                        "tags": {"Bad": np.array([])},
                        "spikes": spikes_struct,
                        "waveforms": {"filt": np.array([[[1, 2]], [[3, 4]], [[5, 6]]])},
                        "acg": {
                            "wide": np.array([[1, 2], [3, 4], [5, 6]]),
                            "narrow": np.array([[1, 2], [3, 4], [5, 6]]),
                            "log10": np.array([[1, 2], [3, 4], [5, 6]]),
                        },
                        "general": {
                            "basename": basename,
                            "cellCount": 3,
                            "animal": {
                                "sex": "male",
                                "species": "rat",
                                "strain": "long-evans",
                                "geneticLine": "WT",
                            },
                        },
                    }
                },
            },
        )

        st, metrics = load_spikes(basepath, brainRegion=["CA1"])
        assert st.n_active == 2
        assert all(metrics.brainRegion == "CA1")


def test_load_spikes_remove_bad_units():
    """Test removal of bad units."""
    with tempfile.TemporaryDirectory() as temp_dir:
        basepath = os.path.join(temp_dir, "session6")
        basename = os.path.basename(basepath)

        # Create MATLAB-style cell array for spike times
        # Each cell's spikes are stored as a column vector (Nx1 array)
        cell1_spikes = np.array([1, 2, 3, 4], dtype="float64").reshape(-1, 1)
        cell2_spikes = np.array([3, 4], dtype="float64").reshape(-1, 1)
        cell3_spikes = np.array([5, 6], dtype="float64").reshape(-1, 1)

        # Create the times structure as a numpy object array
        times_array = np.array(
            [cell1_spikes, cell2_spikes, cell3_spikes], dtype="object"
        )

        # Create the full nested structure that matches your indexing
        spikes_struct = {"times": times_array}
        create_temp_mat_file(
            basepath,
            {
                f"{basename}.session.mat": {
                    "session": {"extracellular": {"sr": 20000}}
                },
                f"{basename}.cell_metrics.cellinfo.mat": {
                    "cell_metrics": {
                        "UID": np.array([1, 2, 3], dtype="object"),
                        "putativeCellType": np.array(["Pyr"] * 3, dtype="object"),
                        "brainRegion": np.array(["CA1"] * 3, dtype="object"),
                        "tags": {"Bad": np.array([2])},
                        "spikes": spikes_struct,
                        "waveforms": {"filt": np.array([[[1, 2]], [[3, 4]], [[5, 6]]])},
                        "acg": {
                            "wide": np.array([[1, 2], [3, 4], [5, 6]]),
                            "narrow": np.array([[1, 2], [3, 4], [5, 6]]),
                            "log10": np.array([[1, 2], [3, 4], [5, 6]]),
                        },
                        "general": {
                            "basename": basename,
                            "cellCount": 3,
                            "animal": {
                                "sex": "male",
                                "species": "rat",
                                "strain": "long-evans",
                                "geneticLine": "WT",
                            },
                        },
                    }
                },
            },
        )

        st, metrics = load_spikes(basepath)
        assert st.n_active == 2
        assert 2 not in metrics["UID"].values


def test_load_spikes_keep_bad_units():
    """Test keeping bad units when remove_bad_unit=False."""
    with tempfile.TemporaryDirectory() as temp_dir:
        basepath = os.path.join(temp_dir, "session7")
        basename = os.path.basename(basepath)

        # Create MATLAB-style cell array for spike times
        # Each cell's spikes are stored as a column vector (Nx1 array)
        cell1_spikes = np.array([1, 2, 3, 4], dtype="float64").reshape(-1, 1)
        cell2_spikes = np.array([3, 4], dtype="float64").reshape(-1, 1)
        cell3_spikes = np.array([5, 6], dtype="float64").reshape(-1, 1)

        # Create the times structure as a numpy object array
        times_array = np.array(
            [cell1_spikes, cell2_spikes, cell3_spikes], dtype="object"
        )

        spikes_struct = {"times": times_array}

        create_temp_mat_file(
            basepath,
            {
                f"{basename}.session.mat": {
                    "session": {"extracellular": {"sr": 20000}}
                },
                f"{basename}.cell_metrics.cellinfo.mat": {
                    "cell_metrics": {
                        "UID": np.array([1, 2, 3], dtype="object"),
                        "putativeCellType": np.array(["Pyr"] * 3, dtype="object"),
                        "brainRegion": np.array(["CA1"] * 3, dtype="object"),
                        "tags": {"Bad": np.array([2])},
                        "spikes": spikes_struct,
                        "waveforms": {"filt": np.array([[[1, 2]], [[3, 4]], [[5, 6]]])},
                        "acg": {
                            "wide": np.array([[1, 2], [3, 4], [5, 6]]),
                            "narrow": np.array([[1, 2], [3, 4], [5, 6]]),
                            "log10": np.array([[1, 2], [3, 4], [5, 6]]),
                        },
                        "general": {
                            "basename": basename,
                            "cellCount": 3,
                            "animal": {
                                "sex": "male",
                                "species": "rat",
                                "strain": "long-evans",
                                "geneticLine": "WT",
                            },
                        },
                    }
                },
            },
        )

        st, metrics = load_spikes(basepath, remove_bad_unit=False)
        assert st.n_active == 3
        assert 2 in metrics["UID"].values


def test_load_spikes_filter_by_other_metric():
    """Test filtering by other arbitrary metrics."""
    with tempfile.TemporaryDirectory() as temp_dir:
        basepath = os.path.join(temp_dir, "session8")
        basename = os.path.basename(basepath)

        # Create MATLAB-style cell array for spike times
        # Each cell's spikes are stored as a column vector (Nx1 array)
        cell1_spikes = np.array([1, 2, 3, 4], dtype="float64").reshape(-1, 1)
        cell2_spikes = np.array([3, 4], dtype="float64").reshape(-1, 1)
        cell3_spikes = np.array([5, 6], dtype="float64").reshape(-1, 1)

        # Create the times structure as a numpy object array
        times_array = np.array(
            [cell1_spikes, cell2_spikes, cell3_spikes], dtype="object"
        )

        spikes_struct = {"times": times_array}
        qualities = ["good", "excellent", "fair"]

        create_temp_mat_file(
            basepath,
            {
                f"{basename}.session.mat": {
                    "session": {"extracellular": {"sr": 20000}}
                },
                f"{basename}.cell_metrics.cellinfo.mat": {
                    "cell_metrics": {
                        "UID": np.array([1, 2, 3], dtype="object"),
                        "putativeCellType": np.array(["Pyr"] * 3, dtype="object"),
                        "brainRegion": np.array(["CA1"] * 3, dtype="object"),
                        "tags": {"Bad": np.array([])},
                        "quality": np.array(qualities, dtype="object"),
                        "spikes": spikes_struct,
                        "waveforms": {"filt": np.array([[[1, 2]], [[3, 4]], [[5, 6]]])},
                        "acg": {
                            "wide": np.array([[1, 2], [3, 4], [5, 6]]),
                            "narrow": np.array([[1, 2], [3, 4], [5, 6]]),
                            "log10": np.array([[1, 2], [3, 4], [5, 6]]),
                        },
                        "general": {
                            "basename": basename,
                            "cellCount": 3,
                            "animal": {
                                "sex": "male",
                                "species": "rat",
                                "strain": "long-evans",
                                "geneticLine": "WT",
                            },
                        },
                    }
                },
            },
        )

        st, metrics = load_spikes(
            basepath, other_metric="quality", other_metric_value="excellent"
        )
        assert st.n_active == 1
        assert metrics.iloc[0].quality == "excellent"


def test_load_spikes_single_cell():
    """Test handling of single cell case."""
    with tempfile.TemporaryDirectory() as temp_dir:
        basepath = os.path.join(temp_dir, "session9")
        basename = os.path.basename(basepath)

        # Create MATLAB-style cell array for spike times
        # Each cell's spikes are stored as a column vector (Nx1 array)
        cell1_spikes = np.array([1, 2, 3, 4], dtype="float64").reshape(-1, 1)

        # Create the times structure as a numpy object array
        times_array = np.array(cell1_spikes, dtype="object")

        spikes_struct = {"times": times_array}

        create_temp_mat_file(
            basepath,
            {
                f"{basename}.session.mat": {
                    "session": {"extracellular": {"sr": 20000}}
                },
                f"{basename}.cell_metrics.cellinfo.mat": {
                    "cell_metrics": {
                        "UID": np.array([1], dtype="object"),
                        "putativeCellType": np.array(["Pyramidal"], dtype="object"),
                        "brainRegion": np.array(["CA1"], dtype="object"),
                        "tags": {"Bad": np.array([])},
                        "spikes": spikes_struct,
                        "waveforms": {"filt": np.array([[[1, 2]]])},
                        "acg": {
                            "wide": np.array([[1, 2]]),
                            "narrow": np.array([[1, 2]]),
                            "log10": np.array([[1, 2]]),
                        },
                        "general": {
                            "basename": basename,
                            "cellCount": 1,
                            "animal": {
                                "sex": "male",
                                "species": "rat",
                                "strain": "long-evans",
                                "geneticLine": "WT",
                            },
                        },
                    }
                },
            },
        )

        st, metrics = load_spikes(basepath)
        assert st.n_active == 1
        assert len(metrics) == 1


def test_load_spikes_with_support():
    """Test loading with time support restriction."""
    with tempfile.TemporaryDirectory() as temp_dir:
        basepath = os.path.join(temp_dir, "session10")
        basename = os.path.basename(basepath)

        create_temp_mat_file(
            basepath,
            {
                f"{basename}.session.mat": {
                    "session": {"extracellular": {"sr": 20000}}
                },
                f"{basename}.cell_metrics.cellinfo.mat": {
                    "cell_metrics": {
                        "UID": np.array([1, 2], dtype="object"),
                        "putativeCellType": np.array(["Pyr"] * 2, dtype="object"),
                        "brainRegion": np.array(["CA1"] * 2, dtype="object"),
                        "tags": {"Bad": np.array([])},
                        "spikes": {
                            "times": np.array(
                                [np.array([[1.0], [2.0]]), np.array([[3.0], [4.0]])],
                                dtype="object",
                            )
                        },
                        "waveforms": {"filt": np.array([[[1, 2]], [[3, 4]]])},
                        "acg": {
                            "wide": np.array([[1, 2], [3, 4]]),
                            "narrow": np.array([[1, 2], [3, 4]]),
                            "log10": np.array([[1, 2], [3, 4]]),
                        },
                        "general": {
                            "basename": basename,
                            "cellCount": 2,
                            "animal": {
                                "sex": "male",
                                "species": "rat",
                                "strain": "long-evans",
                                "geneticLine": "WT",
                            },
                        },
                    }
                },
            },
        )

        support = nel.EpochArray(np.array([[0, 5]]))
        st, metrics = load_spikes(basepath, support=support)
        assert st is not None
        assert st.support is not None


@pytest.fixture
def spike_state_data(monkeypatch):
    metrics = pd.DataFrame({"UID": [11, 22, 33], "bad_unit": [False, True, False]})
    spikes = [
        np.array([0.2, 2.2, 4.2]),
        np.array([0.3, 2.3]),
        np.array([0.4, 2.4, 4.4, 5.4]),
    ]
    states = {
        "WAKEstate": np.array([[0.0, 1.0]]),
        "NREMstate": np.array([[2.0, 3.0]]),
        "REMstate": np.empty((0, 2)),
        "THETA": np.array([[0.1, 0.8], [2.1, 2.8]]),
    }
    monkeypatch.setattr(
        "neuro_py.io.loading.load_extracellular_metadata", lambda _: {"sr": 20000}
    )
    monkeypatch.setattr(
        "neuro_py.io.loading.load_cell_metrics", lambda _: (metrics, {"spikes": spikes})
    )
    monkeypatch.setattr("neuro_py.io.loading.load_SleepState_states", lambda _: states)
    return states


@pytest.mark.parametrize(
    "selection, expected",
    [
        (["WAKEstate", "NREMstate"], [[0.2, 2.2], [0.4, 2.4]]),
        (["NREMstate", "WAKEstate"], [[0.2, 2.2], [0.4, 2.4]]),
        (["WAKEstate", "THETA", "WAKEstate"], [[0.2, 2.2], [0.4, 2.4]]),
        (["WAKEstate", "REMstate"], [[0.2], [0.4]]),
        ("NREMstate", [[2.2], [2.4]]),
    ],
)
def test_load_spikes_restricts_to_state_union(spike_state_data, selection, expected):
    st, metrics = load_spikes("session", brain_state=selection)
    assert isinstance(st, nel.SpikeTrainArray)
    assert metrics.UID.tolist() == [11, 33]
    assert st.n_units == len(metrics)
    for actual, wanted in zip(st.data, expected):
        np.testing.assert_allclose(actual, wanted)
    np.testing.assert_array_equal(spike_state_data["NREMstate"], np.array([[2.0, 3.0]]))


def test_load_spikes_state_union_respects_existing_support(spike_state_data):
    st, metrics = load_spikes(
        "session",
        brain_state=["WAKEstate", "NREMstate"],
        support=nel.EpochArray([[2.0, 2.5]]),
    )
    assert metrics.UID.tolist() == [11, 33]
    np.testing.assert_allclose(st.data[0], [2.2])
    np.testing.assert_allclose(st.data[1], [2.4])
    np.testing.assert_allclose(st.support.data, [[2.0, 2.5]])


def test_load_spikes_missing_state_contributes_no_unrestricted_spikes(spike_state_data):
    with pytest.warns(UserWarning, match="nonTHETA.*missing"):
        st, _ = load_spikes("session", brain_state=["WAKEstate", "nonTHETA"])
    np.testing.assert_allclose(st.data[0], [0.2])


def test_load_spikes_empty_state_selection_returns_empty_spikes(spike_state_data):
    st, metrics = load_spikes("session", brain_state=["REMstate"])
    assert st.isempty
    assert metrics.UID.tolist() == [11, 33]


def test_load_spikes_unavailable_states_preserve_existing_fallback(
    spike_state_data, monkeypatch
):
    monkeypatch.setattr("neuro_py.io.loading.load_SleepState_states", lambda _: None)
    st, _ = load_spikes("session", brain_state=["WAKEstate", "NREMstate"])
    np.testing.assert_allclose(st.data[0], [0.2, 2.2, 4.2])


def test_load_spikes_invalid_state_is_rejected(spike_state_data):
    with pytest.raises(ValueError, match="brain_state"):
        load_spikes("session", brain_state=["WAKEstate", "unknown"])


def test_load_spikes_filter_by_stable():
    """Test loading filtering by stable cells."""
    with tempfile.TemporaryDirectory() as temp_dir:
        # Create test data
        basepath = os.path.join(temp_dir, "session1")
        basename = os.path.basename(basepath)

        # Create MATLAB-style cell array for spike times
        # Each cell's spikes are stored as a column vector (Nx1 array)
        cell1_spikes = np.sort(np.random.poisson(4, size=100)).reshape(-1, 1)
        # cell2_spikes = np.sort(np.random.poisson(4, size=100)).reshape(-1, 1)
        cell2_spikes = np.array([1], dtype="float64").reshape(-1, 1)

        # Create the times structure as a numpy object array
        times_array = np.array([cell1_spikes, cell2_spikes], dtype="object")

        # Create the full nested structure that matches your indexing
        spikes_struct = {"times": times_array}

        create_temp_mat_file(
            basepath,
            {
                f"{basename}.session.mat": {
                    "session": {"extracellular": {"sr": 20000}}
                },
                f"{basename}.cell_metrics.cellinfo.mat": {
                    "cell_metrics": {
                        "UID": np.array([1, 2], dtype="object"),
                        "putativeCellType": np.array(
                            ["Pyramidal", "Interneuron"], dtype="object"
                        ),
                        "brainRegion": np.array(["CA1", "CA3"], dtype="object"),
                        "tags": {"Bad": np.array([])},  # will be UID labels
                        "spikes": spikes_struct,
                        "waveforms": {"filt": np.array([[[1, 2], [3, 4]]])},
                        "acg": {
                            "wide": np.array([[1, 2], [3, 4]]),
                            "narrow": np.array([[1, 2], [3, 4]]),
                            "log10": np.array([[1, 2], [3, 4]]),
                        },
                        "general": {
                            "basename": basename,
                            "cellCount": 2,
                            "animal": {
                                "sex": "male",
                                "species": "rat",
                                "strain": "long-evans",
                                "geneticLine": "WT",
                            },
                        },
                    },
                },
            },
        )

        # Call function
        st, metrics = load_spikes(
            basepath, remove_unstable=True, stable_interval_width=3
        )

        # Assertions
        assert st is not None
        assert metrics is not None
        assert st.n_active == 1
        assert len(metrics) == 1


def test_load_spikes_stability_uses_session_epochs():
    """Ignore recording gaps outside the session epochs when filtering units."""
    with tempfile.TemporaryDirectory() as temp_dir:
        basepath = os.path.join(temp_dir, "session_epochs")
        basename = os.path.basename(basepath)

        create_temp_mat_file(
            basepath,
            {
                f"{basename}.session.mat": {
                    "session": {
                        "extracellular": {"sr": 20000},
                        "epochs": [
                            {"name": "pre", "startTime": 0.0, "stopTime": 12.0},
                            {"name": "post", "startTime": 100.0, "stopTime": 112.0},
                        ],
                    }
                },
                f"{basename}.cell_metrics.cellinfo.mat": {
                    "cell_metrics": {
                        "UID": np.array([1, 2], dtype="object"),
                        "putativeCellType": np.array(["Pyramidal", "Pyramidal"]),
                        "brainRegion": np.array(["CA1", "CA1"]),
                        "tags": {"Bad": np.array([])},
                        "spikes": {
                            "times": np.array(
                                [
                                    np.array(
                                        [[1.0], [4.0], [7.0], [101.0], [104.0], [107.0]]
                                    ),
                                    np.array([[1.0]]),
                                ],
                                dtype="object",
                            )
                        },
                        "waveforms": {"filt": np.array([[[1, 2]], [[3, 4]]])},
                        "acg": {
                            "wide": np.array([[1, 2], [3, 4]]),
                            "narrow": np.array([[1, 2], [3, 4]]),
                            "log10": np.array([[1, 2], [3, 4]]),
                        },
                        "general": {
                            "basename": basename,
                            "cellCount": 2,
                            "animal": {
                                "sex": "male",
                                "species": "rat",
                                "strain": "long-evans",
                                "geneticLine": "WT",
                            },
                        },
                    }
                },
            },
        )

        st, metrics = load_spikes(
            basepath, remove_unstable=True, stable_interval_width=3
        )

        assert st is not None
        assert metrics is not None
        assert st.n_active == 1
        assert metrics["UID"].tolist() == [1]


def test_load_spikes_other_metric_length_mismatch():
    """Test error when other_metric and other_metric_value have different lengths."""
    with tempfile.TemporaryDirectory() as temp_dir:
        basepath = os.path.join(temp_dir, "session11")
        basename = os.path.basename(basepath)

        create_temp_mat_file(
            basepath,
            {
                f"{basename}.session.mat": {
                    "session": {"extracellular": {"sr": 20000}}
                },
                f"{basename}.cell_metrics.cellinfo.mat": {
                    "cell_metrics": {
                        "UID": np.array([1], dtype="object"),
                        "putativeCellType": np.array(["Pyr"], dtype="object"),
                        "brainRegion": np.array(["CA1"], dtype="object"),
                        "tags": {"Bad": np.array([])},
                        "spikes": {
                            "times": np.array(
                                [np.array([[1.0], [2.0]])], dtype="object"
                            )
                        },
                        "waveforms": {"filt": np.array([[[1, 2]]])},
                        "acg": {
                            "wide": np.array([[1, 2]]),
                            "narrow": np.array([[1, 2]]),
                            "log10": np.array([[1, 2]]),
                        },
                        "general": {
                            "basename": basename,
                            "cellCount": 1,
                            "animal": {
                                "sex": "male",
                                "species": "rat",
                                "strain": "long-evans",
                                "geneticLine": "WT",
                            },
                        },
                    }
                },
            },
        )

        with pytest.raises(
            ValueError,
            match="other_metric and other_metric_value must be of same length",
        ):
            load_spikes(
                basepath,
                other_metric=["quality", "depth"],
                other_metric_value=["good"],
            )


def test_load_SleepState_states():
    """Test basic successful loading of SleepState"""
    with tempfile.TemporaryDirectory() as temp_dir:
        basepath = os.path.join(temp_dir, "session11")
        basename = os.path.basename(basepath)

        statenames = np.array(
            [
                "WAKE",
                np.array([], dtype="<U1"),
                "NREM",
                np.array([], dtype="<U1"),
                "REM",
            ],
            dtype=object,
        )

        create_temp_mat_file(
            basepath,
            {
                f"{basename}.SleepState.states.mat": {
                    "SleepState": {
                        "idx": {
                            "statenames": statenames,
                            "states": np.array([1, 2, 3]),
                            "timestamps": np.array([[0, 1], [1, 2], [2, 3]]),
                        },
                        "ints": {
                            "WAKEstate": np.array([[0, 1], [2, 3]]),
                            "NREMstate": np.array([[1, 2], [3, 4]]),
                            "REMstate": np.array([[2, 3], [4, 5]]),
                            "THETA": np.array([[0.5, 1.5], [2.5, 3.5], [4.5, 5.5]]),
                            "nonTHETA": np.array([[1.5, 2.5], [3.5, 4.5]]),
                        },
                    }
                }
            },
        )

        # Call the function under test
        result = load_SleepState_states(basepath)

        # Assertions
        assert result is not None
        assert isinstance(result, dict)
        assert result["wake_id"] == 1
        assert result["rem_id"] == 5
        assert "NREMstate" in result
        assert isinstance(result["states"], np.ndarray)
        assert result["THETA"].shape == (3, 2)


def test_load_SleepState_states_missing_statenames():
    """Test successful loading of SleepState if keywords are missing in SleepState.idx.statenames"""
    with tempfile.TemporaryDirectory() as temp_dir:
        basepath = os.path.join(temp_dir, "session11")
        basename = os.path.basename(basepath)

        statenames = np.array(["NREM", np.array([], dtype="<U1"), "REM"], dtype=object)

        create_temp_mat_file(
            basepath,
            {
                f"{basename}.SleepState.states.mat": {
                    "SleepState": {
                        "idx": {
                            "statenames": statenames,
                            "states": np.array([1, 2, 3]),
                            "timestamps": np.array([[0, 1], [1, 2], [2, 3]]),
                        },
                        "ints": {
                            "WAKEstate": np.array([[0, 1], [2, 3]]),
                            "NREMstate": np.array([[1, 2], [3, 4]]),
                            "REMstate": np.array([[2, 3], [4, 5]]),
                            "THETA": np.array([[0.5, 1.5], [2.5, 3.5], [4.5, 5.5]]),
                            "nonTHETA": np.array([[1.5, 2.5], [3.5, 4.5]]),
                        },
                    }
                }
            },
        )

        # Call the function under test
        result = load_SleepState_states(basepath)

        # Assertions
        assert result["wake_id"] is None
        assert result["rem_id"] == 3


def test_load_ripples_events_basic():
    """Test basic successful loading of ripple events."""
    with tempfile.TemporaryDirectory() as temp_dir:
        basepath = os.path.join(temp_dir, "session_ripples")
        basename = os.path.basename(basepath)

        create_temp_mat_file(
            basepath,
            {
                f"{basename}.ripples.events.mat": {
                    "ripples": {
                        "timestamps": np.array([[0.1, 0.15], [0.5, 0.55], [1.0, 1.05]]),
                        "peaks": np.array([[0.125], [0.525], [1.025]]),
                        "amplitude": np.array([[100.0], [150.0], [120.0]]),
                        "duration": np.array([[0.05], [0.05], [0.05]]),
                        "frequency": np.array([[150.0], [160.0], [155.0]]),
                        "peakNormedPower": np.array([[2.5], [3.0], [2.8]]),
                        "detectorName": "auto_detector",
                        "detectorinfo": {
                            "detectorname": "auto_detector",
                            "detectionparms": {
                                "Channels": np.array([10, 11]),
                            },
                        },
                    }
                },
            },
        )

        df = load_ripples_events(basepath)

        assert not df.empty
        assert len(df) == 3
        assert "start" in df.columns
        assert "stop" in df.columns
        assert "peaks" in df.columns
        assert "amplitude" in df.columns
        assert "duration" in df.columns
        assert "frequency" in df.columns
        assert "detectorName" in df.columns
        assert "ripple_channel" in df.columns
        assert (df["ripple_channel"] == 10).all()
        assert "basepath" in df.columns
        assert df.start.iloc[0] == 0.1
        assert df.stop.iloc[0] == 0.15
        assert df.peaks.iloc[0] == 0.125


def test_load_ripples_events_epoch_array():
    """Test loading ripple events as EpochArray."""
    with tempfile.TemporaryDirectory() as temp_dir:
        basepath = os.path.join(temp_dir, "session_ripples_epoch")
        basename = os.path.basename(basepath)

        create_temp_mat_file(
            basepath,
            {
                f"{basename}.ripples.events.mat": {
                    "ripples": {
                        "timestamps": np.array([[0.1, 0.15], [0.5, 0.55]]),
                        "peaks": np.array([[0.125], [0.525]]),
                        "amplitude": np.array([[100.0], [150.0]]),
                        "duration": np.array([[0.05], [0.05]]),
                        "frequency": np.array([[150.0], [160.0]]),
                        "detectorName": "auto_detector",
                    }
                },
            },
        )

        epochs = load_ripples_events(basepath, return_epoch_array=True)

        assert epochs is not None
        assert isinstance(epochs, nel.EpochArray)
        assert epochs.n_intervals == 2


def test_load_theta_cycles_basic():
    """Test basic successful loading of theta cycles."""
    with tempfile.TemporaryDirectory() as temp_dir:
        basepath = os.path.join(temp_dir, "session_theta")
        basename = os.path.basename(basepath)

        create_temp_mat_file(
            basepath,
            {
                f"{basename}.thetacycles.events.mat": {
                    "thetacycles": {
                        "timestamps": np.array([[0.1, 0.25], [0.25, 0.4], [0.4, 0.55]]),
                        "duration": np.array([0.15, 0.15, 0.15]),
                        "center": np.array([0.175, 0.325, 0.475]),
                        "peaks": np.array([0.2, 0.35, 0.5]),
                        "detectorinfo": {"theta_channel": 15},
                    }
                },
            },
        )

        df = load_theta_cycles(basepath)

        assert not df.empty
        assert len(df) == 3
        assert "start" in df.columns
        assert "stop" in df.columns
        assert "duration" in df.columns
        assert "center" in df.columns
        assert "trough" in df.columns
        assert "theta_channel" in df.columns
        assert df.start.iloc[0] == 0.1
        assert df.stop.iloc[0] == 0.25
        assert df.theta_channel.iloc[0] == 15


def test_load_theta_cycles_epoch_array():
    """Test loading theta cycles as EpochArray."""
    with tempfile.TemporaryDirectory() as temp_dir:
        basepath = os.path.join(temp_dir, "session_theta_epoch")
        basename = os.path.basename(basepath)

        create_temp_mat_file(
            basepath,
            {
                f"{basename}.thetacycles.events.mat": {
                    "thetacycles": {
                        "timestamps": np.array([[0.1, 0.25], [0.25, 0.4]]),
                        "duration": np.array([0.15, 0.15]),
                        "center": np.array([0.175, 0.325]),
                        "peaks": np.array([0.2, 0.35]),
                        "detectorinfo": {"theta_channel": 15},
                    }
                },
            },
        )

        epochs = load_theta_cycles(basepath, return_epoch_array=True)

        assert epochs is not None
        assert isinstance(epochs, nel.EpochArray)
        assert epochs.n_intervals == 2


def test_load_manipulation_basic():
    """Test basic successful loading of manipulation events."""
    with tempfile.TemporaryDirectory() as temp_dir:
        basepath = os.path.join(temp_dir, "session_manip")
        basename = os.path.basename(basepath)

        create_temp_mat_file(
            basepath,
            {
                f"{basename}.optoStim.manipulation.mat": {
                    "optoStim": {
                        "timestamps": np.array([[1.0, 1.5], [2.0, 2.5], [3.0, 3.5]]),
                        "peaks": np.array([[1.25], [2.25], [3.25]]),
                        "center": np.array([[1.25], [2.25], [3.25]]),
                        "duration": np.array([[0.5], [0.5], [0.5]]),
                        "amplitude": np.array([[100.0], [100.0], [100.0]]),
                        "amplitudeUnits": np.array(["mW", "unused"], dtype=object),
                        "eventIDlabels": np.array(
                            ["stim_on", "stim_off"], dtype=object
                        ),
                        "eventID": np.array([[1], [1], [2]]),
                    }
                },
                f"{basename}.session.mat": {
                    "session": {
                        "epochs": {
                            "name": "task",
                            "startTime": 0.0,
                            "stopTime": 10.0,
                        }
                    }
                },
            },
        )

        result = load_manipulation(basepath, struct_name="optoStim")

        assert result is not None
        assert isinstance(result, dict)
        assert "stim_on" in result
        assert "stim_off" in result
        assert result["stim_on"].n_intervals == 2
        assert result["stim_off"].n_intervals == 1


def test_load_manipulation_dataframe():
    """Test loading manipulation as DataFrame."""
    with tempfile.TemporaryDirectory() as temp_dir:
        basepath = os.path.join(temp_dir, "session_manip_df")
        basename = os.path.basename(basepath)

        create_temp_mat_file(
            basepath,
            {
                f"{basename}.optoStim.manipulation.mat": {
                    "optoStim": {
                        "timestamps": np.array([[1.0, 1.5], [2.0, 2.5]]),
                        "peaks": np.array([[1.25], [2.25]]),
                        "center": np.array([[1.25], [2.25]]),
                        "duration": np.array([[0.5], [0.5]]),
                        "amplitude": np.array([[100.0], [100.0]]),
                        "amplitudeUnits": "mW",
                        "eventIDlabels": np.array(["stim_on"], dtype=object),
                        "eventID": np.array([[1], [1]]),
                    }
                },
            },
        )

        df = load_manipulation(
            basepath, struct_name="optoStim", return_epoch_array=False
        )

        assert df is not None
        assert isinstance(df, pd.DataFrame)
        assert len(df) == 2
        assert "start" in df.columns
        assert "stop" in df.columns
        assert "peaks" in df.columns
        assert "amplitude" in df.columns
        assert "ev_label" in df.columns
        assert df.start.iloc[0] == 1.0
        assert (df["amplitudeUnits"] == "mW").all()


def test_load_all_cell_metrics():
    """Test loading cell metrics from multiple sessions."""
    with tempfile.TemporaryDirectory() as temp_dir:
        basepaths = []
        for i in range(3):
            basepath = os.path.join(temp_dir, f"session_{i}")
            basepaths.append(basepath)
            basename = os.path.basename(basepath)

            create_temp_mat_file(
                basepath,
                {
                    f"{basename}.cell_metrics.cellinfo.mat": {
                        "cell_metrics": {
                            "UID": np.array([1, 2], dtype="object"),
                            "putativeCellType": np.array(
                                ["Pyramidal", "Interneuron"], dtype="object"
                            ),
                            "brainRegion": np.array(["CA1", "CA3"], dtype="object"),
                            "tags": {},
                            "spikes": {
                                "times": np.array(
                                    [
                                        np.array([[1.0], [2.0]]),
                                        np.array([[3.0], [4.0]]),
                                    ],
                                    dtype="object",
                                )
                            },
                            "waveforms": {"filt": np.array([[[1, 2]], [[3, 4]]])},
                            "acg": {
                                "wide": np.array([[1, 2], [3, 4]]),
                                "narrow": np.array([[1, 2], [3, 4]]),
                                "log10": np.array([[1, 2], [3, 4]]),
                            },
                            "general": {
                                "basename": basename,
                                "cellCount": 2,
                                "animal": {
                                    "sex": "male",
                                    "species": "rat",
                                    "strain": "long-evans",
                                    "geneticLine": "WT",
                                },
                            },
                        }
                    },
                },
            )

        df = load_all_cell_metrics(basepaths)

        assert df is not None
        assert len(df) == 6  # 2 cells per session * 3 sessions
        assert "UID" in df.columns
        assert "basepath" in df.columns
        assert len(df.basepath.unique()) == 3


def test_load_deepSuperficialfromRipple():
    """Deep/superficial loader returns channels and ripple traces from a MAT file."""
    with tempfile.TemporaryDirectory() as basepath:
        filename = os.path.join(
            basepath, "session.deepSuperficialfromRipple.channelinfo.mat"
        )
        data = {
            "deepSuperficialfromRipple": {
                "channel": [[np.array([1, 2])]],
                "ripple_channels": [[[[(np.array([1, 2]),)]]]],
                "channelDistance": [[np.array([[0.0], [1.0]])]],
                "channelClass": [[[np.array([["deep"]]), np.array([["superficial"]])]]],
                "ripple_power": [[[np.array([[1.0, 2.0]])]]],
                "ripple_amplitude": [[[np.array([[3.0, 4.0]])]]],
                "SWR_diff": [[[np.array([[5.0, 6.0]])]]],
                "SWR_amplitude": [[[np.array([[7.0, 8.0]])]]],
                "ripple_time_axis": [[[np.array([-0.1, 0.0, 0.1])]]],
                "ripple_average": [
                    [[[np.array([[1.0, 4.0], [2.0, 5.0], [3.0, 6.0]])]]]
                ],
            }
        }
        open(filename, "wb").close()
        with (
            patch("neuro_py.io.loading.load_mat", return_value=data),
            patch("neuro_py.io.loading.load_brain_regions", return_value={}),
        ):
            channels, ripple_average, ripple_time_axis = load_deepSuperficialfromRipple(
                basepath
            )

    assert channels["channel"].tolist() == [1.0, 2.0]
    assert ripple_average.shape == (2, 3)
    assert ripple_time_axis.tolist() == [-0.1, 0.0, 0.1]


def test_load_deep_superficial_flattens_ragged_v73_cells():
    """Ragged v7.3 cell arrays retain one metric and trace per channel."""
    data = {
        "deepSuperficialfromRipple": {
            "channel": np.array([1, 2, 3]),
            "channelDistance": np.array([0.0, 1.0, 2.0]),
            "channelClass": ["deep", "superficial", "deep"],
            "ripple_power": [np.array([1.0, 2.0]), np.array([3.0])],
            "ripple_amplitude": [np.array([4.0, 5.0]), np.array([6.0])],
            "SWR_diff": [np.array([7.0, 8.0]), np.array([9.0])],
            "SWR_amplitude": [np.array([10.0, 11.0]), np.array([12.0])],
            "ripple_time_axis": np.array([-0.1, 0.0, 0.1]),
            "ripple_average": [
                np.array([[1.0, 4.0], [2.0, 5.0], [3.0, 6.0]]),
                np.array([[7.0], [8.0], [9.0]]),
            ],
        }
    }
    with (
        patch("glob.glob", return_value=["channelinfo.mat"]),
        patch("neuro_py.io.loading.load_mat", return_value=data),
    ):
        channels, ripple_average, _ = load_deepSuperficialfromRipple("session")

    assert channels["ripple_power"].tolist() == [1.0, 2.0, 3.0]
    assert ripple_average.shape == (3, 3)
    assert ripple_average[:, 0].tolist() == [1.0, 4.0, 7.0]


def test_load_events_epoch_array_and_dataframe():
    """Test load_events returns EpochArray or DataFrame based on load_pandas flag."""
    with tempfile.TemporaryDirectory() as temp_dir:
        basepath = os.path.join(temp_dir, "session_events")
        basename = os.path.basename(basepath)
        event_name = "my_events"

        create_temp_mat_file(
            basepath,
            {
                f"{basename}.{event_name}.events.mat": {
                    event_name: {
                        "timestamps": np.array([[0.0, 1.0], [2.0, 3.0]]),
                        "amplitude": np.array([1.0, 2.0]),
                        "labels": np.array(["a", "b"], dtype=object),
                        "extra2d": np.array([[1, 2], [3, 4]]),
                    }
                }
            },
        )

        epoch = load_events(basepath, event_name)
        assert isinstance(epoch, nel.EpochArray)
        assert epoch.n_intervals == 2

        df = load_events(basepath, event_name, load_pandas=True)
        assert isinstance(df, pd.DataFrame)
        assert list(df.columns[:2]) == ["starts", "stops"]
        assert "amplitude" in df.columns
        assert "labels" in df.columns
        assert "extra2d" not in df.columns


def test_load_events_accepts_event_aligned_v73_lists(tmp_path, monkeypatch):
    """v7.3 list-backed event metadata is retained as a dataframe column."""
    basepath = tmp_path / "session"
    basepath.mkdir()
    (basepath / "session.MergePoints.events.mat").touch()
    monkeypatch.setattr(
        "neuro_py.io.loading.load_mat",
        lambda _: {
            "MergePoints": {
                "timestamps": np.array([[0.0, 1.0], [2.0, 3.0]]),
                "foldernames": ["first", "second"],
            }
        },
    )

    events = load_events(str(basepath), "MergePoints", load_pandas=True)

    assert events["foldernames"].tolist() == ["first", "second"]


def test_load_channel_tags_and_extracellular_metadata():
    """Test load_channel_tags and load_extracellular_metadata from session file."""
    with tempfile.TemporaryDirectory() as temp_dir:
        basepath = os.path.join(temp_dir, "session_meta")
        basename = os.path.basename(basepath)

        create_temp_mat_file(
            basepath,
            {
                f"{basename}.session.mat": {
                    "session": {
                        "channelTags": {
                            "ripple": {"channels": np.array([1, 2])},
                            "theta": {"channels": np.array([3, 4])},
                        },
                        "extracellular": {
                            "sr": 20000,
                            "nElectrodeGroups": 1,
                            "chanCoords": {
                                "x": np.array([10, 20, 30, 40]),
                                "y": np.array([1, 2, 3, 4]),
                            },
                            "electrodeGroups": {"channels": np.array([1, 2, 3, 4])},
                        },
                    }
                }
            },
        )

        tags = load_channel_tags(basepath)
        assert isinstance(tags, dict)
        assert "ripple" in tags
        assert "theta" in tags

        meta = load_extracellular_metadata(basepath)
        assert isinstance(meta, dict)
        assert meta.get("sr") == 20000


def test_load_probe_layout():
    """Test probe layout mapping from session extracellular metadata."""
    with tempfile.TemporaryDirectory() as temp_dir:
        basepath = os.path.join(temp_dir, "session_probe")
        basename = os.path.basename(basepath)

        create_temp_mat_file(
            basepath,
            {
                f"{basename}.session.mat": {
                    "session": {
                        "extracellular": {
                            "nElectrodeGroups": 1,
                            "chanCoords": {
                                "x": np.array([10, 20, 30, 40]),
                                "y": np.array([1, 2, 3, 4]),
                            },
                            "electrodeGroups": {"channels": np.array([1, 2, 3, 4])},
                        }
                    }
                }
            },
        )

        probe_layout = load_probe_layout(basepath)
        assert isinstance(probe_layout, pd.DataFrame)
        assert list(probe_layout.columns) == ["x", "y", "shank", "channels"]
        assert probe_layout["channels"].tolist() == [0, 1, 2, 3]
        assert probe_layout["shank"].tolist() == [0, 0, 0, 0]


def test_load_probe_layout_accepts_float_v73_channel_groups(monkeypatch):
    """v7.3 channel groups can be lists of float-valued MATLAB arrays."""
    data = {
        "session": {
            "extracellular": {
                "nElectrodeGroups": 2.0,
                "chanCoords": {"x": np.array([10, 20, 30]), "y": np.array([1, 2, 3])},
                "electrodeGroups": {
                    "channels": [np.array([1.0, 2.0]), np.array([3.0])]
                },
            }
        }
    }
    monkeypatch.setattr("glob.glob", lambda _: ["session.mat"])
    monkeypatch.setattr("neuro_py.io.loading.load_mat", lambda _: data)

    probe_layout = load_probe_layout("session")

    assert probe_layout is not None
    assert probe_layout["channels"].tolist() == [0, 1, 2]
    assert probe_layout["shank"].tolist() == [0, 0, 1]


def test_load_emg():
    """Test loading EMG data and high/low epoch extraction."""
    with tempfile.TemporaryDirectory() as temp_dir:
        basepath = os.path.join(temp_dir, "session_emg")
        basename = os.path.basename(basepath)

        create_temp_mat_file(
            basepath,
            {
                f"{basename}.EMGFromLFP.LFP.mat": {
                    "EMGFromLFP": {
                        "data": np.array([0.1, 0.95, 0.1, 0.99]),
                        "timestamps": np.array([0.0, 1.0, 2.0, 3.0]),
                    }
                }
            },
        )

        emg, high_emg_epoch, low_emg_epoch = load_emg(basepath, threshold=0.9)
        assert isinstance(emg, nel.AnalogSignalArray)
        assert isinstance(high_emg_epoch, nel.EpochArray)
        assert isinstance(low_emg_epoch, nel.EpochArray)
        assert emg.data.flatten().shape[0] == 4
        assert high_emg_epoch.n_intervals == 2
        assert low_emg_epoch.n_intervals >= 1


def test_load_lfp_method():
    """Test LFPLoader.load_lfp populates lfp with returned data."""
    lfp_data = np.array([[1, 2], [3, 4], [5, 6], [7, 8]], dtype=np.int16)
    timestep = np.array([0.0, 1.0, 2.0, 3.0])

    loader = LFPLoader.__new__(LFPLoader)
    loader.basepath = "dummy"
    loader.nChannels = 2
    loader.channels = None
    loader.fs_lfp = 1250.0
    loader.ext = "lfp"
    loader.epoch = np.array([0.0, 3.0])

    with patch("neuro_py.io.loading.loadLFP", return_value=(lfp_data, timestep)):
        loader.load_lfp()

    assert isinstance(loader.lfp, nel.AnalogSignalArray)
    assert loader.lfp.data.shape == (2, 4)
    assert loader.lfp.abscissa_vals.shape[0] == 4


def test_LFPLoader_init_loads_lfp():
    """Test LFPLoader initialization loads lfp using loadXML/loadLFP."""
    lfp_data = np.array([[1, 2], [3, 4], [5, 6], [7, 8]], dtype=np.int16)
    timestep = np.array([0.0, 1.0, 2.0, 3.0])

    with (
        patch(
            "neuro_py.io.loading.loadXML",
            return_value=(2, 1250.0, 20000.0, {0: [0, 1]}),
        ),
        patch(
            "neuro_py.io.loading.loadLFP",
            return_value=(lfp_data, timestep),
        ),
    ):
        loader = LFPLoader(
            "dummy", channels=None, ext="lfp", epoch=np.array([0.0, 3.0])
        )

    assert isinstance(loader.lfp, nel.AnalogSignalArray)
    assert loader.lfp.data.shape == (2, 4)
    assert loader.lfp.abscissa_vals.shape[0] == 4


def test_LFPLoader_dat_uses_fs_dat():
    """Test LFPLoader uses fs_dat when ext='dat'."""
    lfp_data = np.array([[1, 2], [3, 4], [5, 6], [7, 8]], dtype=np.int16)
    timestep = np.array([0.0, 1.0, 2.0, 3.0])

    with (
        patch(
            "neuro_py.io.loading.loadXML",
            return_value=(2, 1250.0, 20000.0, {0: [0, 1]}),
        ),
        patch(
            "neuro_py.io.loading.loadLFP",
            return_value=(lfp_data, timestep),
        ) as mock_load_lfp,
    ):
        LFPLoader("dummy", channels=None, ext="dat", epoch=np.array([0.0, 3.0]))

    assert mock_load_lfp.call_args.kwargs["frequency"] == 20000.0


def test_LFPLoader_uses_full_lazy_source_before_selection():
    """LFPLoader should request the full source and apply channel/epoch selection internally."""
    lfp_data = np.zeros((10, 4), dtype=np.int16)
    timestep = np.arange(10, dtype=float)

    with (
        patch(
            "neuro_py.io.loading.loadXML",
            return_value=(4, 1250.0, 20000.0, {0: [0, 1, 2, 3]}),
        ),
        patch(
            "neuro_py.io.loading.loadLFP",
            return_value=(lfp_data, timestep),
        ) as mock_load_lfp,
    ):
        LFPLoader("dummy", channels=[0, 2], ext="lfp", epoch=np.array([2.0, 4.0]))

    assert mock_load_lfp.call_args.kwargs["channel"] is None


def test_LFPLoader_prefers_time_first_when_epoch_read_is_smaller():
    """When both restrictions are present, LFPLoader should index time first if that reads fewer samples."""

    class TrackingArray:
        def __init__(self, data):
            self._data = data
            self.calls = []

        def __getitem__(self, key):
            self.calls.append(key)
            return self._data[key]

        def __array__(self, dtype=None):
            arr = np.asarray(self._data)
            if dtype is not None:
                arr = arr.astype(dtype, copy=False)
            return arr

    n_samples = 1000
    n_channels = 64
    timestep = np.arange(n_samples, dtype=float) / 1000.0
    tracked = TrackingArray(np.zeros((n_samples, n_channels), dtype=np.int16))

    with (
        patch(
            "neuro_py.io.loading.loadXML",
            return_value=(n_channels, 1250.0, 20000.0, {0: list(range(n_channels))}),
        ),
        patch("neuro_py.io.loading.loadLFP", return_value=(tracked, timestep)),
    ):
        LFPLoader("dummy", channels=[0, 1], ext="lfp", epoch=np.array([0.0, 0.01]))

    first_key = tracked.calls[0]
    assert isinstance(first_key, np.ndarray)
    assert first_key.dtype == np.bool_
    assert first_key.shape[0] == n_samples


def test_LFPLoader_prefers_channels_first_when_channel_read_is_smaller():
    """When both restrictions are present, LFPLoader should index channels first if that reads fewer samples."""

    class TrackingArray:
        def __init__(self, data):
            self._data = data
            self.calls = []

        def __getitem__(self, key):
            self.calls.append(key)
            return self._data[key]

        def __array__(self, dtype=None):
            arr = np.asarray(self._data)
            if dtype is not None:
                arr = arr.astype(dtype, copy=False)
            return arr

    n_samples = 1000
    n_channels = 64
    timestep = np.arange(n_samples, dtype=float) / 1000.0
    tracked = TrackingArray(np.zeros((n_samples, n_channels), dtype=np.int16))

    with (
        patch(
            "neuro_py.io.loading.loadXML",
            return_value=(n_channels, 1250.0, 20000.0, {0: list(range(n_channels))}),
        ),
        patch("neuro_py.io.loading.loadLFP", return_value=(tracked, timestep)),
    ):
        LFPLoader("dummy", channels=[0, 1], ext="lfp", epoch=np.array([0.0, 0.95]))

    first_key = tracked.calls[0]
    assert isinstance(first_key, tuple)
    assert isinstance(first_key[0], slice)


def test_LFPLoader_lfp_alias_returns_self():
    """Test LFPLoader.lfp remains a backward-compatible alias to self."""
    lfp_data = np.array([[1, 2], [3, 4], [5, 6], [7, 8]], dtype=np.int16)
    timestep = np.array([0.0, 1.0, 2.0, 3.0])

    with (
        patch(
            "neuro_py.io.loading.loadXML",
            return_value=(2, 1250.0, 20000.0, {0: [0, 1]}),
        ),
        patch(
            "neuro_py.io.loading.loadLFP",
            return_value=(lfp_data, timestep),
        ),
    ):
        loader = LFPLoader("dummy", channels=None, ext="lfp")

    assert loader.lfp is loader
    assert isinstance(loader, nel.AnalogSignalArray)


def test_VirtualConcatenatedDat_ndim_property():
    """VirtualConcatenatedDat exposes ndim to avoid materializing data via np.ndim."""
    with tempfile.TemporaryDirectory() as temp_dir:
        path = os.path.join(temp_dir, "amplifier.dat")
        mm = np.memmap(path, dtype="int16", mode="w+", shape=(3, 2))
        mm[:] = np.array([[1, 2], [3, 4], [5, 6]], dtype="int16")
        mm.flush()
        del mm

        vdat = VirtualConcatenatedDat(segments=[(path, 3)], n_channels=2, dtype="int16")

        assert vdat.ndim == 2
        assert np.ndim(vdat) == 2


def test_VirtualConcatenatedDat_T_property():
    """VirtualConcatenatedDat exposes transpose without eager materialization."""
    with tempfile.TemporaryDirectory() as temp_dir:
        path = os.path.join(temp_dir, "amplifier.dat")
        mm = np.memmap(path, dtype="int16", mode="w+", shape=(2, 3))
        mm[:] = np.array([[1, 2, 3], [4, 5, 6]], dtype="int16")
        mm.flush()
        del mm

        vdat = VirtualConcatenatedDat(segments=[(path, 2)], n_channels=3, dtype="int16")

        transposed = vdat.T  # should be a lazy wrapper
        assert hasattr(transposed, "__getitem__")
        assert transposed.shape == (3, 2)

        transposed_array = np.asarray(transposed)
        np.testing.assert_array_equal(
            transposed_array, np.array([[1, 4], [2, 5], [3, 6]], dtype="int16")
        )

        assert transposed.T is vdat


def test_VirtualConcatenatedDat_T_does_not_call_asarray(monkeypatch):
    """Accessing .T should not materialize the entire DAT."""
    with tempfile.TemporaryDirectory() as temp_dir:
        path = os.path.join(temp_dir, "amplifier.dat")
        mm = np.memmap(path, dtype="int16", mode="w+", shape=(1, 2))
        mm[:] = np.array([[7, 8]], dtype="int16")
        mm.flush()
        del mm

        vdat = VirtualConcatenatedDat(segments=[(path, 1)], n_channels=2, dtype="int16")

        called = False

        def _mock_asarray(*args, **kwargs):
            nonlocal called
            called = True
            raise AssertionError("Should not materialize via _asarray")

        monkeypatch.setattr(vdat, "_asarray", _mock_asarray)

        t_view = vdat.T  # should not trigger _asarray
        assert called is False
        # basic metadata should work without materialization
        assert t_view.shape == (2, 1)
        assert t_view.ndim == 2
        assert called is False


def test_VirtualConcatenatedDat_T_property_multiple_segments():
    """Transpose handles multiple DAT segments correctly."""
    with tempfile.TemporaryDirectory() as temp_dir:
        path1 = os.path.join(temp_dir, "amplifier1.dat")
        path2 = os.path.join(temp_dir, "amplifier2.dat")

        mm1 = np.memmap(path1, dtype="int16", mode="w+", shape=(2, 2))
        mm1[:] = np.array([[1, 2], [3, 4]], dtype="int16")
        mm1.flush()
        del mm1

        mm2 = np.memmap(path2, dtype="int16", mode="w+", shape=(1, 2))
        mm2[:] = np.array([[5, 6]], dtype="int16")
        mm2.flush()
        del mm2

        vdat = VirtualConcatenatedDat(
            segments=[(path1, 2), (path2, 1)], n_channels=2, dtype="int16"
        )

        transposed = vdat.T
        assert transposed.shape == (2, 3)
        np.testing.assert_array_equal(
            transposed, np.array([[1, 3, 5], [2, 4, 6]], dtype="int16")
        )


def test_VirtualConcatenatedDat_scalar_indexing_matches_numpy():
    """Scalar indexing on VirtualConcatenatedDat should match NumPy semantics."""
    with tempfile.TemporaryDirectory() as temp_dir:
        path = os.path.join(temp_dir, "amplifier.dat")
        arr = np.array([[1, 2, 3], [4, 5, 6], [7, 8, 9], [10, 11, 12]], dtype="int16")
        arr.tofile(path)

        vdat = VirtualConcatenatedDat(segments=[(path, 4)], n_channels=3, dtype="int16")

        np.testing.assert_array_equal(vdat[1], arr[1])
        np.testing.assert_array_equal(vdat[:, 1], arr[:, 1])
        assert np.ndim(vdat[1, 2]) == 0
        assert vdat[1, 2] == arr[1, 2]


def test_VirtualConcatenatedDatView_scalar_indexing_matches_numpy():
    """Scalar indexing on VirtualConcatenatedDatView should match NumPy semantics."""
    with tempfile.TemporaryDirectory() as temp_dir:
        path = os.path.join(temp_dir, "amplifier.dat")
        arr = np.array([[1, 2, 3], [4, 5, 6], [7, 8, 9], [10, 11, 12]], dtype="int16")
        arr.tofile(path)

        vt = VirtualConcatenatedDat(segments=[(path, 4)], n_channels=3, dtype="int16").T
        arr_t = arr.T

        np.testing.assert_array_equal(vt[2], arr_t[2])
        np.testing.assert_array_equal(vt[:, 1], arr_t[:, 1])
        assert np.ndim(vt[2, 1]) == 0
        assert vt[2, 1] == arr_t[2, 1]


def test_VirtualConcatenatedDat_tuple_indexing_len_one_matches_numpy():
    """Single-element tuple indexing (arr[:,]) should behave like NumPy."""
    with tempfile.TemporaryDirectory() as temp_dir:
        path = os.path.join(temp_dir, "amplifier.dat")
        arr = np.array([[1, 2, 3], [4, 5, 6]], dtype="int16")
        arr.tofile(path)

        vdat = VirtualConcatenatedDat(segments=[(path, 2)], n_channels=3, dtype="int16")
        np.testing.assert_array_equal(vdat[:,], arr[:,])


def test_VirtualConcatenatedDat_tuple_indexing_too_many_axes_raises():
    """More than 2 indices should raise IndexError with clear message."""
    with tempfile.TemporaryDirectory() as temp_dir:
        path = os.path.join(temp_dir, "amplifier.dat")
        arr = np.array([[1, 2, 3], [4, 5, 6]], dtype="int16")
        arr.tofile(path)

        vdat = VirtualConcatenatedDat(segments=[(path, 2)], n_channels=3, dtype="int16")
        with pytest.raises(IndexError, match="Too many indices"):
            _ = vdat[:, :, :]


def test_VirtualConcatenatedDatView_tuple_indexing_len_one_matches_numpy():
    """Single-element tuple indexing on transpose view (vt[:,]) should match NumPy."""
    with tempfile.TemporaryDirectory() as temp_dir:
        path = os.path.join(temp_dir, "amplifier.dat")
        arr = np.array([[1, 2, 3], [4, 5, 6]], dtype="int16")
        arr.tofile(path)

        vt = VirtualConcatenatedDat(segments=[(path, 2)], n_channels=3, dtype="int16").T
        np.testing.assert_array_equal(vt[:,], arr.T[:,])


def test_VirtualConcatenatedDat_squeeze_semantics_match_numpy():
    """np.squeeze behavior should align with NumPy for no-op, valid-axis, and invalid-axis cases."""
    with tempfile.TemporaryDirectory() as temp_dir:
        path = os.path.join(temp_dir, "amplifier.dat")
        arr = np.array([[1, 2, 3], [4, 5, 6]], dtype="int16")
        arr.tofile(path)
        vdat = VirtualConcatenatedDat(segments=[(path, 2)], n_channels=3, dtype="int16")

        # No singleton dims: squeeze is a no-op and should preserve laziness.
        assert np.squeeze(vdat) is vdat
        with pytest.raises(ValueError, match="cannot select an axis"):
            np.squeeze(vdat, axis=0)

        path_singleton = os.path.join(temp_dir, "singleton_row.dat")
        arr_singleton = np.array([[42, 43, 44]], dtype="int16")
        arr_singleton.tofile(path_singleton)
        vdat_singleton = VirtualConcatenatedDat(
            segments=[(path_singleton, 1)], n_channels=3, dtype="int16"
        )

        np.testing.assert_array_equal(
            np.squeeze(vdat_singleton), np.squeeze(arr_singleton)
        )
        np.testing.assert_array_equal(
            np.squeeze(vdat_singleton, axis=0), np.squeeze(arr_singleton, axis=0)
        )
        with pytest.raises(ValueError, match="cannot select an axis"):
            np.squeeze(vdat_singleton, axis=1)


def test_VirtualConcatenatedDat_squeeze_invalid_axis_does_not_materialize(monkeypatch):
    """Invalid axis squeeze should raise without materializing lazy DAT."""
    with tempfile.TemporaryDirectory() as temp_dir:
        path = os.path.join(temp_dir, "amplifier.dat")
        arr = np.array([[1, 2, 3], [4, 5, 6]], dtype="int16")
        arr.tofile(path)
        vdat = VirtualConcatenatedDat(segments=[(path, 2)], n_channels=3, dtype="int16")

        def _boom_asarray(*args, **kwargs):
            raise AssertionError("Should not materialize for invalid squeeze axis")

        monkeypatch.setattr(vdat, "_asarray", _boom_asarray)

        with pytest.raises(ValueError, match="cannot select an axis"):
            np.squeeze(vdat, axis=0)


def test_VirtualConcatenatedDat_iscomplex_matches_numpy_shape_and_values():
    """np.iscomplex should return an element-wise bool mask like NumPy arrays."""
    with tempfile.TemporaryDirectory() as temp_dir:
        path = os.path.join(temp_dir, "amplifier.dat")
        arr = np.array([[1, 2, 3], [4, 5, 6]], dtype="int16")
        arr.tofile(path)
        vdat = VirtualConcatenatedDat(segments=[(path, 2)], n_channels=3, dtype="int16")

        mask = np.iscomplex(vdat)
        np.testing.assert_array_equal(mask, np.iscomplex(arr))
        assert mask.shape == vdat.shape
        assert mask.dtype == np.bool_


def test_VirtualConcatenatedDatView_squeeze_semantics_match_numpy():
    """np.squeeze behavior for transpose view should align with NumPy semantics."""
    with tempfile.TemporaryDirectory() as temp_dir:
        path = os.path.join(temp_dir, "amplifier.dat")
        arr = np.array([[1, 2, 3], [4, 5, 6]], dtype="int16")
        arr.tofile(path)
        vt = VirtualConcatenatedDat(segments=[(path, 2)], n_channels=3, dtype="int16").T

        # No singleton dims: squeeze is a no-op and should preserve laziness.
        assert np.squeeze(vt) is vt

        path_singleton = os.path.join(temp_dir, "singleton_row.dat")
        arr_singleton = np.array([[42, 43, 44]], dtype="int16")
        arr_singleton.tofile(path_singleton)
        vt_singleton = VirtualConcatenatedDat(
            segments=[(path_singleton, 1)], n_channels=3, dtype="int16"
        ).T
        arr_t_singleton = arr_singleton.T

        np.testing.assert_array_equal(
            np.squeeze(vt_singleton), np.squeeze(arr_t_singleton)
        )
        np.testing.assert_array_equal(
            np.squeeze(vt_singleton, axis=1), np.squeeze(arr_t_singleton, axis=1)
        )
        with pytest.raises(ValueError, match="cannot select an axis"):
            np.squeeze(vt_singleton, axis=0)


def test_VirtualConcatenatedDatView_squeeze_invalid_axis_does_not_materialize(
    monkeypatch,
):
    """Invalid axis squeeze on transpose view should raise without materialization."""
    with tempfile.TemporaryDirectory() as temp_dir:
        path = os.path.join(temp_dir, "amplifier.dat")
        arr = np.array([[1, 2, 3], [4, 5, 6]], dtype="int16")
        arr.tofile(path)
        vt = VirtualConcatenatedDat(segments=[(path, 2)], n_channels=3, dtype="int16").T

        def _boom_asarray(*args, **kwargs):
            raise AssertionError("Should not materialize for invalid squeeze axis")

        monkeypatch.setattr(vt._base, "_asarray", _boom_asarray)

        with pytest.raises(ValueError, match="cannot select an axis"):
            np.squeeze(vt, axis=0)


def test_VirtualConcatenatedDatView_iscomplex_matches_numpy_shape_and_values():
    """np.iscomplex on transpose view should match NumPy element-wise mask semantics."""
    with tempfile.TemporaryDirectory() as temp_dir:
        path = os.path.join(temp_dir, "amplifier.dat")
        arr = np.array([[1, 2, 3], [4, 5, 6]], dtype="int16")
        arr.tofile(path)
        vt = VirtualConcatenatedDat(segments=[(path, 2)], n_channels=3, dtype="int16").T

        mask = np.iscomplex(vt)
        np.testing.assert_array_equal(mask, np.iscomplex(arr.T))
        assert mask.shape == vt.shape
        assert mask.dtype == np.bool_


def test_LFPLoader_load_lfp_raises_if_already_initialized():
    """Test LFPLoader.load_lfp refuses to reinitialize an already initialized object."""
    lfp_data = np.array([[1, 2], [3, 4], [5, 6], [7, 8]], dtype=np.int16)
    timestep = np.array([0.0, 1.0, 2.0, 3.0])

    with (
        patch(
            "neuro_py.io.loading.loadXML",
            return_value=(2, 1250.0, 20000.0, {0: [0, 1]}),
        ),
        patch(
            "neuro_py.io.loading.loadLFP",
            return_value=(lfp_data, timestep),
        ),
    ):
        loader = LFPLoader("dummy", channels=None, ext="lfp")
        with pytest.raises(RuntimeError, match="already initialized"):
            loader.load_lfp()


def test_LFPLoader_epoch_restricts_time_support():
    """Test LFPLoader applies epoch restriction to loaded timestamps."""
    lfp_data = np.array(
        [[1, 2], [3, 4], [5, 6], [7, 8], [9, 10], [11, 12]], dtype=np.int16
    )
    timestep = np.array([0.0, 1.0, 2.0, 3.0, 4.0, 5.0])

    with (
        patch(
            "neuro_py.io.loading.loadXML",
            return_value=(2, 1250.0, 20000.0, {0: [0, 1]}),
        ),
        patch(
            "neuro_py.io.loading.loadLFP",
            return_value=(lfp_data, timestep),
        ),
    ):
        loader = LFPLoader(
            "dummy", channels=None, ext="lfp", epoch=np.array([1.0, 3.0])
        )

    assert loader.abscissa_vals.min() >= 1.0
    assert loader.abscissa_vals.max() <= 3.0


def test_LFPLoader_multi_epoch_support_matches_epoch_not_recording_span():
    """Support duration should reflect the epochs requested, not the full recording span.

    This guards against the bug where support was collapsed to a single interval
    [min(timestamps), max(timestamps)], which spans the full recording when theta epochs
    are spread across the session.
    """
    # 10 s recording at 4 Hz => 40 samples
    fs = 4.0
    timestep = np.arange(40, dtype=float) / fs  # 0.0 … 9.75 s
    lfp_data = np.zeros((40, 2), dtype=np.int16)

    # Two short theta epochs [1-2 s] and [7-8 s] — total 2 s, but their span is 7 s
    epoch = nel.EpochArray(np.array([[1.0, 2.0], [7.0, 8.0]]))

    with (
        patch(
            "neuro_py.io.loading.loadXML",
            return_value=(2, fs, fs, {0: [0, 1]}),
        ),
        patch(
            "neuro_py.io.loading.loadLFP",
            return_value=(lfp_data, timestep),
        ),
    ):
        loader = LFPLoader("dummy", channels=None, ext="lfp", epoch=epoch)

    # The support should cover 2 epochs, not one flattened interval.
    assert loader.support.n_intervals == 2
    # Total supported duration should be ~2 s, not ~7 s.
    assert loader.support.duration < 3.0


def test_LFPLoader_get_freq_phase_amp_shapes():
    """Test LFPLoader.get_freq_phase_amp output shapes match input signal shape."""
    n_samples = 200
    t = np.arange(n_samples) / 1250.0
    sig_a = np.sin(2 * np.pi * 8 * t)
    sig_b = np.cos(2 * np.pi * 8 * t)
    lfp_data = np.vstack([sig_a, sig_b]).T.astype(np.float32)

    with (
        patch(
            "neuro_py.io.loading.loadXML",
            return_value=(2, 1250.0, 20000.0, {0: [0, 1]}),
        ),
        patch(
            "neuro_py.io.loading.loadLFP",
            return_value=(lfp_data, t),
        ),
    ):
        loader = LFPLoader("dummy", channels=None, ext="lfp")

    filt_sig, phase, amplitude, amplitude_filtered, frequency = (
        loader.get_freq_phase_amp(band2filter=[6, 12], ford=3, kernel_size=5)
    )

    expected_shape = loader.data.shape
    assert filt_sig.shape == expected_shape
    assert phase.shape == expected_shape
    assert amplitude.shape == expected_shape
    assert amplitude_filtered.shape == expected_shape
    assert frequency.shape == expected_shape


def test_LFPLoader_single_channel_selection_returns_one_signal():
    """Test LFPLoader with channels=int returns one signal with preserved time axis."""
    lfp_data = np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float32)
    timestep = np.array([0.0, 1.0, 2.0, 3.0])

    with (
        patch(
            "neuro_py.io.loading.loadXML",
            return_value=(2, 1250.0, 20000.0, {0: [0, 1]}),
        ),
        patch("neuro_py.io.loading.loadLFP", return_value=(lfp_data, timestep)),
    ):
        loader = LFPLoader("dummy", channels=0, ext="lfp")

    assert isinstance(loader, nel.AnalogSignalArray)
    assert loader.data.shape == (1, 4)
    assert loader.abscissa_vals.shape[0] == 4


def test_LFPLoader_multi_channel_selection_returns_many_signals():
    """Test LFPLoader with channels=list returns one row per selected channel."""
    lfp_data = np.array(
        [[1.0, 10.0], [2.0, 20.0], [3.0, 30.0], [4.0, 40.0]], dtype=np.float32
    )
    timestep = np.array([0.0, 1.0, 2.0, 3.0])

    with (
        patch(
            "neuro_py.io.loading.loadXML",
            return_value=(2, 1250.0, 20000.0, {0: [0, 1]}),
        ),
        patch("neuro_py.io.loading.loadLFP", return_value=(lfp_data, timestep)),
    ):
        loader = LFPLoader("dummy", channels=[0, 1], ext="lfp")

    assert isinstance(loader, nel.AnalogSignalArray)
    assert loader.data.shape == (2, 4)
    assert np.allclose(loader.data[0], np.array([1.0, 2.0, 3.0, 4.0]))
    assert np.allclose(loader.data[1], np.array([10.0, 20.0, 30.0, 40.0]))


def test_LFPLoader_get_phase_single_channel_shape():
    """Test LFPLoader.get_phase returns a 2D shape for single-channel data."""
    n_samples = 300
    t = np.arange(n_samples) / 1250.0
    sig = np.sin(2 * np.pi * 8 * t).astype(np.float32)

    with (
        patch(
            "neuro_py.io.loading.loadXML",
            return_value=(1, 1250.0, 20000.0, {0: [0]}),
        ),
        patch("neuro_py.io.loading.loadLFP", return_value=(sig, t)),
    ):
        loader = LFPLoader("dummy", channels=0, ext="lfp")

    phase = loader.get_phase(band2filter=[6, 12], ford=3)
    assert phase.shape == (1, n_samples)


def test_LFPLoader_get_phase_values_are_finite_and_bounded():
    """Phase output should be finite and wrapped to [-pi, pi]."""
    n_samples = 400
    t = np.arange(n_samples) / 1250.0
    sig = np.sin(2 * np.pi * 8 * t).astype(np.float32)

    with (
        patch(
            "neuro_py.io.loading.loadXML",
            return_value=(1, 1250.0, 20000.0, {0: [0]}),
        ),
        patch("neuro_py.io.loading.loadLFP", return_value=(sig, t)),
    ):
        loader = LFPLoader("dummy", channels=0, ext="lfp")

    phase = loader.get_phase(band2filter=[6, 12], ford=3)
    assert np.all(np.isfinite(phase))
    assert np.max(phase) <= np.pi + 1e-8
    assert np.min(phase) >= -np.pi - 1e-8


def test_LFPLoader_get_freq_phase_amp_values_are_finite_and_plausible():
    """Frequency/phase/amplitude outputs should be finite with non-negative amplitudes."""
    n_samples = 800
    t = np.arange(n_samples) / 1250.0
    sig = np.sin(2 * np.pi * 8 * t).astype(np.float32)

    with (
        patch(
            "neuro_py.io.loading.loadXML",
            return_value=(1, 1250.0, 20000.0, {0: [0]}),
        ),
        patch("neuro_py.io.loading.loadLFP", return_value=(sig, t)),
    ):
        loader = LFPLoader("dummy", channels=0, ext="lfp")

    _, phase, amplitude, amplitude_filtered, frequency = loader.get_freq_phase_amp(
        band2filter=[6, 12], ford=3, kernel_size=5
    )

    assert np.all(np.isfinite(phase))
    assert np.all(np.isfinite(amplitude))
    assert np.all(np.isfinite(amplitude_filtered))
    assert np.all(np.isfinite(frequency))
    assert np.all(amplitude >= 0)
    # Ignore edge artifacts and check central tendency near the injected 8 Hz tone.
    central_freq = frequency[0, 100:-100]
    assert np.abs(np.nanmedian(central_freq) - 8.0) < 2.0


def test_LFPLoader_get_freq_phase_amp_nonuniform_timestamps_branch():
    """Non-uniform abscissa values should execute the non-uniform dt branch safely."""
    n_samples = 400
    dt = np.linspace(1 / 1300.0, 1 / 1200.0, n_samples, dtype=np.float64)
    t = np.cumsum(dt) - dt[0]
    sig = np.sin(2 * np.pi * 8 * t).astype(np.float32)

    with (
        patch(
            "neuro_py.io.loading.loadXML",
            return_value=(1, 1250.0, 20000.0, {0: [0]}),
        ),
        patch("neuro_py.io.loading.loadLFP", return_value=(sig, t)),
    ):
        loader = LFPLoader("dummy", channels=0, ext="lfp")

    filt_sig, phase, amplitude, amplitude_filtered, frequency = (
        loader.get_freq_phase_amp(band2filter=[6, 12], ford=3, kernel_size=5)
    )

    for arr in (filt_sig, phase, amplitude, amplitude_filtered, frequency):
        assert arr.shape == (1, n_samples)

    # Core signal outputs should remain finite.
    assert np.all(np.isfinite(filt_sig))
    assert np.all(np.isfinite(phase))
    assert np.all(np.isfinite(amplitude))
    assert np.all(np.isfinite(amplitude_filtered))

    # Frequency should now remain finite in the non-uniform branch as well.
    assert np.all(np.isfinite(frequency))


def test_LFPLoader_individual_feature_methods_shapes_and_finite_values():
    """Individual feature methods should be callable independently and return valid shapes."""
    n_samples = 500
    t = np.arange(n_samples) / 1250.0
    sig_a = np.sin(2 * np.pi * 8 * t)
    sig_b = np.cos(2 * np.pi * 8 * t)
    lfp_data = np.vstack([sig_a, sig_b]).T.astype(np.float32)

    with (
        patch(
            "neuro_py.io.loading.loadXML",
            return_value=(2, 1250.0, 20000.0, {0: [0, 1]}),
        ),
        patch("neuro_py.io.loading.loadLFP", return_value=(lfp_data, t)),
    ):
        loader = LFPLoader("dummy", channels=None, ext="lfp")

    filt_sig = loader.get_filt_sig(band2filter=[6, 12], ford=3)
    phase = loader.get_phase(filt_sig=filt_sig)
    amplitude = loader.get_amplitude(filt_sig=filt_sig)
    amplitude_filtered = loader.get_amplitude_filtered(
        band2filter=[6, 12], ford=3, amplitude=amplitude
    )
    frequency = loader.get_frequency(phase=phase, kernel_size=5)

    expected_shape = (2, n_samples)
    assert filt_sig.shape == expected_shape
    assert phase.shape == expected_shape
    assert amplitude.shape == expected_shape
    assert amplitude_filtered.shape == expected_shape
    assert frequency.shape == expected_shape

    assert np.all(np.isfinite(phase))
    assert np.all(np.isfinite(amplitude))
    assert np.all(np.isfinite(amplitude_filtered))
    assert np.all(np.isfinite(frequency))


def test_LFPLoader_channels_reject_non_integer_values():
    """Non-integer numeric channel selectors should raise instead of silently truncating."""
    lfp_data = np.array(
        [[1.0, 10.0], [2.0, 20.0], [3.0, 30.0], [4.0, 40.0]], dtype=np.float32
    )
    timestep = np.array([0.0, 1.0, 2.0, 3.0])

    with (
        patch(
            "neuro_py.io.loading.loadXML",
            return_value=(2, 1250.0, 20000.0, {0: [0, 1]}),
        ),
        patch("neuro_py.io.loading.loadLFP", return_value=(lfp_data, timestep)),
    ):
        with pytest.raises(IndexError, match="must be integers"):
            LFPLoader("dummy", channels=[0.1, 1.0], ext="lfp")


def test_LFPLoader_get_frequency_requires_at_least_two_timestamps():
    """Frequency computation should fail gracefully for signals with <2 timestamps."""
    loader = LFPLoader.__new__(LFPLoader)
    loader._abscissa_vals = np.array([0.0], dtype=float)

    with pytest.raises(ValueError, match="At least 2 timestamps"):
        loader.get_frequency(phase=np.zeros((1, 1), dtype=np.float32))


def test_LFPLoader_phase_methods_raise_on_invalid_band():
    """Invalid band edges should raise from scipy.signal.butter in both methods."""
    n_samples = 200
    t = np.arange(n_samples) / 1250.0
    sig = np.sin(2 * np.pi * 8 * t).astype(np.float32)

    with (
        patch(
            "neuro_py.io.loading.loadXML",
            return_value=(1, 1250.0, 20000.0, {0: [0]}),
        ),
        patch("neuro_py.io.loading.loadLFP", return_value=(sig, t)),
    ):
        loader = LFPLoader("dummy", channels=0, ext="lfp")

    with pytest.raises(ValueError):
        loader.get_phase(band2filter=[600, 700], ford=3)
    with pytest.raises(ValueError):
        loader.get_freq_phase_amp(band2filter=[600, 700], ford=3, kernel_size=5)


def test_loadLFP_reads_binary_file():
    """Test loadLFP reads a binary lfp file and returns data and timestamps."""
    with tempfile.TemporaryDirectory() as temp_dir:
        basepath = os.path.join(temp_dir, "session_lfp")
        os.makedirs(basepath, exist_ok=True)
        basename = os.path.basename(basepath)

        data = np.array(
            [[1, 2], [3, 4], [5, 6], [7, 8]],
            dtype=np.int16,
        )
        lfp_path = os.path.join(basepath, f"{basename}.lfp")
        data.tofile(lfp_path)

        lfp, timestep = loadLFP(basepath, n_channels=2, frequency=2.0, ext="lfp")

        assert lfp.shape == (4, 2)
        assert timestep.shape[0] == 4
        assert np.allclose(timestep, np.array([0.0, 0.5, 1.0, 1.5]))

        if isinstance(lfp, np.memmap) and hasattr(lfp, "_mmap"):
            lfp._mmap.close()
        del lfp


def test_loadLFP_reads_selected_channel_list():
    """Test loadLFP with a list of channels returns selected columns only."""
    with tempfile.TemporaryDirectory() as temp_dir:
        basepath = os.path.join(temp_dir, "session_lfp_ch")
        os.makedirs(basepath, exist_ok=True)
        basename = os.path.basename(basepath)

        data = np.array(
            [[1, 10, 100], [2, 20, 200], [3, 30, 300], [4, 40, 400]],
            dtype=np.int16,
        )
        lfp_path = os.path.join(basepath, f"{basename}.lfp")
        data.tofile(lfp_path)

        lfp, timestep = loadLFP(
            basepath, n_channels=3, channel=[0, 2], frequency=2.0, ext="lfp"
        )

        assert lfp.shape == (4, 2)
        assert np.array_equal(lfp[:, 0], np.array([1, 2, 3, 4]))
        assert np.array_equal(lfp[:, 1], np.array([100, 200, 300, 400]))
        assert timestep.shape[0] == 4


def _write_epoch_dat_files(basepath, epochs_data):
    basename = os.path.basename(basepath)
    session_content = {
        "session": {
            "epochs": [
                {"name": name, "startTime": 0.0, "stopTime": 1.0}
                for name in epochs_data.keys()
            ]
        }
    }
    create_temp_mat_file(basepath, {f"{basename}.session.mat": session_content})
    for epoch_name, data in epochs_data.items():
        epoch_dir = os.path.join(basepath, epoch_name)
        os.makedirs(epoch_dir, exist_ok=True)
        amp_path = os.path.join(epoch_dir, "amplifier.dat")
        np.asarray(data, dtype=np.int16).tofile(amp_path)
    return session_content


def _write_epoch_open_ephys_dat_files(basepath, epochs_data):
    """Create per-epoch nested Open Ephys continuous.dat files."""
    basename = os.path.basename(basepath)
    session_content = {
        "session": {
            "epochs": [
                {"name": name, "startTime": 0.0, "stopTime": 1.0}
                for name in epochs_data.keys()
            ]
        }
    }
    create_temp_mat_file(basepath, {f"{basename}.session.mat": session_content})
    for epoch_name, data in epochs_data.items():
        oe_dir = os.path.join(
            basepath,
            epoch_name,
            "Record Node 101",
            "experiment1",
            "recording1",
            "continuous",
            "Acquisition_Board-100.Rhythm Data",
        )
        os.makedirs(oe_dir, exist_ok=True)
        dat_path = os.path.join(oe_dir, "continuous.dat")
        np.asarray(data, dtype=np.int16).tofile(dat_path)
    return session_content


def test_loadLFP_dat_fallback_memmap_like():
    """Fallback loads per-epoch amplifier.dat when session dat is missing."""
    with tempfile.TemporaryDirectory() as temp_dir:
        basepath = os.path.join(temp_dir, "session_dat_fallback")
        epochs_data = {
            "epoch1": np.array([[1, 10], [2, 20], [3, 30], [4, 40]], dtype=np.int16),
            "epoch2": np.array([[5, 50], [6, 60]], dtype=np.int16),
        }
        _write_epoch_dat_files(basepath, epochs_data)

        data, ts = loadLFP(basepath, n_channels=2, frequency=2.0, ext="dat")

        assert isinstance(data, VirtualConcatenatedDat)
        assert data.shape == (6, 2)
        assert np.allclose(ts, np.arange(6) / 2.0)
        assert np.array_equal(data[1:3], epochs_data["epoch1"][1:3])


def test_loadLFP_dat_fallback_cross_epoch_slice():
    """Fallback supports slices crossing epoch boundaries."""
    with tempfile.TemporaryDirectory() as temp_dir:
        basepath = os.path.join(temp_dir, "session_dat_cross")
        epochs_data = {
            "epoch1": np.array([[1, 10], [2, 20], [3, 30], [4, 40]], dtype=np.int16),
            "epoch2": np.array([[5, 50], [6, 60]], dtype=np.int16),
        }
        _write_epoch_dat_files(basepath, epochs_data)

        data, _ = loadLFP(basepath, n_channels=2, frequency=2.0, ext="dat")
        stitched = data[3:5]

        expected = np.vstack([epochs_data["epoch1"][3], epochs_data["epoch2"][0]])
        assert np.array_equal(stitched, expected)


def test_loadLFP_dat_fallback_channel_selection():
    """Fallback returns selected channels for int or list channel arguments."""
    with tempfile.TemporaryDirectory() as temp_dir:
        basepath = os.path.join(temp_dir, "session_dat_channels")
        epochs_data = {
            "epoch1": np.array([[1, 10], [2, 20]], dtype=np.int16),
            "epoch2": np.array([[3, 30], [4, 40]], dtype=np.int16),
        }
        _write_epoch_dat_files(basepath, epochs_data)

        one_ch, ts_one = loadLFP(
            basepath, n_channels=2, channel=1, frequency=1.0, ext="dat"
        )
        multi_ch, ts_multi = loadLFP(
            basepath, n_channels=2, channel=[0], frequency=1.0, ext="dat"
        )

        assert ts_one.shape[0] == 4
        expected_one = np.concatenate(
            [epochs_data["epoch1"][:, 1], epochs_data["epoch2"][:, 1]]
        )
        assert np.array_equal(one_ch, expected_one)
        assert multi_ch.shape == (4, 1)
        expected_multi = np.concatenate(
            [epochs_data["epoch1"][:, 0], epochs_data["epoch2"][:, 0]]
        )
        assert np.array_equal(multi_ch[:, 0], expected_multi)
        assert np.array_equal(ts_one, ts_multi)


def test_loadLFP_dat_fallback_open_ephys_nested_paths():
    """Fallback supports per-epoch Open Ephys nested continuous.dat files."""
    with tempfile.TemporaryDirectory() as temp_dir:
        basepath = os.path.join(temp_dir, "session_dat_open_ephys")
        epochs_data = {
            "2025-07-28_09-17-02": np.array(
                [[1, 10], [2, 20], [3, 30]], dtype=np.int16
            ),
            "2025-07-28_09-27-02": np.array([[4, 40], [5, 50]], dtype=np.int16),
        }
        _write_epoch_open_ephys_dat_files(basepath, epochs_data)

        data, ts = loadLFP(basepath, n_channels=2, frequency=2.0, ext="dat")

        assert isinstance(data, VirtualConcatenatedDat)
        assert data.shape == (5, 2)
        assert np.allclose(ts, np.arange(5) / 2.0)

        expected = np.vstack(
            [epochs_data["2025-07-28_09-17-02"], epochs_data["2025-07-28_09-27-02"]]
        )
        np.testing.assert_array_equal(data[:], expected)


def test_loadLFP_dat_fallback_mixed_intan_open_ephys_epochs():
    """Fallback supports sessions that mix Intan and Open Ephys epoch layouts."""
    with tempfile.TemporaryDirectory() as temp_dir:
        basepath = os.path.join(temp_dir, "session_dat_mixed")
        basename = os.path.basename(basepath)
        session_content = {
            "session": {
                "epochs": [
                    {"name": "epoch_intan", "startTime": 0.0, "stopTime": 1.0},
                    {
                        "name": "2025-07-28_09-17-02",
                        "startTime": 1.0,
                        "stopTime": 2.0,
                    },
                ]
            }
        }
        create_temp_mat_file(basepath, {f"{basename}.session.mat": session_content})

        intan_data = np.array([[1, 10], [2, 20]], dtype=np.int16)
        intan_dir = os.path.join(basepath, "epoch_intan")
        os.makedirs(intan_dir, exist_ok=True)
        intan_data.tofile(os.path.join(intan_dir, "amplifier.dat"))

        oe_data = np.array([[3, 30], [4, 40], [5, 50]], dtype=np.int16)
        oe_dir = os.path.join(
            basepath,
            "2025-07-28_09-17-02",
            "Record Node 101",
            "experiment1",
            "recording1",
            "continuous",
            "Acquisition_Board-100.Rhythm Data",
        )
        os.makedirs(oe_dir, exist_ok=True)
        oe_data.tofile(os.path.join(oe_dir, "continuous.dat"))

        data, ts = loadLFP(basepath, n_channels=2, frequency=1.0, ext="dat")
        expected = np.vstack([intan_data, oe_data])

        assert isinstance(data, VirtualConcatenatedDat)
        assert data.shape == expected.shape
        np.testing.assert_array_equal(data[:], expected)
        assert np.allclose(ts, np.arange(expected.shape[0]))


def test_loadLFP_dat_fallback_missing_epoch_file():
    """Fallback raises informative error when an epoch amplifier.dat is missing."""
    with tempfile.TemporaryDirectory() as temp_dir:
        basepath = os.path.join(temp_dir, "session_dat_missing")
        epochs_data = {
            "epoch1": np.array([[1, 10]], dtype=np.int16),
            "epoch2": np.array([[2, 20]], dtype=np.int16),
        }
        _write_epoch_dat_files(basepath, epochs_data)
        missing_path = os.path.join(basepath, "epoch2", "amplifier.dat")
        os.remove(missing_path)

        with pytest.raises(FileNotFoundError, match="amplifier.dat"):
            loadLFP(basepath, n_channels=2, frequency=1.0, ext="dat")


def test_loadLFP_dat_fallback_bad_file_size():
    """Fallback raises informative error on invalid amplifier.dat byte length."""
    with tempfile.TemporaryDirectory() as temp_dir:
        basepath = os.path.join(temp_dir, "session_dat_badsize")
        basename = os.path.basename(basepath)
        session_content = {
            "session": {
                "epochs": [{"name": "epoch1", "startTime": 0.0, "stopTime": 1.0}]
            }
        }
        create_temp_mat_file(basepath, {f"{basename}.session.mat": session_content})
        epoch_dir = os.path.join(basepath, "epoch1")
        os.makedirs(epoch_dir, exist_ok=True)
        amp_path = os.path.join(epoch_dir, "amplifier.dat")
        invalid_size = (2 * np.dtype(np.int16).itemsize) - 1
        with open(amp_path, "wb") as f:
            f.write(
                b"\x00" * invalid_size
            )  # size not divisible by n_channels * bytes_per_sample.

        with pytest.raises(ValueError, match="not divisible"):
            loadLFP(basepath, n_channels=2, frequency=1.0, ext="dat")


def test_loadLFP_dat_prefers_concatenated_file_when_present():
    """Existing behavior preserved when basename.dat exists."""
    with tempfile.TemporaryDirectory() as temp_dir:
        basepath = os.path.join(temp_dir, "session_dat_present")
        os.makedirs(basepath, exist_ok=True)
        basename = os.path.basename(basepath)
        session_content = {
            "session": {
                "epochs": [{"name": "epoch1", "startTime": 0.0, "stopTime": 1.0}]
            }
        }
        create_temp_mat_file(basepath, {f"{basename}.session.mat": session_content})

        data = np.array([[1, 2], [3, 4]], dtype=np.int16)
        dat_path = os.path.join(basepath, f"{basename}.dat")
        data.tofile(dat_path)

        result, _ = loadLFP(basepath, n_channels=2, frequency=1.0, ext="dat")
        assert isinstance(result, np.memmap)
        assert result.shape == (2, 2)

        # Explicitly release memmap-backed file handle before temp dir cleanup on Windows.
        result._mmap.close()
        del result


def test_load_position_reads_whl_and_replaces_missing_values():
    """Position loader reads the standard WHL layout and marks -1 as missing."""
    with tempfile.TemporaryDirectory() as temp_dir:
        filename = os.path.join(temp_dir, "position.whl")
        with open(filename, "w", encoding="utf-8") as file:
            file.write("x1\ty1\tx2\ty2\n1\t2\t-1\t4\n")

        position, fs = load_position(temp_dir, fs=50.0)

    assert fs == 50.0
    assert position.columns.tolist() == ["x1", "y1", "x2", "y2"]
    assert np.isnan(position.loc[0, "x2"])


def test_load_cell_metrics_allows_empty_session_metadata(monkeypatch):
    """Optional empty metadata is broadcast as missing rather than as a cell vector."""
    data = {
        "cell_metrics": {
            "UID": np.array([1, 2]),
            "putativeCellType": np.array(["Pyramidal", "Pyramidal"]),
            "brainRegion": np.array(["CA1", "PFC"]),
            "general": {
                "basename": "session",
                "cellCount": np.array([]),
                "animal": {"sex": np.array([])},
            },
        }
    }
    monkeypatch.setattr("os.path.exists", lambda _: True)
    monkeypatch.setattr("neuro_py.io.loading.load_mat", lambda _: data)

    metrics = load_cell_metrics("session", only_metrics=True)

    assert metrics is not None
    assert metrics["sex"].isna().all()
    assert metrics["cellCount"].tolist() == [2, 2]


def test_load_theta_rem_shift_broadcasts_scalar_phase_statistics(monkeypatch):
    """Session-level phase statistics do not break multi-unit result tables."""
    phase_data = {
        "phasestats": {"m": 0.5, "r": np.array([]), "k": 1.0, "p": 0.1, "mode": 0.0},
        "phasedistros": [],
        "spkphases": [],
    }
    data = {
        "rem_shift_data": {
            "UID": np.array([1, 2]),
            "circ_dist": np.array([0.1, 0.2]),
            "rem_shift": np.array([0.3, 0.4]),
            "non_rem_shift": np.array([0.5, 0.6]),
            "PhaseLockingData_rem": phase_data,
            "PhaseLockingData_wake": phase_data,
        }
    }
    monkeypatch.setattr("glob.glob", lambda _: ["theta_rem_shift.mat"])
    monkeypatch.setattr("neuro_py.io.loading.load_mat", lambda _: data)

    metrics, _ = load_theta_rem_shift("session")

    assert metrics["m_rem"].tolist() == [0.5, 0.5]
    assert metrics["r_wake"].isna().all()


def test_load_mua_events_broadcasts_session_metadata(monkeypatch):
    """MUA metadata arrays shorter than the event table are treated as session data."""
    data = {
        "HSE": {
            "timestamps": np.array([[1.0, 2.0], [3.0, 4.0]]),
            "peaks": np.array([1.5, 3.5]),
            "center": np.array([1.5, 3.5]),
            "duration": np.array([1.0, 1.0]),
            "amplitudes": np.array([4.0, 5.0]),
            "amplitudeUnits": np.array(["uV", "unused"], dtype=object),
            "detectorinfo": {"detectorname": np.array(["HSE", "unused"], dtype=object)},
        }
    }
    monkeypatch.setattr("glob.glob", lambda _: ["mua_ca1_pyr.events.mat"])
    monkeypatch.setattr("neuro_py.io.loading.load_mat", lambda _: data)

    events = load_mua_events("session")

    assert (events["amplitudeUnits"] == "uV").all()
    assert (events["detectorName"] == "HSE").all()


def test_load_deep_superficial_pads_incomplete_channel_metadata(monkeypatch):
    """Partial channel annotations retain all channels with explicit missing values."""
    data = {
        "deepSuperficialfromRipple": {
            "channel": np.array([1, 2]),
            "channelDistance": np.array([]),
            "channelClass": np.array(["deep"], dtype=object),
            "ripple_time_axis": np.array([0.0, 0.1]),
            "ripple_average": np.ones((2, 2)),
        }
    }
    monkeypatch.setattr("glob.glob", lambda _: ["channelinfo.mat"])
    monkeypatch.setattr("neuro_py.io.loading.load_mat", lambda _: data)

    channels, _, _ = load_deepSuperficialfromRipple("session")

    assert channels["channelDistance"].isna().all()
    assert channels["channelClass"].tolist() == ["deep", "unknown"]


@pytest.mark.parametrize(
    ("loader", "kwargs"),
    [
        (load_SWRunitMetrics, {}),
        (load_ied_events, {"manual_events": False}),
        (load_dentate_spikes, {"manual_events": False}),
        (load_theta_rem_shift, {}),
        (load_mua_events, {}),
    ],
)
def test_unavailable_mat_loaders_return_documented_empty_result(loader, kwargs):
    """MAT-backed loaders keep their established missing-file behavior."""
    with tempfile.TemporaryDirectory() as basepath:
        result = loader(basepath, **kwargs)

    if isinstance(result, tuple):
        assert result[0].empty
        assert np.isnan(result[1])
    else:
        assert result.empty


def test_load_barrage_events_uses_empty_result_when_file_is_missing():
    """Barrage loader warns and returns an empty table without event data."""
    with tempfile.TemporaryDirectory() as basepath:
        with pytest.warns(UserWarning, match="No barrage"):
            result = load_barrage_events(basepath)

    assert result.empty


def test_load_basic_data_composes_loader_results(monkeypatch):
    """Basic-data loader preserves the component outputs and XML sampling rate."""
    metrics = pd.DataFrame({"UID": [1]})
    additional = {"spikes": [np.array([0.1])]}
    ripples = pd.DataFrame({"start": [1.0], "stop": [2.0]})
    monkeypatch.setattr(
        "neuro_py.io.loading.loadXML", lambda _: (4, 1250, 20000, {0: [0]})
    )
    monkeypatch.setattr("neuro_py.io.loading.load_ripples_events", lambda _: ripples)
    monkeypatch.setattr(
        "neuro_py.io.loading.load_cell_metrics", lambda _: (metrics, additional)
    )

    result_metrics, result_data, result_ripples, fs_dat = load_basic_data("session")

    assert result_metrics is metrics
    assert result_data is additional
    assert result_ripples is ripples
    assert fs_dat == 20000


def test_loadXML_parses_basic_fields():
    """Test loadXML parses channels, sampling rates, and shank mappings."""
    with tempfile.TemporaryDirectory() as temp_dir:
        basepath = os.path.join(temp_dir, "session_xml")
        os.makedirs(basepath, exist_ok=True)
        basename = os.path.basename(basepath)
        xml_path = os.path.join(basepath, f"{basename}.xml")

        xml_content = """<?xml version=\"1.0\" encoding=\"UTF-8\"?>
<session>
    <acquisitionSystem>
        <nChannels>4</nChannels>
        <samplingRate>20000</samplingRate>
    </acquisitionSystem>
    <fieldPotentials>
        <lfpSamplingRate>1250</lfpSamplingRate>
    </fieldPotentials>
    <anatomicalDescription>
        <channelGroups>
            <group>
                <channel>0</channel>
                <channel>1</channel>
            </group>
            <group>
                <channel>2</channel>
                <channel>3</channel>
            </group>
        </channelGroups>
    </anatomicalDescription>
</session>
"""

        with open(xml_path, "w", encoding="utf-8") as f:
            f.write(xml_content)

        n_channels, fs, fs_dat, shank_to_channel = loadXML(basepath)

        assert n_channels == 4
        assert fs == 1250
        assert fs_dat == 20000
        assert shank_to_channel == {0: [0, 1], 1: [2, 3]}


def test_load_events_curation_is_opt_in_and_consistent(tmp_path):
    basepath = str(tmp_path / "session")
    create_temp_mat_file(
        basepath,
        {
            "session.my_events.events.mat": {
                "my_events": {
                    "timestamps": np.array([[1.0, 2.0], [3.0, 5.0], [7.0, 8.0]]),
                    "peaks": np.array([1.5, 4.0, 7.5]),
                    "amplitude": np.array([10.0, 20.0, 30.0]),
                    "flagged": np.array([2]),
                    "added": np.array([10.0]),
                }
            }
        },
    )
    raw = load_events(basepath, "my_events", load_pandas=True)
    assert raw["starts"].tolist() == [1.0, 3.0, 7.0]
    curated = load_events(
        basepath, "my_events", load_pandas=True, exclude_flagged=True, manual_events=True
    )
    assert curated["starts"].tolist() == [1.0, 7.0, 9.5]
    assert curated["stops"].tolist() == [2.0, 8.0, 10.5]
    assert curated["peaks"].tolist() == [1.5, 7.5, 10.0]
    assert curated["amplitude"].iloc[:2].tolist() == [10.0, 30.0]
    assert np.isnan(curated["amplitude"].iloc[2])
    epochs = load_events(basepath, "my_events", exclude_flagged=True, manual_events=True)
    np.testing.assert_allclose(epochs.data, curated[["starts", "stops"]].to_numpy())


def test_load_events_single_event_and_no_duration_for_manual(tmp_path):
    basepath = str(tmp_path / "session")
    create_temp_mat_file(
        basepath,
        {
            "session.my_events.events.mat": {
                "my_events": {
                    "timestamps": np.array([[1.0, 2.0]]),
                    "peaks": np.array([1.5]),
                    "flagged": np.array([1]),
                    "added": np.array([5.0]),
                }
            }
        },
    )
    raw = load_events(basepath, "my_events", load_pandas=True)
    assert raw["peaks"].tolist() == [1.5]
    with pytest.warns(UserWarning, match="without an existing event duration"):
        curated = load_events(
            basepath,
            "my_events",
            load_pandas=True,
            exclude_flagged=True,
            manual_events=True,
        )
    assert curated.empty
