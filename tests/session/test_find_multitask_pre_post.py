import numpy as np
import pandas as pd

from neuro_py.session import locate_epochs


def test_compress_repeated_epochs_keeps_distant_runs_separate() -> None:
    epochs = pd.DataFrame(
        {
            "environment": ["pre"] + ["track"] * 1999 + ["post"] * 2,
            "startTime": np.arange(2002),
            "stopTime": np.arange(1, 2003),
        }
    )

    compressed = locate_epochs.compress_repeated_epochs(epochs)

    assert compressed["environment"].tolist() == ["pre", "track", "post"]
    assert compressed["startTime"].tolist() == [0, 1, 2000]
    assert compressed["stopTime"].tolist() == [1, 2000, 2002]


def test_find_pre_task_post_accepts_list_input():
    mask, indices = locate_epochs.find_pre_task_post(["sleep", "maze", "sleep"])

    assert np.array_equal(mask, np.array([True, True, True]))
    assert indices == [0, 1, 2]


def test_find_pre_task_post_finds_shifted_pattern():
    mask, indices = locate_epochs.find_pre_task_post(["home", "sleep", "maze", "sleep"])

    assert np.array_equal(mask, np.array([False, True, True, True]))
    assert indices == [1, 2, 3]


def test_novel_epoch_selection_uses_row_positions_and_keeps_metadata() -> None:
    epochs = pd.DataFrame(
        {
            "environment": ["sleep", "maze", "sleep", "novel_maze", "sleep"],
            "behavioralParadigm": ["novel", "familiar", "rem", "novel", "nrem"],
        },
        index=[30, 20, 10, 40, 50],
    )
    original = epochs.copy()

    selected = locate_epochs.find_pre_task_post_optimize_novel(epochs)

    pd.testing.assert_frame_equal(selected, original.iloc[2:5].reset_index(drop=True))
    pd.testing.assert_frame_equal(epochs, original)


def test_final_novel_epoch_without_post_sleep_falls_back_to_complete_triplet() -> None:
    epochs = pd.DataFrame(
        {
            "environment": ["sleep", "maze", "sleep", "novel_maze"],
            "behavioralParadigm": [None, "familiar", None, "novel"],
        }
    )

    selected = locate_epochs.find_pre_task_post_optimize_novel(epochs)

    pd.testing.assert_frame_equal(selected, epochs.iloc[:3])


def test_find_multitask_pre_post():
    # Example usage
    df1 = pd.DataFrame(
        {
            "name": [
                "pre_task_sleep",
                "open_field",
                "injection",
                "post_task_sleep",
                "test",
                "post_task_sleep",
            ],
            "environment": [
                "sleep",
                "open_field",
                "home_cage",
                "sleep",
                "open_field",
                "sleep",
            ],
        }
    )

    epoch_list = locate_epochs.find_multitask_pre_post(
        df1["environment"], task_tag="open_field"
    )
    assert np.allclose(epoch_list, [[0, 1, 3], [3, 4, 5]])

    # Example usage
    df2 = pd.DataFrame(
        {
            "name": ["box", "box", "box", "sleep", "box", "sleep", "tmaze", "sleep"],
            "environment": [
                "box",
                "box",
                "box",
                "sleep",
                "box",
                "sleep",
                "tmaze",
                "sleep",
            ],
        }
    )

    epoch_list = locate_epochs.find_multitask_pre_post(
        df2["environment"], task_tag="box|tmaze"
    )
    assert np.allclose(epoch_list, [[3, 4, 5], [5, 6, 7]])
