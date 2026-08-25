"""Tests to validate the format of the eval tasks in datasets."""

import pathlib

import pytest

from home_assistant_datasets.datasets.assist_data_loader import (
    Action,
    read_dataset_records,
)
from home_assistant_datasets.datasets.assist_eval_task import generate_assist_eval_tasks
from home_assistant_datasets.datasets.dataset_card import read_dataset_card
from home_assistant_datasets.entity_state import EntityState
from home_assistant_datasets.entity_state.diff import get_unexpected_states

DATASETS = [
    "assist",
    "assist-mini",
    "automations",
    "intents",
]


DATASET_PATH = pathlib.Path("datasets/")
IGNORE_FILES = {"__pycache__"}
DATASET_PATHS = [DATASET_PATH / dataset for dataset in DATASETS]


@pytest.mark.parametrize(
    "dataset", DATASET_PATHS, ids=[str(path) for path in DATASET_PATHS]
)
def test_eval_tasks(dataset: str) -> None:
    """Test the format of the record files."""
    for record in read_dataset_records(read_dataset_card(dataset)):
        for eval_task in generate_assist_eval_tasks(record):
            assert eval_task.input_text
            assert eval_task.category
            assert eval_task.task_num is None


def test_assert_task_num() -> None:
    """Test that we can generate multiple tasks for a single record."""
    record = next(read_dataset_records(read_dataset_card(DATASET_PATHS[0])))
    task_iter = generate_assist_eval_tasks(record, 2)

    # Two instances of the first record in the dataset
    eval_task = next(task_iter)
    assert eval_task.task_num == 0
    eval_task = next(task_iter)
    assert eval_task.task_num == 1

    # Two instances of the second record in the dataset
    eval_task = next(task_iter)
    assert eval_task.task_num == 0
    eval_task = next(task_iter)
    assert eval_task.task_num == 1


@pytest.mark.parametrize(
    "dataset", DATASET_PATHS, ids=[str(path) for path in DATASET_PATHS]
)
def test_ignore_changes_names_attributes(dataset: pathlib.Path) -> None:
    """Test that ignore_changes lists attribute names directly."""
    for record in read_dataset_records(read_dataset_card(dataset)):
        for action in record.tests or ():
            for entity_id, ignored in (action.ignore_changes or {}).items():
                # a mapping nested under "attributes" decodes to that literal key
                assert "attributes" not in ignored, (
                    f"ignore_changes for {entity_id} nests names under 'attributes'"
                )


def find_action(dataset: str, sentence: str) -> Action:
    """Return the dataset action containing the specified sentence."""
    for record in read_dataset_records(read_dataset_card(DATASET_PATH / dataset)):
        for action in record.tests or ():
            if sentence in action.sentences:
                return action
    raise AssertionError(f"No action in {dataset} with sentence: {sentence}")


def test_light_color_ignores_derived_color_attributes() -> None:
    """Test that setting a light red does not trip a diff on derived color attributes."""
    action = find_action("intents", "bedroom color red")

    setup = {
        "light.bedroom_lamp": EntityState(
            state="on",
            attributes={
                "brightness": 102,
                "color_mode": "rgb",
                "rgb_color": [0, 0, 255],
                "xy_color": [0.136, 0.04],
                "hs_color": [240.0, 100.0],
            },
        )
    }
    updated = {
        "light.bedroom_lamp": EntityState(
            state="on",
            attributes={
                "brightness": 102,
                "color_mode": "rgb",
                "rgb_color": [255, 0, 0],
                "xy_color": [0.701, 0.299],
                "hs_color": [0.0, 100.0],
            },
        )
    }

    assert not get_unexpected_states(
        setup,
        updated,
        action.expect_changes or {},
        action.ignore_changes or {},
    )
