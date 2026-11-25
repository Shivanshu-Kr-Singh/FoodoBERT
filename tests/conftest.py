"""Shared test fixtures for FoodoBERT test suite."""

import shutil
from pathlib import Path

import pytest

# Large data artifacts are gitignored (see .gitignore). Tests marked
# `requires_local_data` read them and skip cleanly on a fresh checkout / CI.
LOCAL_DATA_SENTINELS = (
    "data/processed/ingredient_vocabulary.json",
    "data/processed/cooking_process_vocabulary.json",
)


def local_data_missing():
    root = Path(__file__).resolve().parent.parent
    return not all((root / p).exists() for p in LOCAL_DATA_SENTINELS)


def pytest_collection_modifyitems(config, items):
    if not local_data_missing():
        return
    skip = pytest.mark.skip(reason="needs gitignored data/processed/ artifacts (not in a fresh checkout)")
    for item in items:
        if "requires_local_data" in item.keywords:
            item.add_marker(skip)


@pytest.fixture
def fixtures_dir():
    """Path to test fixtures directory."""
    return Path(__file__).parent / "fixtures"


@pytest.fixture
def mock_csv_path(fixtures_dir):
    """Path to the mock RecipeNLG CSV fixture."""
    return fixtures_dir / "mock_recipes.csv"


@pytest.fixture
def tmp_dataset_dir(tmp_path, mock_csv_path):
    """Create a temporary dataset directory with the mock CSV for testing."""
    dataset_dir = tmp_path / "dataset"
    dataset_dir.mkdir()
    shutil.copy(mock_csv_path, dataset_dir / "full_dataset.csv")
    return dataset_dir
