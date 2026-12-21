"""
Shared Pytest fixtures for the EduRisk test suite.
"""

from types import SimpleNamespace

import pandas as pd
import pytest

from edurisk.data.validation import EXPECTED_COLUMNS


@pytest.fixture
def valid_dataset() -> pd.DataFrame:
    """
    Create a small dataset satisfying the current validation rules.
    """

    data = {column: [0, 0] for column in sorted(EXPECTED_COLUMNS)}

    data.update(
        {
            "Application order": [1, 2],
            "Daytime/evening attendance": [1, 0],
            "Previous qualification (grade)": [145.0, 130.0],
            "Admission grade": [152.5, 135.0],
            "Age at enrollment": [21, 24],
            "Displaced": [0, 1],
            "International": [0, 1],
            "Target": ["Graduate", "Dropout"],
        }
    )

    return pd.DataFrame(data)


@pytest.fixture
def mock_uci_dataset(valid_dataset: pd.DataFrame) -> SimpleNamespace:
    """
    Create a mock UCI response containing features and target.
    """

    features = valid_dataset.drop(columns=["Target"])
    targets = valid_dataset[["Target"]]

    return SimpleNamespace(
        data=SimpleNamespace(
            features=features,
            targets=targets,
        )
    )
