"""
Check which issues stop the import and which ones only need a warning.
"""

import logging

import pandas as pd
import pytest

from edurisk.data.validation import (
    DataValidationError,
    validate_data_quality,
    validate_dataset,
    validate_structure,
    validate_student_records,
)


def test_valid_dataset(valid_dataset: pd.DataFrame) -> None:
    """
    Start with the unmodified example to check that it passes.
    """

    validate_dataset(valid_dataset)


def test_empty_dataset() -> None:
    """
    Column names alone are no use if I have no student rows.
    """

    df = pd.DataFrame()

    with pytest.raises(DataValidationError, match="Dataset is empty"):
        validate_structure(df)


def test_missing_required_column(valid_dataset: pd.DataFrame) -> None:
    """
    Stop early if a column I rely on is missing.
    """

    df = valid_dataset.drop(columns=["Admission grade"])

    with pytest.raises(DataValidationError, match="Missing required columns"):
        validate_structure(df)


def test_duplicate_column_names(valid_dataset: pd.DataFrame) -> None:
    """
    Two columns with the same name would make feature selection ambiguous.
    """

    df = pd.concat(
        [valid_dataset, valid_dataset[["Admission grade"]]],
        axis=1,
    )

    with pytest.raises(DataValidationError, match="Duplicate column names"):
        validate_structure(df)


def test_missing_values(valid_dataset: pd.DataFrame) -> None:
    """
    Catch missing entries before I start preparing the data.
    """

    valid_dataset.loc[0, "Admission grade"] = float("nan")

    with pytest.raises(DataValidationError, match="Missing values detected"):
        validate_data_quality(valid_dataset)


@pytest.mark.parametrize(
    ("column", "invalid_value"),
    [
        ("Age at enrollment", -5),
        ("Age at enrollment", 0),
        ("Admission grade", 250.0),
        ("Admission grade", -10.0),
        ("Application order", 15),
        ("Application order", -1),
        ("Daytime/evening attendance", 2),
        ("Previous qualification (grade)", 220.0),
        ("Displaced", 3),
        ("International", -1),
        ("Target", "Unknown"),
    ],
)
def test_invalid_student_record(
    valid_dataset: pd.DataFrame,
    column: str,
    invalid_value: int | float | str,
) -> None:
    """
    Check that the student record rules catch values outside the allowed range.
    """

    valid_dataset.loc[0, column] = invalid_value

    with pytest.raises(DataValidationError, match="student records failed validation"):
        validate_student_records(valid_dataset)


def test_duplicate_records_warning(
    valid_dataset: pd.DataFrame,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """
    Flag repeated records so I can look at them before deciding what to keep.
    """

    df = pd.concat(
        [valid_dataset, valid_dataset.iloc[[0]]],
        ignore_index=True,
    )

    with caplog.at_level(logging.WARNING):
        validate_data_quality(df)

    assert "duplicate records" in caplog.text


def test_unexpected_column_warning(
    valid_dataset: pd.DataFrame,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """
    An extra column is worth checking even if the required ones are present.
    """

    valid_dataset["Unexpected column"] = 1

    with caplog.at_level(logging.WARNING):
        validate_structure(valid_dataset)

    assert "Unexpected columns detected" in caplog.text


def test_unexpected_row_count_warning(
    valid_dataset: pd.DataFrame,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """
    Warn me if the number of students changes when I download the file again.
    """

    with caplog.at_level(logging.WARNING):
        validate_structure(valid_dataset)

    assert "Expected 4424 rows, received 2" in caplog.text


@pytest.mark.parametrize(
    ("column", "valid_value"),
    [
        ("Admission grade", 0.0),
        ("Admission grade", 200.0),
        ("Previous qualification (grade)", 0.0),
        ("Previous qualification (grade)", 200.0),
        ("Application order", 0),
        ("Application order", 9),
        ("Age at enrollment", 1),
        ("Target", "Enrolled"),
    ],
)
def test_valid_boundary_values(
    valid_dataset: pd.DataFrame,
    column: str,
    valid_value: int | float | str,
) -> None:
    """
    The lowest and highest allowed values should both pass.
    """

    valid_dataset.loc[0, column] = valid_value

    validate_student_records(valid_dataset)
