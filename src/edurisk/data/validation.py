"""
Dataset validation utilities for the EduRisk project.
"""

import logging

import pandas as pd
from pydantic import ValidationError

from edurisk.schemas.student import StudentRecord

logger = logging.getLogger(__name__)

EXPECTED_ROW_COUNT = 4424

EXPECTED_COLUMNS = frozenset(
    {
        "Marital Status",
        "Application mode",
        "Application order",
        "Course",
        "Daytime/evening attendance",
        "Previous qualification",
        "Previous qualification (grade)",
        "Nacionality",
        "Mother's qualification",
        "Father's qualification",
        "Mother's occupation",
        "Father's occupation",
        "Admission grade",
        "Displaced",
        "Educational special needs",
        "Debtor",
        "Tuition fees up to date",
        "Gender",
        "Scholarship holder",
        "Age at enrollment",
        "International",
        "Curricular units 1st sem (credited)",
        "Curricular units 1st sem (enrolled)",
        "Curricular units 1st sem (evaluations)",
        "Curricular units 1st sem (approved)",
        "Curricular units 1st sem (grade)",
        "Curricular units 1st sem (without evaluations)",
        "Curricular units 2nd sem (credited)",
        "Curricular units 2nd sem (enrolled)",
        "Curricular units 2nd sem (evaluations)",
        "Curricular units 2nd sem (approved)",
        "Curricular units 2nd sem (grade)",
        "Curricular units 2nd sem (without evaluations)",
        "Unemployment rate",
        "Inflation rate",
        "GDP",
        "Target",
    }
)


class DataValidationError(ValueError):
    """
    Raised when the dataset fails required validation checks.
    """


def validate_structure(df: pd.DataFrame) -> None:
    """
    Validate dataset dimensions and expected column names.

    Args:
        df: Raw student dataset.

    Raises:
        DataValidationError: If the dataset structure is invalid.
    """

    if df.empty:
        raise DataValidationError("Dataset is empty.")

    if not df.columns.is_unique:
        duplicate_columns = df.columns[df.columns.duplicated()].tolist()

        raise DataValidationError(f"Duplicate column names detected: {duplicate_columns}")

    actual_columns = set(df.columns)

    missing_columns = EXPECTED_COLUMNS - actual_columns
    unexpected_columns = actual_columns - EXPECTED_COLUMNS

    if missing_columns:
        raise DataValidationError(f"Missing required columns: {sorted(missing_columns)}")

    if unexpected_columns:
        logger.warning(
            "Unexpected columns detected: %s",
            sorted(unexpected_columns),
        )

    if len(df) != EXPECTED_ROW_COUNT:
        logger.warning(
            "Expected %d rows, received %d.",
            EXPECTED_ROW_COUNT,
            len(df),
        )

    logger.info("Dataset structure validation passed.")


def validate_data_quality(df: pd.DataFrame) -> None:
    """
    Check the dataset for missing values and duplicate records.

    Args:
        df: Raw student dataset.

    Raises:
        DataValidationError: If missing values are detected.
    """

    missing_counts = df.isna().sum()
    missing_columns = missing_counts[missing_counts > 0]

    if not missing_columns.empty:
        raise DataValidationError(f"Missing values detected: {missing_columns.to_dict()}")

    duplicate_count = int(df.duplicated().sum())

    if duplicate_count > 0:
        logger.warning(
            "Found %d duplicate records. Further investigation required.",
            duplicate_count,
        )
    else:
        logger.info("No duplicate records detected.")

    logger.info("Dataset quality validation completed.")


def validate_student_records(df: pd.DataFrame) -> None:
    """
    Validate individual student records using Pydantic.

    Args:
        df: Raw student dataset.

    Raises:
        DataValidationError: If any student records are invalid.
    """

    invalid_count = 0

    for record in df.to_dict(orient="records"):
        try:
            StudentRecord.model_validate(record)

        except ValidationError:
            invalid_count += 1

    if invalid_count > 0:
        raise DataValidationError(
            f"{invalid_count} out of {len(df)} student records failed validation."
        )

    logger.info("All %d student records passed schema validation.", len(df))


def validate_dataset(df: pd.DataFrame) -> None:
    """
    Run all required validation checks on the raw dataset.

    Args:
        df: Raw student dataset.

    Raises:
        DataValidationError: If a required validation check fails.
    """

    logger.info("Starting dataset validation.")

    validate_structure(df)
    validate_data_quality(df)
    validate_student_records(df)

    logger.info("Dataset validation completed successfully.")
