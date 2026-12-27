"""
Create the three files I use across notebooks and keep the original student row IDs.
"""

import logging
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd
from sklearn.model_selection import train_test_split

from edurisk.config import Settings, settings
from edurisk.data.ingestion import ingest_data
from edurisk.data.validation import DataValidationError
from edurisk.logging_config import configure_logging

logger = logging.getLogger(__name__ if __name__ != "__main__" else "edurisk.data.splitting")

TARGET_COLUMN = "Target"
ENCODED_TARGET_COLUMN = "Dropout"
ROW_ID_COLUMN = "row_id"
TARGET_MAPPING = {
    "Dropout": 1,
    "Graduate": 0,
    "Enrolled": 0,
}


@dataclass(frozen=True)
class DatasetSplits:
    """
    Keep the features and outcomes together for each of the three groups.
    """

    X_train: pd.DataFrame
    y_train: pd.Series

    X_val: pd.DataFrame
    y_val: pd.Series

    X_test: pd.DataFrame
    y_test: pd.Series


def encode_target(target: pd.Series) -> pd.Series:
    """
    Record whether the student had dropped out by the time the outcome was recorded.
    Dropout is encoded as 1. Graduate and Enrolled are encoded
    as 0 based on their recorded status at the observation point.

    Args:
        target: Original student outcome labels.

    Returns:
        Binary target series containing 0 and 1.

    Raises:
        DataValidationError: If missing or unknown labels are found.
    """

    logger.info("Encoding student outcomes into a binary target.")

    if target.isna().any():
        raise DataValidationError("Target contains missing values.")

    unknown_labels = set(target.unique()) - set(TARGET_MAPPING)
    if unknown_labels:
        raise DataValidationError(f"Unexpected target labels: {sorted(unknown_labels, key=str)}")

    encoded_target = target.map(TARGET_MAPPING).astype("int8")

    logger.info("Target encoding completed successfully.")

    return encoded_target


def split_dataset(
    X: pd.DataFrame,
    y: pd.Series,
    config: Settings,
) -> DatasetSplits:
    """
    Split the students twice and keep a similar dropout rate in each group.

    Args:
        X: Feature matrix containing the original student features.
        y: Encoded binary dropout target.
        config: Application configuration containing split proportions
            and the random seed.

    Returns:
        A DatasetSplits object containing all six partitions.

    Raises:
        DataValidationError: If the input data fails integrity checks.
    """

    logger.info("Starting stratified dataset splitting")

    if X.empty or y.empty:
        raise DataValidationError("Features and target must not be empty.")

    if not X.index.equals(y.index):
        raise DataValidationError("Feature and target indices are not aligned.")

    if not X.index.is_unique:
        raise DataValidationError("Dataset indices must be unique.")

    if TARGET_COLUMN in X.columns:
        raise DataValidationError("Target column detected in feature matrix.")

    if y.isna().any() or set(y.unique()) != {0, 1}:
        raise DataValidationError("Target must contain both binary classes without missing values.")

    # I need 15% for validation and 15% for testing by default, so I set aside 30% first.
    X_train, X_temp, y_train, y_temp = train_test_split(
        X,
        y,
        test_size=config.holdout_size,
        random_state=config.random_state,
        stratify=y,
    )

    # Now I only have those 30% of the rows left. To get 15% of the original data for testing,
    # I need half of this group. The settings work out the ratio if I change either size.
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp,
        y_temp,
        test_size=config.relative_test_size,
        random_state=config.random_state,
        stratify=y_temp,
    )

    logger.info("Training dataset: %d records.", len(X_train))
    logger.info("Validation dataset: %d records.", len(X_val))
    logger.info("Test dataset: %d records.", len(X_test))

    logger.info("Dataset splitting completed successfully.")

    return DatasetSplits(
        X_train=X_train,
        y_train=y_train,
        X_val=X_val,
        y_val=y_val,
        X_test=X_test,
        y_test=y_test,
    )


def prepare_split_for_storage(
    X: pd.DataFrame,
    y: pd.Series,
) -> pd.DataFrame:
    """
    Put each student's outcome back alongside their features before saving the CSV.

    Args:
        X: Feature matrix for an individual dataset split.
        y: Corresponding encoded target.

    Returns:
        A DataFrame indexed by the original row ID.

    Raises:
        DataValidationError: If features and target are inconsistent.
    """

    if not X.index.equals(y.index):
        raise DataValidationError("Cannot save a split with misaligned features and target.")

    if not X.index.is_unique:
        raise DataValidationError("Row identifiers must be unique.")

    reserved_columns = {
        TARGET_COLUMN,
        ENCODED_TARGET_COLUMN,
        ROW_ID_COLUMN,
    }

    conflicting_columns = reserved_columns.intersection(X.columns)

    if conflicting_columns:
        raise DataValidationError(
            f"Reserved columns found in features: {sorted(conflicting_columns)}"
        )

    split_df = X.copy()

    split_df[ENCODED_TARGET_COLUMN] = y

    split_df.index.name = ROW_ID_COLUMN

    return split_df


def save_dataset_splits(
    splits: DatasetSplits,
    output_dir: Path,
) -> None:
    """
    Save the three CSV files together once all three are ready.
    If the folder already exists, keep the splits used in the earlier experiments.

    Args:
        splits: DatasetSplits containing all three partitions.
        output_dir: Destination directory for the split files.

    Raises:
        FileExistsError: If the split directory already exists.
        DataValidationError: If a split fails integrity checks.
    """

    if output_dir.exists():
        raise FileExistsError(
            f"Dataset splits already exist at {output_dir}. Refusing to overwrite existing splits."
        )

    output_dir.parent.mkdir(parents=True, exist_ok=True)

    datasets = {
        "train.csv": (splits.X_train, splits.y_train),
        "validation.csv": (splits.X_val, splits.y_val),
        "test.csv": (splits.X_test, splits.y_test),
    }

    with TemporaryDirectory(dir=output_dir.parent) as temp_dir:
        staging_dir = Path(temp_dir) / "splits"
        staging_dir.mkdir()

        for filename, (X, y) in datasets.items():
            split_df = prepare_split_for_storage(X, y)

            split_df.to_csv(
                staging_dir / filename,
                index=True,
                encoding="utf-8",
            )

            logger.info(
                "Prepared %s with %d records.",
                filename,
                len(split_df),
            )

        staging_dir.rename(output_dir)

    logger.info("All dataset splits saved to %s.", output_dir)


def main() -> None:
    """Check existing files against the split I would get with the current settings."""
    configure_logging()
    paths = (settings.train_data_path, settings.validation_data_path, settings.test_data_path)
    if settings.splits_dir.exists() and not all(path.is_file() for path in paths):
        raise DataValidationError(
            "Incomplete split directory. Expected train.csv, validation.csv and test.csv."
        )

    df = ingest_data(
        dataset_id=settings.dataset_id,
        file_path=settings.raw_data_path,
    )

    X = df.drop(columns=[TARGET_COLUMN])
    y = encode_target(df[TARGET_COLUMN])

    splits = split_dataset(
        X=X,
        y=y,
        config=settings,
    )

    if settings.splits_dir.exists():
        # A file can still exist after someone removes a row or changes the seed.
        # Comparing each row with the original split also checks IDs, order and labels.
        expected = (
            (splits.X_train, splits.y_train),
            (splits.X_val, splits.y_val),
            (splits.X_test, splits.y_test),
        )
        for path, (features, target) in zip(paths, expected, strict=True):
            reference = prepare_split_for_storage(features, target)
            try:
                saved = pd.read_csv(path, index_col=ROW_ID_COLUMN)
                pd.testing.assert_frame_equal(saved, reference, check_dtype=False, check_exact=True)
            except (ValueError, AssertionError, KeyError) as error:
                raise DataValidationError(
                    f"{path.name} does not match the raw data and current split settings. "
                    "Check the source and settings before regenerating. No files were replaced."
                ) from error

        logger.info("Verified all three existing splits. Skipping generation.")
        return

    save_dataset_splits(
        splits=splits,
        output_dir=settings.splits_dir,
    )

    logger.info("Dataset preparation completed successfully.")


if __name__ == "__main__":
    main()
