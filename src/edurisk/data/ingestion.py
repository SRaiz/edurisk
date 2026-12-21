"""
Data ingestion utilities for the EduRisk project.
"""

import logging
from pathlib import Path
from tempfile import NamedTemporaryFile

import pandas as pd
from ucimlrepo import fetch_ucirepo

from edurisk.config import settings
from edurisk.data.validation import validate_dataset
from edurisk.logging_config import configure_logging

logger = logging.getLogger(__name__ if __name__ != "__main__" else "edurisk.data.ingestion")


def download_dataset(dataset_id: int) -> pd.DataFrame:
    """
    Download the student dataset from the UCI ML Repository.

    Args:
        dataset_id: Unique identifier of the UCI dataset

    Returns:
        A dataframe containing the original features and target.
    """

    logger.info(f"Downloading dataset from UCI with ID {dataset_id}.")

    dataset = fetch_ucirepo(id=dataset_id)
    logger.info("Dataset downloaded successfully.")

    features = dataset.data.features
    target = dataset.data.targets
    logger.debug("Feature matrix shape: %s", features.shape)
    logger.debug("Target shape: %s", target.shape)

    df = pd.concat([features, target], axis=1)
    logger.info(
        "Dataset contains %d rows and %d columns",
        df.shape[0],
        df.shape[1],
    )

    return df


def save_raw_dataset(df: pd.DataFrame, file_path: Path) -> None:
    """
    Save the raw dataset to a CSV file.

    Args:
        df: DataFrame containing the downloaded dataset.
        file_path: Destination path for the raw CSV file.
    """

    file_path.parent.mkdir(parents=True, exist_ok=True)

    logger.info("Saving raw dataset to %s", file_path)

    with NamedTemporaryFile(
        dir=file_path.parent,
        suffix=".tmp",
        delete=False,
    ) as temp_file:
        temp_path = Path(temp_file.name)

    try:
        df.to_csv(temp_path, index=False, encoding="utf-8")
        temp_path.replace(file_path)
    finally:
        temp_path.unlink(missing_ok=True)

    logger.info("Raw dataset saved successfully.")


def load_raw_dataset(file_path: Path) -> pd.DataFrame:
    """
    Load the raw student dataset from a CSV file.

    Args:
        file_path: Path to the raw dataset.

    Returns:
        A DataFrame containing the raw student dataset.
    """

    logger.info("Loading raw dataset from %s", file_path)

    df = pd.read_csv(file_path, encoding="utf-8")

    logger.info(
        "Loaded %d rows and %d columns.",
        df.shape[0],
        df.shape[1],
    )

    return df


def ingest_data(dataset_id: int, file_path: Path) -> pd.DataFrame:
    """
    Obtain, validate and persist the raw student dataset.

    Reuse an existing local dataset when available. Otherwise,
    download the dataset from UCI and save it after validation.

    Args:
        dataset_id: Unique identifier of the UCI dataset.
        file_path: Local path to the raw dataset.

    Returns:
        A validated student DataFrame.
    """

    logger.info("Starting data ingestion.")

    dataset_exists = file_path.is_file()

    if dataset_exists:
        logger.info("Existing dataset found. Skipping download.")
        df = load_raw_dataset(file_path)

    else:
        logger.info("No local dataset found. Downloading from UCI.")
        df = download_dataset(dataset_id)

    validate_dataset(df)

    if not dataset_exists:
        save_raw_dataset(
            df=df,
            file_path=file_path,
        )

    logger.info("Data ingestion completed successfully.")

    return df


def main() -> None:
    """
    Run the EduRisk data ingestion pipeline.
    """

    configure_logging()

    ingest_data(
        dataset_id=settings.dataset_id,
        file_path=settings.raw_data_path,
    )


if __name__ == "__main__":
    main()
