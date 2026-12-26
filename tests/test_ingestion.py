"""Check what happens on the first download and when I run ingestion again."""

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pandas as pd
import pytest
from pandas.testing import assert_frame_equal

from edurisk.config import settings
from edurisk.data.ingestion import ingest_data, save_raw_dataset
from edurisk.data.validation import DataValidationError


def test_fresh_ingestion(
    tmp_path: Path,
    valid_dataset: pd.DataFrame,
    mock_uci_dataset: SimpleNamespace,
) -> None:
    """
    On the first run I should get a checked copy of the data on disk.
    """

    file_path = tmp_path / "raw" / "students.csv"

    with patch(
        "edurisk.data.ingestion.fetch_ucirepo",
        return_value=mock_uci_dataset,
    ) as mock_fetch:
        result = ingest_data(
            dataset_id=settings.dataset_id,
            file_path=file_path,
        )

    mock_fetch.assert_called_once_with(id=settings.dataset_id)

    assert file_path.is_file()

    assert_frame_equal(
        result,
        valid_dataset,
        check_like=True,
    )

    saved_data = pd.read_csv(file_path)

    assert_frame_equal(
        saved_data,
        result,
    )


def test_cached_ingestion(
    tmp_path: Path,
    valid_dataset: pd.DataFrame,
) -> None:
    """
    A second run should use the existing CSV without calling UCI again.
    """

    file_path = tmp_path / "students.csv"

    valid_dataset.to_csv(file_path, index=False)

    with patch("edurisk.data.ingestion.fetch_ucirepo") as mock_fetch:
        result = ingest_data(
            dataset_id=settings.dataset_id,
            file_path=file_path,
        )

    mock_fetch.assert_not_called()

    assert_frame_equal(result, valid_dataset)


def test_invalid_download_is_not_saved(
    tmp_path: Path,
    mock_uci_dataset: SimpleNamespace,
) -> None:
    """
    If the download fails validation, there should be no new CSV to reuse.
    """

    file_path = tmp_path / "students.csv"

    mock_uci_dataset.data.features.loc[0, "Age at enrollment"] = -5

    with (
        patch(
            "edurisk.data.ingestion.fetch_ucirepo",
            return_value=mock_uci_dataset,
        ),
        pytest.raises(DataValidationError, match="student records failed validation"),
    ):
        ingest_data(
            dataset_id=settings.dataset_id,
            file_path=file_path,
        )

    assert not file_path.exists()


def test_invalid_cached_dataset_is_preserved(
    tmp_path: Path,
    valid_dataset: pd.DataFrame,
) -> None:
    """
    Keep the invalid local file so I can check what went wrong.
    """

    file_path = tmp_path / "students.csv"

    invalid_dataset = valid_dataset.drop(columns=["Admission grade"])
    invalid_dataset.to_csv(file_path, index=False)

    original_content = file_path.read_bytes()

    with (
        patch("edurisk.data.ingestion.fetch_ucirepo") as mock_fetch,
        pytest.raises(DataValidationError, match="Missing required columns"),
    ):
        ingest_data(
            dataset_id=settings.dataset_id,
            file_path=file_path,
        )

    mock_fetch.assert_not_called()

    assert file_path.read_bytes() == original_content


def test_download_failure_does_not_create_file(tmp_path: Path) -> None:
    """
    A failed download should raise the error and leave no partial CSV.
    """

    file_path = tmp_path / "students.csv"

    with (
        patch(
            "edurisk.data.ingestion.fetch_ucirepo",
            side_effect=ConnectionError("Unable to connect to UCI"),
        ),
        pytest.raises(ConnectionError, match="Unable to connect to UCI"),
    ):
        ingest_data(
            dataset_id=settings.dataset_id,
            file_path=file_path,
        )

    assert not file_path.exists()


def test_failed_save_preserves_existing_file(
    tmp_path: Path,
    valid_dataset: pd.DataFrame,
) -> None:
    """
    If a write fails, only the previous file should remain.
    """

    file_path = tmp_path / "students.csv"

    valid_dataset.to_csv(file_path, index=False)

    original_content = file_path.read_bytes()

    with (
        patch.object(
            pd.DataFrame,
            "to_csv",
            side_effect=OSError("Disk write failed"),
        ),
        pytest.raises(OSError, match="Disk write failed"),
    ):
        save_raw_dataset(
            df=valid_dataset,
            file_path=file_path,
        )

    assert file_path.read_bytes() == original_content
    assert not list(tmp_path.glob("*.tmp"))
