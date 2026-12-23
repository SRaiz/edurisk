"""
Centralised configuration for the Edurisk ML Application.
"""

from pathlib import Path
from typing import Literal, Self

from pydantic import Field, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    """
    Application settings for data ingestion and model development.
    """

    model_config = SettingsConfigDict(
        env_prefix="EDURISK_",
        env_file=PROJECT_ROOT / ".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # Dataset configuration
    dataset_id: int = Field(default=697, gt=0)
    dataset_filename: str = "students.csv"

    # Directory configuration
    data_dir: Path = PROJECT_ROOT / "data"
    artifacts_dir: Path = PROJECT_ROOT / "artifacts"
    reports_dir: Path = PROJECT_ROOT / "reports"

    # Reproducibility
    random_state: int = Field(default=42, ge=0, le=2**32 - 1)

    # Dataset splitting configuration
    validation_size: float = Field(default=0.15, gt=0, lt=1)
    test_size: float = Field(default=0.15, gt=0, lt=1)

    # Logging configuration
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"] = "INFO"

    @model_validator(mode="after")
    def validate_split_sizes(self) -> Self:
        """
        Ensure validation and test sizes leave data for training.
        """

        if self.validation_size + self.test_size >= 1:
            raise ValueError("The sum of validation_size and test_size must be less than 1.")

        return self

    @property
    def raw_data_dir(self) -> Path:
        """
        Return the raw dataset directory.
        """
        return self.data_dir / "raw"

    @property
    def processed_data_dir(self) -> Path:
        """
        Return the processed dataset directory.
        """
        return self.data_dir / "processed"

    @property
    def splits_dir(self) -> Path:
        """
        Return the directory containing persisted dataset splits.
        """
        return self.processed_data_dir / "splits"

    @property
    def train_data_path(self) -> Path:
        """
        Return the training dataset path.
        """
        return self.splits_dir / "train.csv"

    @property
    def validation_data_path(self) -> Path:
        """
        Return the validation dataset path.
        """
        return self.splits_dir / "validation.csv"

    @property
    def test_data_path(self) -> Path:
        """
        Return the test dataset path.
        """
        return self.splits_dir / "test.csv"

    @property
    def raw_data_path(self) -> Path:
        """
        Return the complete path to the raw dataset.
        """
        return self.raw_data_dir / self.dataset_filename

    @property
    def train_size(self) -> float:
        """
        Return the proportion of data reserved for training.
        """
        return 1.0 - self.holdout_size

    @property
    def holdout_size(self) -> float:
        """
        Return the combined validation and test proportion.
        """
        return self.validation_size + self.test_size

    @property
    def relative_test_size(self) -> float:
        """
        Return the test proportion within the temporary holdout.
        """
        return self.test_size / self.holdout_size


settings = Settings()
