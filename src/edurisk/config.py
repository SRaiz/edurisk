"""
I keep the paths, split sizes and random seed here so the notebooks,
training code and API can use the same settings.
"""

from pathlib import Path
from typing import Literal, Self

from pydantic import Field, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    """
    Read project defaults and any overrides from the EDURISK_ environment variables.
    """

    model_config = SettingsConfigDict(
        env_prefix="EDURISK_",
        env_file=PROJECT_ROOT / ".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # The dataset ID comes from UCI. The filename is what I use locally.
    dataset_id: int = Field(default=697, gt=0)
    dataset_filename: str = "students.csv"

    # Keep paths relative to the project so the notebooks can run from a different folder.
    data_dir: Path = PROJECT_ROOT / "data"
    artifacts_dir: Path = PROJECT_ROOT / "artifacts"
    reports_dir: Path = PROJECT_ROOT / "reports"

    # Use the same seed when I recreate the splits or run the models again.
    random_state: int = Field(default=42, ge=0, le=2**32 - 1)

    # Both percentages refer to the full dataset before I split it.
    validation_size: float = Field(default=0.15, gt=0, lt=1)
    test_size: float = Field(default=0.15, gt=0, lt=1)

    # Change this to DEBUG when I need to check the intermediate steps.
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"] = "INFO"

    @model_validator(mode="after")
    def validate_split_sizes(self) -> Self:
        """
        Check that I still have students left for training after setting aside both groups.
        """

        if self.validation_size + self.test_size >= 1:
            raise ValueError("The sum of validation_size and test_size must be less than 1.")

        return self

    @property
    def raw_data_dir(self) -> Path:
        """
        Folder where I keep the original file from UCI.
        """
        return self.data_dir / "raw"

    @property
    def processed_data_dir(self) -> Path:
        """
        Folder for the data I prepare from the original CSV.
        """
        return self.data_dir / "processed"

    @property
    def splits_dir(self) -> Path:
        """
        Keep the three splits together so I can reuse them across notebooks.
        """
        return self.processed_data_dir / "splits"

    @property
    def train_data_path(self) -> Path:
        """
        Training rows used for exploration, fitting and cross-validation.
        """
        return self.splits_dir / "train.csv"

    @property
    def validation_data_path(self) -> Path:
        """
        Validation rows used to compare the original and tuned models.
        """
        return self.splits_dir / "validation.csv"

    @property
    def test_data_path(self) -> Path:
        """
        Students kept aside until I finish comparing the models.
        """
        return self.splits_dir / "test.csv"

    @property
    def raw_data_path(self) -> Path:
        """
        Location of the CSV to check before downloading the dataset again.
        """
        return self.raw_data_dir / self.dataset_filename

    @property
    def train_size(self) -> float:
        """
        Share left for training after I take out validation and test students.
        """
        return 1.0 - self.holdout_size

    @property
    def holdout_size(self) -> float:
        """
        Share I need to set aside in the first of the two splits.
        """
        return self.validation_size + self.test_size

    @property
    def relative_test_size(self) -> float:
        """
        Work out the test share for the second split.

        For example, if I set aside 30% of the students and need 15% of the
        original group for testing, I need half of the students I set aside.
        """
        return self.test_size / self.holdout_size


settings = Settings()
