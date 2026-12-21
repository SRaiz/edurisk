"""
Centralised configuration for the Edurisk ML Application.
"""

from pathlib import Path
from typing import Literal

from pydantic import Field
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

    # Logging configuration
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"] = "INFO"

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
    def raw_data_path(self) -> Path:
        """
        Return the complete path to the raw dataset.
        """
        return self.raw_data_dir / self.dataset_filename


settings = Settings()
