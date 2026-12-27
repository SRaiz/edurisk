"""Save the fitted pipeline together with the settings used for the final run."""

import json
from pathlib import Path

import joblib
from sklearn.pipeline import Pipeline
from sklearn.utils.validation import check_is_fitted

from edurisk.config import settings

MODEL_DIR = settings.artifacts_dir / "models"


def save_pipeline(pipeline: Pipeline, metadata: dict, directory: Path = MODEL_DIR) -> Path:
    """Keep the fitted encoder and scaler with the classifier for future predictions."""
    check_is_fitted(pipeline)
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / "dropout_pipeline.joblib"
    description = json.dumps(metadata, indent=2, allow_nan=False)
    joblib.dump(pipeline, path, compress=3)
    (directory / "model_metadata.json").write_text(description + "\n", encoding="utf-8")
    return path


def load_pipeline(directory: Path = MODEL_DIR) -> Pipeline:
    """Only load a trusted local Joblib file. Loading one can execute code."""
    pipeline = joblib.load(directory / "dropout_pipeline.joblib")
    check_is_fitted(pipeline)
    return pipeline
