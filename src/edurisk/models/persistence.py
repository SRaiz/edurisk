"""
Save the fitted pipeline together with the settings used for the final run.
"""

import json
from pathlib import Path

import joblib
from sklearn.pipeline import Pipeline
from sklearn.utils.validation import check_is_fitted

from edurisk.config import settings

MODEL_DIR = settings.artifacts_dir / "models"


def save_pipeline(pipeline: Pipeline, metadata: dict, directory: Path = MODEL_DIR) -> Path:
    """
    Keep the fitted encoder and scaler with the classifier for future predictions.
    """

    # I want to catch an unfitted pipeline before I overwrite the model I saved earlier.
    check_is_fitted(pipeline)
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / "dropout_pipeline.joblib"

    # I'll check that I can write the settings as JSON before saving either file.
    # This way I can look up the features and library versions without loading the model.
    description = json.dumps(metadata, indent=2, allow_nan=False)

    # Saving the preprocessing steps too means a new batch of students will use
    # the same course categories and grade scaling I learnt during training.
    joblib.dump(pipeline, path, compress=3)
    (directory / "model_metadata.json").write_text(description + "\n", encoding="utf-8")
    return path


def load_pipeline(directory: Path = MODEL_DIR) -> Pipeline:
    """
    Only load a trusted local Joblib file. Loading one can execute code.
    """
    pipeline = joblib.load(directory / "dropout_pipeline.joblib")

    # Check the copy I loaded from disk before I use it for any predictions.
    check_is_fitted(pipeline)
    return pipeline


def load_model_metadata(directory: Path = MODEL_DIR) -> dict:
    """
    Load the information I saved alongside the final trained
    pipeline in Notebook 05.

    This includes the selected model, admission features,
    training details and the outreach target.
    """

    # The metadata file is stored in the same folder as the
    # trained pipeline.
    metadata_path = directory / "model_metadata.json"

    # Read the JSON file and convert its contents into a Python
    # dictionary so that I can access the individual fields.
    with metadata_path.open("r", encoding="utf-8") as file:
        metadata = json.load(file)

    if not isinstance(metadata, dict):
        raise ValueError("Model metadata must be a JSON object.")

    return metadata
