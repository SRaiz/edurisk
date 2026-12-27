"""Score admission records without fitting the model again."""

import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline

from edurisk.features.preprocessing import ADMISSION_FEATURES


def predict_students(pipeline: Pipeline, students: pd.DataFrame) -> pd.DataFrame:
    """Return one class and dropout score per row, preserving the original index."""
    if students.empty or not students.columns.is_unique or not students.index.is_unique:
        raise ValueError("Provide at least one student with unique row IDs and columns.")
    if set(students.columns) != set(ADMISSION_FEATURES):
        raise ValueError("Provide exactly the seven admission features.")
    features = students[ADMISSION_FEATURES]
    if not all(pd.api.types.is_numeric_dtype(dtype) for dtype in features.dtypes):
        raise ValueError("All admission fields must be numeric.")
    if not np.isfinite(features.to_numpy(dtype=float)).all():
        raise ValueError("Admission fields must be finite.")
    for name in ["Admission grade", "Previous qualification (grade)"]:
        if not features[name].between(0, 200).all():
            raise ValueError(f"{name} must be between 0 and 200.")
    if not features["Daytime/evening attendance"].isin([0, 1]).all():
        raise ValueError("Attendance must be 0 or 1.")
    if not features["Application order"].isin(range(10)).all():
        raise ValueError("Application order must be a whole number from 0 to 9.")
    if not np.array_equal(pipeline.classes_, [0, 1]):
        raise ValueError("Expected classes 0 and 1.")
    return pd.DataFrame(
        {
            "predicted_outcome": pipeline.predict(features),
            "dropout_score": pipeline.predict_proba(features)[:, 1],
        },
        index=features.index,
    )
