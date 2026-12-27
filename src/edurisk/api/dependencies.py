"""
Share the loaded model and batch scoring steps across API routes.
"""

import pandas as pd
from fastapi import HTTPException, Request, status
from sklearn.pipeline import Pipeline

from edurisk.schemas.prediction import BatchPredictionRequest
from edurisk.services.prediction import predict_students


def get_pipeline(request: Request) -> Pipeline:
    """
    Prediction and outreach endpoints use the same pipeline and availability check.
    """
    # I loaded the pipeline at startup, so I can reuse it for each request.
    pipeline = getattr(request.app.state, "pipeline", None)
    if pipeline is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="The trained pipeline is unavailable.",
        )
    return pipeline


def score_batch(batch: BatchPredictionRequest, request: Request) -> pd.DataFrame:
    """
    Use the same scores for batch predictions and outreach rankings.
    """
    pipeline = get_pipeline(request)

    # Keep the student IDs as the index so that only the seven admission
    # details reach the model and each score stays with the right student.
    records = [student.model_dump(by_alias=True) for student in batch.students]
    students = pd.DataFrame(records).set_index("student_id")
    return predict_students(pipeline, students)
