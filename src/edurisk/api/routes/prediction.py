"""
Use the saved pipeline to predict dropout risk from a student's admission details.
"""

import pandas as pd
from fastapi import APIRouter, Request

from edurisk.api.dependencies import get_pipeline, score_batch
from edurisk.schemas.prediction import (
    BatchPredictionRequest,
    BatchPredictionResponse,
    PredictionRequest,
    PredictionResponse,
)
from edurisk.services.prediction import predict_students

router = APIRouter(prefix="/predict", tags=["Predictions"])


@router.post("", responses={503: {"description": "The trained pipeline is unavailable."}})
def predict_student(student: PredictionRequest, request: Request) -> PredictionResponse:
    """
    Return the predicted outcome and dropout score for one student.

    A predicted outcome of 1 represents dropout. The score is on a scale
    from 0 to 1 and can be used to compare students for outreach.
    """

    pipeline = get_pipeline(request)

    # The service expects the column names from Notebook 05. Putting the
    # dictionary inside a list gives me a DataFrame with one student per row.
    student_df = pd.DataFrame([student.model_dump(by_alias=True)])
    predictions = predict_students(pipeline, student_df)

    # The service can score several students. Here I only need the one record.
    result = predictions.to_dict(orient="records")[0]
    return PredictionResponse.model_validate(result)


@router.post("/batch", responses={503: {"description": "The trained pipeline is unavailable."}})
def predict_batch(batch: BatchPredictionRequest, request: Request) -> BatchPredictionResponse:
    """
    Predict dropout risk for 1 to 1,000 students in one request.

    Use a unique, non-empty string ID for each student. If any record is invalid,
    the entire request is rejected. Results follow the original student order.
    """
    predictions = score_batch(batch, request)

    # Bring each ID back from the index alongside its prediction.
    results = predictions.reset_index().to_dict(orient="records")
    return BatchPredictionResponse(predictions=results)
