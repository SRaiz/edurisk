"""
Describe the group being considered for outreach and the resulting shortlist.
"""

from pydantic import BaseModel, Field

from edurisk.schemas.prediction import BatchPredictionRequest, StudentPrediction


class OutreachRequest(BatchPredictionRequest):
    """
    Use the same admission details and unique IDs as a batch prediction.
    """

    # If I leave this out, the API uses the capacity saved with the model.
    outreach_capacity: float | None = Field(
        default=None,
        gt=0,
        le=1,
        description="Fraction to shortlist. Omit to use the saved capacity (currently 0.20).",
    )


class RankedStudent(StudentPrediction):
    """
    Keep the original prediction so I can compare it with the outreach decision.
    """

    risk_rank: int = Field(ge=1)
    selected_for_outreach: bool


class OutreachResponse(BaseModel):
    """
    Show the capacity used and where each student fell in this batch.
    """

    total_students: int
    outreach_capacity: float
    available_slots: int
    rankings: list[RankedStudent]
