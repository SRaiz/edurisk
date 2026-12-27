"""
Prepare a suggested outreach list for review.
"""

from fastapi import APIRouter, HTTPException, Request, status

from edurisk.api.dependencies import score_batch
from edurisk.schemas.outreach import OutreachRequest, OutreachResponse
from edurisk.services.outreach import rank_for_outreach

router = APIRouter(tags=["Outreach"])


@router.post("/outreach", responses={503: {"description": "Model resources unavailable."}})
def outreach(batch: OutreachRequest, request: Request) -> OutreachResponse:
    """
    Rank up to 1,000 students by dropout score for human review.

    Submit the whole group together. Each request has its own ranking and
    capacity. Places are rounded down, so small groups can have zero places.
    A shortlist flag is a suggestion for outreach only.
    """
    # A different capacity here applies to this request only.
    capacity = batch.outreach_capacity
    if capacity is None:
        metadata = getattr(request.app.state, "model_metadata", None)
        if metadata is None:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="The model metadata is unavailable.",
            )
        capacity = metadata.outreach_capacity

    predictions = score_batch(batch, request)
    ranked = rank_for_outreach(predictions, capacity)

    # Keep everyone in the response so I can see who came just below the cut-off.
    return OutreachResponse(
        total_students=len(ranked),
        outreach_capacity=capacity,
        available_slots=int(ranked["selected_for_outreach"].sum()),
        rankings=ranked.reset_index().to_dict(orient="records"),
    )
