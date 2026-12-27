"""
Make the information saved alongside the trained model available
through the EduRisk API.
"""

from fastapi import APIRouter, HTTPException, Request, status

# Keep all model-related endpoints together under the same URL
# prefix and the same section in the API documentation.
router = APIRouter(
    prefix="/model",
    tags=["Model"],
)


@router.get("/info")
def get_model_info(request: Request) -> dict:
    """
    Return information about the model currently being used
    to generate student dropout predictions.

    This includes the selected model, the admission features
    required for prediction and the outreach target.
    """

    # The metadata should already be available since I loaded it
    # alongside the trained pipeline during application startup.
    metadata = getattr(request.app.state, "model_metadata", None)

    if metadata is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="The model metadata is unavailable.",
        )

    # Return the information someone using the API would need
    # without exposing all the training parameters.
    return {
        "model_name": metadata["model"],
        "model_version": metadata["version"],
        "training_students": metadata["training_rows"],
        "number_of_features": len(metadata["features"]),
        "features": metadata["features"],
        "target": metadata["target"],
        "positive_class": metadata["positive_class"],
        "outreach_capacity": metadata["outreach_capacity"],
        "target_recall": metadata["target_recall"],
    }
