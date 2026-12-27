"""
Make the information saved alongside the trained model available
through the EduRisk API.
"""

from fastapi import APIRouter, HTTPException, Request, status

from edurisk.schemas.model import ModelInfo

# Keep all model-related endpoints together under the same URL
# prefix and the same section in the API documentation.
router = APIRouter(
    prefix="/model",
    tags=["Model"],
)


@router.get("/info")
def get_model_info(request: Request) -> ModelInfo:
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

    # I already checked the metadata at startup, so I can return it directly.
    return metadata
