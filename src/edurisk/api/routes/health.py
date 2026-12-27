"""
Check whether the EduRisk API is responding to requests and
the resources required by the application are available.
"""

from fastapi import APIRouter, HTTPException, Request, status

# Keep the health check under its own section in the API documentation.
router = APIRouter(tags=["Health"])


@router.get("/health")
def health_check(request: Request) -> dict[str, str | bool]:
    """
    Check whether the trained pipeline and its metadata are
    available in the application state.
    """

    # Both resources should have been loaded when the application
    # started. Check each one separately.
    model_loaded = getattr(request.app.state, "pipeline", None) is not None
    metadata_loaded = getattr(request.app.state, "model_metadata", None) is not None

    # The application is only ready to serve all its endpoints
    # when both resources are available.
    if not model_loaded or not metadata_loaded:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="The trained pipeline or model metadata is unavailable.",
        )

    return {
        "status": "healthy",
        "model_loaded": model_loaded,
        "metadata_loaded": metadata_loaded,
    }
