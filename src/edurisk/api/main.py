"""
This is the entry point for the EduRisk REST API.

The application will allow users to generate student dropout risk
scores using the admission details available at the time of enrolment.
"""

import logging
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager

from fastapi import FastAPI

from edurisk.api.routes import health, model, outreach, prediction
from edurisk.logging_config import configure_logging
from edurisk.models.persistence import load_model_metadata, load_pipeline
from edurisk.schemas.model import ModelInfo

# Use the logging configuration I created earlier so that the API
# follows the same logging format as the rest of the project.
configure_logging()

logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncGenerator[None, None]:
    """
    Load the trained pipeline and its metadata when the application
    starts so that I can reuse both across incoming requests.

    Once the application shuts down, remove both resources from
    the application state.
    """

    logger.info("Starting the EduRisk API.")

    try:
        # Load the complete pipeline once instead of reading it
        # from disk for every prediction request.
        logger.info("Loading the trained dropout prediction pipeline.")
        pipeline = load_pipeline()

        # I also need the information saved alongside the model
        # so that I can make it available through the API.
        logger.info("Loading the model metadata.")

        # A file can contain valid JSON and still be missing the training row count.
        # Check every field the endpoint needs before I report the API as healthy.
        metadata = ModelInfo.model_validate(load_model_metadata())

        # Make sure the admission features recorded in the metadata
        # are the same ones the trained pipeline expects.
        if list(pipeline.feature_names_in_) != metadata.features:
            raise ValueError("Model features do not match the saved metadata.")

        # Keep both resources available for the API endpoints once
        # I have checked that the feature names match.
        app.state.pipeline = pipeline
        app.state.model_metadata = metadata

    except Exception:
        logger.exception("Unable to load the trained pipeline or its metadata.")
        raise

    logger.info("The trained pipeline and metadata have been loaded successfully.")

    try:
        # The application can now start accepting requests.
        yield

    finally:
        # Remove both resources from the application state when
        # the server shuts down.
        del app.state.pipeline
        del app.state.model_metadata

        logger.info("The trained pipeline and metadata have been released.")
        logger.info("EduRisk API shutdown complete.")


# Let's create the FastAPI application and provide some information
# about the project that will be displayed in the API documentation.
app = FastAPI(
    title="EduRisk API",
    description=(
        "An API for predicting student dropout risk using seven admission-related "
        "features. The application also supports prioritising students for "
        "outreach when the university has limited support resources."
    ),
    version="0.1.0",
    lifespan=lifespan,
)

# Register the health, model information prediction and outreach routes with the application.
app.include_router(health.router)
app.include_router(model.router)
app.include_router(prediction.router)
app.include_router(outreach.router)
