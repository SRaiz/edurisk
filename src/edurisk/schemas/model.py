"""
Check the saved model information before the API accepts requests.
"""

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, computed_field


class ModelInfo(BaseModel):
    """
    Keep the fields I need for the model information endpoint.
    """

    # Notebook 05 also saves library versions and training parameters.
    # I can leave those in the file without including them in the API response.
    model_config = ConfigDict(
        strict=True, extra="ignore", allow_inf_nan=False, str_strip_whitespace=True
    )

    # Read the names used in the saved file and keep the API field names from Step 1.7.
    model_name: str = Field(validation_alias="model", min_length=1)
    model_version: str = Field(validation_alias="version", min_length=1)
    training_students: int = Field(validation_alias="training_rows", gt=0)
    features: list[str] = Field(min_length=1)

    # The prediction service uses the score for class 1 to rank dropout risk.
    target: Literal["Dropout"]
    positive_class: int = Field(ge=1, le=1)

    # These are the original outreach settings. The test results are recorded separately.
    outreach_capacity: float = Field(gt=0, le=1)
    target_recall: float = Field(ge=0, le=1)

    @computed_field
    @property
    def number_of_features(self) -> int:
        """Count the features from the list I checked against the trained pipeline."""
        return len(self.features)
