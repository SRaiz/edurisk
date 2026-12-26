"""
Rules for checking the original student details before I encode the outcome.
"""

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class StudentRecord(BaseModel):
    """
    Check the fields where I know the permitted values or ranges from the data dictionary.
    """

    model_config = ConfigDict(
        strict=True,
        extra="ignore",
        allow_inf_nan=False,
        hide_input_in_errors=True,
    )

    # Check the application and attendance details against the codes used in the file.
    application_order: int = Field(
        alias="Application order",
        ge=0,
        le=9,
    )

    daytime_evening_attendance: int = Field(
        alias="Daytime/evening attendance",
        ge=0,
        le=1,
    )

    # Both grades use the original 0 to 200 scale. I check them before scaling.
    previous_qualification_grade: float = Field(
        alias="Previous qualification (grade)",
        ge=0,
        le=200,
    )

    admission_grade: float = Field(
        alias="Admission grade",
        ge=0,
        le=200,
    )

    # Other student details I check even if I leave them out of the model.
    age_at_enrollment: int = Field(
        alias="Age at enrollment",
        gt=0,
    )

    displaced: int = Field(
        alias="Displaced",
        ge=0,
        le=1,
    )

    international: int = Field(
        alias="International",
        ge=0,
        le=1,
    )

    # At this stage I still have the three original outcomes from UCI.
    target: Literal["Dropout", "Graduate", "Enrolled"] = Field(
        alias="Target",
    )
