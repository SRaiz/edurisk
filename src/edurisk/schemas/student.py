"""
Pydantic schemas for validating raw student records.
"""

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class StudentRecord(BaseModel):
    """
    Validate selected fields from the raw student dataset.
    """

    model_config = ConfigDict(
        strict=True,
        extra="ignore",
        allow_inf_nan=False,
        hide_input_in_errors=True,
    )

    # Application information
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

    # Academic information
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

    # Student information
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

    # Target variable
    target: Literal["Dropout", "Graduate", "Enrolled"] = Field(
        alias="Target",
    )
