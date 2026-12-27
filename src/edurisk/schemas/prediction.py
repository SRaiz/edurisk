"""
Check admission details and predictions for individual students and batches.
"""

from typing import Annotated

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StringConstraints,
    computed_field,
    field_validator,
)

MAX_BATCH_SIZE = 1_000
StudentId = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]


class PredictionRequest(BaseModel):
    """
    Only ask for the seven details available when a student applies.
    """

    # A typo in a field name should be reported to the person making the request.
    # I also want to catch any extra columns such as the student's actual outcome.
    model_config = ConfigDict(strict=True, extra="forbid", allow_inf_nan=False)

    # The API uses short field names. When I prepare the DataFrame, I need the
    # exact column names I used when training the pipeline in Notebook 05.
    application_mode: int = Field(ge=0, serialization_alias="Application mode")
    application_order: int = Field(ge=0, le=9, serialization_alias="Application order")
    course: int = Field(ge=0, serialization_alias="Course")
    attendance: int = Field(ge=0, le=1, serialization_alias="Daytime/evening attendance")
    previous_qualification: int = Field(ge=0, serialization_alias="Previous qualification")

    # Both grades are on the original 0 to 200 scale. The pipeline takes care of scaling.
    previous_qualification_grade: float = Field(
        ge=0, le=200, serialization_alias="Previous qualification (grade)"
    )
    admission_grade: float = Field(ge=0, le=200, serialization_alias="Admission grade")


class PredictionResponse(BaseModel):
    """
    Return the predicted class and the score I use to rank students for outreach.
    """

    model_config = ConfigDict(strict=True, extra="forbid", allow_inf_nan=False)

    # A student can still be considered for outreach even if the predicted class is 0.
    predicted_outcome: int = Field(ge=0, le=1)
    dropout_score: float = Field(ge=0, le=1)


class BatchStudent(PredictionRequest):
    """
    I need the same seven admission details for each student, plus an ID
    so I can match the prediction back to the right person.
    """

    student_id: StudentId


class BatchPredictionRequest(BaseModel):
    """
    Check all the students before sending the batch to the model.
    """

    model_config = ConfigDict(strict=True, extra="forbid")

    # A single request can contain up to 1,000 students to keep the workload bounded.
    students: list[BatchStudent] = Field(min_length=1, max_length=MAX_BATCH_SIZE)

    @field_validator("students")
    @classmethod
    def check_student_ids(cls, students: list[BatchStudent]) -> list[BatchStudent]:
        # Two students can have the same admission details. Their IDs must still
        # be different so that I can tell which score belongs to whom.
        if len({student.student_id for student in students}) != len(students):
            raise ValueError("Each student_id must be unique within the batch.")
        return students


class StudentPrediction(PredictionResponse):
    """
    Keep the original student ID alongside the predicted class and score.
    """

    student_id: StudentId


class BatchPredictionResponse(BaseModel):
    """
    Return one prediction per student in the order they were submitted.
    """

    predictions: list[StudentPrediction]

    @computed_field
    @property
    def total_students(self) -> int:
        # Count the results I am actually returning to the caller.
        return len(self.predictions)
