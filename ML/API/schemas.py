"""
Request and response schemas for the API.

The request model is generated from models/feature_metadata.json (the file
written by train.py alongside the model), so the API's numeric ranges,
categories and optional fields are the same definitions that
model_service.validate_student() enforces. Nothing is typed in twice: when
the model is retrained, the schema follows.

Request rules
  * numeric inputs: JSON numbers only (no strings, no booleans), finite,
    within the feature's valid range;
  * categorical inputs: exactly one of the training categories;
  * inputs whose training data had missing values are optional (absent or
    null) and are imputed by the saved pipeline, as in training; all other
    inputs are required;
  * Gender, Semester_GPA and CGPA (required by the original API) are still
    accepted for backward compatibility but never reach the model;
  * any other field is rejected, so a misspelt optional field cannot be
    silently ignored and imputed.
"""

from typing import Annotated, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, create_model

from model_service import ACCEPTED_IGNORED_FIELDS, load_metadata


EXAMPLE_REQUEST = {
    "Age": 20,
    "Family_Income": 30000,
    "Study_Hours_per_Day": 4,
    "Attendance_Rate": 65,
    "Assignment_Delay_Days": 6,
    "Travel_Time_Minutes": 45,
    "Stress_Index": 8,
    "GPA": 1.5,
    "Internet_Access": "No",
    "Part_Time_Job": "No",
    "Scholarship": "No",
    "Semester": "Year 4",
    "Department": "CS",
    "Parental_Education": "Master",
}


def _number(low, high, description):
    return Annotated[
        float,
        Field(strict=True, ge=low, le=high, allow_inf_nan=False, description=description),
    ]


def _numeric_field(meta):
    low, high = meta["valid_range"]
    unit = f" ({meta['unit']})" if meta["unit"] else ""
    description = f"{meta['label']}{unit}, {low:g}-{high:g}."

    if meta["missing_allowed"]:
        description += f" Optional: if omitted or null, imputed with {meta['imputation_value']:g}."
        return Optional[_number(low, high, description)], None
    return _number(low, high, description), ...


def _categorical_field(meta):
    allowed = Literal[tuple(meta["categories"])]
    description = "One of: " + ", ".join(meta["categories"]) + "."

    if meta["missing_allowed"]:
        description += f" Optional: if omitted or null, imputed with '{meta['imputation_value']}'."
        return Optional[allowed], Field(None, description=description)
    return allowed, Field(..., description=description)


def _ignored_field(name, gpa_range):
    note = "Accepted for backward compatibility and ignored: not a model input."
    if name == "Gender":
        return Optional[str], Field(
            None, max_length=50, description=note, json_schema_extra={"deprecated": True}
        )
    # Semester_GPA / CGPA: still checked against the GPA scale so that invalid
    # values are reported rather than silently accepted.
    low, high = gpa_range
    return Optional[_number(low, high, f"{note} If sent, must be {low:g}-{high:g}.")], Field(
        None, json_schema_extra={"deprecated": True}
    )


def build_student_model(metadata=None):
    """Pydantic request model for POST /predict, generated from feature metadata."""

    metadata = metadata or load_metadata()
    fields = {}

    for meta in metadata["numeric_features"]:
        fields[meta["name"]] = _numeric_field(meta)

    for meta in metadata["categorical_features"]:
        fields[meta["name"]] = _categorical_field(meta)

    gpa_range = next(m["valid_range"] for m in metadata["numeric_features"] if m["name"] == "GPA")
    for name in ACCEPTED_IGNORED_FIELDS:
        if name not in fields:
            fields[name] = _ignored_field(name, gpa_range)

    return create_model(
        "StudentData",
        __config__=ConfigDict(extra="forbid", json_schema_extra={"examples": [EXAMPLE_REQUEST]}),
        **fields,
    )


StudentData = build_student_model()


# ============================================================
# RESPONSES
# ============================================================

class _Strict(BaseModel):
    # Response models forbid unknown keys so that a field added to the
    # service but not documented here fails the tests instead of silently
    # disappearing from the response.
    model_config = ConfigDict(extra="forbid")


class Factor(_Strict):
    factor: str
    feature: str
    effect: Literal["increases risk", "reduces risk"]
    direction: str
    importance: Literal["strong", "moderate", "weak"]
    contribution: float
    detail: str


class Recommendation(_Strict):
    type: str
    factor: str
    title: str
    description: str
    priority: Literal["Critical", "High", "Medium", "Low"]


class PredictionResponse(_Strict):
    # Original response fields (unchanged)
    risk_probability: float = Field(description="Model-estimated dropout probability, 0-1.")
    risk_percentage: float = Field(description="risk_probability as a percentage.")
    risk_level: Literal["High", "Medium", "Low"] = Field(description="Capacity-based risk band.")
    risk_factors: list[Factor] = Field(description="Inputs that raise this student's predicted risk.")
    risk_reducing_factors: list[Factor] = Field(description="Inputs that lower it.")
    recommendations: list[Recommendation]
    # Added in M1/M2
    relative_risk_percentile: float = Field(
        description="Share (0-100) of reference students scored at or below this student. A ranking, not a probability."
    )
    risk_band_label: str
    suggested_action: str
    model_version: str
    input_warnings: list[str] = Field(description="E.g. values outside the training range (extrapolation).")
    imputed_inputs: list[str] = Field(description="Optional inputs that were missing and imputed.")
    ignored_inputs: list[str] = Field(description="Fields that were sent but are not model inputs, e.g. Gender.")
    interpretation_note: str
    explanation_note: str


class HealthResponse(BaseModel):
    message: str
    status: Literal["healthy", "unavailable"]
    model_loaded: bool
    model_version: Optional[str] = None
    api_version: str


class ErrorDetail(BaseModel):
    field: Optional[str] = Field(description="Request field the problem is about (dot-separated path), if any.")
    message: str
    type: str


class ErrorResponse(BaseModel):
    error: Literal["invalid_input", "model_unavailable", "internal_error"]
    message: str
    detail: list[ErrorDetail] = []
