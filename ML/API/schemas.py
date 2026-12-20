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
    error: Literal["invalid_input", "not_found", "method_not_allowed", "conflict", "model_unavailable",
                   "database_unavailable", "database_busy", "database_cancelled", "internal_error"]
    message: str
    detail: list[ErrorDetail] = []


# ============================================================
# GET /model-info
# ============================================================

class NumericInput(_Strict):
    name: str
    label: str
    unit: str
    valid_range: tuple[float, float] = Field(description="Values outside this range are rejected (422).")
    training_range: tuple[float, float] = Field(
        description="Range seen in training; values outside it are scored with a warning."
    )
    required: bool
    imputed_with: Optional[float] = Field(description="Value used when the input is omitted (null if required).")


class CategoricalInput(_Strict):
    name: str
    categories: list[str] = Field(description="Accepted values (exact spelling).")
    category_labels: dict[str, str] = Field(description="Advisor-facing label for each category.")
    required: bool
    imputed_with: Optional[str] = Field(description="Value used when the input is omitted (null if required).")


class ModelInputs(_Strict):
    numeric: list[NumericInput]
    categorical: list[CategoricalInput]


class IgnoredField(_Strict):
    name: str
    reason: str


class RiskBandDefinition(_Strict):
    name: Literal["High", "Medium", "Low"]
    label: str
    top_share: float = Field(description="Cumulative share of reference students at or above this band.")
    min_score: float = Field(description="Lowest risk_probability in this band.")
    suggested_action: str


class RiskBands(_Strict):
    method: str
    score_definition: str
    percentile_definition: str
    bands: list[RiskBandDefinition] = Field(description="Ordered from highest to lowest risk.")


class Metrics(_Strict):
    roc_auc: float
    pr_auc_average_precision: float
    brier_score: float
    log_loss: float
    expected_calibration_error_10_bins: float


class BaselineMetrics(_Strict):
    roc_auc: float
    brier_score: float


class BandOutcome(_Strict):
    students: int
    share: float
    actual_dropouts: int
    observed_dropout_rate: float
    share_of_all_dropouts: float


class FlaggedOutcome(_Strict):
    flagged_share: float
    precision: float
    recall: float


class DataSummary(_Strict):
    rows: int
    dropout_rate: float


class SplitSummary(_Strict):
    method: str
    test_size: float
    train_rows: int
    test_rows: int
    validation_method: str


class EvaluationSummary(_Strict):
    """Figures copied from reports/evaluation_report.json (benchmark dataset only)."""

    dataset_note: str
    generated_at_utc: str
    data: DataSummary
    split: SplitSummary
    validation_out_of_fold: Metrics
    test: Metrics = Field(description="Live model on the held-out test split.")
    test_baselines: dict[str, BaselineMetrics] = Field(
        description="v1_original (the original model) and gpa_only_baseline on the same test split."
    )
    risk_bands_on_test: dict[str, BandOutcome]
    flagged_high_or_medium_on_test: FlaggedOutcome


class ModelInfoResponse(_Strict):
    model_version: str
    description: Optional[str]
    model_type: str
    inputs: ModelInputs
    ignored_fields: list[IgnoredField] = Field(description="Accepted in requests but never used by the model.")
    risk_bands: RiskBands
    explanation_method: Optional[str]
    interpretation_note: str
    explanation_note: str
    evaluation: Optional[EvaluationSummary] = Field(
        description="Recorded evaluation figures, or null if the evaluation report is missing, "
                    "incomplete or for a different model version."
    )


# ============================================================
# STUDENTS (M3)
# ============================================================
#
# Limits come from the database columns (API/db/models.py) and the allowed
# semesters from the model's feature metadata, so nothing is defined twice.
# Department is free text (non-empty): the model's five departments are not
# imposed on student records.

import re  # noqa: E402
import unicodedata  # noqa: E402
import uuid  # noqa: E402
from datetime import datetime  # noqa: E402

from pydantic import AfterValidator, StringConstraints, model_validator  # noqa: E402
from pydantic_core import PydanticCustomError  # noqa: E402

from .db.models import ENROLLMENT_YEAR_RANGE, Student  # noqa: E402
from .db.schemas import StudentRead  # noqa: E402,F401  (response model for a student)


def _column_length(name):
    return Student.__table__.c[name].type.length


# PostgreSQL's largest integer (bigint): the database cannot use a larger OFFSET.
PG_BIGINT_MAX = 2**63 - 1


def _no_nul(value):
    # PostgreSQL text columns cannot store the NUL character; reject it here
    # instead of letting the database fail with a 500.
    if "\x00" in value:
        raise ValueError("Text must not contain the NUL character (\\u0000)")
    return value


def _nfc(value):
    # One stored form per text: "é" typed as one character or as "e" + accent
    # would otherwise be two different (but identical-looking) values, e.g. two
    # student_codes for one student.
    return unicodedata.normalize("NFC", value)


def _max_length(limit):
    # Checked after NFC, on the form that is stored: normalising can shorten
    # text (e + accent -> é) and, for a few characters, lengthen it
    # (e.g. Devanagari U+0958 -> U+0915 U+093C). Same error as Pydantic's own.
    def check(value):
        if len(value) > limit:
            raise PydanticCustomError("string_too_long", "String should have at most {max_length} characters",
                                      {"max_length": limit})
        return value
    return check


# student_code: an ASCII allowlist. Only these characters can ever be stored,
# so Unicode look-alikes (Cyrillic "А", fullwidth "Ａ"), invisible characters,
# combining marks and unusual spaces are all rejected by construction.
STUDENT_CODE_CHARACTERS = "A-Z a-z 0-9 - _ / ."
_STUDENT_CODE_PATTERN = re.compile(r"[A-Za-z0-9_./-]+")
# Only ASCII whitespace is trimmed; any other leading/trailing character
# (no-break space, zero-width space, ...) stays and is rejected.
_ASCII_WHITESPACE = " \t\n\r\f\v"


def _student_code(value):
    """Trim ASCII whitespace, check length and characters, store in upper case."""

    limit = _column_length("student_code")
    code = value.strip(_ASCII_WHITESPACE)
    if not code:
        raise PydanticCustomError("string_too_short", "String should have at least {min_length} character",
                                  {"min_length": 1})
    if len(code) > limit:
        raise PydanticCustomError("string_too_long", "String should have at most {max_length} characters",
                                  {"max_length": limit})
    if not _STUDENT_CODE_PATTERN.fullmatch(code):
        # The submitted value is not repeated (it may identify a student).
        raise PydanticCustomError(
            "string_pattern_mismatch",
            "student_code may contain only ASCII letters A-Z and a-z, digits 0-9, hyphen (-), underscore (_), "
            "slash (/) and period (.); no spaces or other characters",
        )
    # Codes are case-insensitive: cs-2026-001 and CS-2026-001 are one code.
    return code.upper()


def _text(name, description, *extra_checks):
    # Order matters: StringConstraints must come first so Pydantic applies them
    # inside its string check (type, trimming, non-empty); a validator placed
    # before them would turn trimming off.
    return Annotated[
        str,
        StringConstraints(strict=True, strip_whitespace=True, min_length=1),
        AfterValidator(_nfc),
        AfterValidator(_max_length(_column_length(name))),
        AfterValidator(_no_nul),
        *(AfterValidator(check) for check in extra_checks),
        # The limit is enforced by _max_length; this only documents it in /docs.
        Field(description=description, json_schema_extra={"minLength": 1, "maxLength": _column_length(name)}),
    ]


SEMESTERS = tuple(
    next(m for m in load_metadata()["categorical_features"] if m["name"] == "Semester")["categories"]
)

StudentCode = Annotated[
    str,
    StringConstraints(strict=True),
    AfterValidator(_student_code),
    Field(
        description=(
            "Institution's student identifier; unique. Allowed characters: " + STUDENT_CODE_CHARACTERS
            + ". Leading/trailing ASCII whitespace is removed; stored and compared in upper case."
        ),
        json_schema_extra={"minLength": 1, "maxLength": _column_length("student_code"),
                           "pattern": "^[A-Za-z0-9_./-]+$"},
    ),
]
StudentName = _text("name", "Full name. Surrounding spaces are removed.")
Department = _text("department", "Department (free text). Surrounding spaces are removed.")
Semester = Annotated[
    Literal[SEMESTERS],
    Field(description="Year of study, as used by the risk model: " + ", ".join(SEMESTERS) + "."),
]
EnrollmentYear = Annotated[
    int,
    Field(strict=True, ge=ENROLLMENT_YEAR_RANGE[0], le=ENROLLMENT_YEAR_RANGE[1],
          description=f"Year of enrolment, {ENROLLMENT_YEAR_RANGE[0]}-{ENROLLMENT_YEAR_RANGE[1]}."),
]

STUDENT_SEARCH_MAX = 100
StudentSearch = Annotated[
    str,
    StringConstraints(strict=True, strip_whitespace=True, min_length=1),
    AfterValidator(_nfc),
    AfterValidator(_max_length(STUDENT_SEARCH_MAX)),
    AfterValidator(_no_nul),
    Field(json_schema_extra={"minLength": 1, "maxLength": STUDENT_SEARCH_MAX}),
]
STUDENT_RISK_FILTERS = ("High", "Medium", "Low", "not_assessed")

STUDENT_EXAMPLE = {
    "student_code": "DEMO-0001",
    "name": "Demo Student",
    "department": "CS",
    "semester": "Year 2",
    "enrollment_year": 2025,
}


class StudentCreate(BaseModel):
    model_config = ConfigDict(extra="forbid", json_schema_extra={"examples": [STUDENT_EXAMPLE]})

    student_code: StudentCode
    name: StudentName
    department: Department
    semester: Semester
    enrollment_year: EnrollmentYear


class StudentUpdate(BaseModel):
    """
    Partial update: send only the fields to change. A field that is sent
    must be valid (null is not allowed: every student field is required).
    """

    model_config = ConfigDict(extra="forbid", json_schema_extra={"examples": [{"semester": "Year 3"}]})

    # Defaults are not validated, so an omitted field stays None (= unchanged),
    # while an explicit null fails the type check.
    student_code: StudentCode = None
    name: StudentName = None
    department: Department = None
    semester: Semester = None
    enrollment_year: EnrollmentYear = None

    @model_validator(mode="after")
    def _not_empty(self):
        if not self.model_fields_set:
            raise ValueError("Send at least one field to update")
        return self

    def changes(self):
        return self.model_dump(exclude_unset=True)


class StudentListParams(BaseModel):
    """Query parameters for GET /students."""

    model_config = ConfigDict(extra="forbid")

    limit: int = Field(50, ge=1, le=200, description="Page size (1-200).")
    offset: int = Field(0, ge=0, le=PG_BIGINT_MAX, description="Number of students to skip.")
    department: Optional[Department] = Field(None, description="Only this department (exact match).")
    semester: Optional[Semester] = Field(None, description="Only this year of study.")
    q: Optional[StudentSearch] = Field(
        None, description="Case-insensitive search: students whose student_code or name contains this text.")
    risk_level: Optional[Literal[(*STUDENT_RISK_FILTERS,)]] = Field(
        None, description="Band of the student's latest assessment (High, Medium, Low), or not_assessed.")
    sort: Literal[("code", "risk")] = Field(
        "code", description="code (default): by student_code. risk: latest risk_probability, highest first; "
                            "students without an assessment last.")


class LatestAssessment(BaseModel):
    """The student's newest stored assessment, summarised (factors are in GET /assessments/{id})."""

    id: uuid.UUID
    risk_level: Literal[("High", "Medium", "Low")]
    risk_probability: float
    relative_risk_percentile: float
    model_version: str
    assessment_date: datetime


class StudentListItem(StudentRead):
    latest_assessment: Optional[LatestAssessment] = Field(
        description="Newest assessment, or null if the student has never been assessed.")
    open_interventions: int = Field(description="Interventions with status planned or in_progress.")
    open_intervention_advisors: list[str] = Field(
        description="Distinct assigned_to values of the open interventions, sorted; empty if none are assigned.")


class StudentList(BaseModel):
    items: list[StudentListItem] = Field(description="Students in the requested order (default: student_code).")
    total: int = Field(description="Number of students matching the filters (all pages).")
    limit: int
    offset: int


# ============================================================
# RISK ASSESSMENTS (M3 Stage 3)
# ============================================================
#
# An assessment is a stored snapshot of one POST /students/{id}/assess
# response. The model output is kept exactly as the service returned it. The
# full set of inputs is not stored, but the factor text does contain the
# submitted values of the features it lists (see AssessmentRead).

import uuid  # noqa: E402
from datetime import datetime  # noqa: E402
from typing import Any  # noqa: E402

from .db.models import RISK_LEVELS, RiskAssessment  # noqa: E402

ASSESSMENT_NOTE = (
    "A stored snapshot: the model's output for the inputs submitted at assessment_date, made with "
    "model_version. It is never changed afterwards; each new assessment is a new record. "
    "risk_probability is the model's estimated dropout probability (benchmark training data, not "
    "validated for decisions about real students); relative_risk_percentile ranks the student against "
    "the reference students and is not a probability. risk_level is a priority band based on advisor "
    "capacity, not a predicted or certain outcome."
)

ModelVersion = Annotated[
    str,
    StringConstraints(strict=True, strip_whitespace=True, min_length=1,
                      max_length=RiskAssessment.__table__.c["model_version"].type.length),
    AfterValidator(_no_nul),
]


class AssessmentCreated(PredictionResponse):
    """The POST /predict response for this student, plus the stored record's identifiers."""

    assessment_id: uuid.UUID = Field(description="Id of the stored assessment (GET /assessments/{id}).")
    student_id: uuid.UUID
    assessment_date: datetime = Field(description="When the assessment was stored (with time zone).")
    assessment_note: str = Field(description="How to read a stored assessment.")


class AssessmentRead(BaseModel):
    """
    A stored assessment. contributing_factors holds the factors that raised
    the risk, then those that reduced it (each has "effect"). Factors and
    recommendations are returned as stored, in the shape of the model
    version that produced them.

    The factors are the model's explanation, and they quote the values that
    were submitted for the features they list: a numeric factor's "detail"
    states the value (e.g. "Attendance (70%) is below the training
    average..."), and a categorical factor's "direction" is the submitted
    category. Values filled in by imputation never appear in factors.
    """

    id: uuid.UUID
    student_id: uuid.UUID
    student_code: str = Field(description="The student's identifier (name and department are not included).")
    model_version: str
    risk_probability: float = Field(description="Model-estimated dropout probability, 0-1.")
    relative_risk_percentile: float = Field(
        description="Share (0-100) of reference students scored at or below this student. A ranking, not a probability."
    )
    risk_level: Literal[RISK_LEVELS] = Field(description="Capacity-based priority band, not an outcome.")
    contributing_factors: list[dict[str, Any]]
    recommendations: list[dict[str, Any]]
    assessment_date: datetime


class AssessmentDetail(AssessmentRead):
    assessment_note: str


class AssessmentListParams(BaseModel):
    """Query parameters for the assessment history lists."""

    model_config = ConfigDict(extra="forbid")

    limit: int = Field(50, ge=1, le=200, description="Page size (1-200).")
    offset: int = Field(0, ge=0, le=PG_BIGINT_MAX, description="Number of assessments to skip.")
    risk_level: Optional[Literal[RISK_LEVELS]] = Field(None, description="Only this risk band.")
    model_version: Optional[ModelVersion] = Field(None, description="Only assessments made by this model version.")


class AssessmentList(BaseModel):
    items: list[AssessmentRead] = Field(description="Newest first (assessment_date, then id).")
    total: int = Field(description="Number of assessments matching the filters (all pages).")
    limit: int
    offset: int
    assessment_note: str


# ============================================================
# INTERVENTIONS (M3 Stage 4)
# ============================================================
#
# Interventions record advisor actions for synthetic/demo students. Free-text
# fields (description, outcome_notes) can hold sensitive information about a
# student: they are never logged, never echoed in error messages, and
# outcome_notes is left out of list responses (it is in the single-item
# responses only).

from datetime import date  # noqa: E402

from pydantic import BeforeValidator  # noqa: E402

from .db.interventions import OPEN_STATUSES  # noqa: E402
from .db.models import INTERVENTION_PRIORITIES, INTERVENTION_STATUSES, Intervention  # noqa: E402

# Limits for the free-text columns, which are unbounded TEXT in the database.
INTERVENTION_DESCRIPTION_MAX = 2000
INTERVENTION_NOTES_MAX = 4000
DUE_DATE_RANGE = (date(ENROLLMENT_YEAR_RANGE[0], 1, 1), date(ENROLLMENT_YEAR_RANGE[1], 12, 31))
_ISO_DATE = re.compile(r"\d{4}-\d{2}-\d{2}")


# Characters that are invisible or change how text is displayed. Trimming
# only removes whitespace, so without these rules a value made of zero-width
# spaces counts as "not blank", and "ADVISOR-01" followed by an invisible
# character looks like ADVISOR-01 but never matches the assigned_to filter.
#   Cc control, Cf format (zero-width, bidi, BOM), Co private use,
#   Cs surrogates, Cn unassigned, Zl/Zp line and paragraph separators.
_HIDDEN_CATEGORIES = {"Cc", "Cf", "Co", "Cs", "Cn", "Zl", "Zp"}
# Long text may contain line breaks and tabs, and the zero-width (non-)joiner,
# which some scripts (e.g. Devanagari conjuncts) and emoji sequences need.
_TEXT_ALLOWED = {"\n", "\r", "\t", "\u200c", "\u200d"}
_VISIBLE_CATEGORIES = ("L", "N", "P", "S")


def _visible(value):
    # Letters, digits, punctuation or symbols: something a reader can see.
    if not any(unicodedata.category(ch)[0] in _VISIBLE_CATEGORIES for ch in value):
        raise PydanticCustomError("text_not_visible", "Text must contain at least one visible character")
    return value


def _label_characters(value):
    # Short labels: no hidden characters and no whitespace except the plain
    # space (a no-break or ideographic space looks the same but does not match).
    for ch in value:
        if ch != " " and (unicodedata.category(ch) in _HIDDEN_CATEGORIES or ch.isspace()):
            # The character is not repeated: the value may identify a person.
            raise PydanticCustomError(
                "text_characters",
                "Must not contain control, invisible or formatting characters, line breaks, tabs, "
                "or spaces other than the ordinary space",
            )
    return value


def _text_characters(value):
    # Long text: line breaks and tabs are allowed; other hidden characters,
    # including the bidi overrides that make text display differently from
    # how it is stored, are not.
    for ch in value:
        if ch not in _TEXT_ALLOWED and unicodedata.category(ch) in _HIDDEN_CATEGORIES:
            raise PydanticCustomError(
                "text_characters",
                "Must not contain control, invisible or formatting characters (line breaks and tabs are allowed)",
            )
    return value


def _bounded_text(limit, description, characters):
    # Same base rules as the student text fields (_text): strict string,
    # surrounding whitespace removed, not blank, NFC, length checked after NFC,
    # no NUL; then the character rule and at least one visible character.
    return Annotated[
        str,
        StringConstraints(strict=True, strip_whitespace=True, min_length=1),
        AfterValidator(_nfc),
        AfterValidator(_max_length(limit)),
        AfterValidator(_no_nul),
        AfterValidator(characters),
        AfterValidator(_visible),
        Field(description=description, json_schema_extra={"minLength": 1, "maxLength": limit}),
    ]


def _iso_date(value):
    # Only "YYYY-MM-DD" strings (or date objects): Pydantic's lax date parsing
    # would otherwise also read numbers as Unix timestamps.
    if isinstance(value, date) and not isinstance(value, datetime):
        return value
    if isinstance(value, str) and _ISO_DATE.fullmatch(value):
        return value
    raise PydanticCustomError("date_format", "Date should be in YYYY-MM-DD format")


def _intervention_column_length(name):
    return Intervention.__table__.c[name].type.length


InterventionType = _bounded_text(
    _intervention_column_length("intervention_type"),
    "Kind of action, free text (e.g. a recommendation type such as academic_support). "
    "Surrounding spaces are removed; one line, no invisible characters.",
    _label_characters,
)
InterventionDescription = _bounded_text(
    INTERVENTION_DESCRIPTION_MAX, "What will be done. Not blank; line breaks and tabs allowed.", _text_characters,
)
AssignedTo = _bounded_text(
    _intervention_column_length("assigned_to"),
    "Advisor responsible (free text, e.g. an advisor code; one line, no invisible characters). "
    "Synthetic/demo values only.",
    _label_characters,
)
OutcomeNotes = _bounded_text(
    INTERVENTION_NOTES_MAX, "What happened. Not blank; line breaks and tabs allowed; never logged.", _text_characters,
)
DueDate = Annotated[
    date,
    BeforeValidator(_iso_date),
    Field(ge=DUE_DATE_RANGE[0], le=DUE_DATE_RANGE[1],
          description=f"Due date, YYYY-MM-DD ({DUE_DATE_RANGE[0].year}-{DUE_DATE_RANGE[1].year})."),
]
Priority = Annotated[Literal[INTERVENTION_PRIORITIES], Field(description="One of " + ", ".join(INTERVENTION_PRIORITIES) + ".")]
Status = Annotated[Literal[INTERVENTION_STATUSES], Field(description="One of " + ", ".join(INTERVENTION_STATUSES) + ".")]

INTERVENTION_EXAMPLE = {
    "intervention_type": "academic_support",
    "description": "Weekly mentoring session on study planning.",
    "priority": "High",
    "assigned_to": "ADVISOR-01",
    "due_date": "2027-01-15",
}


class InterventionCreate(BaseModel):
    """
    A new intervention for the student in the URL. It starts as planned (or
    in_progress); completing or cancelling is done with PATCH, so that
    completed_at is always set by the server.
    """

    model_config = ConfigDict(extra="forbid", json_schema_extra={"examples": [INTERVENTION_EXAMPLE]})

    intervention_type: InterventionType
    description: InterventionDescription
    priority: Priority
    status: Literal[OPEN_STATUSES] = Field("planned", description="planned (default) or in_progress.")
    assigned_to: Optional[AssignedTo] = None
    due_date: Optional[DueDate] = None
    assessment_id: Optional[uuid.UUID] = Field(
        None, description="Optional: one of this student's risk assessments that prompted the action."
    )
    outcome_notes: Optional[OutcomeNotes] = None


class InterventionUpdate(BaseModel):
    """
    Partial update: send only the fields to change. assigned_to, due_date,
    assessment_id and outcome_notes may be set to null to clear them; the
    other fields cannot be null.
    """

    model_config = ConfigDict(extra="forbid", json_schema_extra={"examples": [
        {"status": "completed", "outcome_notes": "Student attended three sessions."}]})

    # Defaults are not validated: an omitted field stays None (= unchanged),
    # while an explicit null fails the type check for the non-nullable fields.
    intervention_type: InterventionType = None
    description: InterventionDescription = None
    priority: Priority = None
    status: Status = None
    assigned_to: Optional[AssignedTo] = None
    due_date: Optional[DueDate] = None
    assessment_id: Optional[uuid.UUID] = None
    outcome_notes: Optional[OutcomeNotes] = None

    @model_validator(mode="after")
    def _not_empty(self):
        if not self.model_fields_set:
            raise ValueError("Send at least one field to update")
        return self

    def changes(self):
        return self.model_dump(exclude_unset=True)


class InterventionSummary(BaseModel):
    """
    An intervention in a list. The student is identified by id and
    student_code only; outcome_notes is left out of lists (see
    has_outcome_notes and GET /interventions/{id}).
    """

    id: uuid.UUID
    student_id: uuid.UUID
    student_code: str
    assessment_id: Optional[uuid.UUID]
    intervention_type: str
    description: str
    assigned_to: Optional[str]
    status: Literal[INTERVENTION_STATUSES]
    priority: Literal[INTERVENTION_PRIORITIES]
    created_at: datetime
    due_date: Optional[date]
    completed_at: Optional[datetime] = Field(description="Set by the server when, and only when, status is completed.")
    has_outcome_notes: bool


class InterventionDetail(InterventionSummary):
    outcome_notes: Optional[str]


class InterventionListParams(BaseModel):
    """Query parameters for the intervention lists."""

    model_config = ConfigDict(extra="forbid")

    limit: int = Field(50, ge=1, le=200, description="Page size (1-200).")
    offset: int = Field(0, ge=0, le=PG_BIGINT_MAX, description="Number of interventions to skip.")
    status: Optional[Status] = Field(None, description="Only this status.")
    priority: Optional[Priority] = Field(None, description="Only this priority.")
    assigned_to: Optional[AssignedTo] = Field(None, description="Only this advisor (exact match).")
    due_from: Optional[DueDate] = Field(None, description="Due on or after this date (YYYY-MM-DD).")
    due_to: Optional[DueDate] = Field(None, description="Due on or before this date (YYYY-MM-DD).")
    state: Optional[Literal[("open", "closed", "overdue")]] = Field(
        None, description="open (planned or in_progress), closed (completed or cancelled), or overdue "
                          "(open and due before the server's current date).")
    sort: Literal[("created", "due")] = Field(
        "created", description="created (default): newest first. due: earliest due date first, undated last.")

    @model_validator(mode="after")
    def _date_order(self):
        if self.due_from and self.due_to and self.due_from > self.due_to:
            raise PydanticCustomError("date_range", "due_from must not be after due_to")
        return self


class AllInterventionsParams(InterventionListParams):
    student_id: Optional[uuid.UUID] = Field(None, description="Only this student's interventions.")


class InterventionList(BaseModel):
    items: list[InterventionSummary] = Field(description="Newest first (created_at, then id).")
    total: int = Field(description="Number of interventions matching the filters (all pages).")
    limit: int
    offset: int


# ============================================================
# DASHBOARD (M3 Stage 6)
# ============================================================

class DashboardSummary(BaseModel):
    """Aggregate counts only; no student is identified."""

    total_students: int
    assessed_students: int = Field(description="Students with at least one stored assessment.")
    latest_risk_levels: dict[Literal[(*RISK_LEVELS, "not_assessed")], int] = Field(
        description="Students by the band of their latest assessment (a priority band, not an outcome).")
    total_assessments: int
    interventions_by_status: dict[Literal[INTERVENTION_STATUSES], int]
    open_interventions: int = Field(description="Status planned or in_progress.")
    overdue_interventions: int = Field(description="Open interventions whose due_date is before today (server date).")
    unassigned_open_interventions: int
    open_interventions_by_priority: dict[Literal[INTERVENTION_PRIORITIES], int]
    generated_at: datetime
