"""
Assessment history endpoints (M3 Stage 3). Read-only: assessments are
created by POST /students/{student_id}/assess (in main.py, next to /predict,
because both run the model) and are never changed or deleted through the API.

Responses identify the student by id and student_code only (no name or
department). The stored factors do contain some of the submitted values (see
AssessmentRead in schemas.py). Errors from the repository become HTTP responses in main.py:

    StudentNotFound     404 not_found
    AssessmentNotFound  404 not_found
"""

import uuid
from typing import Annotated

from fastapi import APIRouter, Depends, Query
from sqlalchemy.orm import Session

from .db import assessments as repository
from .db.database import get_db
from .query import NO_QUERY_PARAMETERS, reject_repeated_query_parameters
from .schemas import (
    ASSESSMENT_NOTE,
    AssessmentDetail,
    AssessmentList,
    AssessmentListParams,
    AssessmentRead,
    ErrorResponse,
)


def _responses(*codes):
    descriptions = {
        404: "Student or assessment not found", 422: "Invalid input",
        500: "Unexpected server error", 503: "Database not available, data temporarily busy (database_busy, Retry-After) or operation cancelled",
    }
    return {code: {"model": ErrorResponse, "description": descriptions[code]} for code in codes}


router = APIRouter(tags=["assessments"])

DB = Annotated[Session, Depends(get_db)]
SINGLE_VALUES = [Depends(reject_repeated_query_parameters)]   # list parameters take one value each
Params = Annotated[AssessmentListParams, Query()]


def _read(assessment, student_code):
    return {**AssessmentRead.model_validate(
        {**{c: getattr(assessment, c) for c in (
            "id", "student_id", "model_version", "risk_probability", "relative_risk_percentile",
            "risk_level", "contributing_factors", "recommendations", "assessment_date")},
         "student_code": student_code}
    ).model_dump()}


def _page(rows, total, params):
    return {
        "items": [_read(assessment, code) for assessment, code in rows],
        "total": total, "limit": params.limit, "offset": params.offset,
        "assessment_note": ASSESSMENT_NOTE,
    }


def _filters(params):
    return dict(limit=params.limit, offset=params.offset, risk_level=params.risk_level,
                model_version=params.model_version)


@router.get("/students/{student_id}/assessments", dependencies=SINGLE_VALUES, response_model=AssessmentList,
            responses=_responses(404, 422, 500, 503))
def list_student_assessments(student_id: uuid.UUID, params: Params, db: DB):
    """One student's assessment history, newest first. 404 if the student does not exist."""

    rows, total = repository.list_student_assessments(db, student_id, **_filters(params))
    return _page(rows, total, params)


@router.get("/assessments", dependencies=SINGLE_VALUES, response_model=AssessmentList, responses=_responses(422, 500, 503))
def list_assessments(params: Params, db: DB):
    """All stored assessments, newest first, filterable by risk level and model version."""

    rows, total = repository.list_assessments(db, **_filters(params))
    return _page(rows, total, params)


@router.get("/assessments/{assessment_id}", dependencies=NO_QUERY_PARAMETERS, response_model=AssessmentDetail,
            responses=_responses(404, 422, 500, 503))
def get_assessment(assessment_id: uuid.UUID, db: DB):
    assessment, student_code = repository.get_assessment(db, assessment_id)
    return {**_read(assessment, student_code), "assessment_note": ASSESSMENT_NOTE}
