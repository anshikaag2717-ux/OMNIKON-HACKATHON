"""
Intervention endpoints (M3 Stage 4). Thin routes: validate (schemas.py), call
the repository (db/interventions.py), return the stored intervention.

For synthetic/demo data only: there is no authentication yet, so anyone who
can reach the API can read and change every intervention.

Lists identify the student by id and student_code only (no name, department
or model inputs) and leave out outcome_notes. Errors from the repository
become HTTP responses in main.py:

    StudentNotFound          404 not_found
    InterventionNotFound     404 not_found
    AssessmentNotForStudent  422 invalid_input (assessment missing or another student's)
    InvalidTransition        409 conflict (status change not allowed)
    InterventionClosed       409 conflict (completed/cancelled: only outcome_notes can change)
"""

import uuid
from typing import Annotated

from fastapi import APIRouter, Depends, Query, Response
from sqlalchemy.orm import Session

from .db import interventions as repository
from .db.database import get_db
from .query import NO_QUERY_PARAMETERS, reject_repeated_query_parameters
from .schemas import (
    AllInterventionsParams,
    ErrorResponse,
    InterventionCreate,
    InterventionDetail,
    InterventionList,
    InterventionListParams,
    InterventionUpdate,
)


def _responses(*codes):
    descriptions = {
        404: "Student or intervention not found", 409: "Status change not allowed",
        422: "Invalid input", 500: "Unexpected server error", 503: "Database not available, data temporarily busy (database_busy, Retry-After) or operation cancelled",
    }
    return {code: {"model": ErrorResponse, "description": descriptions[code]} for code in codes}


router = APIRouter(tags=["interventions"])

DB = Annotated[Session, Depends(get_db)]
SINGLE_VALUES = [Depends(reject_repeated_query_parameters)]   # list parameters take one value each

_SUMMARY_FIELDS = ("id", "student_id", "assessment_id", "intervention_type", "description", "assigned_to",
                   "status", "priority", "created_at", "due_date", "completed_at")


def _summary(intervention, student_code):
    return {**{f: getattr(intervention, f) for f in _SUMMARY_FIELDS}, "student_code": student_code,
            "has_outcome_notes": intervention.outcome_notes is not None}


def _detail(intervention, student_code):
    return {**_summary(intervention, student_code), "outcome_notes": intervention.outcome_notes}


def _page(rows, total, params):
    return {"items": [_summary(i, code) for i, code in rows], "total": total,
            "limit": params.limit, "offset": params.offset}


def _filters(params):
    return {name: getattr(params, name) for name in InterventionListParams.model_fields}


@router.post("/students/{student_id}/interventions", dependencies=NO_QUERY_PARAMETERS, status_code=201, response_model=InterventionDetail,
             responses=_responses(404, 422, 500, 503))
def create_intervention(student_id: uuid.UUID, intervention: InterventionCreate, response: Response, db: DB):
    """
    Record an intervention for this student (status planned or in_progress).
    An assessment_id, if sent, must be one of this student's assessments (422 otherwise).
    """

    created, code = repository.create_intervention(db, student_id, intervention.model_dump())
    response.headers["Location"] = f"/interventions/{created.id}"
    return _detail(created, code)


@router.get("/students/{student_id}/interventions", dependencies=SINGLE_VALUES, response_model=InterventionList,
            responses=_responses(404, 422, 500, 503))
def list_student_interventions(student_id: uuid.UUID, params: Annotated[InterventionListParams, Query()], db: DB):
    """One student's interventions, newest first. 404 if the student does not exist."""

    rows, total = repository.list_student_interventions(db, student_id, **_filters(params))
    return _page(rows, total, params)


@router.get("/interventions", dependencies=SINGLE_VALUES, response_model=InterventionList, responses=_responses(422, 500, 503))
def list_interventions(params: Annotated[AllInterventionsParams, Query()], db: DB):
    """All interventions, newest first, filterable by student, status, priority, advisor and due date."""

    rows, total = repository.list_interventions(db, student_id=params.student_id, **_filters(params))
    return _page(rows, total, params)


@router.get("/interventions/{intervention_id}", dependencies=NO_QUERY_PARAMETERS, response_model=InterventionDetail,
            responses=_responses(404, 422, 500, 503))
def get_intervention(intervention_id: uuid.UUID, db: DB):
    return _detail(*repository.get_intervention(db, intervention_id))


@router.patch("/interventions/{intervention_id}", dependencies=NO_QUERY_PARAMETERS, response_model=InterventionDetail,
              responses=_responses(404, 409, 422, 500, 503))
def update_intervention(intervention_id: uuid.UUID, changes: InterventionUpdate, db: DB):
    """
    Change only the fields sent. Status moves forward only (planned -> in_progress ->
    completed/cancelled); completing sets completed_at. Completed and cancelled
    interventions are closed: they cannot be reopened, and only outcome_notes can change.
    """

    return _detail(*repository.update_intervention(db, intervention_id, changes.changes()))
