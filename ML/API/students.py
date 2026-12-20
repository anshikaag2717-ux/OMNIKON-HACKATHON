"""
Student endpoints (M3). Thin routes: validate (schemas.py), call the
repository (db/students.py), return the stored student. Errors raised by the
repository are turned into HTTP responses by the handlers in main.py:

    StudentNotFound       404 not_found
    DuplicateStudentCode  409 conflict
    StudentHasHistory     409 conflict (delete refused)
    database not configured / unreachable  503 database_unavailable
"""

import uuid
from typing import Annotated

from fastapi import APIRouter, Depends, Query, Response
from sqlalchemy.orm import Session

from .db import students as repository
from .db.database import get_db
from .query import NO_QUERY_PARAMETERS, reject_repeated_query_parameters
from .schemas import ErrorResponse, StudentCreate, StudentList, StudentListParams, StudentRead, StudentUpdate


def _responses(*codes):
    descriptions = {
        404: "Student not found", 409: "Conflict", 422: "Invalid input",
        500: "Unexpected server error", 503: "Database not available, data temporarily busy (database_busy, Retry-After) or operation cancelled",
    }
    return {code: {"model": ErrorResponse, "description": descriptions[code]} for code in codes}


router = APIRouter(prefix="/students", tags=["students"])

DB = Annotated[Session, Depends(get_db)]
SINGLE_VALUES = [Depends(reject_repeated_query_parameters)]   # list parameters take one value each


@router.post("", dependencies=NO_QUERY_PARAMETERS, status_code=201, response_model=StudentRead, responses=_responses(409, 422, 500, 503))
def create_student(student: StudentCreate, response: Response, db: DB):
    """Create a student. 409 if the student_code is already used."""

    created = repository.create_student(db, student.model_dump())
    response.headers["Location"] = f"/students/{created.id}"
    return created


@router.get("", dependencies=SINGLE_VALUES, response_model=StudentList, responses=_responses(422, 500, 503))
def list_students(params: Annotated[StudentListParams, Query()], db: DB):
    """
    Students, paginated: filter by department, semester, latest risk band or a
    search text (student_code or name); order by student_code (default) or by
    latest risk. Each item adds the student's latest assessment (summary), the
    number of open interventions and the advisors assigned to them.
    """

    rows, total = repository.list_students(
        db, limit=params.limit, offset=params.offset, department=params.department, semester=params.semester,
        q=params.q, risk_level=params.risk_level, sort=params.sort,
    )
    status = repository.triage_status(db, [row.id for row in rows])
    items = []
    for row in rows:
        latest, open_count, advisors = status[row.id]
        items.append({
            **StudentRead.model_validate(row).model_dump(),
            "latest_assessment": None if latest is None else {
                "id": latest.id, "risk_level": latest.risk_level, "risk_probability": latest.risk_probability,
                "relative_risk_percentile": latest.relative_risk_percentile,
                "model_version": latest.model_version, "assessment_date": latest.assessment_date,
            },
            "open_interventions": open_count,
            "open_intervention_advisors": advisors,
        })
    return {"items": items, "total": total, "limit": params.limit, "offset": params.offset}


@router.get("/{student_id}", dependencies=NO_QUERY_PARAMETERS, response_model=StudentRead, responses=_responses(404, 422, 500, 503))
def get_student(student_id: uuid.UUID, db: DB):
    return repository.get_student(db, student_id)


@router.patch("/{student_id}", dependencies=NO_QUERY_PARAMETERS, response_model=StudentRead, responses=_responses(404, 409, 422, 500, 503))
def update_student(student_id: uuid.UUID, changes: StudentUpdate, db: DB):
    """Change only the fields sent. 409 if the new student_code is already used."""

    return repository.update_student(db, student_id, changes.changes())


@router.delete("/{student_id}", dependencies=NO_QUERY_PARAMETERS, status_code=204, responses=_responses(404, 409, 422, 500, 503))
def delete_student(student_id: uuid.UUID, db: DB):
    """
    Delete a student who has no risk assessments or interventions.
    Refused with 409 otherwise, so that history is never removed by accident.
    """

    repository.delete_student(db, student_id)
    return Response(status_code=204)
