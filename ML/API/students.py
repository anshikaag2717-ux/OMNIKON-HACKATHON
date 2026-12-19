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
    """Students ordered by student_code, filtered by department and/or semester, paginated."""

    rows, total = repository.list_students(
        db, limit=params.limit, offset=params.offset, department=params.department, semester=params.semester,
    )
    return {"items": rows, "total": total, "limit": params.limit, "offset": params.offset}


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
