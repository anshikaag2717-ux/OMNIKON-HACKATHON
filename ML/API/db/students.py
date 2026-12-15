"""
Student database operations (repository layer).

Routes call these functions and never query the database themselves. Each
write commits its own transaction; on failure the transaction is rolled back
and a domain exception is raised, which the API turns into an HTTP error
without exposing SQL.

Deletion policy
    The foreign keys cascade (deleting a student would delete their risk
    assessments and interventions). Losing that history by accident is worse
    than an extra step, so delete_student() refuses while any related record
    exists and raises StudentHasHistory. The student row is locked first, so
    a record added concurrently cannot be deleted by the cascade.
"""

from sqlalchemy import func, select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm.exc import StaleDataError

from .models import Intervention, RiskAssessment, Student


STUDENT_CODE_UNIQUE_INDEX = "ix_students_student_code"
_UNIQUE_VIOLATION = "23505"


class StudentNotFound(LookupError):
    """No student with this id."""


class DuplicateStudentCode(ValueError):
    """Another student already has this student_code."""


class StudentHasHistory(RuntimeError):
    """The student has assessments or interventions, so deleting would remove history."""

    def __init__(self, assessments, interventions):
        self.assessments = assessments
        self.interventions = interventions
        super().__init__(f"student has {assessments} assessment(s) and {interventions} intervention(s)")


def _is_duplicate_code(exc):
    orig = getattr(exc, "orig", None)
    diag = getattr(orig, "diag", None)
    return getattr(orig, "sqlstate", None) == _UNIQUE_VIOLATION and \
        getattr(diag, "constraint_name", None) == STUDENT_CODE_UNIQUE_INDEX


def _commit(session, student):
    """Commit, translating a duplicate student_code into DuplicateStudentCode (after rollback)."""

    try:
        session.commit()
    except IntegrityError as exc:
        session.rollback()
        if _is_duplicate_code(exc):
            raise DuplicateStudentCode() from None
        raise
    session.refresh(student)          # server-generated values (timestamps, updated_at)
    return student


def create_student(session, data):
    """Insert a student from validated fields (dict). Returns the stored row."""

    student = Student(**data)
    session.add(student)
    return _commit(session, student)


def get_student(session, student_id):
    """The student with this UUID. Raises StudentNotFound."""

    student = session.get(Student, student_id)
    if student is None:
        raise StudentNotFound()
    return student


def list_students(session, *, limit, offset, department=None, semester=None):
    """
    (students, total) matching the filters, ordered by student_code (unique,
    so the order and therefore the pages are deterministic).
    """

    filters = []
    if department is not None:
        filters.append(Student.department == department)
    if semester is not None:
        filters.append(Student.semester == semester)

    total = session.scalar(select(func.count()).select_from(Student).where(*filters))
    rows = session.scalars(
        select(Student).where(*filters).order_by(Student.student_code, Student.id).limit(limit).offset(offset)
    ).all()
    return rows, total


def update_student(session, student_id, changes):
    """Apply validated changes (dict of fields to set). Raises StudentNotFound / DuplicateStudentCode."""

    student = get_student(session, student_id)
    for field, value in changes.items():
        setattr(student, field, value)
    try:
        return _commit(session, student)
    except StaleDataError:
        # The student was deleted by another request after we loaded it:
        # the UPDATE matched no row. Same answer as if it had never existed.
        session.rollback()
        raise StudentNotFound() from None


def related_record_counts(session, student_id):
    assessments = session.scalar(
        select(func.count()).select_from(RiskAssessment).where(RiskAssessment.student_id == student_id)
    )
    interventions = session.scalar(
        select(func.count()).select_from(Intervention).where(Intervention.student_id == student_id)
    )
    return assessments, interventions


def delete_student(session, student_id):
    """
    Delete a student with no assessments or interventions.
    Raises StudentNotFound, or StudentHasHistory (nothing is deleted).
    """

    # FOR UPDATE: a concurrent insert of an assessment/intervention for this
    # student must wait for us (and vice versa), so the check below stays true
    # until the delete commits.
    student = session.scalars(select(Student).where(Student.id == student_id).with_for_update()).first()
    if student is None:
        session.rollback()
        raise StudentNotFound()

    assessments, interventions = related_record_counts(session, student_id)
    if assessments or interventions:
        session.rollback()
        raise StudentHasHistory(assessments, interventions)

    session.delete(student)
    session.commit()
