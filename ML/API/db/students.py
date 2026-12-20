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

from sqlalchemy import func, or_, select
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


NOT_ASSESSED = "not_assessed"
SORT_ORDERS = ("code", "risk")


def _latest_assessments():
    """Subquery: each student's newest assessment (assessment_date, then id, as in the history lists)."""

    return (
        select(RiskAssessment)
        .distinct(RiskAssessment.student_id)
        .order_by(RiskAssessment.student_id, RiskAssessment.assessment_date.desc(), RiskAssessment.id.desc())
        .subquery("latest")
    )


def _escape_like(value):
    return value.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")


def list_students(session, *, limit, offset, department=None, semester=None, q=None, risk_level=None, sort="code"):
    """
    (students, total) matching the filters.

    q             case-insensitive substring of student_code or name
    risk_level    band of the student's latest assessment, or NOT_ASSESSED
    sort          "code": by student_code (unique, so pages are deterministic);
                  "risk": latest risk_probability, highest first, students
                  without an assessment last, then student_code.
    """

    latest = _latest_assessments()
    filters = []
    if department is not None:
        filters.append(Student.department == department)
    if semester is not None:
        filters.append(Student.semester == semester)
    if q is not None:
        pattern = f"%{_escape_like(q)}%"
        filters.append(or_(Student.student_code.ilike(pattern, escape="\\"), Student.name.ilike(pattern, escape="\\")))
    if risk_level == NOT_ASSESSED:
        filters.append(latest.c.id.is_(None))
    elif risk_level is not None:
        filters.append(latest.c.risk_level == risk_level)

    base = select(Student).outerjoin(latest, latest.c.student_id == Student.id).where(*filters)
    total = session.scalar(select(func.count()).select_from(base.subquery()))
    if sort == "risk":
        order = (latest.c.risk_probability.desc().nulls_last(), Student.student_code, Student.id)
    else:
        order = (Student.student_code, Student.id)
    rows = session.scalars(base.order_by(*order).limit(limit).offset(offset)).all()
    return rows, total


def triage_status(session, student_ids):
    """
    {student_id: (latest assessment or None, number of open interventions,
    advisors assigned to those open interventions)} for the given students:
    what a student list shows next to each row.
    """

    from .interventions import OPEN_STATUSES   # avoids a circular import at module load

    ids = list(student_ids)
    if not ids:
        return {}
    latest = _latest_assessments()
    newest = {row.student_id: row for row in session.execute(select(latest).where(latest.c.student_id.in_(ids)))}
    open_counts = dict(session.execute(
        select(Intervention.student_id, func.count())
        .where(Intervention.student_id.in_(ids), Intervention.status.in_(OPEN_STATUSES))
        .group_by(Intervention.student_id)
    ).all())
    advisors = {}
    for sid, name in session.execute(
        select(Intervention.student_id, Intervention.assigned_to)
        .where(Intervention.student_id.in_(ids), Intervention.status.in_(OPEN_STATUSES),
               Intervention.assigned_to.is_not(None))
        .distinct()
        .order_by(Intervention.student_id, Intervention.assigned_to)
    ):
        advisors.setdefault(sid, []).append(name)
    return {sid: (newest.get(sid), open_counts.get(sid, 0), advisors.get(sid, [])) for sid in ids}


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
