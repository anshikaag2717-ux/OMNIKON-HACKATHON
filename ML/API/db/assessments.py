"""
Risk-assessment database operations (repository layer).

Assessments are historical snapshots: each scoring of a student creates a new
row, and no function here updates or deletes one. Routes call these functions
and never query the database themselves.

Integrity
    An assessment is always stored under the student_id taken from the URL
    (the request body cannot name a student). lock_student() takes a
    FOR KEY SHARE lock on that student's row before the model runs and keeps
    it until the insert commits, so the student cannot be deleted in between
    (delete_student's FOR UPDATE waits, then sees the new history and
    refuses). Ordinary student updates are not blocked by this lock.
"""

from sqlalchemy import func, select

from .models import RiskAssessment, Student
from .students import StudentNotFound


class AssessmentNotFound(LookupError):
    """No assessment with this id."""


def lock_student(session, student_id):
    """Check that the student exists and lock the row against deletion until commit. Raises StudentNotFound."""

    found = session.scalar(
        select(Student.id).where(Student.id == student_id).with_for_update(read=True, key_share=True)
    )
    if found is None:
        session.rollback()
        raise StudentNotFound()


def create_assessment(session, student_id, result):
    """
    Store one model-service result (student_risk.assess_student output) as a
    new history record, unchanged, and commit. Returns the stored row.

    contributing_factors holds the factors that raised the risk followed by
    those that reduced it, exactly as the service returned them (each factor
    states its own "effect").
    """

    assessment = RiskAssessment(
        student_id=student_id,
        model_version=result["model_version"],
        risk_probability=result["risk_probability"],
        relative_risk_percentile=result["relative_risk_percentile"],
        risk_level=result["risk_level"],
        contributing_factors=[*result["risk_factors"], *result["risk_reducing_factors"]],
        recommendations=result["recommendations"],
        # Time of this insert (not of the transaction start), so that every
        # record has its own timestamp and newest-first ordering is exact.
        assessment_date=func.clock_timestamp(),
    )
    session.add(assessment)
    try:
        session.commit()
    except Exception:
        session.rollback()
        raise
    session.refresh(assessment)
    return assessment


def _with_code():
    return select(RiskAssessment, Student.student_code).join(Student, RiskAssessment.student_id == Student.id)


def list_assessments(session, *, limit, offset, student_id=None, risk_level=None, model_version=None):
    """
    ([(assessment, student_code), ...], total) matching the filters, newest
    first (assessment_date, then id, so the order is deterministic).
    """

    filters = []
    if student_id is not None:
        filters.append(RiskAssessment.student_id == student_id)
    if risk_level is not None:
        filters.append(RiskAssessment.risk_level == risk_level)
    if model_version is not None:
        filters.append(RiskAssessment.model_version == model_version)

    total = session.scalar(select(func.count()).select_from(RiskAssessment).where(*filters))
    rows = session.execute(
        _with_code().where(*filters)
        .order_by(RiskAssessment.assessment_date.desc(), RiskAssessment.id.desc())
        .limit(limit).offset(offset)
    ).all()
    return rows, total


def list_student_assessments(session, student_id, **params):
    """One student's history (see list_assessments). Raises StudentNotFound."""

    if session.get(Student, student_id) is None:
        raise StudentNotFound()
    return list_assessments(session, student_id=student_id, **params)


def get_assessment(session, assessment_id):
    """(assessment, student_code). Raises AssessmentNotFound."""

    row = session.execute(_with_code().where(RiskAssessment.id == assessment_id)).first()
    if row is None:
        raise AssessmentNotFound()
    return row
