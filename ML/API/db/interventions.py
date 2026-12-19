"""
Intervention database operations (repository layer).

An intervention is an action planned or taken for one student, optionally
linked to one of that student's risk assessments. Routes call these
functions and never query the database themselves.

Lifecycle (status)
    planned      -> in_progress, completed, cancelled
    in_progress  -> completed, cancelled
    completed, cancelled: closed. A closed intervention cannot be reopened
    (create a new one instead), and only its outcome_notes can still be
    edited. A field sent with the value it already has is not a change
    (so a client may send the whole intervention back): sending the current
    status again is not a transition, and an unchanged field is not refused
    on a closed intervention.

    completed_at is set by the server (the time of the update that completes
    the intervention) and never by the client. The database requires
    completed_at to be set exactly when status = 'completed'
    (ck_interventions_completed_at_matches_status); closing for good keeps that
    record instead of clearing it on a reopen.

Integrity
    * An intervention always belongs to the student in the URL; the request
      body cannot name a student.
    * A linked assessment must belong to that same student. The database's
      foreign key only checks that the assessment exists, so this is checked
      here, inside the transaction that writes the link. Assessments are
      never changed or deleted through the API, and a student with
      interventions cannot be deleted, so the check stays true.
    * Creation takes the same FOR KEY SHARE lock on the student as an
      assessment (the student cannot be deleted in between); an update locks
      the intervention row (FOR UPDATE), so concurrent status changes are
      applied one after the other and each sees the other's result.
"""

from sqlalchemy import func, select

from .assessments import lock_student
from .models import Intervention, RiskAssessment, Student
from .students import StudentNotFound


OPEN_STATUSES = ("planned", "in_progress")
CLOSED_STATUSES = ("completed", "cancelled")
TRANSITIONS = {
    "planned": ("in_progress", "completed", "cancelled"),
    "in_progress": ("completed", "cancelled"),
    "completed": (),
    "cancelled": (),
}
EDITABLE_WHEN_CLOSED = ("outcome_notes",)


class InterventionNotFound(LookupError):
    """No intervention with this id."""


class AssessmentNotForStudent(ValueError):
    """The assessment_id does not name an assessment of this intervention's student (or does not exist)."""


class InvalidTransition(ValueError):
    """The requested status change is not allowed."""

    def __init__(self, current, requested):
        self.current = current
        self.requested = requested
        super().__init__(f"{current} -> {requested}")


class InterventionClosed(ValueError):
    """Fields other than outcome_notes cannot change once an intervention is completed or cancelled."""

    def __init__(self, status, fields):
        self.status = status
        self.fields = fields
        super().__init__(f"{status}: {', '.join(fields)}")


def _check_assessment(session, assessment_id, student_id):
    owner = session.scalar(select(RiskAssessment.student_id).where(RiskAssessment.id == assessment_id))
    if owner != student_id:          # missing, or another student's: same answer
        session.rollback()
        raise AssessmentNotForStudent()


def _commit(session, intervention):
    try:
        session.commit()
    except Exception:
        session.rollback()
        raise
    session.refresh(intervention)
    return intervention


def _with_code():
    return select(Intervention, Student.student_code).join(Student, Intervention.student_id == Student.id)


def _new_intervention(student_id, data):
    # Separate so that tests can simulate a value the database refuses.
    return Intervention(
        student_id=student_id,
        **data,
        # Time of this insert (not the transaction start), so newest-first
        # ordering is exact; completed_at is set only by a completing update.
        created_at=func.clock_timestamp(),
        completed_at=None,
    )


def create_intervention(session, student_id, data):
    """
    Insert an intervention for this student from validated fields (dict) and
    commit. Returns (intervention, student_code).
    Raises StudentNotFound or AssessmentNotForStudent (nothing is stored).
    """

    lock_student(session, student_id)
    if data.get("assessment_id") is not None:
        _check_assessment(session, data["assessment_id"], student_id)
    intervention = _new_intervention(student_id, data)
    session.add(intervention)
    _commit(session, intervention)
    return intervention, intervention.student.student_code


def get_intervention(session, intervention_id):
    """(intervention, student_code). Raises InterventionNotFound."""

    row = session.execute(_with_code().where(Intervention.id == intervention_id)).first()
    if row is None:
        raise InterventionNotFound()
    return row


def list_interventions(session, *, limit, offset, student_id=None, status=None, priority=None,
                       assigned_to=None, due_from=None, due_to=None, state=None, sort="created"):
    """
    ([(intervention, student_code), ...], total) matching the filters, newest
    first (created_at, then id, so the order is deterministic). due_from and
    due_to are inclusive; interventions without a due date never match them.

    state   "open" (planned or in_progress), "closed" (completed or
            cancelled) or "overdue" (open, due before the server's date).
    sort    "created" (default, newest first) or "due" (earliest due date
            first, undated last, then newest first).
    """

    filters = []
    if student_id is not None:
        filters.append(Intervention.student_id == student_id)
    if status is not None:
        filters.append(Intervention.status == status)
    if priority is not None:
        filters.append(Intervention.priority == priority)
    if assigned_to is not None:
        filters.append(Intervention.assigned_to == assigned_to)
    if due_from is not None:
        filters.append(Intervention.due_date >= due_from)
    if due_to is not None:
        filters.append(Intervention.due_date <= due_to)
    if state == "open":
        filters.append(Intervention.status.in_(OPEN_STATUSES))
    elif state == "closed":
        filters.append(Intervention.status.in_(CLOSED_STATUSES))
    elif state == "overdue":
        filters.append(Intervention.status.in_(OPEN_STATUSES))
        filters.append(Intervention.due_date < func.current_date())

    newest = (Intervention.created_at.desc(), Intervention.id.desc())
    order = (Intervention.due_date.asc().nulls_last(), *newest) if sort == "due" else newest

    total = session.scalar(select(func.count()).select_from(Intervention).where(*filters))
    rows = session.execute(
        _with_code().where(*filters)
        .order_by(*order)
        .limit(limit).offset(offset)
    ).all()
    return rows, total


def list_student_interventions(session, student_id, **params):
    """One student's interventions (see list_interventions). Raises StudentNotFound."""

    if session.scalar(select(Student.id).where(Student.id == student_id)) is None:
        raise StudentNotFound()
    return list_interventions(session, student_id=student_id, **params)


def update_intervention(session, intervention_id, changes):
    """
    Apply validated changes (dict of fields sent) under the lifecycle rules
    above and commit. Returns (intervention, student_code).
    Raises InterventionNotFound, InvalidTransition, InterventionClosed or
    AssessmentNotForStudent (nothing is changed).
    """

    intervention = session.scalars(
        select(Intervention).where(Intervention.id == intervention_id).with_for_update()
    ).first()
    if intervention is None:
        session.rollback()
        raise InterventionNotFound()

    # Only real changes count: a field sent with its current value is ignored.
    changes = {field: value for field, value in changes.items() if getattr(intervention, field) != value}
    current = intervention.status
    requested = changes.get("status", current)
    if requested != current and requested not in TRANSITIONS[current]:
        session.rollback()
        raise InvalidTransition(current, requested)

    if current in CLOSED_STATUSES:
        locked = sorted(f for f in changes if f != "status" and f not in EDITABLE_WHEN_CLOSED)
        if changes.get("outcome_notes", "") is None:
            locked.append("outcome_notes")           # the recorded outcome can be corrected, not removed
        if locked:
            session.rollback()
            raise InterventionClosed(current, locked)

    if changes.get("assessment_id") is not None:
        _check_assessment(session, changes["assessment_id"], intervention.student_id)

    for field, value in changes.items():
        setattr(intervention, field, value)
    if requested == "completed" and current != "completed":
        intervention.completed_at = func.clock_timestamp()
    _commit(session, intervention)
    return intervention, intervention.student.student_code
