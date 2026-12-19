"""
Dashboard aggregates (repository layer): counts only, never student details.

Every figure is counted by the database. The counts are separate queries in
one READ COMMITTED transaction, so a write that lands between them can make
two figures disagree slightly (the same caveat as list totals).
"""

from sqlalchemy import func, select

from .interventions import OPEN_STATUSES
from .models import INTERVENTION_PRIORITIES, INTERVENTION_STATUSES, RISK_LEVELS, Intervention, RiskAssessment, Student
from .students import NOT_ASSESSED, _latest_assessments


def summary(session):
    """Counts for the advisor dashboard (see DashboardSummary)."""

    total_students = session.scalar(select(func.count()).select_from(Student))
    total_assessments = session.scalar(select(func.count()).select_from(RiskAssessment))

    latest = _latest_assessments()
    by_level = dict(session.execute(select(latest.c.risk_level, func.count()).group_by(latest.c.risk_level)).all())
    assessed = sum(by_level.values())
    latest_levels = {level: by_level.get(level, 0) for level in RISK_LEVELS}
    latest_levels[NOT_ASSESSED] = total_students - assessed

    by_status = dict(session.execute(
        select(Intervention.status, func.count()).group_by(Intervention.status)).all())
    statuses = {status: by_status.get(status, 0) for status in INTERVENTION_STATUSES}

    is_open = Intervention.status.in_(OPEN_STATUSES)
    overdue = session.scalar(select(func.count()).select_from(Intervention).where(
        is_open, Intervention.due_date < func.current_date()))
    unassigned = session.scalar(select(func.count()).select_from(Intervention).where(
        is_open, Intervention.assigned_to.is_(None)))
    open_by_priority = dict(session.execute(
        select(Intervention.priority, func.count()).where(is_open).group_by(Intervention.priority)).all())

    return {
        "total_students": total_students,
        "assessed_students": assessed,
        "latest_risk_levels": latest_levels,
        "total_assessments": total_assessments,
        "interventions_by_status": statuses,
        "open_interventions": sum(statuses[s] for s in OPEN_STATUSES),
        "overdue_interventions": overdue,
        "unassigned_open_interventions": unassigned,
        "open_interventions_by_priority": {p: open_by_priority.get(p, 0) for p in INTERVENTION_PRIORITIES},
        "generated_at": session.scalar(select(func.now())),
    }
