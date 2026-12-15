"""
Pydantic views of the database models (read side).

``model_validate(orm_object)`` turns a loaded model into a plain,
serialisable object (from_attributes=True), so later API routes can return
database rows without exposing ORM objects. Write schemas (create/update)
belong with the endpoints that will use them (M3 Stage 2).
"""

import uuid
from datetime import date, datetime
from typing import Any, Literal, Optional

from pydantic import BaseModel, ConfigDict

from .models import INTERVENTION_PRIORITIES, INTERVENTION_STATUSES, RISK_LEVELS


class _ORM(BaseModel):
    model_config = ConfigDict(from_attributes=True)


class StudentRead(_ORM):
    id: uuid.UUID
    student_code: str
    name: str
    department: str
    semester: str
    enrollment_year: int
    created_at: datetime
    updated_at: datetime


class RiskAssessmentRead(_ORM):
    id: uuid.UUID
    student_id: uuid.UUID
    model_version: str
    risk_probability: float
    relative_risk_percentile: float
    risk_level: Literal[RISK_LEVELS]
    contributing_factors: list[dict[str, Any]]
    recommendations: list[dict[str, Any]]
    assessment_date: datetime


class InterventionRead(_ORM):
    id: uuid.UUID
    student_id: uuid.UUID
    assessment_id: Optional[uuid.UUID]
    intervention_type: str
    description: str
    assigned_to: Optional[str]
    status: Literal[INTERVENTION_STATUSES]
    priority: Literal[INTERVENTION_PRIORITIES]
    created_at: datetime
    due_date: Optional[date]
    completed_at: Optional[datetime]
    outcome_notes: Optional[str]
