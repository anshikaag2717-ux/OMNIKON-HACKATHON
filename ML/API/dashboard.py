"""
Dashboard endpoint (M3 Stage 6): aggregate counts for the advisor dashboard.

Counts only: no names, codes, notes or model inputs. The advisor priority
queue is GET /students?sort=risk, which is paginated and filterable.
"""

from typing import Annotated

from fastapi import APIRouter, Depends
from sqlalchemy.orm import Session

from .db import dashboard as repository
from .db.database import get_db
from .query import NO_QUERY_PARAMETERS
from .schemas import DashboardSummary, ErrorResponse

router = APIRouter(tags=["dashboard"])

DB = Annotated[Session, Depends(get_db)]


@router.get("/dashboard/summary", dependencies=NO_QUERY_PARAMETERS, response_model=DashboardSummary,
            responses={code: {"model": ErrorResponse} for code in (422, 500, 503)})
def dashboard_summary(db: DB):
    """Students by latest risk band, assessment and intervention counts (no student details)."""

    return repository.summary(db)
