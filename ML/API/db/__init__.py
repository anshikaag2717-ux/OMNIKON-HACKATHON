"""
Student Root database layer (PostgreSQL, SQLAlchemy 2.0, Alembic).

    database.py  configuration (DATABASE_URL), engine, sessions, get_db dependency
    base.py      declarative Base and constraint naming convention
    models.py    Student, RiskAssessment, Intervention
    schemas.py   Pydantic read views of the models

Schema changes are made with Alembic migrations (ML/migrations), never with
Base.metadata.create_all().
"""

from .base import Base
from .models import Intervention, RiskAssessment, Student

__all__ = ["Base", "Intervention", "RiskAssessment", "Student"]
