"""Initial schema: students, risk assessments and interventions.

Generated with alembic revision --autogenerate from API/db/models.py and
reviewed by hand. Requires PostgreSQL 13 or later (gen_random_uuid() is
built in from 13). Downgrade drops the three tables and all their data.

Revision ID: 9287fc702943
Revises: 
Create Date: 2026-12-15 20:49:54.462502

"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa
from sqlalchemy.dialects import postgresql

# revision identifiers, used by Alembic.
revision: str = '9287fc702943'
down_revision: Union[str, Sequence[str], None] = None
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    """Upgrade schema."""
    op.create_table('students',
    sa.Column('id', sa.Uuid(), server_default=sa.text('gen_random_uuid()'), nullable=False),
    sa.Column('student_code', sa.String(length=50), nullable=False),
    sa.Column('name', sa.String(length=200), nullable=False),
    sa.Column('department', sa.String(length=100), nullable=False),
    sa.Column('semester', sa.String(length=20), nullable=False),
    sa.Column('enrollment_year', sa.SmallInteger(), nullable=False),
    sa.Column('created_at', sa.DateTime(timezone=True), server_default=sa.text('now()'), nullable=False),
    sa.Column('updated_at', sa.DateTime(timezone=True), server_default=sa.text('now()'), nullable=False),
    sa.CheckConstraint('enrollment_year BETWEEN 1900 AND 2100', name=op.f('ck_students_enrollment_year_range')),
    sa.CheckConstraint('length(btrim(department)) > 0', name=op.f('ck_students_department_not_blank')),
    sa.CheckConstraint('length(btrim(name)) > 0', name=op.f('ck_students_name_not_blank')),
    sa.CheckConstraint('length(btrim(semester)) > 0', name=op.f('ck_students_semester_not_blank')),
    sa.CheckConstraint('length(btrim(student_code)) > 0', name=op.f('ck_students_student_code_not_blank')),
    sa.PrimaryKeyConstraint('id', name=op.f('pk_students'))
    )
    op.create_index(op.f('ix_students_student_code'), 'students', ['student_code'], unique=True)
    op.create_table('risk_assessments',
    sa.Column('id', sa.Uuid(), server_default=sa.text('gen_random_uuid()'), nullable=False),
    sa.Column('student_id', sa.Uuid(), nullable=False),
    sa.Column('model_version', sa.String(length=20), nullable=False),
    sa.Column('risk_probability', sa.Float(), nullable=False),
    sa.Column('relative_risk_percentile', sa.Float(), nullable=False),
    sa.Column('risk_level', sa.String(length=10), nullable=False),
    sa.Column('contributing_factors', postgresql.JSONB(astext_type=sa.Text()), server_default=sa.text("'[]'::jsonb"), nullable=False),
    sa.Column('recommendations', postgresql.JSONB(astext_type=sa.Text()), server_default=sa.text("'[]'::jsonb"), nullable=False),
    sa.Column('assessment_date', sa.DateTime(timezone=True), server_default=sa.text('now()'), nullable=False),
    sa.CheckConstraint("jsonb_typeof(contributing_factors) = 'array'", name=op.f('ck_risk_assessments_contributing_factors_is_array')),
    sa.CheckConstraint("jsonb_typeof(recommendations) = 'array'", name=op.f('ck_risk_assessments_recommendations_is_array')),
    sa.CheckConstraint("risk_level IN ('High', 'Medium', 'Low')", name=op.f('ck_risk_assessments_risk_level_allowed')),
    sa.CheckConstraint('relative_risk_percentile >= 0 AND relative_risk_percentile <= 100', name=op.f('ck_risk_assessments_relative_risk_percentile_range')),
    sa.CheckConstraint('risk_probability >= 0 AND risk_probability <= 1', name=op.f('ck_risk_assessments_risk_probability_range')),
    sa.ForeignKeyConstraint(['student_id'], ['students.id'], name=op.f('fk_risk_assessments_student_id_students'), ondelete='CASCADE'),
    sa.PrimaryKeyConstraint('id', name=op.f('pk_risk_assessments'))
    )
    op.create_index('ix_risk_assessments_risk_level_assessment_date', 'risk_assessments', ['risk_level', sa.literal_column('assessment_date DESC')], unique=False)
    op.create_index('ix_risk_assessments_student_id_assessment_date', 'risk_assessments', ['student_id', sa.literal_column('assessment_date DESC')], unique=False)
    op.create_table('interventions',
    sa.Column('id', sa.Uuid(), server_default=sa.text('gen_random_uuid()'), nullable=False),
    sa.Column('student_id', sa.Uuid(), nullable=False),
    sa.Column('assessment_id', sa.Uuid(), nullable=True),
    sa.Column('intervention_type', sa.String(length=50), nullable=False),
    sa.Column('description', sa.Text(), nullable=False),
    sa.Column('assigned_to', sa.String(length=200), nullable=True),
    sa.Column('status', sa.String(length=20), server_default=sa.text("'planned'"), nullable=False),
    sa.Column('priority', sa.String(length=10), nullable=False),
    sa.Column('created_at', sa.DateTime(timezone=True), server_default=sa.text('now()'), nullable=False),
    sa.Column('due_date', sa.Date(), nullable=True),
    sa.Column('completed_at', sa.DateTime(timezone=True), nullable=True),
    sa.Column('outcome_notes', sa.Text(), nullable=True),
    sa.CheckConstraint("(status = 'completed') = (completed_at IS NOT NULL)", name=op.f('ck_interventions_completed_at_matches_status')),
    sa.CheckConstraint("priority IN ('Critical', 'High', 'Medium', 'Low')", name=op.f('ck_interventions_priority_allowed')),
    sa.CheckConstraint("status IN ('planned', 'in_progress', 'completed', 'cancelled')", name=op.f('ck_interventions_status_allowed')),
    sa.CheckConstraint('length(btrim(intervention_type)) > 0', name=op.f('ck_interventions_intervention_type_not_blank')),
    sa.ForeignKeyConstraint(['assessment_id'], ['risk_assessments.id'], name=op.f('fk_interventions_assessment_id_risk_assessments'), ondelete='SET NULL'),
    sa.ForeignKeyConstraint(['student_id'], ['students.id'], name=op.f('fk_interventions_student_id_students'), ondelete='CASCADE'),
    sa.PrimaryKeyConstraint('id', name=op.f('pk_interventions'))
    )
    op.create_index(op.f('ix_interventions_assessment_id'), 'interventions', ['assessment_id'], unique=False)
    op.create_index('ix_interventions_status_due_date', 'interventions', ['status', 'due_date'], unique=False)
    op.create_index('ix_interventions_student_id_created_at', 'interventions', ['student_id', sa.literal_column('created_at DESC')], unique=False)


def downgrade() -> None:
    """Downgrade schema."""
    op.drop_index('ix_interventions_student_id_created_at', table_name='interventions')
    op.drop_index('ix_interventions_status_due_date', table_name='interventions')
    op.drop_index(op.f('ix_interventions_assessment_id'), table_name='interventions')
    op.drop_table('interventions')
    op.drop_index('ix_risk_assessments_student_id_assessment_date', table_name='risk_assessments')
    op.drop_index('ix_risk_assessments_risk_level_assessment_date', table_name='risk_assessments')
    op.drop_table('risk_assessments')
    op.drop_index(op.f('ix_students_student_code'), table_name='students')
    op.drop_table('students')
